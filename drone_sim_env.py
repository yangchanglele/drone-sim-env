"""无人机仿真环境接口（Gazebo + PX4 SITL / MAVROS）。

对外提供 reset / step / close 三个方法，符合 QwenSimEnv（sim/env_adapter.py）
定义的接口契约，观测与动作字段顺序见《05_仿真对接说明.md》。

接口约定
  reset() -> {"state": (9,) float32, "image": (H,W,3) uint8, "instruction": str}
  step(a) -> (obs, reward, done, info)，其中 info["success"] 为 bool
  状态 9 维：[x, y, z, yaw, vx, vy, vz, gripper_state, box_rel_height]
  动作 5 维：[vx, vy, vz, yaw_rate, gripper]，控制频率 10 Hz，每步 0.1 s
  gripper 动作 0(全开)~1(全闭)，状态中映射为 -1(全开)/+1(全闭)

依赖飞控/结构侧确认的项（setpoint 类型、夹爪话题、平台与成功判据）
以 TODO 标注，待接口冻结后替换。
"""
import rospy
import numpy as np
import cv2
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

try:
    from sim.env_adapter import QwenSimEnv
except Exception:
    # sim 目录不在 PYTHONPATH 时退化为基础类，保证本文件可独立导入
    QwenSimEnv = object


class DroneSimEnv(QwenSimEnv):
    """策略侧仅调用 reset / step / close 三个方法。"""

    STEP_DURATION = 0.1          # 10 Hz；一次 step 必须在物理上推进 0.1 秒
    MAX_STEPS = 300              # 一局最多 30 秒，防止永远不结束
    HOLD_STEPS = 30              # 保持 3 秒 = 30 步

    def __init__(self):
        if not rospy.core.is_initialized():
            rospy.init_node('drone_sim_interface', anonymous=True)
        self.bridge = CvBridge()

        # 订阅：位置(ENU, z 向上)、速度(ENU)、夹爪朝下相机
        self.pose_sub = rospy.Subscriber('/mavros/local_position/pose', PoseStamped, self._pose_callback)
        self.vel_sub = rospy.Subscriber('/mavros/local_position/velocity_local', TwistStamped, self._vel_callback)
        self.image_sub = rospy.Subscriber('/camera/color/image_raw', Image, self._image_callback)

        # 发布：MAVROS 的 cmd_vel 收 ENU 速度（z 向上为正），与状态坐标系一致；
        # MAVROS 内部按 mav_frame 参数转成 PX4 的 NED，不在此处取反。
        self.vel_pub = rospy.Publisher('/mavros/setpoint_velocity/cmd_vel', TwistStamped, queue_size=1)

        # TODO: 夹爪真实控制话题/服务和状态反馈；现在先用占位话题
        self.gripper_pub = rospy.Publisher('/gripper/cmd', TwistStamped, queue_size=1)

        self.current_pose = None
        self.current_vel = None
        self.current_image = None
        self.gripper_cmd = 0.0            # 0 全开，1 全闭（动作口径）
        self.box_rel_height = 0.0         # TODO: 用深度图/雷达算真实箱体相对高度

        self.task_command = '对准箱体中心'  # 中文短句，键名是 instruction
        self._steps = 0
        self._grasp_z = None
        self._hold_since = None

        # PX4 Offboard 要求先持续发设定值（>2Hz）再切模式；先发一条悬停
        self._publish_velocity(0.0, 0.0, 0.0, 0.0)
        rospy.sleep(0.3)

        # 等待首帧位姿/速度/图像数据；相机缺失时超时后继续初始化
        for _ in range(50):
            if self.current_pose is not None and self.current_vel is not None and self.current_image is not None:
                break
            rospy.sleep(0.1)

    # ---------- ROS 回调 ----------
    def _pose_callback(self, msg):
        self.current_pose = msg.pose

    def _vel_callback(self, msg):
        self.current_vel = msg.twist

    def _image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        except Exception:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
            if cv_image.ndim == 2:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
            else:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        self.current_image = cv2.resize(cv_image, (224, 224), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _quaternion_to_yaw(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return float(np.arctan2(siny_cosp, cosy_cosp))

    # ---------- 对外接口 ----------
    def reset(self):
        """重置环境并返回首帧观测 dict {state, image, instruction}。

        按 QwenSimEnv 契约，reset 仅返回观测（不返回 reward/done/info）。
        """
        # TODO: 将飞行器与箱体复位至初始位姿（P1 空场景可先悬停）
        self.gripper_cmd = 0.0
        self.box_rel_height = 0.0
        self._steps = 0
        self._grasp_z = None
        self._hold_since = None
        self._publish_velocity(0.0, 0.0, 0.0, 0.0)
        rospy.sleep(self.STEP_DURATION)
        return self._obs()

    def step(self, action):
        """执行一步：action = [vx, vy, vz, yaw_rate, gripper]"""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size != 5:
            raise ValueError('action 必须是 5 个数：[vx, vy, vz, yaw_rate, gripper]，现在是 %d 个' % a.size)
        low = np.array([-1.0, -1.0, -1.0, -0.5, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 0.5, 1.0], dtype=np.float32)
        vx, vy, vz, yaw_rate, gripper = np.clip(a, low, high)

        self._publish_velocity(float(vx), float(vy), float(vz), float(yaw_rate))
        self._publish_gripper(float(gripper))
        self.gripper_cmd = float(gripper)
        rospy.sleep(self.STEP_DURATION)   # 必须保持 0.1 秒，不能只推进一帧
        self._steps += 1
        self._update_box_height()

        success = self._check_success()
        done = bool(success or self._steps >= self.MAX_STEPS)
        reward = 1.0 if success else 0.0
        return self._obs(), reward, done, {"success": bool(success)}

    def close(self):
        self._publish_velocity(0.0, 0.0, 0.0, 0.0)
        rospy.signal_shutdown('simulation closed')

    # ---------- 内部辅助 ----------
    def _publish_velocity(self, vx, vy, vz, yaw_rate):
        cmd = TwistStamped()
        cmd.header.stamp = rospy.Time.now()
        cmd.twist.linear.x = vx
        cmd.twist.linear.y = vy
        cmd.twist.linear.z = vz          # 向上为正（ENU）
        cmd.twist.angular.z = yaw_rate
        self.vel_pub.publish(cmd)

    def _publish_gripper(self, gripper):
        cmd = TwistStamped()
        cmd.header.stamp = rospy.Time.now()
        cmd.twist.linear.x = gripper     # TODO: 换成夹爪_controller 真正的消息类型
        self.gripper_pub.publish(cmd)

    def _obs(self):
        return {
            "state": self._pack_state(),
            "image": self.current_image if self.current_image is not None else np.zeros((224, 224, 3), np.uint8),
            "instruction": self.task_command,
        }

    def _pack_state(self):
        """顺序固定：[x, y, z, yaw, vx, vy, vz, gripper_state, box_rel_height]"""
        if self.current_pose is None or self.current_vel is None:
            return np.zeros(9, dtype=np.float32)
        p = self.current_pose.position
        v = self.current_vel.linear
        # 夹爪反馈口径：-1 全开，+1 全闭（TODO: 有真实反馈时改成读反馈）
        gripper_state = 2.0 * self.gripper_cmd - 1.0
        return np.array([
            p.x, p.y, p.z,
            self._quaternion_to_yaw(self.current_pose.orientation),
            v.x, v.y, v.z,
            gripper_state,
            self.box_rel_height,
        ], dtype=np.float32)

    def _height(self):
        return float(self.current_pose.position.z) if self.current_pose is not None else 0.0

    def _update_box_height(self):
        # TODO: 由深度图/雷达融合计算真实值；P1 空场景保持 0
        self.box_rel_height = 0.0

    def _check_success(self):
        """成功判据：夹稳 + 提升 0.5 m + 保持 3 s 不脱落。"""
        grasped = self.gripper_cmd >= 0.9 and self.box_rel_height <= 0.15
        if not grasped:
            self._grasp_z = None
            self._hold_since = None
            return False
        if self._grasp_z is None:
            self._grasp_z = self._height()
            self._hold_since = self._steps
        return (self._height() - self._grasp_z >= 0.5
                and self._steps - self._hold_since >= self.HOLD_STEPS)


if __name__ == '__main__':
    env = DroneSimEnv()
    obs, reward, done, info = env.reset()
    print('state shape:', obs['state'].shape)
    print('image shape:', obs['image'].shape)
    print('instruction:', obs['instruction'])
    for i in range(10):
        obs, reward, done, info = env.step([0.5, 0.0, 0.0, 0.0, 0.5])
        print('step %2d: %s success=%s' % (i + 1, np.round(obs['state'], 3), info['success']))
        if done:
            break
    env.close()
