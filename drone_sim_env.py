"""无人机仿真环境统一接口（支持 B492-00 六自由度刚体物理 / ROS 2 Gazebo Sim / ROS 1 MAVROS 三后端）。

对外严格保持策略侧 QwenSimEnv（sim/env_adapter.py）接口契约：
  reset() -> {"state": (9,) float32, "image": (224,224,3) uint8, "instruction": str}
  step(a) -> (obs, reward, done, info)，其中 info["success"] 为 bool
  状态 9 维：[x, y, z, yaw, vx, vy, vz, gripper_state, box_rel_height]
  动作 5 维：[vx, vy, vz, yaw_rate, gripper]，控制频率 10 Hz，每步 0.1 s
  gripper 动作 0(全开)~1(全闭)，状态中映射为 -1(全开)..+1(全闭)

相比初始版本的改进：
1. 修复原版 __main__ 自检中 `obs, reward, done, info = env.reset()` 与 reset() 单字典返回值的解包崩溃；
2. 默认内置 `backend="b492_physics"`（基于 B492-00 真实质量惯量、前倾 30° Livox Mid-360 射线测距、
   四脚架收放与 set_payload 载荷耦合的 400 Hz 刚体动力学），在无 ROS 的 Windows/macOS/Linux 上开箱即用；
3. 新增 `backend="ros2_gz"` 对接 B492-00 的 Gazebo Sim + ROS 2 (rclpy) + Livox Mid-360 点云链路；
4. 完整保留 `backend="ros1_mavros"` 向后兼容原有 ROS 1 / MAVROS 环境。
"""

from __future__ import annotations

import importlib.util
import math
import numpy as np

from b492_sim.dynamics import B492RigidBodySim
from b492_sim.ros2_gz_bridge import B492GazeboBackend, probe_ros2_gz_environment
from b492_sim.sensors import B492SensorSuite
from b492_sim.specs import load_b492_spec

try:
    from sim.env_adapter import QwenSimEnv
except Exception:
    QwenSimEnv = object


class DroneSimEnv(QwenSimEnv):
    """策略侧仅调用 reset / step / close（可选 set_payload）四个方法。"""

    STEP_DURATION = 0.1          # 10 Hz；一次 step 在物理上精确推进 0.1 秒
    MAX_STEPS = 300              # 单局最多 30 秒
    HOLD_STEPS = 30              # 抓取抬升后保持 3 秒 = 30 步
    BOX_SIZE_M = (0.24, 0.24, 0.20)

    def __init__(
        self,
        backend: str = "auto",
        task_command: str = "对准箱体中心并抓取抬升",
        seed: int | None = None,
        world_sdf: str | None = None,
    ):
        """初始化仿真接口。

        backend:
          - "auto"        : 默认优先使用确定性可复现的 "b492_physics"；
          - "b492_physics": 纯 Python/NumPy B492-00 六自由度刚体动力学 + Mid-360 射线传感器；
          - "ros2_gz"     : 连接 B492-00 Gazebo Sim + ROS 2 (rclpy) 在线软件在环；
          - "ros1_mavros" : 兼容旧版 ROS 1 rospy + MAVROS 话题。
        """
        valid_backends = ("auto", "b492_physics", "ros2_gz", "ros1_mavros")
        if backend not in valid_backends:
            raise ValueError(f"backend 必须是 {valid_backends} 之一，收到 {backend}")

        if backend == "auto":
            self.backend_name = "b492_physics"
        else:
            self.backend_name = backend

        self.task_command = str(task_command)
        self.rng = np.random.default_rng(seed)
        self.spec = load_b492_spec()

        self.gripper_cmd = 0.0
        self.box_rel_height = 0.0
        self.box_pos = np.array([0.45, 0.0, 0.5 * self.BOX_SIZE_M[2]], dtype=np.float64)
        self.box_mass_kg = 0.50
        self.box_attached = False
        self._steps = 0
        self._grasp_z: float | None = None
        self._hold_since: int | None = None

        self._phys: B492RigidBodySim | None = None
        self._sensors: B492SensorSuite | None = None
        self._gz: B492GazeboBackend | None = None

        if self.backend_name == "b492_physics":
            self._phys = B492RigidBodySim(spec=self.spec, dt_physics=0.0025)
            self._sensors = B492SensorSuite(spec=self.spec, seed=0 if seed is None else int(seed))
            self._phys.reset_in_air(pos=np.array([0.0, 0.0, 0.85], dtype=np.float64), folded_legs=True)
        elif self.backend_name == "ros2_gz":
            self._gz = B492GazeboBackend(world_sdf=world_sdf, spec=self.spec)
        else:
            self._init_ros1_mavros()

    def _init_ros1_mavros(self) -> None:
        if importlib.util.find_spec("rospy") is None:
            raise RuntimeError("当前环境未安装 ROS 1 rospy，请改用 backend='b492_physics' 或 backend='ros2_gz'。")
        import cv2
        import rospy
        from cv_bridge import CvBridge
        from geometry_msgs.msg import PoseStamped, TwistStamped
        from sensor_msgs.msg import Image

        self._rospy = rospy
        self._cv2 = cv2
        self._TwistStamped = TwistStamped
        if not rospy.core.is_initialized():
            rospy.init_node("drone_sim_interface", anonymous=True)
        self.bridge = CvBridge()
        self.current_pose = None
        self.current_vel = None
        self.current_image = None

        self.pose_sub = rospy.Subscriber("/mavros/local_position/pose", PoseStamped, self._pose_callback)
        self.vel_sub = rospy.Subscriber("/mavros/local_position/velocity_local", TwistStamped, self._vel_callback)
        self.image_sub = rospy.Subscriber("/camera/color/image_raw", Image, self._image_callback)
        self.vel_pub = rospy.Publisher("/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=1)
        self.gripper_pub = rospy.Publisher("/gripper/cmd", TwistStamped, queue_size=1)

        self._publish_ros1_velocity(0.0, 0.0, 0.0, 0.0)
        rospy.sleep(0.3)
        for _ in range(50):
            if self.current_pose is not None and self.current_vel is not None and self.current_image is not None:
                break
            rospy.sleep(0.1)

    # ---------- ROS 1 回调 ----------
    def _pose_callback(self, msg) -> None:
        self.current_pose = msg.pose

    def _vel_callback(self, msg) -> None:
        self.current_vel = msg.twist

    def _image_callback(self, msg) -> None:
        cv2 = self._cv2
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        except Exception:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            if cv_image.ndim == 2:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
            else:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        self.current_image = cv2.resize(cv_image, (224, 224), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        return float(math.atan2(siny_cosp, cosy_cosp))

    def set_payload(self, mass_kg: float) -> None:
        """动态更新抓取载荷质量（kg）。"""
        self.box_mass_kg = float(max(0.0, mass_kg))
        if self._phys is not None and self.box_attached:
            self._phys.set_payload(self.box_mass_kg)

    # ---------- 对外核心契约接口 ----------
    def reset(self, seed: int | None = None, box_xy: tuple[float, float] | None = None) -> dict:
        """重置环境并返回首帧观测 dict {state, image, instruction}。"""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.gripper_cmd = 0.0
        self.box_attached = False
        self._steps = 0
        self._grasp_z = None
        self._hold_since = None

        if box_xy is not None:
            bx, by = float(box_xy[0]), float(box_xy[1])
        else:
            bx = float(self.rng.uniform(-0.45, 0.45))
            by = float(self.rng.uniform(-0.45, 0.45))
        self.box_pos = np.array([bx, by, 0.5 * self.BOX_SIZE_M[2]], dtype=np.float64)

        if self.backend_name == "b492_physics" and self._phys is not None:
            start_pos = np.array(
                [
                    bx + float(self.rng.uniform(-0.35, 0.35)),
                    by + float(self.rng.uniform(-0.35, 0.35)),
                    float(self.rng.uniform(0.65, 0.95)),
                ],
                dtype=np.float64,
            )
            self._phys.reset_in_air(pos=start_pos, folded_legs=True, gripper=0.0, payload_kg=0.0)
            self._update_box_height()
        elif self.backend_name == "ros2_gz" and self._gz is not None:
            self._gz.set_gear(self.spec.fold_rad)
            self._gz.step_command(0.0, 0.0, 0.0, 0.0, 0.0, self.STEP_DURATION)
            self._update_box_height()
        else:
            self._publish_ros1_velocity(0.0, 0.0, 0.0, 0.0)
            self._rospy.sleep(self.STEP_DURATION)
            self._update_box_height()

        return self._obs()

    def step(self, action) -> tuple[dict, float, bool, dict]:
        """执行一步 10 Hz 控制：action = [vx, vy, vz, yaw_rate, gripper]。"""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size != 5:
            raise ValueError(f"action 必须是 5 个数：[vx, vy, vz, yaw_rate, gripper]，收到 {a.size} 个")
        low = np.array([-1.0, -1.0, -1.0, -0.5, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 0.5, 1.0], dtype=np.float32)
        vx, vy, vz, yaw_rate, gripper = np.clip(a, low, high)
        self.gripper_cmd = float(gripper)

        prev_dist = self._horizontal_and_vertical_target_dist()

        if self.backend_name == "b492_physics" and self._phys is not None:
            self._phys.set_gear_target(self.spec.fold_rad)
            self._phys.step_velocity_command(
                vx=float(vx),
                vy=float(vy),
                vz=float(vz),
                yaw_rate=float(yaw_rate),
                gripper_cmd=float(gripper),
                duration_s=self.STEP_DURATION,
            )
            self._update_physical_grasp()
        elif self.backend_name == "ros2_gz" and self._gz is not None:
            self._gz.step_command(float(vx), float(vy), float(vz), float(yaw_rate), float(gripper), self.STEP_DURATION)
        else:
            self._publish_ros1_velocity(float(vx), float(vy), float(vz), float(yaw_rate))
            self._publish_ros1_gripper(float(gripper))
            self._rospy.sleep(self.STEP_DURATION)

        self._steps += 1
        self._update_box_height()

        curr_dist = self._horizontal_and_vertical_target_dist()
        success = self._check_success()
        done = bool(success or self._steps >= self.MAX_STEPS)

        # 稠密引导奖励 + 成功终局奖励，兼顾可训练性与成功判据
        reward = 4.0 * (prev_dist - curr_dist) + (0.15 if self.box_attached else 0.0)
        if success:
            reward += 10.0

        info = {
            "success": bool(success),
            "backend": self.backend_name,
            "box_attached": bool(self.box_attached),
            "box_rel_height": float(self.box_rel_height),
            "steps": int(self._steps),
        }
        return self._obs(), float(reward), done, info

    def close(self) -> None:
        if self.backend_name == "ros2_gz" and self._gz is not None:
            self._gz.close()
        elif self.backend_name == "ros1_mavros":
            self._publish_ros1_velocity(0.0, 0.0, 0.0, 0.0)
            self._rospy.signal_shutdown("simulation closed")

    # ---------- 内部物理与观测封装 ----------
    def _update_physical_grasp(self) -> None:
        if self._phys is None:
            return
        st = self._phys.state
        xy_err = float(np.linalg.norm(st.pos[:2] - self.box_pos[:2]))
        belly_z = float(st.pos[2]) + float(self.spec.belly_gripper_origin_m[2])
        box_top_z = float(self.box_pos[2]) + 0.5 * self.BOX_SIZE_M[2]
        clearance = belly_z - box_top_z

        if not self.box_attached:
            if xy_err <= 0.12 and -0.04 <= clearance <= 0.09 and st.gripper >= 0.85:
                self.box_attached = True
                self._phys.set_payload(self.box_mass_kg)
        else:
            if st.gripper < 0.65:
                self.box_attached = False
                self._phys.set_payload(0.0)
                self.box_pos[2] = 0.5 * self.BOX_SIZE_M[2]
            else:
                self.box_pos = np.array(
                    [st.pos[0], st.pos[1], max(0.5 * self.BOX_SIZE_M[2], belly_z - 0.5 * self.BOX_SIZE_M[2])],
                    dtype=np.float64,
                )

    def _horizontal_and_vertical_target_dist(self) -> float:
        p = self._position_enu()
        if not self.box_attached:
            target = np.array([self.box_pos[0], self.box_pos[1], self.BOX_SIZE_M[2] + 0.08], dtype=np.float64)
        else:
            base_z = self._grasp_z if self._grasp_z is not None else 0.28
            target = np.array([self.box_pos[0], self.box_pos[1], base_z + 0.55], dtype=np.float64)
        return float(np.linalg.norm(p - target))

    def _position_enu(self) -> np.ndarray:
        if self.backend_name == "b492_physics" and self._phys is not None:
            return self._phys.state.pos.copy()
        if self.backend_name == "ros2_gz" and self._gz is not None:
            return self._gz.pose_enu[:3].copy()
        if getattr(self, "current_pose", None) is not None:
            p = self.current_pose.position
            return np.array([p.x, p.y, p.z], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)

    def _publish_ros1_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None:
        cmd = self._TwistStamped()
        cmd.header.stamp = self._rospy.Time.now()
        cmd.twist.linear.x = vx
        cmd.twist.linear.y = vy
        cmd.twist.linear.z = vz
        cmd.twist.angular.z = yaw_rate
        self.vel_pub.publish(cmd)

    def _publish_ros1_gripper(self, gripper: float) -> None:
        cmd = self._TwistStamped()
        cmd.header.stamp = self._rospy.Time.now()
        cmd.twist.linear.x = gripper
        self.gripper_pub.publish(cmd)

    def _obs(self) -> dict:
        if self.backend_name == "b492_physics" and self._phys is not None and self._sensors is not None:
            image = self._sensors.render_camera_rgb(
                self._phys.state, box_center_world=self.box_pos, box_size_m=self.BOX_SIZE_M, mode="downward", size=(224, 224)
            )
        elif self.backend_name == "ros2_gz" and self._gz is not None:
            image = self._gz.latest_rgb
        else:
            image = (
                self.current_image
                if getattr(self, "current_image", None) is not None
                else np.zeros((224, 224, 3), np.uint8)
            )
        return {
            "state": self._pack_state(),
            "image": image,
            "instruction": self.task_command,
        }

    def _pack_state(self) -> np.ndarray:
        """顺序固定：[x, y, z, yaw, vx, vy, vz, gripper_state, box_rel_height]。"""
        if self.backend_name == "b492_physics" and self._phys is not None:
            st = self._phys.state
            _, _, yaw = self._phys.euler_rpy()
            gripper_state = 2.0 * float(st.gripper) - 1.0
            return np.array(
                [st.pos[0], st.pos[1], st.pos[2], yaw, st.vel[0], st.vel[1], st.vel[2], gripper_state, self.box_rel_height],
                dtype=np.float32,
            )

        if self.backend_name == "ros2_gz" and self._gz is not None:
            pe = self._gz.pose_enu
            ve = self._gz.vel_enu
            yaw = self._quaternion_to_yaw(pe[3], pe[4], pe[5], pe[6])
            gripper_state = 2.0 * self.gripper_cmd - 1.0
            return np.array(
                [pe[0], pe[1], pe[2], yaw, ve[0], ve[1], ve[2], gripper_state, self.box_rel_height],
                dtype=np.float32,
            )

        if getattr(self, "current_pose", None) is None or getattr(self, "current_vel", None) is None:
            return np.zeros(9, dtype=np.float32)
        p = self.current_pose.position
        o = self.current_pose.orientation
        v = self.current_vel.linear
        gripper_state = 2.0 * self.gripper_cmd - 1.0
        return np.array(
            [
                p.x,
                p.y,
                p.z,
                self._quaternion_to_yaw(o.x, o.y, o.z, o.w),
                v.x,
                v.y,
                v.z,
                gripper_state,
                self.box_rel_height,
            ],
            dtype=np.float32,
        )

    def _height(self) -> float:
        return float(self._position_enu()[2])

    def _update_box_height(self) -> None:
        if self.backend_name == "b492_physics" and self._phys is not None and self._sensors is not None:
            if self.box_attached:
                self.box_rel_height = 0.0
            else:
                scan = self._sensors.scan_lidar(
                    self._phys.state, box_center_world=self.box_pos, box_size_m=self.BOX_SIZE_M, add_noise=False
                )
                self.box_rel_height = float(scan.box_rel_height_m)
        elif self.backend_name == "ros2_gz" and self._gz is not None:
            self.box_rel_height = float(self._gz.box_rel_height)
        else:
            self.box_rel_height = 0.0

    def _check_success(self) -> bool:
        """成功判据：夹稳 + 提升 0.5 m + 保持 3 s 不脱落。"""
        if self.backend_name == "b492_physics":
            grasped = self.box_attached
        else:
            grasped = self.gripper_cmd >= 0.9 and self.box_rel_height <= 0.15

        if not grasped:
            self._grasp_z = None
            self._hold_since = None
            return False
        if self._grasp_z is None:
            self._grasp_z = self._height()
            self._hold_since = self._steps
        return (self._height() - self._grasp_z >= 0.5) and (self._steps - self._hold_since >= self.HOLD_STEPS)


if __name__ == "__main__":
    print("环境探测：", probe_ros2_gz_environment())
    env = DroneSimEnv(backend="b492_physics", seed=42)
    obs = env.reset(box_xy=(0.25, -0.15))
    print("state shape:", obs["state"].shape, "dtype:", obs["state"].dtype)
    print("image shape:", obs["image"].shape, "dtype:", obs["image"].dtype)
    print("instruction:", obs["instruction"])
    for step_idx in range(12):
        # 演示向箱体上方靠近并逐渐准备闭合夹爪
        st_vec = obs["state"]
        vx_c = np.clip(1.5 * (0.25 - st_vec[0]), -0.8, 0.8)
        vy_c = np.clip(1.5 * (-0.15 - st_vec[1]), -0.8, 0.8)
        vz_c = np.clip(1.5 * (0.28 - st_vec[2]), -0.6, 0.6)
        obs, reward, done, info = env.step([vx_c, vy_c, vz_c, 0.0, 0.2])
        print(f"step {step_idx + 1:2d}: state={np.round(obs['state'], 3)} reward={reward:+.3f} success={info['success']}")
        if done:
            break
    env.close()
