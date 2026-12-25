"""B492-00 ROS 2 (rclpy) + Gazebo Sim (gz.transport) 跨发行版联调桥接器。

消除原 B492-00 check.sh 对 Ubuntu 26.04 / Python 3.14 / ROS 2 Lyrical 的硬编码版本限制，
同时兼容 Ubuntu 22.04 (ROS 2 Humble)、24.04 (Jazzy) 与 26.04 (Lyrical) 下的 Gazebo Sim，
对接 kz_b492_t30 的四脚架伺服、脚底触地传感器、前倾 30° Livox Mid-360 点云与 PX4 Offboard 话题。
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
import numpy as np

from .specs import B492PhysicalSpec, load_b492_spec


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def probe_ros2_gz_environment() -> dict[str, Any]:
    """真实探测当前主机 ROS 2、Gazebo Sim、Livox 消息库与 PX4 SITL 可用状态（零伪造在线状态）。"""
    rclpy_ok = _has_module("rclpy")
    gz_transport_ok = _has_module("gz.transport") or _has_module("gz")
    livox_msg_ok = _has_module("livox_ros_driver2")
    px4_msgs_ok = _has_module("px4_msgs")
    gz_cli = shutil.which("gz")
    px4_cli = shutil.which("px4")

    gz_version = None
    if gz_cli:
        try:
            cp = subprocess.run([gz_cli, "sim", "--versions"], capture_output=True, text=True, timeout=4)
            if cp.returncode == 0 and cp.stdout.strip():
                gz_version = cp.stdout.strip().splitlines()[0].strip()
        except Exception:
            gz_version = None

    return {
        "ros_distro": os.environ.get("ROS_DISTRO") or None,
        "rclpy_available": rclpy_ok,
        "gz_transport_available": gz_transport_ok,
        "livox_ros_driver2_available": livox_msg_ok,
        "px4_msgs_available": px4_msgs_ok,
        "gz_cli_found": bool(gz_cli),
        "gz_sim_version": gz_version,
        "px4_sitl_found": bool(px4_cli),
        "ready_for_live_sitl": bool(rclpy_ok and gz_transport_ok and gz_cli),
    }


class B492GazeboBackend:
    """对接真实 Gazebo Sim + ROS 2 (kz_b492_t30) 的在线软件在环后端。

    仅在 probe_ros2_gz_environment()['ready_for_live_sitl'] 为 True 的 Linux / WSL2 环境实例化。
    """

    def __init__(
        self,
        world_name: str = "b492_t30_flight",
        model_name: str = "kz_b492_t30",
        world_sdf: Path | str | None = None,
        headless: bool = True,
        spec: B492PhysicalSpec | None = None,
    ):
        env_report = probe_ros2_gz_environment()
        if not env_report["ready_for_live_sitl"]:
            raise RuntimeError(
                f"当前主机未就绪 ROS 2 + Gazebo Sim 运行时：{env_report}。"
                "请切换至 WSL2 Ubuntu (Humble/Jazzy/Lyrical) 或使用 backend='b492_physics' 离线刚体模式。"
            )

        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu
        from geometry_msgs.msg import Twist
        from gz.transport import Node as GzNode
        from gz.msgs.clock_pb2 import Clock
        from gz.msgs.contacts_pb2 import Contacts
        from gz.msgs.double_pb2 import Double
        from gz.msgs.image_pb2 import Image as GzImage
        from gz.msgs.model_pb2 import Model
        from gz.msgs.pose_v_pb2 import Pose_V

        self.spec = spec or load_b492_spec()
        self.world_name = world_name
        self.model_name = model_name
        self._Double = Double
        self._rclpy = rclpy

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = rclpy.create_node("b492_rl_env_bridge")
        self.cmd_vel_pub = self.ros_node.create_publisher(Twist, f"/{model_name}/cmd_vel", 10)
        self._Twist = Twist

        self.sim_time = 0.0
        self.pose_enu = np.array([0.0, 0.0, -self.spec.foot_z_open_m, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.prev_pose_t = 0.0
        self.vel_enu = np.zeros(3, dtype=np.float64)
        self.leg_angles = np.zeros(4, dtype=np.float64)
        self.rotor_speeds = np.zeros(4, dtype=np.float64)
        self.hit_counts = np.zeros(4, dtype=np.int64)
        self.latest_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        self.imu_count = 0
        self.cloud_count = 0
        self.box_rel_height = 0.0

        self.ros_node.create_subscription(Imu, "/livox/imu", self._on_ros_imu, qos_profile_sensor_data)
        if env_report["livox_ros_driver2_available"]:
            from livox_ros_driver2.msg import CustomMsg

            self.ros_node.create_subscription(
                CustomMsg, "/livox/lidar_custom", self._on_livox_custom, qos_profile_sensor_data
            )

        self.gz_node = GzNode()
        m_prefix = f"/model/{model_name}"
        w_prefix = f"/world/{world_name}"
        self.gear_pub = self.gz_node.advertise(f"{m_prefix}/gear/target_rad", Double)
        self.gripper_pub = self.gz_node.advertise(f"{m_prefix}/gripper/target_norm", Double)

        self.gz_node.subscribe(Clock, "/clock", self._on_clock)
        self.gz_node.subscribe(Model, f"{w_prefix}{m_prefix}/joint_state", self._on_joint)
        self.gz_node.subscribe(Pose_V, f"{w_prefix}/dynamic_pose/info", self._on_pose)
        self.gz_node.subscribe(GzImage, "/front/image_raw", self._on_image)
        for idx in range(4):
            self.gz_node.subscribe(
                Contacts,
                f"{w_prefix}{m_prefix}/link/leg_{idx}/sensor/touch_{idx}/contact",
                self._make_foot_cb(idx),
            )

        self._sim_proc: subprocess.Popen[str] | None = None
        if world_sdf is not None:
            sdf_path = Path(world_sdf).resolve()
            cmd = ["gz", "sim", "-s", "-r"]
            if headless:
                cmd.append("--headless-rendering")
            cmd.extend(["-v", "2", str(sdf_path)])
            self._sim_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _on_clock(self, msg) -> None:
        self.sim_time = float(msg.sim.sec) + float(msg.sim.nsec) * 1e-9

    def _on_joint(self, msg) -> None:
        q = {j.name: (j.axis1.position, j.axis1.velocity) for j in msg.joint}
        if "leg_0_hinge" in q:
            self.leg_angles = np.array([q[f"leg_{i}_hinge"][0] for i in range(4)], dtype=np.float64)
        if "rotor_0_joint" in q:
            self.rotor_speeds = np.array([q[f"rotor_{i}_joint"][1] for i in range(4)], dtype=np.float64)

    def _on_pose(self, msg) -> None:
        t = float(msg.header.stamp.sec) + float(msg.header.stamp.nsec) * 1e-9
        for p in msg.pose:
            if p.name == self.model_name:
                new_pos = np.array([p.position.x, p.position.y, p.position.z], dtype=np.float64)
                dt = t - self.prev_pose_t
                if 1e-4 < dt < 1.0 and self.prev_pose_t > 0.0:
                    self.vel_enu = (new_pos - self.pose_enu[:3]) / dt
                self.pose_enu = np.array(
                    [new_pos[0], new_pos[1], new_pos[2], p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w],
                    dtype=np.float64,
                )
                self.prev_pose_t = t

    def _make_foot_cb(self, idx: int):
        def _cb(msg) -> None:
            if msg.contact:
                self.hit_counts[idx] += 1

        return _cb

    def _on_image(self, msg) -> None:
        if msg.width and len(msg.data) == msg.width * msg.height * 3:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            ys = np.linspace(0, msg.height - 1, 224).astype(np.int32)
            xs = np.linspace(0, msg.width - 1, 224).astype(np.int32)
            self.latest_rgb = arr[np.ix_(ys, xs)].copy()

    def _on_ros_imu(self, _msg) -> None:
        self.imu_count += 1

    def _on_livox_custom(self, msg) -> None:
        self.cloud_count += 1
        if msg.points:
            zs = np.array([pt.z for pt in msg.points], dtype=np.float64)
            finite = zs[np.isfinite(zs)]
            if len(finite) > 0:
                self.box_rel_height = float(max(0.0, self.pose_enu[2] - np.percentile(finite, 10)))

    def set_gear(self, angle_rad: float) -> None:
        clipped = float(np.clip(angle_rad, 0.0, self.spec.fold_rad))
        self.gear_pub.publish(self._Double(data=clipped))

    def step_command(self, vx: float, vy: float, vz: float, yaw_rate: float, gripper: float, duration_s: float) -> None:
        tw = self._Twist()
        tw.linear.x = float(vx)
        tw.linear.y = float(vy)
        tw.linear.z = float(vz)
        tw.angular.z = float(yaw_rate)
        self.cmd_vel_pub.publish(tw)
        self.gripper_pub.publish(self._Double(data=float(np.clip(gripper, 0.0, 1.0))))

        t_end = time.monotonic() + duration_s
        while time.monotonic() < t_end:
            self._rclpy.spin_once(self.ros_node, timeout_sec=0.01)

    def close(self) -> None:
        if self._sim_proc is not None and self._sim_proc.poll() is None:
            self._sim_proc.terminate()
            try:
                self._sim_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._sim_proc.kill()
        self.ros_node.destroy_node()
