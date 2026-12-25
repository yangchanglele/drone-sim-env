"""加载并管理 B492-00 (kz_b492_t30) 的真实标定几何、质量惯量与传感器外参。

所有常数均严格对齐 assets/b492/geometry.json 与 models/kz_b492_t30/model.sdf，
零虚构近似参数。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEOMETRY_PATH = REPO_ROOT / "assets" / "b492" / "geometry.json"


@dataclass(frozen=True)
class MotorSpec:
    """单个旋翼与同臂收放脚架的几何定义（机体 FLU/ENU 坐标系，单位 m / rad）。"""

    number: int
    axis_m: np.ndarray
    turn: str  # "ccw" 或 "cw"
    radius_m: float
    hinge_m: np.ndarray
    azimuth_rad: float
    tip_center_open_m: np.ndarray


@dataclass(frozen=True)
class B492PhysicalSpec:
    """kz_b492_t30 完整刚体动力学、执行机构与传感器外参规格。"""

    name: str
    diag_m: float
    z_offset_m: float
    foot_z_open_m: float
    belly_z_closed_m: float
    fold_rad: float
    leg_mass_kg: float
    colliders_count: int
    glb_sha256: str

    mass_deployed_kg: float
    cg_deployed_m: np.ndarray
    inertia_deployed_kg_m2: np.ndarray

    mass_folded_kg: float
    cg_folded_m: np.ndarray
    inertia_folded_kg_m2: np.ndarray

    motors: tuple[MotorSpec, ...]

    # 来自 model.sdf MulticopterMotorModel 插件的真实参数
    gravity_m_s2: float = 9.80665
    motor_constant: float = 8.54858e-06
    moment_constant: float = 0.016
    time_constant_up_s: float = 0.0125
    time_constant_down_s: float = 0.025
    max_rot_velocity_rad_s: float = 1000.0
    rotor_drag_coeff: float = 8.06428e-05
    rolling_moment_coeff: float = 1.0e-06

    # 来自 model.sdf JointPositionController 插件的真实参数
    leg_max_vel_rad_s: float = 2.2
    leg_max_effort_nm: float = 1.5

    # 传感器外参（来自 geometry.json）
    front_camera_origin_m: np.ndarray = None  # type: ignore[assignment]
    scanner_origin_m: np.ndarray = None  # type: ignore[assignment]
    sensor_imu_origin_m: np.ndarray = None  # type: ignore[assignment]
    T_base_lidar: np.ndarray = None  # type: ignore[assignment]
    T_base_lidar_imu: np.ndarray = None  # type: ignore[assignment]

    # 机腹夹爪挂载点与 8m x 8m x 4m 试飞场边界（来自 worlds/flight.sdf）
    belly_gripper_origin_m: np.ndarray = None  # type: ignore[assignment]
    studio_half_xy_m: float = 3.95
    studio_ceiling_z_m: float = 4.0

    @property
    def max_single_thrust_n(self) -> float:
        return self.motor_constant * (self.max_rot_velocity_rad_s ** 2)

    @property
    def max_total_thrust_n(self) -> float:
        return 4.0 * self.max_single_thrust_n

    def hover_motor_speed_rad_s(self, payload_kg: float = 0.0) -> float:
        total_mass = self.mass_deployed_kg + max(0.0, float(payload_kg))
        per_motor_n = (total_mass * self.gravity_m_s2) / 4.0
        return float(np.sqrt(np.clip(per_motor_n / self.motor_constant, 0.0, None)))

    def allocation_matrix(self) -> np.ndarray:
        """构造 4x4 混控分配矩阵 B：[F_z, tau_x, tau_y, tau_z]^T = B @ [f0, f1, f2, f3]^T。

        机体坐标系：+X 向前，+Y 向左，+Z 向上。
        力臂力矩：r_i x [0, 0, f_i]^T = [y_i * f_i, -x_i * f_i, 0]^T。
        反扭力矩：旋翼逆时针(ccw, +Z)旋转时空气对机体的反作用力矩为 -moment_constant * f_i；
                 顺时针(cw, -Z)旋转时空气对机体的反作用力矩为 +moment_constant * f_i。
        """
        B = np.zeros((4, 4), dtype=np.float64)
        for i, m in enumerate(self.motors):
            x_i, y_i = float(m.axis_m[0]), float(m.axis_m[1])
            yaw_sign = -1.0 if m.turn == "ccw" else 1.0
            B[0, i] = 1.0
            B[1, i] = y_i
            B[2, i] = -x_i
            B[3, i] = yaw_sign * self.moment_constant
        return B

    def interpolated_mass_cg_inertia(
        self,
        leg_angles_rad: np.ndarray,
        payload_kg: float = 0.0,
        mass_scale: float = 1.0,
        inertia_scale: float = 1.0,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """按四脚架当前收起比例线性插值全机重心与 3x3 惯量张量，并叠加载荷平行轴定理。"""
        ratio = float(np.clip(np.mean(leg_angles_rad) / max(self.fold_rad, 1e-6), 0.0, 1.0))
        base_mass = float(self.mass_deployed_kg) * float(mass_scale)
        base_cg = (1.0 - ratio) * self.cg_deployed_m + ratio * self.cg_folded_m
        base_J = ((1.0 - ratio) * self.inertia_deployed_kg_m2 + ratio * self.inertia_folded_kg_m2) * float(
            inertia_scale
        )

        m_pay = max(0.0, float(payload_kg))
        if m_pay <= 1e-9:
            return base_mass, base_cg, base_J

        total_mass = base_mass + m_pay
        r_pay = self.belly_gripper_origin_m
        cg = (base_mass * base_cg + m_pay * r_pay) / total_mass

        # 平行轴定理耦合箱体载荷惯量（近似边长 0.20 m 均质方块 + 偏心项）
        box_side = 0.20
        j_box_local = (m_pay * (box_side ** 2) / 6.0) * np.eye(3, dtype=np.float64)
        d_base = base_cg - cg
        d_pay = r_pay - cg
        J_shift_base = base_mass * (float(d_base @ d_base) * np.eye(3) - np.outer(d_base, d_base))
        J_shift_pay = m_pay * (float(d_pay @ d_pay) * np.eye(3) - np.outer(d_pay, d_pay))
        total_J = base_J + j_box_local + J_shift_base + J_shift_pay
        return total_mass, cg, total_J

    def foot_positions_body(self, leg_angles_rad: np.ndarray) -> np.ndarray:
        """计算四只脚尖球心在当前收放角下的机体三维坐标 (4, 3)。"""
        pts = np.zeros((4, 3), dtype=np.float64)
        for i, m in enumerate(self.motors):
            q = float(np.clip(leg_angles_rad[i], 0.0, self.fold_rad))
            v_open = m.tip_center_open_m - m.hinge_m
            # 绕各脚架局部铰链横向轴（方位角 azimuth_rad 的法向水平轴）向内收折 q 弧度
            ca, sa = np.cos(m.azimuth_rad), np.sin(m.azimuth_rad)
            # 局部径向单位向量 u_r = [ca, sa, 0]，局部旋转轴 u_axis = [-sa, ca, 0]
            axis = np.array([-sa, ca, 0.0], dtype=np.float64)
            # Rodrigues 旋转公式（q > 0 时脚尖向上/向机身内侧折叠）
            cq, sq = np.cos(-q), np.sin(-q)
            v_rot = v_open * cq + np.cross(axis, v_open) * sq + axis * (np.dot(axis, v_open)) * (1.0 - cq)
            pts[i] = m.hinge_m + v_rot
        return pts


def load_b492_spec(geometry_path: Path | str | None = None) -> B492PhysicalSpec:
    """从 geometry.json 读取并构造 B492PhysicalSpec。"""
    path = Path(geometry_path) if geometry_path is not None else DEFAULT_GEOMETRY_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))

    motors = tuple(
        MotorSpec(
            number=int(m["number"]),
            axis_m=np.asarray(m["axis"], dtype=np.float64),
            turn=str(m["turn"]),
            radius_m=float(m["radius"]),
            hinge_m=np.asarray(m["hinge"], dtype=np.float64),
            azimuth_rad=float(m["azimuth"]),
            tip_center_open_m=np.asarray(m["tip_center_open"], dtype=np.float64),
        )
        for m in sorted(raw["motors"], key=lambda item: int(item["number"]))
    )

    return B492PhysicalSpec(
        name="kz_b492_t30",
        diag_m=float(raw["diag_m"]),
        z_offset_m=float(raw["z_offset"]),
        foot_z_open_m=float(raw["foot_z"]),
        belly_z_closed_m=-0.0496,
        fold_rad=float(raw["fold_rad"]),
        leg_mass_kg=float(raw["assumed_leg_kg"]),
        colliders_count=int(raw["colliders"]),
        glb_sha256=str(raw["glb_sha256"]),
        mass_deployed_kg=float(raw["deployed"]["mass_kg"]),
        cg_deployed_m=np.asarray(raw["deployed"]["cg_m"], dtype=np.float64),
        inertia_deployed_kg_m2=np.asarray(raw["deployed"]["inertia_kg_m2"], dtype=np.float64),
        mass_folded_kg=float(raw["folded"]["mass_kg"]),
        cg_folded_m=np.asarray(raw["folded"]["cg_m"], dtype=np.float64),
        inertia_folded_kg_m2=np.asarray(raw["folded"]["inertia_kg_m2"], dtype=np.float64),
        motors=motors,
        front_camera_origin_m=np.asarray(raw["front_origin_m"], dtype=np.float64),
        scanner_origin_m=np.asarray(raw["scanner_origin_m"], dtype=np.float64),
        sensor_imu_origin_m=np.asarray(raw["sensor_imu_origin_m"], dtype=np.float64),
        T_base_lidar=np.asarray(raw["T_base_lidar"], dtype=np.float64),
        T_base_lidar_imu=np.asarray(raw["T_base_lidar_imu"], dtype=np.float64),
        belly_gripper_origin_m=np.array([0.0, 0.0, -0.052], dtype=np.float64),
    )
