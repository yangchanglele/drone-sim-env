"""B492-00 (kz_b492_t30) 六自由度 SE(3) 刚体动力学、几何级联飞控与三项物理自检。

物理建模覆盖：
1. SE(3) 刚体平动与欧拉转动方程（RK4 姿态四元数积分，400 Hz 物理子步）；
2. 四旋翼非对称一阶电机转速滞后（升速 12.5 ms / 降速 25.0 ms）与旋翼气动线性阻力；
3. 四脚架收放伺服（0..1.8169 rad，限速 2.2 rad/s）及展开/收起惯量张量实时插值；
4. 四只脚底球头接地弹簧阻尼碰撞与触地计数（对齐 B492-00 hit_counts[0..3]）；
5. 机腹夹爪一阶惯性与 set_payload(0.3..1.0 kg) 动态挂载耦合；
6. 策略侧三项基准物理自检：定点悬停、逆时针 +15° 偏航、无阻力自由落体。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .specs import B492PhysicalSpec, load_b492_spec


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """归一化 [x, y, z, w] 四元数，保持 w >= 0 消除双覆盖跳变。"""
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    out = q / n
    if out[3] < 0.0:
        out = -out
    return out


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """将 [x, y, z, w] 单位四元数转为机体到世界 (ENU) 的 3x3 旋转矩阵 R。"""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """从 3x3 旋转矩阵提取 ZYX 航姿角 (roll, pitch, yaw)，单位 rad。"""
    pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """由 ZYX 欧拉角 (roll, pitch, yaw) 生成 [x, y, z, w] 单位四元数。"""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """四元数微分 dq/dt = 0.5 * q (x) [omega_x, omega_y, omega_z, 0]。"""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    wx, wy, wz = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    return 0.5 * np.array(
        [
            w * wx + y * wz - z * wy,
            w * wy + z * wx - x * wz,
            w * wz + x * wy - y * wx,
            -x * wx - y * wy - z * wz,
        ],
        dtype=np.float64,
    )


def wrap_angle_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """三维向量叉乘轻量内联实现，消除小数组通用广播开销。"""
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], dtype=np.float64)


def inv3x3(M: np.ndarray) -> np.ndarray:
    """3x3 惯量矩阵闭式伴随求逆。"""
    m00, m01, m02 = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    m10, m11, m12 = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    m20, m21, m22 = float(M[2, 0]), float(M[2, 1]), float(M[2, 2])
    c00 = m11 * m22 - m12 * m21
    c01 = -(m10 * m22 - m12 * m20)
    c02 = m10 * m21 - m11 * m20
    det = m00 * c00 + m01 * c01 + m02 * c02
    inv_det = 1.0 / det
    return np.array(
        [
            [c00 * inv_det, (m02 * m21 - m01 * m22) * inv_det, (m01 * m12 - m02 * m11) * inv_det],
            [c01 * inv_det, (m00 * m22 - m02 * m20) * inv_det, (m02 * m10 - m00 * m12) * inv_det],
            [c02 * inv_det, (m01 * m20 - m00 * m21) * inv_det, (m00 * m11 - m01 * m10) * inv_det],
        ],
        dtype=np.float64,
    )


@dataclass
class B492State:
    """B492 刚体瞬时完整状态快照。"""

    t: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0781], dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    omega_body: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    motor_omega: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    leg_angles: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    gripper: float = 0.0
    gripper_vel: float = 0.0
    payload_kg: float = 0.0
    armed: bool = True
    foot_contacts: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=bool))
    hit_counts: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=np.int64))
    specific_force_body: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 9.80665], dtype=np.float64))


class B492RigidBodySim:
    """B492-00 六自由度刚体与级联飞控仿真器。"""

    FOOT_RADIUS_M = 0.00542  # 来自 model.sdf foot_0..3 <sphere><radius>0.00542</radius>

    def __init__(
        self,
        spec: B492PhysicalSpec | None = None,
        dt_physics: float = 0.0025,
        enable_drag: bool = True,
        enable_ground: bool = True,
    ):
        self.spec = spec or load_b492_spec()
        self.dt_physics = float(dt_physics)
        self.enable_drag = bool(enable_drag)
        self.enable_ground = bool(enable_ground)

        self._B = self.spec.allocation_matrix()
        self._B_inv = np.linalg.inv(self._B)

        # 域随机化参数（reset 时可配置）
        self.mass_scale: float = 1.0
        self.inertia_scale: float = 1.0
        self.thrust_scale: np.ndarray = np.ones(4, dtype=np.float64)
        self.wind_world: np.ndarray = np.zeros(3, dtype=np.float64)

        self.gear_target_rad: float = 0.0
        self.yaw_target_rad: float = 0.0
        self.state = B492State()
        self.reset_on_ground()

    def set_domain_randomization(
        self,
        mass_scale: float = 1.0,
        inertia_scale: float = 1.0,
        thrust_scale: np.ndarray | None = None,
        wind_world: np.ndarray | None = None,
    ) -> None:
        self.mass_scale = float(np.clip(mass_scale, 0.7, 1.4))
        self.inertia_scale = float(np.clip(inertia_scale, 0.6, 1.5))
        self.thrust_scale = (
            np.ones(4, dtype=np.float64)
            if thrust_scale is None
            else np.clip(np.asarray(thrust_scale, dtype=np.float64), 0.75, 1.25)
        )
        self.wind_world = (
            np.zeros(3, dtype=np.float64)
            if wind_world is None
            else np.clip(np.asarray(wind_world, dtype=np.float64), -3.5, 3.5)
        )

    def set_payload(self, payload_kg: float) -> None:
        """动态设置机腹抓取载荷质量（kg），0 表示空载，正式抓取范围 0.3..1.0 kg。"""
        self.state.payload_kg = float(np.clip(payload_kg, 0.0, 1.5))

    def set_gear_target(self, target_rad: float) -> None:
        """设置四脚架目标收折角（0.0 = 展开着陆态，fold_rad = 1.8169 rad 收起巡航态）。"""
        self.gear_target_rad = float(np.clip(target_rad, 0.0, self.spec.fold_rad))

    def reset_on_ground(self, xy: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0) -> B492State:
        """复位至地面四脚静止待命姿态（对应 B492-00 首飞 rest 状态）。"""
        z_rest = -self.spec.foot_z_open_m
        self.gear_target_rad = 0.0
        self.yaw_target_rad = float(yaw)
        self.state = B492State(
            t=0.0,
            pos=np.array([float(xy[0]), float(xy[1]), z_rest], dtype=np.float64),
            vel=np.zeros(3, dtype=np.float64),
            quat=euler_to_quat(0.0, 0.0, yaw),
            omega_body=np.zeros(3, dtype=np.float64),
            motor_omega=np.zeros(4, dtype=np.float64),
            leg_angles=np.zeros(4, dtype=np.float64),
            gripper=0.0,
            gripper_vel=0.0,
            payload_kg=0.0,
            armed=True,
            foot_contacts=np.ones(4, dtype=bool),
            hit_counts=np.ones(4, dtype=np.int64),
            specific_force_body=np.array([0.0, 0.0, self.spec.gravity_m_s2], dtype=np.float64),
        )
        return self.state

    def reset_in_air(
        self,
        pos: np.ndarray,
        vel: np.ndarray | None = None,
        rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        folded_legs: bool = True,
        gripper: float = 0.0,
        payload_kg: float = 0.0,
    ) -> B492State:
        """复位至空中悬停初态（用于强化学习课程各阶段高吞吐随机开局）。"""
        leg_q = self.spec.fold_rad if folded_legs else 0.0
        self.gear_target_rad = leg_q
        self.yaw_target_rad = float(rpy[2])
        w_hover = self.spec.hover_motor_speed_rad_s(payload_kg=payload_kg) * math.sqrt(self.mass_scale)
        self.state = B492State(
            t=0.0,
            pos=np.asarray(pos, dtype=np.float64).copy(),
            vel=np.zeros(3, dtype=np.float64) if vel is None else np.asarray(vel, dtype=np.float64).copy(),
            quat=euler_to_quat(float(rpy[0]), float(rpy[1]), float(rpy[2])),
            omega_body=np.zeros(3, dtype=np.float64),
            motor_omega=np.full(4, w_hover, dtype=np.float64),
            leg_angles=np.full(4, leg_q, dtype=np.float64),
            gripper=float(np.clip(gripper, 0.0, 1.0)),
            gripper_vel=0.0,
            payload_kg=float(max(0.0, payload_kg)),
            armed=True,
            foot_contacts=np.zeros(4, dtype=bool),
            hit_counts=np.zeros(4, dtype=np.int64),
            specific_force_body=np.array([0.0, 0.0, self.spec.gravity_m_s2], dtype=np.float64),
        )
        return self.state

    def compute_motor_cmd_from_acc(
        self,
        acc_world_des: np.ndarray,
        yaw_des: float,
        yaw_rate_des: float = 0.0,
    ) -> np.ndarray:
        """SE(3) 几何姿态级联分配：由期望世界系加速度 + 期望偏航角解算四路电机目标转速 (rad/s)。"""
        st = self.state
        if not st.armed:
            return np.zeros(4, dtype=np.float64)

        mass, cg_body, J = self.spec.interpolated_mass_cg_inertia(
            st.leg_angles,
            payload_kg=st.payload_kg,
            mass_scale=self.mass_scale,
            inertia_scale=self.inertia_scale,
        )
        R = quat_to_rotmat(st.quat)

        # 限制水平加速度使最大倾角 <= 24 度，兼顾机动响应与抗风扰姿态裕度
        g = self.spec.gravity_m_s2
        max_horiz_acc = g * math.tan(math.radians(24.0))
        a_xy = np.asarray(acc_world_des[:2], dtype=np.float64)
        n_xy = float(np.linalg.norm(a_xy))
        if n_xy > max_horiz_acc:
            a_xy = a_xy * (max_horiz_acc / n_xy)
        a_z = float(np.clip(acc_world_des[2], -0.65 * g, 1.2 * g))

        f_vec_world = mass * np.array([a_xy[0], a_xy[1], a_z + g], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_vec_world))
        b3_des = f_vec_world / max(f_norm, 1e-6)

        # 用期望偏航方向构造正交旋转矩阵 R_des = [b1_des, b2_des, b3_des]
        c_yaw = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0], dtype=np.float64)
        b2_raw = cross3(b3_des, c_yaw)
        b2_norm = float(np.linalg.norm(b2_raw))
        if b2_norm < 1e-6:
            b2_des = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0], dtype=np.float64)
        else:
            b2_des = b2_raw / b2_norm
        b1_des = cross3(b2_des, b3_des)
        R_des = np.column_stack([b1_des, b2_des, b3_des])

        # SO(3) 姿态误差 e_R = 0.5 * vee(R_des^T R - R^T R_des)
        skew_err = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_R = np.array([skew_err[2, 1], skew_err[0, 2], skew_err[1, 0]], dtype=np.float64)

        omega_des = np.array([0.0, 0.0, float(yaw_rate_des)], dtype=np.float64)
        e_omega = st.omega_body - (R.T @ R_des @ omega_des)

        # 精确前馈抵消重心偏置引起的静重力力矩，消除悬停倾角稳态漂移
        gravity_body = R.T @ np.array([0.0, 0.0, -mass * g], dtype=np.float64)
        cg_grav_torque = cross3(cg_body, gravity_body)

        k_R = np.array([3.2, 3.2, 1.8], dtype=np.float64)
        k_w = np.array([0.62, 0.62, 0.35], dtype=np.float64)
        tau_des = -(k_R * e_R) - (k_w * e_omega) + cross3(st.omega_body, J @ st.omega_body) - cg_grav_torque

        # 总升力补偿当前姿态倾角余弦，保持偏航与机动期间高度零跌落
        b3_curr = R[:, 2]
        cos_tilt = max(0.5, float(b3_curr[2]))
        f_total = float(np.clip(f_vec_world[2] / cos_tilt, 0.0, self.spec.max_total_thrust_n))

        # PX4 保升力优先偏航去饱和：限制瞬态偏航力矩不挤占垂直悬停总升力裕度
        headroom = min(0.25 * f_total, 0.5 * max(0.0, self.spec.max_total_thrust_n - f_total))
        max_yaw_tau = max(0.02, 2.0 * self.spec.moment_constant * headroom)
        tau_z_limited = float(np.clip(tau_des[2], -max_yaw_tau, max_yaw_tau))

        wrench = np.array([f_total, tau_des[0], tau_des[1], tau_z_limited], dtype=np.float64)
        motor_forces = self._B_inv @ wrench

        # 保偏航/姿态优先抗饱和裁剪
        motor_forces = np.clip(motor_forces, 0.0, self.spec.max_single_thrust_n)
        return np.sqrt(motor_forces / self.spec.motor_constant)

    def step_velocity_command(
        self,
        vx: float,
        vy: float,
        vz: float,
        yaw_rate: float,
        gripper_cmd: float | None = None,
        duration_s: float = 0.01,
    ) -> B492State:
        """按世界系 (ENU) 期望线速度 + 偏航角速度推进 duration_s 秒。"""
        n_sub = max(1, int(round(duration_s / self.dt_physics)))
        dt = duration_s / n_sub
        v_target = np.array([float(vx), float(vy), float(vz)], dtype=np.float64)
        kp_vel = np.array([4.2, 4.2, 5.0], dtype=np.float64)

        for _ in range(n_sub):
            self.yaw_target_rad = wrap_angle_pi(self.yaw_target_rad + float(yaw_rate) * dt)
            acc_des = kp_vel * (v_target - self.state.vel)
            w_cmd = self.compute_motor_cmd_from_acc(acc_des, self.yaw_target_rad, float(yaw_rate))
            self._step_physics_substep(w_cmd, gripper_cmd=gripper_cmd, dt=dt)
        return self.state

    def step_position_command(
        self,
        target_pos: np.ndarray,
        target_yaw: float = 0.0,
        gripper_cmd: float | None = None,
        duration_s: float = 0.01,
        max_vel: float = 1.8,
    ) -> B492State:
        """按世界系期望位置 + 期望偏航角闭环推进 duration_s 秒（用于自动起降验收与基线对照）。"""
        n_sub = max(1, int(round(duration_s / self.dt_physics)))
        dt = duration_s / n_sub
        p_des = np.asarray(target_pos, dtype=np.float64)
        kp_pos = np.array([2.4, 2.4, 2.8], dtype=np.float64)
        kd_vel = np.array([3.2, 3.2, 3.8], dtype=np.float64)

        for _ in range(n_sub):
            pos_err = p_des - self.state.pos
            v_des = kp_pos * pos_err
            v_norm = float(np.linalg.norm(v_des))
            if v_norm > max_vel:
                v_des = v_des * (max_vel / v_norm)
            acc_des = kd_vel * (v_des - self.state.vel)
            self.yaw_target_rad = float(target_yaw)
            w_cmd = self.compute_motor_cmd_from_acc(acc_des, self.yaw_target_rad, 0.0)
            self._step_physics_substep(w_cmd, gripper_cmd=gripper_cmd, dt=dt)
        return self.state

    def step_raw_motors(
        self,
        motor_omega_cmd: np.ndarray,
        gripper_cmd: float | None = None,
        duration_s: float = 0.01,
    ) -> B492State:
        """直接给定四路电机目标转速 (rad/s) 推进 duration_s 秒。"""
        n_sub = max(1, int(round(duration_s / self.dt_physics)))
        dt = duration_s / n_sub
        w_cmd = np.asarray(motor_omega_cmd, dtype=np.float64)
        for _ in range(n_sub):
            self._step_physics_substep(w_cmd, gripper_cmd=gripper_cmd, dt=dt)
        return self.state

    def _step_physics_substep(
        self,
        motor_omega_cmd: np.ndarray,
        gripper_cmd: float | None,
        dt: float,
    ) -> None:
        st = self.state

        # 1. 四脚架收放位置伺服
        max_dq = self.spec.leg_max_vel_rad_s * dt
        dq = np.clip(self.gear_target_rad - st.leg_angles, -max_dq, max_dq)
        st.leg_angles = np.clip(st.leg_angles + dq, 0.0, self.spec.fold_rad)

        # 2. 机腹夹爪带惯性二阶响应（0 = 全开，1 = 全闭）
        if gripper_cmd is not None:
            g_target = float(np.clip(gripper_cmd, 0.0, 1.0))
            g_acc = 18.0 * (g_target - st.gripper) - 7.5 * st.gripper_vel
            st.gripper_vel = float(np.clip(st.gripper_vel + g_acc * dt, -3.0, 3.0))
            st.gripper = float(np.clip(st.gripper + st.gripper_vel * dt, 0.0, 1.0))
            if st.gripper in (0.0, 1.0) and (st.gripper - g_target) * st.gripper_vel >= 0.0:
                st.gripper_vel = 0.0

        # 3. 电机一阶非对称时间常数更新
        if not st.armed:
            st.motor_omega[:] = 0.0
        else:
            w_target = np.clip(motor_omega_cmd, 0.0, self.spec.max_rot_velocity_rad_s)
            taus = np.where(
                w_target >= st.motor_omega,
                self.spec.time_constant_up_s,
                self.spec.time_constant_down_s,
            )
            alpha = 1.0 - np.exp(-dt / taus)
            st.motor_omega = np.clip(
                st.motor_omega + alpha * (w_target - st.motor_omega),
                0.0,
                self.spec.max_rot_velocity_rad_s,
            )

        # 4. 计算当前姿态下的质量、重心与惯量张量
        mass, cg_body, J = self.spec.interpolated_mass_cg_inertia(
            st.leg_angles,
            payload_kg=st.payload_kg,
            mass_scale=self.mass_scale,
            inertia_scale=self.inertia_scale,
        )
        J_inv = inv3x3(J)
        R = quat_to_rotmat(st.quat)

        # 5. 旋翼推力与反扭力矩
        f_motors = self.spec.motor_constant * self.thrust_scale * (st.motor_omega ** 2)
        wrench_body = self._B @ f_motors
        thrust_world = R @ np.array([0.0, 0.0, wrench_body[0]], dtype=np.float64)
        tau_body = wrench_body[1:4].copy()

        # 重心水平偏移引起的重力俯仰/横滚附加力矩
        gravity_world = np.array([0.0, 0.0, -mass * self.spec.gravity_m_s2], dtype=np.float64)
        gravity_body = R.T @ gravity_world
        tau_body += cross3(cg_body, gravity_body)

        # 6. 旋翼诱导线性气动阻力（与转速和相对风速成正比）
        drag_world = np.zeros(3, dtype=np.float64)
        if self.enable_drag:
            v_rel = st.vel - self.wind_world
            omega_sum = float(np.sum(st.motor_omega))
            drag_coeff = self.spec.rotor_drag_coeff * max(omega_sum, 400.0)
            drag_world = -drag_coeff * np.array([v_rel[0], v_rel[1], 0.35 * v_rel[2]], dtype=np.float64)

        # 7. 四只脚底球头与地面 z=0 的弹簧阻尼接触模型（高空巡航 z > 0.22m 时快速跳过近地几何求交）
        contact_force_world = np.zeros(3, dtype=np.float64)
        contact_tau_body = np.zeros(3, dtype=np.float64)
        if self.enable_ground and float(st.pos[2]) < 0.22:
            feet_body = self.spec.foot_positions_body(st.leg_angles)
            # 扣除脚底球半径使静止高度严格等于 -foot_z_open_m = 0.0780754 m
            foot_offset_z = self.spec.foot_z_open_m - float(np.mean(self.spec.foot_positions_body(np.zeros(4))[:, 2]))
            feet_body[:, 2] += foot_offset_z
            k_ground = 4800.0
            c_ground = 95.0
            c_horiz = 42.0
            for i in range(4):
                r_b = feet_body[i]
                r_w = R @ r_b
                p_foot = st.pos + r_w
                v_foot = st.vel + R @ np.cross(st.omega_body, r_b)
                penetration = -float(p_foot[2])
                if penetration > 0.0:
                    fn = max(0.0, k_ground * penetration - c_ground * float(v_foot[2]))
                    fh_x = -c_horiz * float(v_foot[0])
                    fh_y = -c_horiz * float(v_foot[1])
                    max_f_fric = 0.85 * fn
                    fh_norm = math.hypot(fh_x, fh_y)
                    if fh_norm > max_f_fric and fh_norm > 1e-9:
                        scale_f = max_f_fric / fh_norm
                        fh_x *= scale_f
                        fh_y *= scale_f
                    f_i_w = np.array([fh_x, fh_y, fn], dtype=np.float64)
                    contact_force_world += f_i_w
                    contact_tau_body += np.cross(r_b, R.T @ f_i_w)
                    if not st.foot_contacts[i]:
                        st.hit_counts[i] += 1
                    st.foot_contacts[i] = True
                else:
                    st.foot_contacts[i] = False

        # 8. 平动二阶运动学更新与转动 RK4 推进
        total_non_grav_world = thrust_world + drag_world + contact_force_world
        acc_world = (total_non_grav_world + gravity_world) / mass
        st.specific_force_body = R.T @ (total_non_grav_world / mass)

        st.pos = st.pos + st.vel * dt + 0.5 * acc_world * (dt * dt)
        st.vel = st.vel + acc_world * dt

        # 试飞场边界软约束（8m x 8m x 4m 室内实验场）
        half_xy = self.spec.studio_half_xy_m
        for axis_idx in (0, 1):
            if abs(st.pos[axis_idx]) > half_xy:
                st.pos[axis_idx] = math.copysign(half_xy, float(st.pos[axis_idx]))
                if st.vel[axis_idx] * st.pos[axis_idx] > 0.0:
                    st.vel[axis_idx] = 0.0
        if st.pos[2] > self.spec.studio_ceiling_z_m:
            st.pos[2] = self.spec.studio_ceiling_z_m
            if st.vel[2] > 0.0:
                st.vel[2] = 0.0

        total_tau_body = tau_body + contact_tau_body

        def omega_dot(w: np.ndarray) -> np.ndarray:
            return J_inv @ (total_tau_body - cross3(w, J @ w))

        k1_w = omega_dot(st.omega_body)
        k2_w = omega_dot(st.omega_body + 0.5 * dt * k1_w)
        k3_w = omega_dot(st.omega_body + 0.5 * dt * k2_w)
        k4_w = omega_dot(st.omega_body + dt * k3_w)
        w_next = st.omega_body + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        w_mid = 0.5 * (st.omega_body + w_next)

        k1_q = quat_derivative(st.quat, st.omega_body)
        k2_q = quat_derivative(st.quat + 0.5 * dt * k1_q, w_mid)
        k3_q = quat_derivative(st.quat + 0.5 * dt * k2_q, w_mid)
        k4_q = quat_derivative(st.quat + dt * k3_q, w_next)
        st.quat = quat_normalize(st.quat + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
        st.omega_body = np.clip(w_next, -18.0, 18.0)
        st.t += dt

    def euler_rpy(self) -> tuple[float, float, float]:
        return rotmat_to_euler_xyz(quat_to_rotmat(self.state.quat))


def run_physics_self_checks() -> dict[str, dict[str, float | bool]]:
    """执行《仿真任务与环境设计方案.md》第四节要求的三项策略侧物理自检：
    1. hover：定点悬停 3.0 s，最大位置漂移 < 0.02 m；
    2. yaw_ccw_15deg：悬停中逆时针偏航 +15°，稳态偏航误差 < 1.0°，高度漂移 < 0.03 m；
    3. freefall：2.0 m 高空断电无阻力自由落体 0.50 s，与解析解 z0 - 0.5*g*t^2 误差 < 1e-3 m。
    """
    results: dict[str, dict[str, float | bool]] = {}

    # 自检 1：定点悬停
    sim_hover = B492RigidBodySim()
    target_h = np.array([0.0, 0.0, 1.5], dtype=np.float64)
    sim_hover.reset_in_air(pos=target_h.copy())
    max_drift = 0.0
    for _ in range(300):
        sim_hover.step_position_command(target_h, target_yaw=0.0, duration_s=0.01)
        max_drift = max(max_drift, float(np.linalg.norm(sim_hover.state.pos - target_h)))
    results["hover"] = {
        "passed": bool(max_drift < 0.02),
        "max_pos_drift_m": round(max_drift, 6),
    }

    # 自检 2：逆时针 +15° 偏航
    sim_yaw = B492RigidBodySim()
    sim_yaw.reset_in_air(pos=target_h.copy())
    yaw_goal = math.radians(15.0)
    max_alt_drift = 0.0
    for _ in range(300):
        sim_yaw.step_position_command(target_h, target_yaw=yaw_goal, duration_s=0.01)
        max_alt_drift = max(max_alt_drift, abs(float(sim_yaw.state.pos[2]) - 1.5))
    _, _, final_yaw = sim_yaw.euler_rpy()
    yaw_err_deg = abs(math.degrees(wrap_angle_pi(final_yaw - yaw_goal)))
    results["yaw_ccw_15deg"] = {
        "passed": bool(yaw_err_deg < 1.0 and max_alt_drift < 0.03),
        "final_yaw_deg": round(math.degrees(final_yaw), 4),
        "yaw_error_deg": round(yaw_err_deg, 4),
        "max_alt_drift_m": round(max_alt_drift, 6),
    }

    # 自检 3：无气动阻力自由落体
    sim_fall = B492RigidBodySim(enable_drag=False, enable_ground=False)
    z0 = 2.0
    sim_fall.reset_in_air(pos=np.array([0.0, 0.0, z0], dtype=np.float64))
    sim_fall.state.armed = False
    sim_fall.state.motor_omega[:] = 0.0
    t_fall = 0.50
    sim_fall.step_raw_motors(np.zeros(4), duration_s=t_fall)
    z_analytic = z0 - 0.5 * sim_fall.spec.gravity_m_s2 * (t_fall ** 2)
    z_err = abs(float(sim_fall.state.pos[2]) - z_analytic)
    results["freefall"] = {
        "passed": bool(z_err < 1.0e-3),
        "measured_z_m": round(float(sim_fall.state.pos[2]), 6),
        "analytic_z_m": round(z_analytic, 6),
        "abs_error_m": round(z_err, 7),
    }

    return results
