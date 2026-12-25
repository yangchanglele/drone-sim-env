"""B492-00 四阶段课程学习强化学习环境（B492CurriculumEnv）。

完整落地《仿真任务与环境设计方案.md》规划的四级课程体系，且四个阶段共享完全统一的
16 维观测空间与 5 维动作空间，使神经网络权重可跨阶段无损继承迁移（Curriculum Transfer）：

- Stage 1 (stage1_nav_grip)：六自由度 B492 随机目标点飞行 / 夹爪带惯性精准开合停稳；
- Stage 2 (stage2_hover)   ：随机初速、姿态扰动、风扰与质量扰动下定点悬停停稳；
- Stage 3 (stage3_approach)：巡航收起四脚架、飞抵随机箱体正上方并下探进入机腹抓取窗口；
- Stage 4 (stage4_grasp_lift)：对准夹紧 → set_payload(0.3..1.0 kg) 真实重力惯量耦合 → 抬升 0.5 m → 保持 3.0 s。
"""

from __future__ import annotations

import math
import numpy as np

from .dynamics import B492RigidBodySim, wrap_angle_pi
from .sensors import B492SensorSuite
from .specs import B492PhysicalSpec, load_b492_spec


STAGE_NAMES: dict[int, str] = {
    1: "stage1_nav_grip",
    2: "stage2_hover",
    3: "stage3_approach",
    4: "stage4_grasp_lift",
}


class B492CurriculumEnv:
    """基于 B492-00 真实刚体动力学的四阶段课程强化学习环境（Gymnasium 兼容五元组 step）。"""

    DT_CTRL = 0.02  # 50 Hz 策略控制频率（内部每次推进 8 个 400 Hz RK4 物理子步）
    OBS_DIM = 16
    ACT_DIM = 5  # [vx_cmd, vy_cmd, vz_cmd, yaw_rate_cmd, gripper_cmd] in [-1, 1]

    MAX_VEL_XY = 1.6
    MAX_VEL_Z = 1.2
    MAX_YAW_RATE = 0.8
    BOX_SIZE_M = (0.24, 0.24, 0.20)

    def __init__(
        self,
        stage: int = 1,
        domain_rand: bool = True,
        seed: int | None = None,
        spec: B492PhysicalSpec | None = None,
    ):
        if stage not in STAGE_NAMES:
            raise ValueError(f"stage 必须为 1..4 之一，收到 {stage}")
        self.stage = int(stage)
        self.domain_rand = bool(domain_rand)
        self.spec = spec or load_b492_spec()
        self.rng = np.random.default_rng(seed)

        self.sim = B492RigidBodySim(spec=self.spec, dt_physics=0.005)
        self.sensors = B492SensorSuite(spec=self.spec, seed=0 if seed is None else int(seed))

        self.observation_space_dim = self.OBS_DIM
        self.action_space_dim = self.ACT_DIM
        self.action_space_low = np.full(self.ACT_DIM, -1.0, dtype=np.float32)
        self.action_space_high = np.full(self.ACT_DIM, 1.0, dtype=np.float32)

        self.max_steps = {1: 200, 2: 200, 3: 240, 4: 360}[self.stage]
        self.hold_target_steps = int(round(3.0 / self.DT_CTRL))  # Stage 4 保持 3.0 s = 150 步

        self.goal_pos = np.array([0.0, 0.0, 1.2], dtype=np.float64)
        self.goal_yaw = 0.0
        self.box_pos = np.array([0.5, 0.0, 0.10], dtype=np.float64)
        self.box_mass_kg = 0.5
        self.box_grasped = False
        self.grasp_z = 0.0
        self.hold_counter = 0
        self.gripper_target = 0.0
        self.subtask = "navigate"
        self.prev_dist = 0.0
        self.prev_grip_err = 0.0
        self.steps = 0

    def set_stage(self, stage: int) -> None:
        """动态切换课程阶段（保持同一个环境与物理实例，便于在线课程晋级）。"""
        if stage not in STAGE_NAMES:
            raise ValueError(f"stage 必须为 1..4 之一，收到 {stage}")
        self.stage = int(stage)
        self.max_steps = {1: 200, 2: 200, 3: 240, 4: 360}[self.stage]

    def set_payload(self, mass_kg: float) -> None:
        self.sim.set_payload(mass_kg)

    def _apply_randomization(self) -> None:
        if not self.domain_rand:
            self.sim.set_domain_randomization(1.0, 1.0, np.ones(4), np.zeros(3))
            return
        scale = 0.5 if self.stage == 1 else 1.0
        m_s = float(self.rng.uniform(1.0 - 0.10 * scale, 1.0 + 0.10 * scale))
        j_s = float(self.rng.uniform(1.0 - 0.20 * scale, 1.0 + 0.20 * scale))
        t_s = self.rng.uniform(1.0 - 0.08 * scale, 1.0 + 0.08 * scale, size=4)
        wind_lim = 0.6 if self.stage == 1 else (1.5 if self.stage in (2, 3) else 2.0)
        wind = np.array(
            [
                float(self.rng.uniform(-wind_lim, wind_lim)),
                float(self.rng.uniform(-wind_lim, wind_lim)),
                float(self.rng.uniform(-0.25 * wind_lim, 0.25 * wind_lim)),
            ],
            dtype=np.float64,
        )
        self.sim.set_domain_randomization(m_s, j_s, t_s, wind)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._apply_randomization()
        self.steps = 0
        self.hold_counter = 0
        self.box_grasped = False
        self.grasp_z = 0.0

        if self.stage == 1:
            self.subtask = "navigate" if self.rng.random() < 0.7 else "gripper"
            start_pos = np.array(
                [
                    float(self.rng.uniform(-1.0, 1.0)),
                    float(self.rng.uniform(-1.0, 1.0)),
                    float(self.rng.uniform(0.7, 1.6)),
                ],
                dtype=np.float64,
            )
            init_grip = float(self.rng.uniform(0.1, 0.9))
            self.sim.reset_in_air(pos=start_pos, folded_legs=True, gripper=init_grip)
            self.goal_yaw = 0.0
            if self.subtask == "navigate":
                for _ in range(40):
                    cand = np.array(
                        [
                            float(self.rng.uniform(-1.5, 1.5)),
                            float(self.rng.uniform(-1.5, 1.5)),
                            float(self.rng.uniform(0.6, 1.8)),
                        ],
                        dtype=np.float64,
                    )
                    if np.linalg.norm(cand - start_pos) > 0.65:
                        self.goal_pos = cand
                        break
                self.gripper_target = 0.0
            else:
                self.goal_pos = start_pos.copy()
                for _ in range(40):
                    gt = float(self.rng.uniform(0.0, 1.0))
                    if abs(gt - init_grip) > 0.35:
                        self.gripper_target = gt
                        break
            self.box_pos = np.array([2.5, 2.5, 0.10], dtype=np.float64)

        elif self.stage == 2:
            self.subtask = "hover_stabilize"
            self.goal_pos = np.array(
                [
                    float(self.rng.uniform(-0.8, 0.8)),
                    float(self.rng.uniform(-0.8, 0.8)),
                    float(self.rng.uniform(0.9, 1.6)),
                ],
                dtype=np.float64,
            )
            offset = self.rng.uniform(-0.35, 0.35, size=3)
            init_vel = self.rng.uniform(-0.65, 0.65, size=3)
            init_rpy = (
                float(self.rng.uniform(-0.18, 0.18)),
                float(self.rng.uniform(-0.18, 0.18)),
                float(self.rng.uniform(-0.35, 0.35)),
            )
            self.goal_yaw = 0.0
            self.gripper_target = 0.0
            self.sim.reset_in_air(
                pos=np.clip(self.goal_pos + offset, [-2.0, -2.0, 0.45], [2.0, 2.0, 2.5]),
                vel=init_vel,
                rpy=init_rpy,
                folded_legs=True,
                gripper=0.0,
            )
            self.box_pos = np.array([2.5, 2.5, 0.10], dtype=np.float64)

        elif self.stage == 3:
            self.subtask = "approach_box"
            bx = float(self.rng.uniform(-1.1, 1.1))
            by = float(self.rng.uniform(-1.1, 1.1))
            self.box_pos = np.array([bx, by, 0.5 * self.BOX_SIZE_M[2]], dtype=np.float64)
            # 机腹夹爪位于机体原点下方 0.052m，箱体顶面 z=0.20m，故机体中心抓取位 z = 0.20 + 0.052 + 0.04 = 0.292m
            self.goal_pos = np.array([bx, by, self.BOX_SIZE_M[2] + 0.092], dtype=np.float64)
            self.goal_yaw = 0.0
            self.gripper_target = 0.0
            start_pos = np.array(
                [
                    bx + float(self.rng.uniform(-1.0, 1.0)),
                    by + float(self.rng.uniform(-1.0, 1.0)),
                    float(self.rng.uniform(0.9, 1.5)),
                ],
                dtype=np.float64,
            )
            self.sim.reset_in_air(pos=start_pos, folded_legs=True, gripper=0.0)

        else:
            # Stage 4: 接近 -> 夹紧挂载 0.3..1.0 kg -> 抬升 0.5 m -> 保持 3.0 s
            self.subtask = "grasp_lift_hold"
            bx = float(self.rng.uniform(-0.8, 0.8))
            by = float(self.rng.uniform(-0.8, 0.8))
            self.box_pos = np.array([bx, by, 0.5 * self.BOX_SIZE_M[2]], dtype=np.float64)
            self.box_mass_kg = float(self.rng.uniform(0.30, 1.00)) if self.domain_rand else 0.50
            self.goal_pos = np.array([bx, by, self.BOX_SIZE_M[2] + 0.085], dtype=np.float64)
            self.goal_yaw = 0.0
            self.gripper_target = 0.0
            start_pos = np.array(
                [
                    bx + float(self.rng.uniform(-0.65, 0.65)),
                    by + float(self.rng.uniform(-0.65, 0.65)),
                    float(self.rng.uniform(0.65, 1.15)),
                ],
                dtype=np.float64,
            )
            self.sim.reset_in_air(pos=start_pos, folded_legs=True, gripper=0.0)

        self.prev_dist = float(np.linalg.norm(self.goal_pos - self.sim.state.pos))
        self.prev_grip_err = abs(self.sim.state.gripper - self.gripper_target)
        return self._obs(), self._info(False)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if a.size != self.ACT_DIM:
            raise ValueError(f"动作维度应为 {self.ACT_DIM}，收到 {a.size}")

        vx_cmd = float(a[0]) * self.MAX_VEL_XY
        vy_cmd = float(a[1]) * self.MAX_VEL_XY
        vz_cmd = float(a[2]) * self.MAX_VEL_Z
        yr_cmd = float(a[3]) * self.MAX_YAW_RATE
        # a[4] in [-1, 1] 映射到夹爪开度 [0, 1]
        grip_cmd = 0.5 * (float(a[4]) + 1.0)

        if self.stage == 1 and self.subtask == "gripper":
            vx_cmd, vy_cmd, vz_cmd, yr_cmd = 0.0, 0.0, 0.0, 0.0

        # 巡航高度 > 0.39 m 时自动收起四脚架避免遮挡机腹夹爪，低空非抓取着陆才展开
        if self.stage in (3, 4):
            self.sim.set_gear_target(self.spec.fold_rad)
        else:
            self.sim.set_gear_target(self.spec.fold_rad if self.sim.state.pos[2] > 0.39 else 0.0)

        self.sim.step_velocity_command(
            vx=vx_cmd,
            vy=vy_cmd,
            vz=vz_cmd,
            yaw_rate=yr_cmd,
            gripper_cmd=grip_cmd,
            duration_s=self.DT_CTRL,
        )
        self.steps += 1

        st = self.sim.state
        roll, pitch, yaw = self.sim.euler_rpy()
        speed = float(np.linalg.norm(st.vel))

        # Stage 4 抓取吸附与载荷脱落物理判定
        if self.stage == 4:
            grasp_anchor = np.array([self.box_pos[0], self.box_pos[1], self.BOX_SIZE_M[2] + 0.085], dtype=np.float64)
            xy_err = float(np.linalg.norm(st.pos[:2] - grasp_anchor[:2]))
            z_err = abs(float(st.pos[2]) - float(grasp_anchor[2]))
            if not self.box_grasped:
                if xy_err < 0.12 and z_err < 0.075 and st.gripper >= 0.82:
                    self.box_grasped = True
                    self.grasp_z = float(st.pos[2])
                    self.sim.set_payload(self.box_mass_kg)
                    # 抓取成功后目标点立即切换为抬升 +0.62 m 保持点，留出抗载荷扰动裕量
                    self.goal_pos = np.array([self.box_pos[0], self.box_pos[1], self.grasp_z + 0.62], dtype=np.float64)
                    self.gripper_target = 1.0
                    self.prev_dist = float(np.linalg.norm(self.goal_pos - st.pos))
                else:
                    # 接近箱体时张开夹爪，进入抓取窗口后引导闭合
                    self.gripper_target = 1.0 if (xy_err < 0.12 and z_err < 0.08) else 0.0
            else:
                if st.gripper < 0.65:
                    # 空中松爪导致箱体脱落
                    self.box_grasped = False
                    self.hold_counter = 0
                    self.sim.set_payload(0.0)
                    self.box_pos[2] = 0.5 * self.BOX_SIZE_M[2]
                    self.goal_pos = grasp_anchor
                    self.gripper_target = 0.0
                    self.prev_dist = float(np.linalg.norm(self.goal_pos - st.pos))
                else:
                    self.box_pos = np.array([st.pos[0], st.pos[1], max(0.10, st.pos[2] - 0.185)], dtype=np.float64)

        dist = float(np.linalg.norm(self.goal_pos - st.pos))
        grip_err = abs(st.gripper - self.gripper_target)

        # 分阶段稠密奖励 + 成功判据
        ctrl_penalty = 0.0015 * float(np.sum(a[:4] ** 2))
        success = False

        if self.stage == 1:
            if self.subtask == "navigate":
                reward = 8.0 * (self.prev_dist - dist) - ctrl_penalty - 0.002
                success = dist < 0.15
            else:
                reward = 8.0 * (self.prev_grip_err - grip_err) - 0.001 * (a[4] ** 2) - 0.002
                success = grip_err < 0.08 and abs(st.gripper_vel) < 0.12
            if success:
                reward += 10.0

        elif self.stage == 2:
            tilt = math.hypot(roll, pitch)
            reward = 7.5 * (self.prev_dist - dist) - 0.04 * speed - 0.05 * tilt - ctrl_penalty
            in_zone = dist < 0.11 and speed < 0.14 and tilt < math.radians(6.0)
            self.hold_counter = (self.hold_counter + 1) if in_zone else 0
            if in_zone:
                reward += 0.25
            success = self.hold_counter >= 25  # 连续稳停 0.5 s
            if success:
                reward += 12.0

        elif self.stage == 3:
            xy_err = float(np.linalg.norm(st.pos[:2] - self.goal_pos[:2]))
            z_err = abs(float(st.pos[2]) - float(self.goal_pos[2]))
            reward = 8.0 * (self.prev_dist - dist) - 0.03 * grip_err - ctrl_penalty
            success = xy_err < 0.10 and z_err < 0.06 and speed < 0.22 and st.gripper < 0.25
            if success:
                reward += 12.0

        else:
            reward = 7.5 * (self.prev_dist - dist) + 2.5 * (self.prev_grip_err - grip_err) - ctrl_penalty
            if self.box_grasped:
                lift_gain = float(st.pos[2]) - self.grasp_z
                reward += 0.08
                if lift_gain >= 0.50 and dist < 0.18:
                    self.hold_counter += 1
                    reward += 0.20
                else:
                    self.hold_counter = max(0, self.hold_counter - 1)
                success = self.hold_counter >= self.hold_target_steps
                if success:
                    reward += 20.0

        # 坠地翻滚保护截断
        crashed = float(st.pos[2]) < 0.045 or max(abs(roll), abs(pitch)) > math.radians(68.0)
        if crashed:
            reward -= 8.0

        self.prev_dist = dist
        self.prev_grip_err = grip_err

        terminated = bool(success or crashed)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        return self._obs(), float(reward), terminated, truncated, self._info(success, crashed=crashed)

    def heuristic_action(self) -> np.ndarray:
        """手写级联规则基线控制器（对应《方案》第五节第 2 项"可解性对照"基线阶梯）。"""
        st = self.sim.state
        pos_err = self.goal_pos - st.pos

        if self.stage == 1 and self.subtask == "gripper":
            g_act = 2.0 * self.gripper_target - 1.0
            return np.array([0.0, 0.0, 0.0, 0.0, g_act], dtype=np.float32)

        if self.stage in (3, 4) and not self.box_grasped:
            xy_err = float(np.linalg.norm(pos_err[:2]))
            # 连续平滑下滑道：水平未对准时保持安全净空，随水平误差收敛平滑下探至抓取位
            z_glide = float(self.goal_pos[2]) + 0.34 * math.tanh(3.2 * max(0.0, xy_err - 0.04))
            smooth_goal = np.array([self.goal_pos[0], self.goal_pos[1], z_glide], dtype=np.float64)
            pos_err = smooth_goal - st.pos

        # 挂载重载时补偿稳态重力推力效率偏差，保证抬升高度稳定越过 +0.50 m 阈值
        z_trim = 0.14 * float(st.payload_kg)
        v_des = np.array(
            [
                1.8 * pos_err[0] - 0.30 * st.vel[0],
                1.8 * pos_err[1] - 0.30 * st.vel[1],
                2.2 * pos_err[2] - 0.25 * st.vel[2] + z_trim,
            ],
            dtype=np.float64,
        )
        # 近地下降限速缓冲，防止高速俯冲触地擦撞
        if float(st.pos[2]) < 0.48 and v_des[2] < -0.40:
            v_des[2] = max(v_des[2], -0.40)
        ax = float(np.clip(v_des[0] / self.MAX_VEL_XY, -1.0, 1.0))
        ay = float(np.clip(v_des[1] / self.MAX_VEL_XY, -1.0, 1.0))
        az = float(np.clip(v_des[2] / self.MAX_VEL_Z, -1.0, 1.0))
        _, _, yaw = self.sim.euler_rpy()
        ayaw = float(np.clip(1.5 * wrap_angle_pi(self.goal_yaw - yaw) / self.MAX_YAW_RATE, -1.0, 1.0))
        agrip = float(np.clip(2.0 * self.gripper_target - 1.0, -1.0, 1.0))
        return np.array([ax, ay, az, ayaw, agrip], dtype=np.float32)

    def _obs(self) -> np.ndarray:
        st = self.sim.state
        roll, pitch, yaw = self.sim.euler_rpy()
        rel_pos = np.clip((self.goal_pos - st.pos) / 2.5, -2.0, 2.0)
        vel_norm = np.clip(st.vel / 2.0, -2.0, 2.0)
        att_err = np.array([roll, pitch, wrap_angle_pi(yaw - self.goal_yaw)], dtype=np.float64)
        omega_norm = np.clip(st.omega_body / 4.0, -2.0, 2.0)
        extra = np.array(
            [
                st.gripper - self.gripper_target,
                st.gripper_vel / 3.0,
                1.0 if self.box_grasped else (1.0 if (self.stage == 1 and self.subtask == "gripper") else 0.0),
                (self.stage - 1) / 3.0,
            ],
            dtype=np.float64,
        )
        return np.concatenate([rel_pos, vel_norm, att_err, omega_norm, extra]).astype(np.float32)

    def _info(self, success: bool, crashed: bool = False) -> dict:
        st = self.sim.state
        return {
            "success": bool(success),
            "crashed": bool(crashed),
            "stage": self.stage,
            "stage_name": STAGE_NAMES[self.stage],
            "subtask": self.subtask,
            "distance": float(np.linalg.norm(self.goal_pos - st.pos)),
            "box_grasped": bool(self.box_grasped),
            "payload_kg": float(st.payload_kg),
            "hold_steps": int(self.hold_counter),
            "steps": int(self.steps),
        }

    def close(self) -> None:
        pass
