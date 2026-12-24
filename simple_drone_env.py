"""简化无人机仿真环境（课程学习第 1 阶段原型，纯 numpy，无需 ROS/Gazebo）。

用途：验证"随机给任务 + 强化学习训练"这套闭环是否成立，作为正式 Gazebo
环境的接口与奖励设计参照。接口遵循 Gymnasium 风格：reset / step / close。

与策略侧 PPO 接口文档的关系：
  - 本原型只做质点的"移动 + 夹爪开合"，对应课程最简阶段；
  - 正式环境需替换为文档中的倾转六旋翼 13 维执行器（6 推力 + 6 倾转角 + 1 夹爪）
    与 100 Hz 物理步长，观测、奖励、成功判据的设计思路保持一致。
"""

import numpy as np


class SimpleDroneEnv:
    """随机任务无人机环境。

    task:
      "navigate" —— 随机生成一个目标点，控制无人机飞到并停稳；
      "gripper"  —— 随机要求张开或闭合夹爪；
      "mixed"    —— 每局随机抽上面两种之一（观测含任务标识）。
    """

    metadata = {"render_modes": []}

    # 物理与任务参数
    DT = 0.01                 # 100 Hz，与 PPO 对接文档一致
    MAX_STEPS = 400           # 单局最多 4 秒
    MAX_ACC = 6.0             # 加速度上限 m/s^2（原型简化值）
    DRAG = 2.0                # 速度阻尼 1/s
    MAX_SPEED = 3.0           # 速度上限 m/s
    WORKSPACE = 2.0           # 工作空间半边长 m
    GOAL_TOL = 0.15           # 到达判定：离目标 < 0.15 m（第 1 阶段不要求停稳）
    SPEED_TOL = 0.20          # 停稳判定：留作后续阶段使用
    GRIP_TOL = 0.08           # 夹爪到位判定阈值

    def __init__(self, task="navigate", seed=None):
        valid = ("navigate", "gripper", "mixed")
        if task not in valid:
            raise ValueError(f"task 必须是 {valid} 之一")
        self.task = task
        self.rng = np.random.default_rng(seed)

        # 动作空间：3 维加速度 + 1 维夹爪指令，均归一化到 [-1, 1]
        self.action_space_low = np.full(4, -1.0, dtype=np.float32)
        self.action_space_high = np.full(4, 1.0, dtype=np.float32)
        # 观测：相对目标位移(3) + 速度(3) + 夹爪误差/速度(2) + 任务标识(2) = 10 维
        self.observation_space_dim = 10

        self.pos = np.zeros(3, dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)
        self.goal = np.zeros(3, dtype=np.float32)
        self.gripper = 0.0            # 0 = 全开，1 = 全闭
        self.gripper_vel = 0.0        # 夹爪开合速度（带惯性）
        self.gripper_target = 0.0     # 本局夹爪目标
        self.active_task = "navigate"
        self.wind = np.zeros(3, dtype=np.float32)
        self.mass_scale = 1.0
        self.prev_dist = 0.0
        self.steps = 0

    # ---------- 对外接口 1：重置（随机生成一个任务/环境） ----------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 随机任务类型
        if self.task == "mixed":
            self.active_task = "navigate" if self.rng.random() < 0.5 else "gripper"
        else:
            self.active_task = self.task

        # 域随机化：扰动、质量、起点
        self.wind = self.rng.uniform(-0.4, 0.4, size=3).astype(np.float32)
        self.mass_scale = float(self.rng.uniform(0.9, 1.1))
        self.pos = self.rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
        self.vel = np.zeros(3, dtype=np.float32)
        self.gripper = float(self.rng.uniform(0.1, 0.9))
        self.gripper_vel = 0.0

        if self.active_task == "navigate":
            # 随机目标点，保证开局离目标足够远
            for _ in range(50):
                self.goal = self.rng.uniform(-self.WORKSPACE, self.WORKSPACE, size=3).astype(np.float32)
                if np.linalg.norm(self.goal - self.pos) > 0.6:
                    break
            self.gripper_target = 0.0
        else:
            # 随机目标开度，且离当前开度足够远
            for _ in range(50):
                self.gripper_target = float(self.rng.uniform(0.0, 1.0))
                if abs(self.gripper_target - self.gripper) > 0.35:
                    break
            self.goal = self.pos.copy()

        self.prev_dist = self._distance()
        self.prev_g_err = abs(self.gripper - self.gripper_target)
        self.steps = 0
        return self._obs(), {"task": self.active_task}

    # ---------- 对外接口 2：执行一步 ----------
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space_low, self.action_space_high)
        acc_cmd = action[:3] * self.MAX_ACC
        grip_cmd = action[3]

        # 夹爪带惯性：指令是开合"力"，需学会提前收力停稳（0=开, 1=闭）
        g_acc = 8.0 * grip_cmd - 4.0 * self.gripper_vel
        self.gripper_vel += g_acc * self.DT
        self.gripper = float(np.clip(self.gripper + self.gripper_vel * self.DT, 0.0, 1.0))

        if self.active_task == "navigate":
            # 简化质点动力学：加速度 - 阻尼 + 风扰，除以质量系数
            acc = (acc_cmd - self.DRAG * self.vel + self.wind) / self.mass_scale
            self.vel = np.clip(self.vel + acc * self.DT, -self.MAX_SPEED, self.MAX_SPEED)
            self.pos = np.clip(self.pos + self.vel * self.DT,
                               -self.WORKSPACE, self.WORKSPACE)
        # gripper 任务下飞机悬停不动，只操作夹爪

        dist = self._distance()
        speed = float(np.linalg.norm(self.vel))
        self.steps += 1

        # 奖励：稠密奖励为主，避免"稀疏奖励陷阱"
        if self.active_task == "navigate":
            # 进度奖励为主：距离缩短多少给多少分，动作好坏直接体现在奖励差里
            progress = self.prev_dist - dist
            reward = 8.0 * progress - 0.001 * float(np.sum(action[:3] ** 2)) - 0.001
            success = dist < self.GOAL_TOL
            if success:
                reward += 10.0
            self.prev_dist = dist
        else:
            g_err = abs(self.gripper - self.gripper_target)
            g_progress = self.prev_g_err - g_err
            reward = 8.0 * g_progress - 0.001 * (grip_cmd ** 2) - 0.001
            success = g_err < self.GRIP_TOL and abs(self.gripper_vel) < 0.08
            if success:
                reward += 10.0
            self.prev_g_err = g_err

        # terminated = 任务本身结束；truncated = 超时截断（两者分开）
        terminated = bool(success)
        truncated = self.steps >= self.MAX_STEPS
        info = {"success": success, "task": self.active_task,
                "distance": float(dist), "steps": self.steps}
        return self._obs(), float(reward), terminated, truncated, info

    # ---------- 对外接口 3：关闭 ----------
    def close(self):
        pass

    # ---------- 内部工具 ----------
    def _distance(self):
        return float(np.linalg.norm(self.goal - self.pos))

    def _obs(self):
        # 用"相对目标的位移"而非绝对坐标，利于策略泛化到任意目标点
        if self.active_task == "navigate":
            rel = self.goal - self.pos
            task_tag = np.array([1.0, 0.0], dtype=np.float32)
        else:
            rel = np.zeros(3, dtype=np.float32)
            task_tag = np.array([0.0, 1.0], dtype=np.float32)
        return np.concatenate([rel, self.vel,
                               np.array([self.gripper - self.gripper_target, self.gripper_vel],
                                        dtype=np.float32),
                               task_tag]).astype(np.float32)


def smoke_test(task="mixed", n_episodes=20, n_steps=400):
    """冒烟测试：随机动作跑若干局，确认接口、维度、奖励、成功判据都正常。"""
    env = SimpleDroneEnv(task=task, seed=0)
    obs, info = env.reset()
    assert obs.shape == (env.observation_space_dim,), "观测维度不符"
    assert obs.dtype == np.float32, "观测类型应为 float32"
    total_reward = 0.0
    successes = 0
    for ep in range(n_episodes):
        obs, info = env.reset()
        for _ in range(n_steps):
            action = env.rng.uniform(-1, 1, size=4).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (env.observation_space_dim,), "step 后观测维度不符"
            assert np.isfinite(reward), "奖励出现 NaN/Inf"
            total_reward += reward
            if terminated or truncated:
                break
        successes += int(info["success"])
    env.close()
    print(f"[{task}] 随机策略 {n_episodes} 局：平均回报 {total_reward/n_episodes:.2f}，"
          f"偶然成功率 {successes}/{n_episodes}（接近 0 说明任务需要学习，符合预期）")


if __name__ == "__main__":
    for t in ("navigate", "gripper", "mixed"):
        smoke_test(t)
