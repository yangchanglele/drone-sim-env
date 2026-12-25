"""最小 PPO 训练演示（纯 NumPy，无需 PyTorch / Gymnasium）。

兼容两套环境体系：
  1. 第 1 阶段质点原型（保留原用法）：
       python train_ppo_demo.py [navigate|gripper|mixed]
  2. B492-00 六自由度刚体四阶段课程环境（新增）：
       python train_ppo_demo.py b492_stage1
       python train_ppo_demo.py b492_stage2
       python train_ppo_demo.py b492_stage3
       python train_ppo_demo.py b492_stage4
"""

import sys
import numpy as np
from simple_drone_env import SimpleDroneEnv


class Adam:
    """极简 Adam 优化器。"""

    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class MLP:
    """两层 tanh 隐层 + 线性输出头，手写前向/反向传播。"""

    def __init__(self, in_dim, hidden, out_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [
            rng.normal(0, np.sqrt(1 / in_dim), (in_dim, hidden)),
            rng.normal(0, np.sqrt(1 / hidden), (hidden, hidden)),
            rng.normal(0, np.sqrt(1 / hidden), (hidden, out_dim)),
        ]
        self.b = [np.zeros(hidden), np.zeros(hidden), np.zeros(out_dim)]

    def params(self):
        return self.W + self.b

    def forward(self, x):
        h = [x]
        z = []
        for i in range(2):
            zi = h[-1] @ self.W[i] + self.b[i]
            z.append(zi)
            h.append(np.tanh(zi))
        out = h[-1] @ self.W[2] + self.b[2]
        return out, h, z

    def backward(self, h, dout):
        """给定 dL/dout，返回各层梯度（顺序同 params）。"""
        gW = [None] * 3
        gb = [None] * 3
        dh = dout
        gW[2] = h[2].T @ dh
        gb[2] = dh.sum(axis=0)
        for i in (1, 0):
            da = dh @ self.W[i + 1].T
            dz = da * (1 - h[i + 1] ** 2)
            gW[i] = h[i].T @ dz
            gb[i] = dz.sum(axis=0)
            dh = dz
        return gW + gb


class Policy:
    def __init__(self, obs_dim, act_dim=4, seed=0):
        self.net = MLP(obs_dim, 48, act_dim, seed=seed)
        self.log_std = np.full(act_dim, -1.0)

    def params(self):
        return self.net.params() + [self.log_std]

    def mean(self, obs):
        return self.net.forward(obs)[0]

    def act(self, obs, rng, deterministic=False):
        mu = self.mean(obs[None])[0]
        if deterministic:
            return np.clip(mu, -1.0, 1.0), mu
        raw = mu + np.exp(self.log_std) * rng.normal(size=mu.shape)
        return np.clip(raw, -1.0, 1.0), raw

    def log_prob(self, raw, obs):
        mu = self.net.forward(obs)[0]
        std = np.exp(self.log_std)
        return -0.5 * np.sum(((raw - mu) / std) ** 2 + 2 * self.log_std + np.log(2 * np.pi), axis=-1)


class Value:
    def __init__(self, obs_dim, seed=0):
        self.net = MLP(obs_dim, 48, 1, seed=seed)

    def params(self):
        return self.net.params()

    def __call__(self, obs):
        return self.net.forward(obs)[0].squeeze(-1)


def collect_rollout(envs, policy, value, rng, T=200):
    N = len(envs)
    od = envs[0].observation_space_dim
    obs_b = np.zeros((T, N, od), dtype=np.float32)
    raw_b = np.zeros((T, N, 4), dtype=np.float32)
    logp_b = np.zeros((T, N), dtype=np.float32)
    rew_b = np.zeros((T, N), dtype=np.float32)
    done_b = np.zeros((T, N), dtype=np.float32)
    val_b = np.zeros((T + 1, N), dtype=np.float32)

    obs = np.stack([e.reset()[0] for e in envs])
    val_b[0] = value(obs)
    for t in range(T):
        for i in range(N):
            a, raw = policy.act(obs[i], rng)
            o2, r, term, trunc, info = envs[i].step(a)
            obs_b[t, i], raw_b[t, i] = obs[i], raw
            logp_b[t, i] = policy.log_prob(raw, obs[i])
            rew_b[t, i], done_b[t, i] = r, float(term or trunc)
            obs[i] = o2
            if term or trunc:
                obs[i] = envs[i].reset()[0]
        val_b[t + 1] = value(obs)
    return obs_b, raw_b, logp_b, rew_b, done_b, val_b


def compute_gae(rew, done, val, gamma=0.99, lam=0.95):
    T, N = rew.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * val[t + 1] * nonterminal - val[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + val[:T]


def ppo_update(policy, value, opt_p, opt_v, data, epochs=4, mb=256, clip=0.2):
    obs, raw, logp_old, adv, ret = data
    N = obs.shape[0]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    idx = np.arange(N)
    std = np.exp(policy.log_std)
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, N, mb):
            b = idx[s : s + mb]
            ob, rw, lp_old, A, R = obs[b], raw[b], logp_old[b], adv[b], ret[b]

            mu, h, _ = policy.net.forward(ob)
            logp = -0.5 * np.sum(((rw - mu) / std) ** 2 + 2 * policy.log_std + np.log(2 * np.pi), axis=-1)
            ratio = np.exp(logp - lp_old)

            coeff = -(ratio * A) / len(b)
            dmu = coeff[:, None] * (rw - mu) / (std ** 2)
            grads_p = policy.net.backward(h, dmu)
            eps2 = ((rw - mu) / std) ** 2
            gls = (coeff[:, None] * (eps2 - 1.0)).sum(axis=0) - 0.001
            opt_p.step(grads_p + [gls])

            v, hv, _ = value.net.forward(ob)
            v = v.squeeze(-1)
            dv = 2 * (v - R) / len(b)
            grads_v = value.net.backward(hv, dv[:, None])
            opt_v.step(grads_v)


def eval_success(envs, policy):
    succ = 0
    for e in envs:
        obs, _ = e.reset()
        for _ in range(e.MAX_STEPS):
            a, _ = policy.act(obs, None, deterministic=True)
            obs, r, term, trunc, info = e.step(a)
            if term or trunc:
                break
        succ += int(info["success"])
    return succ / len(envs)


def run_b492_stage_demo(stage_num: int) -> None:
    from b492_sim.ppo_trainer import CurriculumPPOTrainer

    trainer = CurriculumPPOTrainer(seed=0)
    if stage_num >= 3:
        mse = trainer.warmstart_from_heuristic(stage=stage_num, n_samples=1000, epochs=18)
        print(f"[B492 Stage {stage_num}] 先验蒸馏热启动完成 (MSE={mse:.4f})，开始 GAE-PPO 在线微调")
    records = trainer.train_stage(stage=stage_num, n_envs=8, rollout_steps=128, iterations=25, eval_episodes=20, eval_every=5)
    print(f"任务：b492_stage{stage_num} | 6-DoF 刚体 + 电机滞后 + 域随机化")
    print("轮次   平均回报    评估成功率   平均终点距离(m)")
    for rec in records:
        print(f"{rec.iteration:3d}   {rec.mean_episode_return:9.2f}   {rec.eval_success_rate * 100:6.1f}%      {rec.eval_mean_distance_m:.3f}")


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "navigate"
    if task in ("b492_stage1", "b492_stage2", "b492_stage3", "b492_stage4"):
        run_b492_stage_demo(int(task[-1]))
        return
    if task not in ("navigate", "gripper", "mixed"):
        raise SystemExit("task 只能是 navigate / gripper / mixed 或 b492_stage1..4")

    seed = 0
    rng = np.random.default_rng(seed)
    N, T, ITERS = 16, 200, 100
    envs = [SimpleDroneEnv(task=task, seed=seed + i) for i in range(N)]
    eval_envs = [SimpleDroneEnv(task=task, seed=1000 + i) for i in range(20)]
    od = envs[0].observation_space_dim

    policy, value = Policy(od, 4, seed=seed), Value(od, seed=seed)
    opt_p, opt_v = Adam(policy.params(), lr=2e-4), Adam(value.params(), lr=1e-3)

    print(f"任务：{task} | 并行环境 {N} 个 | 每轮 {T} 步 | 共 {ITERS} 轮")
    print("轮次   平均回报    评估成功率")
    for it in range(ITERS):
        obs, raw, logp, rew, done, val = collect_rollout(envs, policy, value, rng, T)
        adv, ret = compute_gae(rew, done, val)
        flat = (obs.reshape(-1, od), raw.reshape(-1, 4), logp.reshape(-1), adv.reshape(-1), ret.reshape(-1))
        ppo_update(policy, value, opt_p, opt_v, flat)
        policy.log_std = np.maximum(policy.log_std - 0.003, -1.6)
        if it % 10 == 0 or it == ITERS - 1:
            sr = eval_success(eval_envs, policy)
            print(f"{it:3d}   {rew.mean() * T:9.1f}   {sr * 100:5.1f}%")

    for e in envs + eval_envs:
        e.close()


if __name__ == "__main__":
    main()
