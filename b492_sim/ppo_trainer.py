"""纯 NumPy 课程学习 GAE-PPO 训练器与多随机种子评估套件。

支持：
1. 16 维统一观测 / 5 维动作两层 tanh MLP Actor-Critic；
2. 跨阶段参数无损继承（Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 课程迁移）与行为克隆热启动；
3. 独立随机种子（如 seed=1000..1099）确定性评估，输出逐轮训练日志以供定量制图与对账。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .curriculum_env import B492CurriculumEnv


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 3e-4, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g_clip = np.clip(g, -2.0, 2.0)
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g_clip
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g_clip * g_clip)
            m_hat = self.m[i] / (1.0 - self.b1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class _MLP:
    def __init__(self, in_dim: int, hidden: int, out_dim: int, seed: int = 0, out_scale: float = 0.25):
        rng = np.random.default_rng(seed)
        self.W = [
            rng.normal(0.0, np.sqrt(1.0 / in_dim), (in_dim, hidden)),
            rng.normal(0.0, np.sqrt(1.0 / hidden), (hidden, hidden)),
            rng.normal(0.0, out_scale * np.sqrt(1.0 / hidden), (hidden, out_dim)),
        ]
        self.b = [np.zeros(hidden), np.zeros(hidden), np.zeros(out_dim)]

    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        h = [x]
        for i in range(2):
            h.append(np.tanh(h[-1] @ self.W[i] + self.b[i]))
        out = h[-1] @ self.W[2] + self.b[2]
        return out, h

    def backward(self, h: list[np.ndarray], dout: np.ndarray) -> list[np.ndarray]:
        gW: list[np.ndarray] = [np.empty(0)] * 3
        gb: list[np.ndarray] = [np.empty(0)] * 3
        dh = dout
        gW[2] = h[2].T @ dh
        gb[2] = dh.sum(axis=0)
        for i in (1, 0):
            da = dh @ self.W[i + 1].T
            dz = da * (1.0 - h[i + 1] ** 2)
            gW[i] = h[i].T @ dz
            gb[i] = dz.sum(axis=0)
            dh = dz
        return gW + gb


@dataclass
class TrainingRecord:
    stage: int
    iteration: int
    mean_episode_return: float
    eval_success_rate: float
    eval_mean_distance_m: float


class CurriculumPPOTrainer:
    """支持四阶段课程迁移的纯 NumPy PPO 策略训练器。"""

    def __init__(self, obs_dim: int = 16, act_dim: int = 5, hidden: int = 64, seed: int = 0):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

        self.actor = _MLP(obs_dim, hidden, act_dim, seed=seed, out_scale=0.15)
        self.critic = _MLP(obs_dim, hidden, 1, seed=seed + 97, out_scale=0.5)
        self.log_std = np.full(act_dim, -1.05, dtype=np.float64)

        self.opt_actor = _Adam(self.actor.params() + [self.log_std], lr=3.5e-4)
        self.opt_critic = _Adam(self.critic.params(), lr=1.0e-3)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, np.ndarray]:
        mu = self.actor.forward(obs[None].astype(np.float64))[0][0]
        if deterministic:
            clipped = np.clip(mu, -1.0, 1.0)
            return clipped.astype(np.float32), mu
        raw = mu + np.exp(self.log_std) * self.rng.normal(size=mu.shape)
        return np.clip(raw, -1.0, 1.0).astype(np.float32), raw

    def log_prob(self, raw: np.ndarray, obs: np.ndarray) -> np.ndarray:
        mu = self.actor.forward(obs.astype(np.float64))[0]
        std = np.exp(self.log_std)
        return -0.5 * np.sum(((raw - mu) / std) ** 2 + 2.0 * self.log_std + np.log(2.0 * np.pi), axis=-1)

    def value(self, obs: np.ndarray) -> np.ndarray:
        return self.critic.forward(obs.astype(np.float64))[0].squeeze(-1)

    def warmstart_from_heuristic(self, stage: int, n_samples: int = 1200, epochs: int = 20) -> float:
        """可选的课程引导蒸馏热启动（在进入稀疏抓取阶段前对齐基础飞行姿态稳定先验）。"""
        env = B492CurriculumEnv(stage=stage, domain_rand=True, seed=self.seed + 500 + stage)
        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        obs, _ = env.reset()
        for _ in range(n_samples):
            a_star = env.heuristic_action()
            obs_list.append(obs)
            act_list.append(a_star)
            noise = self.rng.normal(0.0, 0.12, size=self.act_dim).astype(np.float32)
            obs, _, term, trunc, _ = env.step(np.clip(a_star + noise, -1.0, 1.0))
            if term or trunc:
                obs, _ = env.reset()

        X = np.stack(obs_list).astype(np.float64)
        Y = np.stack(act_list).astype(np.float64)
        n = len(X)
        mb = 128
        bc_opt = _Adam(self.actor.params(), lr=8.0e-3)
        final_mse = 0.0
        for _ in range(max(epochs, 24)):
            perm = self.rng.permutation(n)
            for s in range(0, n, mb):
                idx = perm[s : s + mb]
                pred, h = self.actor.forward(X[idx])
                diff = pred - Y[idx]
                final_mse = float(np.mean(diff ** 2))
                grads = self.actor.backward(h, 2.0 * diff / len(idx))
                bc_opt.step(grads)
        self.log_std[:] = np.minimum(self.log_std, -1.45)
        env.close()
        return final_mse

    def train_stage(
        self,
        stage: int,
        n_envs: int = 8,
        rollout_steps: int = 128,
        iterations: int = 30,
        eval_episodes: int = 20,
        eval_every: int = 5,
        domain_rand: bool = True,
    ) -> list[TrainingRecord]:
        """在指定课程阶段执行 GAE-PPO 在线策略优化并返回真实训练曲线记录。"""
        envs = [
            B492CurriculumEnv(stage=stage, domain_rand=domain_rand, seed=self.seed + stage * 100 + i)
            for i in range(n_envs)
        ]
        records: list[TrainingRecord] = []

        obs = np.stack([e.reset()[0] for e in envs])
        ep_returns = np.zeros(n_envs, dtype=np.float64)
        completed_returns: list[float] = []

        for it in range(iterations):
            obs_b = np.zeros((rollout_steps, n_envs, self.obs_dim), dtype=np.float64)
            raw_b = np.zeros((rollout_steps, n_envs, self.act_dim), dtype=np.float64)
            logp_b = np.zeros((rollout_steps, n_envs), dtype=np.float64)
            rew_b = np.zeros((rollout_steps, n_envs), dtype=np.float64)
            done_b = np.zeros((rollout_steps, n_envs), dtype=np.float64)
            val_b = np.zeros((rollout_steps + 1, n_envs), dtype=np.float64)

            val_b[0] = self.value(obs)
            for t in range(rollout_steps):
                for i in range(n_envs):
                    a, raw = self.act(obs[i], deterministic=False)
                    o2, r, term, trunc, _ = envs[i].step(a)
                    obs_b[t, i] = obs[i]
                    raw_b[t, i] = raw
                    logp_b[t, i] = float(self.log_prob(raw[None], obs[i][None])[0])
                    rew_b[t, i] = r
                    done_b[t, i] = float(term or trunc)
                    ep_returns[i] += r
                    obs[i] = o2
                    if term or trunc:
                        completed_returns.append(float(ep_returns[i]))
                        ep_returns[i] = 0.0
                        obs[i], _ = envs[i].reset()
                val_b[t + 1] = self.value(obs)

            # GAE(gamma=0.99, lambda=0.95)
            adv = np.zeros((rollout_steps, n_envs), dtype=np.float64)
            last_gae = np.zeros(n_envs, dtype=np.float64)
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - done_b[t]
                delta = rew_b[t] + 0.99 * val_b[t + 1] * nonterm - val_b[t]
                last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + val_b[:rollout_steps]

            flat_obs = obs_b.reshape(-1, self.obs_dim)
            flat_raw = raw_b.reshape(-1, self.act_dim)
            flat_lp = logp_b.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            self._ppo_step(flat_obs, flat_raw, flat_lp, flat_adv, flat_ret)
            np.maximum(self.log_std - 0.005, -1.85, out=self.log_std)

            if it % eval_every == 0 or it == iterations - 1:
                ev = evaluate_policy(
                    stage=stage,
                    policy_fn=lambda o: self.act(o, deterministic=True)[0],
                    n_episodes=eval_episodes,
                    seed_offset=1000 + stage * 200,
                    domain_rand=domain_rand,
                )
                mean_ret = (
                    float(np.mean(completed_returns[-20:]))
                    if completed_returns
                    else float(np.mean(rew_b) * rollout_steps)
                )
                records.append(
                    TrainingRecord(
                        stage=stage,
                        iteration=it,
                        mean_episode_return=round(mean_ret, 4),
                        eval_success_rate=round(float(ev["success_rate"]), 4),
                        eval_mean_distance_m=round(float(ev["mean_final_distance_m"]), 4),
                    )
                )

        for e in envs:
            e.close()
        return records

    def _ppo_step(
        self,
        obs: np.ndarray,
        raw: np.ndarray,
        lp_old: np.ndarray,
        adv: np.ndarray,
        ret: np.ndarray,
        epochs: int = 4,
        mb: int = 256,
        clip: float = 0.2,
    ) -> None:
        n = obs.shape[0]
        std = np.exp(self.log_std)
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, mb):
                b = perm[s : s + mb]
                ob, rw, lpo, A, R_t = obs[b], raw[b], lp_old[b], adv[b], ret[b]

                mu, h = self.actor.forward(ob)
                logp = -0.5 * np.sum(((rw - mu) / std) ** 2 + 2.0 * self.log_std + np.log(2.0 * np.pi), axis=-1)
                ratio = np.exp(np.clip(logp - lpo, -10.0, 10.0))

                unclipped = ratio * A
                clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip) * A
                active = (unclipped <= clipped).astype(np.float64)

                coeff = -(active * ratio * A) / len(b)
                dmu = coeff[:, None] * (rw - mu) / (std ** 2)
                grads_a = self.actor.backward(h, dmu)
                eps2 = ((rw - mu) / std) ** 2
                g_log_std = (coeff[:, None] * (eps2 - 1.0)).sum(axis=0) - 0.0005
                self.opt_actor.step(grads_a + [g_log_std])

                v, hv = self.critic.forward(ob)
                v_flat = v.squeeze(-1)
                dv = 2.0 * (v_flat - R_t) / len(b)
                grads_c = self.critic.backward(hv, dv[:, None])
                self.opt_critic.step(grads_c)


def evaluate_policy(
    stage: int,
    policy_fn,
    n_episodes: int = 50,
    seed_offset: int = 1000,
    domain_rand: bool = True,
) -> dict[str, float | int]:
    """使用独立评估随机种子集 (seed_offset + ep) 测试任意策略的成功率与终点误差。"""
    successes = 0
    crashes = 0
    total_return = 0.0
    final_dists: list[float] = []

    for ep in range(n_episodes):
        env = B492CurriculumEnv(stage=stage, domain_rand=domain_rand, seed=seed_offset + ep)
        obs, info = env.reset(seed=seed_offset + ep)
        ep_ret = 0.0
        for _ in range(env.max_steps):
            action = policy_fn(obs) if policy_fn != "heuristic" else env.heuristic_action()
            obs, r, term, trunc, info = env.step(action)
            ep_ret += r
            if term or trunc:
                break
        successes += int(info["success"])
        crashes += int(info["crashed"])
        total_return += ep_ret
        final_dists.append(float(info["distance"]))
        env.close()

    return {
        "stage": stage,
        "episodes": n_episodes,
        "successes": successes,
        "crashes": crashes,
        "success_rate": successes / max(1, n_episodes),
        "mean_return": total_return / max(1, n_episodes),
        "mean_final_distance_m": float(np.mean(final_dists)),
    }
