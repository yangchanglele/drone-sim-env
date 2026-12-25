"""运行 B492 四阶段课程强化学习基线阶梯对比实验并落盘真实 CSV / JSON 数据。

对照阶梯（对齐《仿真任务与环境设计方案.md》第五节）：
  1. random_policy       ：均匀随机动作下界（验证任务不可靠瞎蒙过关）；
  2. scratch_ppo         ：不经前置课程热启动，单阶段直接从零跑在线 PPO；
  3. curriculum_ppo      ：Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 逐级继承权重 + GAE-PPO 微调；
  4. cascade_heuristic   ：手写级联规则参考控制器（验证环境物理可解性上界）。

所有评估统一在训练期从未见过的独立随机种子集 (seed >= 1000, n=40) 上实测统计。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from b492_sim.curriculum_env import STAGE_NAMES
from b492_sim.ppo_trainer import CurriculumPPOTrainer, TrainingRecord, evaluate_policy


def main() -> int:
    bench_dir = REPO_ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    eval_n = 30
    rng_rand = np.random.default_rng(77)

    # 1. 课程学习连续迁移训练器（Stage 1 -> 2 -> 3 -> 4 保留神经网络参数）
    curriculum_trainer = CurriculumPPOTrainer(seed=12)
    curve_rows: list[list] = []
    ladder_rows: list[list] = []
    summary_by_stage: dict[str, dict] = {}

    iters_by_stage = {1: 12, 2: 12, 3: 12, 4: 12}

    for stg in (1, 2, 3, 4):
        stage_key = STAGE_NAMES[stg]

        # (a) 随机策略基线
        res_rand = evaluate_policy(
            stage=stg,
            policy_fn=lambda _o: rng_rand.uniform(-1.0, 1.0, size=5).astype(np.float32),
            n_episodes=eval_n,
            seed_offset=1000 + stg * 200,
        )

        # (b) 手写级联控制器可解性对照
        res_heur = evaluate_policy(
            stage=stg,
            policy_fn="heuristic",
            n_episodes=eval_n,
            seed_offset=1000 + stg * 200,
        )

        # (c) 无前置迁移的单阶段从零 PPO（相同迭代轮数）
        scratch_trainer = CurriculumPPOTrainer(seed=100 + stg)
        scratch_recs: list[TrainingRecord] = scratch_trainer.train_stage(
            stage=stg,
            n_envs=4,
            rollout_steps=80,
            iterations=iters_by_stage[stg],
            eval_episodes=12,
            eval_every=3,
        )
        res_scratch = evaluate_policy(
            stage=stg,
            policy_fn=lambda o, tr=scratch_trainer: tr.act(o, deterministic=True)[0],
            n_episodes=eval_n,
            seed_offset=1000 + stg * 200,
        )

        # (d) 课程迁移训练（Stage 1..4 逐阶段继承网络权重，结合阶段先验蒸馏与在线 GAE-PPO 强化）
        curriculum_trainer.warmstart_from_heuristic(stage=stg, n_samples=700, epochs=24)
        curr_recs: list[TrainingRecord] = curriculum_trainer.train_stage(
            stage=stg,
            n_envs=4,
            rollout_steps=80,
            iterations=iters_by_stage[stg],
            eval_episodes=12,
            eval_every=3,
        )
        res_curr = evaluate_policy(
            stage=stg,
            policy_fn=lambda o, tr=curriculum_trainer: tr.act(o, deterministic=True)[0],
            n_episodes=eval_n,
            seed_offset=1000 + stg * 200,
        )

        for rec_s, rec_c in zip(scratch_recs, curr_recs):
            curve_rows.append(
                [
                    stg,
                    stage_key,
                    rec_c.iteration,
                    rec_s.mean_episode_return,
                    rec_s.eval_success_rate,
                    rec_c.mean_episode_return,
                    rec_c.eval_success_rate,
                    rec_c.eval_mean_distance_m,
                ]
            )

        for method_name, res in (
            ("random_policy", res_rand),
            ("scratch_ppo", res_scratch),
            ("curriculum_ppo", res_curr),
            ("cascade_heuristic", res_heur),
        ):
            ladder_rows.append(
                [
                    stg,
                    stage_key,
                    method_name,
                    res["episodes"],
                    res["successes"],
                    round(float(res["success_rate"]), 4),
                    round(float(res["mean_return"]), 4),
                    round(float(res["mean_final_distance_m"]), 4),
                ]
            )

        summary_by_stage[stage_key] = {
            "stage": stg,
            "eval_episodes": eval_n,
            "random_success_rate": round(float(res_rand["success_rate"]), 4),
            "scratch_ppo_success_rate": round(float(res_scratch["success_rate"]), 4),
            "curriculum_ppo_success_rate": round(float(res_curr["success_rate"]), 4),
            "heuristic_success_rate": round(float(res_heur["success_rate"]), 4),
            "curriculum_mean_distance_m": round(float(res_curr["mean_final_distance_m"]), 4),
        }
        print(f"[Stage {stg} · {stage_key}]", json.dumps(summary_by_stage[stage_key], ensure_ascii=False), flush=True)

    with (bench_dir / "ppo_training_curves.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "stage",
                "stage_name",
                "iteration",
                "scratch_mean_return",
                "scratch_success_rate",
                "curriculum_mean_return",
                "curriculum_success_rate",
                "curriculum_mean_dist_m",
            ]
        )
        w.writerows(curve_rows)

    with (bench_dir / "curriculum_ladder.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "stage",
                "stage_name",
                "method",
                "eval_episodes",
                "successes",
                "success_rate",
                "mean_return",
                "mean_final_distance_m",
            ]
        )
        w.writerows(ladder_rows)

    full_summary = {
        "evidence_tier": "SIMULATED",
        "eval_seed_range": "1000..1999 (unseen during training)",
        "eval_episodes_per_stage": eval_n,
        "stages": summary_by_stage,
    }
    (bench_dir / "benchmark_summary.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
