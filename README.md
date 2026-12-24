# 无人机仿真环境代码汇总

## 文件说明

- `drone_sim_env.py`：Qwen 仿真接口实现，对外提供 reset / step / close 三个方法，符合策略侧 QwenSimEnv 接口契约（9 维状态、5 维动作、10 Hz）。已用策略侧 check_env 做离线自检（ok=True，0 问题）。飞控 setpoint 消息类型、夹爪真实话题、成功判据最终口径以 TODO 标出，待确认后替换。
- `simple_drone_env.py`：随机目标点导航与夹爪开合的简化环境，纯 Python 小原型。
- `train_ppo_demo.py`：最小 PPO 训练演示，纯 Python 小原型。
- `仿真任务与环境设计方案.md`：分阶段任务设计与接口对齐说明。

其中 `simple_drone_env.py`、`train_ppo_demo.py`、`仿真任务与环境设计方案.md` 是任务与奖励设计阶段的方法尝试，不含 ROS / Gazebo 依赖，与 `drone_sim_env.py` 的接口实现分开看。

## 运行

```bash
python drone_sim_env.py     # 需要 ROS / MAVROS 环境
python train_ppo_demo.py    # 纯 numpy，可直接运行
```
