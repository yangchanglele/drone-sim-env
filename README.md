# B492-00 无人机六自由度刚体与四阶段强化学习仿真环境

本仓库将组内原有的强化学习课程学习原型（`simple_drone_env.py`、`train_ppo_demo.py`、`drone_sim_env.py`）与 **空智Lab B492-00（`kz_b492_t30`）** 软件在环仿真模型整合为统一工程：在无 ROS 依赖的本地 Python 环境中即可运行基于 `kz_b492_t30` 标定质量、惯量张量、四脚架收放与前倾 30° Livox Mid-360 射线测距的六自由度刚体仿真，同时提供面向 Linux / WSL2 的 ROS 2（Humble / Jazzy / Lyrical）与 Gazebo Sim 联调桥接器。

---

## 一、目录结构与核心模块

```text
drone-sim-env/
├── b492_sim/                          # B492-00 刚体物理、传感器、四阶段课程与 ROS 2 桥接包
│   ├── specs.py                       # 读取 assets/b492/geometry.json 质量惯量、混控矩阵与外参
│   ├── dynamics.py                    # SE(3) 刚体动力学、电机非对称滞后、四脚触地与三项物理自检
│   ├── sensors.py                     # 前倾 30° Livox Mid-360 射线点云、200 Hz IMU 与合成 RGB 相机
│   ├── curriculum_env.py              # 统一 16 维观测 / 5 维动作的 Stage 1..4 课程强化学习环境
│   ├── ppo_trainer.py                 # 支持跨阶段权重迁移的纯 NumPy GAE-PPO 训练与多随机种子评估器
│   └── ros2_gz_bridge.py              # 跨发行版 ROS 2 (rclpy) + Gazebo Sim (gz.transport) 在线桥接
├── assets/b492/geometry.json          # kz_b492_t30 展开/收起双姿态重心、3x3 惯量张量与雷达外参真源
├── models/
│   ├── kz_b492_t30/                   # B492-00 118 碰撞体、四脚架伺服与 Mid-360 传感器 SDF 模型
│   └── kz_b492_grasp_box/             # 0.24 x 0.24 x 0.20 m (0.50 kg) 带顶面对准标靶的可抓取箱体
├── worlds/
│   ├── flight.sdf                     # B492-00 8m x 8m x 4m 室内标定试飞场
│   └── flight_grasp.sdf               # 含目标抓取箱体的 Stage 3/4 空中抓取试飞场
├── scripts/
│   ├── sync_b492_assets.py            # 按 SHA-256 校验同步本地 B492-00 网格(.glb)与 mid360.csv
│   ├── run_b492_flight_acceptance.py  # 首飞起降收放脚架验收 + Stage 4 六轮抓取连播轨迹对账导出
│   └── run_curriculum_benchmark.py    # 四阶段随机策略 / 从零 PPO / 课程迁移 PPO / 规则基线对比实验
├── benchmarks/                        # 由脚本实测落盘的 CSV 轨迹与 JSON 验收摘要（证据等级：SIMULATED）
├── tests/test_b492_suite.py           # 物理参数、三项自检、四阶段确定性与接口契约自动化测试
├── drone_sim_env.py                   # 符合 QwenSimEnv 契约的统一接口（支持 b492_physics / ros2_gz / ros1_mavros）
├── simple_drone_env.py                # 保留的第 1 阶段质点简化环境（向后兼容）
├── train_ppo_demo.py                  # 支持原质点任务与 b492_stage1..4 刚体任务的 PPO 训练入口
├── 仿真任务与环境设计方案.md            # 四阶段课程设计原理与 B492-00 物理参数映射说明
└── licenses/                          # 上游 BSD-3-Clause 与 MIT 许可证及来源声明
```

---

## 二、物理参数与接口契约对齐

1. **机体与动力参数（来源：`assets/b492/geometry.json`、`models/kz_b492_t30/model.sdf`）**：
   - 整机对角轴距 `0.4921 m`，空载总重 `2.3593 kg`，共 `118` 个几何碰撞体；
   - 四电机 X500 布局坐标 `(±0.174, ±0.174, 0.06) m`，推力系数 `8.54858e-6 N/(rad/s)^2`，反扭系数 `0.016 m`，单电机转速上限 `1000 rad/s`（最大总升力 `34.19 N`，支持挂载 `0.3..1.0 kg` 箱体载荷）；
   - 非对称一阶电机滞后：升速时间常数 `12.5 ms`，降速时间常数 `25.0 ms`；
   - 四脚架收放行程 `0..1.8169 rad`（最大角速度 `2.2 rad/s`），随收折角实时插值全机重心与 `3×3` 惯量张量，并在 `set_payload(mass_kg)` 触发时按平行轴定理叠加载荷惯量。

2. **策略侧三项基准物理自检（`b492_sim.run_physics_self_checks`）**：
   - `hover`：`1.5 m` 高度定点悬停 `3.0 s`，引入静重心偏置力矩前馈后最大位置漂移 `< 0.002 m`；
   - `yaw_ccw_15deg`：悬停状态下逆时针偏航 `+15°`，保升力优先偏航去饱和下稳态角度误差 `< 0.01°`、高度漂移 `< 0.005 m`；
   - `freefall`：`2.0 m` 断电无气动阻力自由落体 `0.50 s`，与解析解 $z_0 - \frac{1}{2}gt^2$ 绝对误差 `< 1e-6 m`。

3. **`QwenSimEnv` 接口（`drone_sim_env.py`）**：
   - `reset()` 返回单个观测字典 `{"state": (9,) float32, "image": (224,224,3) uint8, "instruction": str}`（已修复旧版 `__main__` 自检将返回值按四元组解包的错误）；
   - `step(action)` 接收 `5` 维动作 `[vx, vy, vz, yaw_rate, gripper]`（`10 Hz` 控制步长 `0.1 s`），其中 `box_rel_height` 由前倾 `30°` Livox Mid-360 射线束与机腹测距实时求交计算。

---

## 三、快速运行（纯 Python + NumPy，跨平台免 ROS）

```bash
pip install numpy

# 1. 运行全部 6 组物理、传感器、课程确定性与接口契约单元测试
python tests/test_b492_suite.py

# 2. 验证 QwenSimEnv 9 维状态 + 224x224 机腹对准视觉接口
python drone_sim_env.py

# 3. 运行 B492 首飞闭环验收（起飞->收脚架->悬停->降落->放脚架->四脚触地上锁）及 Stage 4 六轮抓取轨迹对账
python scripts/run_b492_flight_acceptance.py

# 4. 运行 PPO 训练演示（支持原 navigate / gripper / mixed 及新增 b492_stage1..4）
python train_ppo_demo.py navigate
python train_ppo_demo.py b492_stage1

# 5. 复现四阶段基线阶梯实验并刷新 benchmarks/ 下的 CSV 与 JSON 记录
python scripts/run_curriculum_benchmark.py
```

---

## 四、对接本地 B492-00 网格与 WSL2 ROS 2 / Gazebo Sim

为避免大体积二进制文件进入版本库，`.glb` 视觉网格与 `mid360.csv` 扫描表按需从本地 `B492-00` 原始包同步并校验 `fuselage.glb` 的 SHA-256：

```bash
python scripts/sync_b492_assets.py --b492-source <PATH_TO_B492_DIR_OR_ZIP>
```

在已安装 ROS 2（Ubuntu 22.04 Humble / 24.04 Jazzy / 26.04 Lyrical）与 Gazebo Sim 的 Linux 或 WSL2 环境中，可将 `DroneSimEnv` 切换至在线软件在环后端：

```python
from drone_sim_env import DroneSimEnv

env = DroneSimEnv(backend="ros2_gz", world_sdf="worlds/flight_grasp.sdf")
obs = env.reset()
```

---

## 五、证据分级与边界说明

- `benchmarks/` 目录下的轨迹、传感器计数与成功率统计均由本仓库确定性刚体仿真器实测生成，证据等级为 `SIMULATED`，不得等同于真机飞行实验数据。
- 在未安装 WSL2 Linux、ROS 2 与 Gazebo Sim 的纯 Windows 主机上，`backend="b492_physics"` 离线刚体模式及全部单元测试已实测通过；`backend="ros2_gz"` 在线 Gazebo 联调需在具备 ROS 2 与 `gz sim` 的 Linux 环境中进一步验证（当前纯 Windows 主机状态标为 `UNVERIFIED`）。
- 上游模型、插件配置与扫描表的版权及许可详见 [licenses/NOTICE.md](licenses/NOTICE.md)。
