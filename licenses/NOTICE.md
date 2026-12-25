# 第三方模型、物理参数与开源许可声明

本仓库在原强化学习课程原型（`simple_drone_env.py`、`train_ppo_demo.py`、`drone_sim_env.py`）基础上，融合了 **空智Lab B492-00（`kz_b492_t30`）** 软件在环仿真底座的物理标定参数、SDF 多体模型与传感器配置。各上游开源资产的来源与授权保留如下（不暗示上游项目对本仓库背书）：

1. **`kz_b492_t30` 机体物理模型与标定参数**（`assets/b492/geometry.json`、`models/kz_b492_t30/`、`worlds/flight.sdf`）：
   - 外观几何、四脚架收放铰链、118 个碰撞体、展开/收起双姿态惯量标定及试飞场出自 **空智Lab B492 第 00 期教学工程**。
   - X500 四旋翼基础气动与传感器插件派生自 PX4 Gazebo Models 与 Rudis Laboratories，适用 BSD 3-Clause 许可（见 `licenses/PX4-Gazebo-LICENSE` 与 `licenses/Rudis-LICENSE`）。
2. **Livox Mid-360 激光雷达仿真配置**：
   - Gazebo Sim 雷达与 IMU 插件配置参考 `mathaimp/livox_gz_sim`（MIT 许可，见 `licenses/livox_gz_sim-LICENSE.txt`）。
   - 非重复扫描表 `mid360.csv` 来源为 `Livox-SDK/livox_laser_simulation`（MIT 许可，见 `licenses/scan_patterns-LICENSE.txt`），可通过 `python scripts/sync_b492_assets.py` 从本地 `B492-00` 压缩包或目录按 SHA-256 校验同步。
3. **跨平台六自由度刚体动力学、四阶段课程环境与强化学习训练器**（`b492_sim/`、`scripts/`、`tests/`）：
   - 本仓库新增实现，遵循 MIT 许可开源。
