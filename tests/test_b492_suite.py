"""B492-00 融合仓库全链路自动化单元测试套件。"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from b492_sim.curriculum_env import B492CurriculumEnv
from b492_sim.dynamics import B492RigidBodySim, run_physics_self_checks
from b492_sim.sensors import B492SensorSuite
from b492_sim.specs import load_b492_spec
from drone_sim_env import DroneSimEnv
from simple_drone_env import SimpleDroneEnv


def test_b492_physical_spec_consistency() -> None:
    spec = load_b492_spec()
    assert abs(spec.diag_m - 0.492146) < 1e-4
    assert abs(spec.mass_deployed_kg - 2.359308) < 1e-4
    assert spec.colliders_count == 118
    assert len(spec.motors) == 4

    # 混控矩阵满秩可逆
    B = spec.allocation_matrix()
    assert B.shape == (4, 4)
    assert np.linalg.matrix_rank(B) == 4

    # 空载与 +1.0 kg 满载悬停转速均在 1000 rad/s 物理上限以内
    assert 800.0 < spec.hover_motor_speed_rad_s(0.0) < 850.0
    assert spec.hover_motor_speed_rad_s(1.0) < spec.max_rot_velocity_rad_s


def test_three_strategy_physics_self_checks() -> None:
    checks = run_physics_self_checks()
    assert checks["hover"]["passed"] is True
    assert checks["yaw_ccw_15deg"]["passed"] is True
    assert checks["freefall"]["passed"] is True


def test_leg_folding_and_payload_coupling() -> None:
    spec = load_b492_spec()
    m0, cg0, J0 = spec.interpolated_mass_cg_inertia(np.zeros(4), payload_kg=0.0)
    m1, cg1, J1 = spec.interpolated_mass_cg_inertia(np.full(4, spec.fold_rad), payload_kg=0.0)
    assert abs(m0 - m1) < 1e-9
    # 收起脚架后重心 Z 坐标上移（对应 geometry.json folded_cg_delta_mm）
    assert cg1[2] > cg0[2]
    assert not np.allclose(J0, J1)

    m_pay, cg_pay, J_pay = spec.interpolated_mass_cg_inertia(np.full(4, spec.fold_rad), payload_kg=0.6)
    assert abs(m_pay - (m1 + 0.6)) < 1e-9
    assert cg_pay[2] < cg1[2]
    assert np.all(np.linalg.eigvalsh(J_pay) > np.linalg.eigvalsh(J1))


def test_livox_mid360_lidar_and_camera_sensors() -> None:
    sim = B492RigidBodySim()
    sensors = B492SensorSuite(seed=7)
    sim.reset_in_air(pos=np.array([0.0, 0.0, 0.90]))
    box_pos = np.array([0.0, 0.0, 0.10])

    scan = sensors.scan_lidar(sim.state, box_center_world=box_pos, add_noise=False)
    assert scan.valid_points > 100
    assert 0.55 < scan.box_rel_height_m < 0.75

    imu = sensors.sample_imu(sim.state, add_noise=False)
    assert imu.linear_accel_m_s2.shape == (3,)
    assert np.all(np.isfinite(imu.angular_vel_rad_s))

    rgb_down = sensors.render_camera_rgb(sim.state, box_center_world=box_pos, mode="downward", size=(224, 224))
    rgb_front = sensors.render_camera_rgb(sim.state, mode="front", size=(320, 240))
    assert rgb_down.shape == (224, 224, 3) and rgb_down.dtype == np.uint8
    assert rgb_front.shape == (240, 320, 3) and rgb_front.dtype == np.uint8


def test_all_four_curriculum_stages_and_determinism() -> None:
    for stg in (1, 2, 3, 4):
        env_a = B492CurriculumEnv(stage=stg, seed=123)
        env_b = B492CurriculumEnv(stage=stg, seed=123)
        obs_a, _ = env_a.reset(seed=123)
        obs_b, _ = env_b.reset(seed=123)
        assert obs_a.shape == (16,) and obs_a.dtype == np.float32
        assert np.allclose(obs_a, obs_b)

        for _ in range(30):
            act = env_a.heuristic_action()
            obs_a, r_a, term_a, trunc_a, info_a = env_a.step(act)
            obs_b, r_b, term_b, trunc_b, info_b = env_b.step(act)
            assert np.allclose(obs_a, obs_b)
            assert abs(r_a - r_b) < 1e-9
            assert term_a == term_b and trunc_a == trunc_b
            if term_a or trunc_a:
                break
        env_a.close()
        env_b.close()


def test_qwen_sim_env_contract_and_legacy_simple_env() -> None:
    # 1. 验证修复后的 DroneSimEnv 满足 QwenSimEnv 契约（reset 单字典返回、9 维状态、5 维动作）
    qenv = DroneSimEnv(backend="b492_physics", seed=9)
    obs = qenv.reset(box_xy=(0.15, -0.10))
    assert isinstance(obs, dict)
    assert set(obs.keys()) == {"state", "image", "instruction"}
    assert obs["state"].shape == (9,) and obs["state"].dtype == np.float32
    assert obs["image"].shape == (224, 224, 3) and obs["image"].dtype == np.uint8

    obs2, rew, done, info = qenv.step([0.2, -0.1, -0.2, 0.0, 0.5])
    assert obs2["state"].shape == (9,)
    assert np.isfinite(rew)
    assert isinstance(done, bool) and isinstance(info["success"], bool)
    qenv.close()

    # 2. 验证组员原有的 SimpleDroneEnv 100% 向后兼容无破坏
    senv = SimpleDroneEnv(task="mixed", seed=3)
    s_obs, s_info = senv.reset()
    assert s_obs.shape == (10,) and s_obs.dtype == np.float32
    assert s_info["task"] in ("navigate", "gripper")
    senv.close()


def run_all_tests() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    fns = [
        test_b492_physical_spec_consistency,
        test_three_strategy_physics_self_checks,
        test_leg_folding_and_payload_coupling,
        test_livox_mid360_lidar_and_camera_sensors,
        test_all_four_curriculum_stages_and_determinism,
        test_qwen_sim_env_contract_and_legacy_simple_env,
    ]
    for fn in fns:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"全部 {len(fns)} 组单元测试通过。")


if __name__ == "__main__":
    run_all_tests()
