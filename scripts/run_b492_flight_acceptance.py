"""B492-00 跨平台首飞闭环验收与 Stage 4 六轮连播确定性轨迹生成脚本。

输出真实仿真测量文件至 benchmarks/（严格标注 SIMULATED 证据等级）：
1. benchmarks/b492_flight_acceptance/
   - trajectory.csv  : t, x, y, z, qx, qy, qz, qw, leg0..3, foot0..3
   - motors.csv      : t, motor0, motor1, motor2, motor3
   - height.csv      : simulation_s, height_from_start_m（对齐 B492-00 第 2~4 秒中位数零点）
   - events.json     : rest -> takeoff_request -> retract_command -> folded -> hover ->
                       land_request -> extend_command -> extended -> all_feet -> disarmed
   - sensors.json    : Livox Mid-360 点云计数、有效点数与 200 Hz IMU 消息计数
   - physics_checks.json : 悬停 / 逆时针 +15° 偏航 / 无阻力自由落体三项物理自检结果
2. benchmarks/stage4_grasp_rollouts.csv & stage4_rounds_summary.json
   - 6 轮不同箱体位置与载荷质量 (0.35..0.90 kg) 的接近-夹持-抬升-稳停完整轨迹对账表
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

from b492_sim.curriculum_env import B492CurriculumEnv
from b492_sim.dynamics import B492RigidBodySim, run_physics_self_checks
from b492_sim.sensors import B492SensorSuite
from b492_sim.specs import load_b492_spec


def run_b492_sitl_acceptance(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = load_b492_spec()
    sim = B492RigidBodySim(spec=spec, dt_physics=0.0025)
    sensors = B492SensorSuite(spec=spec, seed=2026)

    sim.reset_on_ground(xy=(0.0, 0.0), yaw=0.0)
    dt_step = 0.02  # 50 Hz 采样与雷达帧率一致

    track: list[list[float]] = []
    motors: list[list[float]] = []
    events: list[dict] = []
    cloud_count = 0
    imu_count = 0
    last_valid_pts = 0
    last_total_pts = 0

    def record_frame() -> None:
        nonlocal cloud_count, imu_count, last_valid_pts, last_total_pts
        st = sim.state
        track.append(
            [
                st.t,
                float(st.pos[0]),
                float(st.pos[1]),
                float(st.pos[2]),
                float(st.quat[0]),
                float(st.quat[1]),
                float(st.quat[2]),
                float(st.quat[3]),
                *[float(a) for a in st.leg_angles],
                *[int(c) for c in st.hit_counts],
            ]
        )
        motors.append([st.t, *[float(w) for w in st.motor_omega]])
        scan = sensors.scan_lidar(st, box_center_world=None, add_noise=True)
        cloud_count += 1
        last_valid_pts = scan.valid_points
        last_total_pts = scan.total_rays
        # 200 Hz IMU 对应每 0.02s 采样 4 条
        for _ in range(4):
            sensors.sample_imu(st, add_noise=True)
            imu_count += 1

    def mark_event(action: str) -> None:
        st = sim.state
        events.append(
            {
                "action": action,
                "time": round(float(st.t), 4),
                "xyz": [round(float(v), 5) for v in st.pos],
                "joint_rad": [round(float(a), 5) for a in st.leg_angles],
                "contact": [int(c) for c in st.hit_counts],
            }
        )

    # 阶段 1：地面四脚静止自检 4.0 s（覆盖第 2~4 秒零点标定窗口）
    sim.state.armed = False
    for _ in range(int(round(4.0 / dt_step))):
        sim.step_raw_motors(np.zeros(4), duration_s=dt_step)
        record_frame()
    mark_event("rest")

    # 阶段 2：解锁起飞至 2.25 m（对齐 B492-00 height_max - zero > 2.0 m 断言）
    sim.state.armed = True
    mark_event("takeoff_request")
    hover_target = np.array([0.0, 0.0, 2.35], dtype=np.float64)
    retracted_cmd_sent = False
    folded_logged = False

    for _ in range(int(round(6.0 / dt_step))):
        sim.step_position_command(hover_target, target_yaw=0.0, duration_s=dt_step, max_vel=1.4)
        record_frame()
        if not retracted_cmd_sent and sim.state.pos[2] > 0.39:
            sim.set_gear_target(spec.fold_rad)
            retracted_cmd_sent = True
            mark_event("retract_command")
        if retracted_cmd_sent and not folded_logged:
            if float(np.max(np.abs(sim.state.leg_angles - spec.fold_rad))) < 0.002:
                folded_logged = True
                mark_event("folded")

    # 阶段 3：空中稳态悬停 3.5 s
    for _ in range(int(round(3.5 / dt_step))):
        sim.step_position_command(hover_target, target_yaw=0.0, duration_s=dt_step, max_vel=1.0)
        record_frame()
    mark_event("hover")

    # 阶段 4：平滑下降、低于 1.36 m 自动展开四脚架、四脚触地后落地上锁停桨
    mark_event("land_request")
    extend_sent = False
    extended_logged = False
    hits_before_land = sim.state.hit_counts.copy()
    all_feet_logged = False

    z_ref = float(sim.state.pos[2])
    for _ in range(int(round(8.0 / dt_step))):
        z_ref = max(0.05, z_ref - 0.42 * dt_step)
        land_pt = np.array([0.0, 0.0, z_ref], dtype=np.float64)
        sim.step_position_command(land_pt, target_yaw=0.0, duration_s=dt_step, max_vel=0.65)
        record_frame()

        if not extend_sent and sim.state.pos[2] < 1.36:
            sim.set_gear_target(0.0)
            extend_sent = True
            mark_event("extend_command")
        if extend_sent and not extended_logged:
            if float(np.max(np.abs(sim.state.leg_angles))) < 0.002:
                extended_logged = True
                mark_event("extended")
        if extended_logged and not all_feet_logged:
            if all(int(sim.state.hit_counts[i]) > int(hits_before_land[i]) for i in range(4)):
                all_feet_logged = True
                mark_event("all_feet")
                break

    # 触地后自动上锁停转 0.6 s，确认末次四个电机转速严格归零
    sim.state.armed = False
    for _ in range(int(round(0.6 / dt_step))):
        sim.step_raw_motors(np.zeros(4), duration_s=dt_step)
        record_frame()
    mark_event("disarmed")

    table = np.asarray(track, dtype=np.float64)
    motor_arr = np.asarray(motors, dtype=np.float64)

    # 严格执行 B492-00 flight_test.py 的全部验收断言
    zero_z = float(np.median(table[(table[:, 0] >= 2.0) & (table[:, 0] <= 4.0), 3]))
    max_rel_h = float(table[:, 3].max() - zero_z)
    assert folded_logged and extended_logged and all_feet_logged, "脚架收放或四脚触地事件未完整触发"
    assert max_rel_h > 2.0, f"最大相对起飞高度不足 2.0 m：{max_rel_h}"
    assert np.all(np.abs(motor_arr[-1, 1:]) < 1e-9), "落地上锁后电机转速未归零"
    assert last_valid_pts > 0 and imu_count > 0, "雷达或 IMU 采样计数异常"

    np.savetxt(
        out_dir / "trajectory.csv",
        table,
        delimiter=",",
        fmt="%.7f",
        header="t,x,y,z,qx,qy,qz,qw,leg0,leg1,leg2,leg3,foot0,foot1,foot2,foot3",
        comments="",
    )
    np.savetxt(
        out_dir / "motors.csv",
        motor_arr,
        delimiter=",",
        fmt="%.6f",
        header="t,motor0,motor1,motor2,motor3",
        comments="",
    )
    np.savetxt(
        out_dir / "height.csv",
        np.column_stack([table[:, 0], table[:, 3] - zero_z]),
        delimiter=",",
        fmt="%.6f",
        header="simulation_s,height_from_start_m",
        comments="",
    )

    sensors_meta = {
        "evidence_tier": "SIMULATED",
        "cloud": cloud_count,
        "imu": imu_count,
        "points": last_total_pts,
        "valid": last_valid_pts,
        "frame": "livox_frame",
    }
    (out_dir / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "sensors.json").write_text(json.dumps(sensors_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    phys_checks = run_physics_self_checks()
    (out_dir / "physics_checks.json").write_text(json.dumps(phys_checks, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(bool(item["passed"]) for item in phys_checks.values()), f"三项物理自检未全部通过：{phys_checks}"

    return {
        "frames": len(table),
        "duration_s": round(float(table[-1, 0]), 2),
        "zero_height_m": round(zero_z, 6),
        "max_relative_height_m": round(max_rel_h, 4),
        "sensors": sensors_meta,
        "physics_checks": phys_checks,
    }


def run_stage4_six_rounds(benchmarks_dir: Path) -> dict:
    """运行 6 轮不同种子与载荷质量的 Stage 4 抓取-抬升-保持全程轨迹，供仿真回放与对账检验。"""
    csv_path = benchmarks_dir / "stage4_grasp_rollouts.csv"
    summary_path = benchmarks_dir / "stage4_rounds_summary.json"

    rounds_meta: list[dict] = []
    rows: list[list] = []
    seeds = [201, 202, 203, 204, 205, 206]

    for r_idx, sd in enumerate(seeds, start=1):
        env = B492CurriculumEnv(stage=4, domain_rand=True, seed=sd)
        obs, info = env.reset(seed=sd)
        contact_frame = -1
        grasp_lock_frame = -1
        lift_start_frame = -1
        hold_complete_frame = -1

        for f_idx in range(env.max_steps):
            act = env.heuristic_action()
            obs, rew, term, trunc, info = env.step(act)
            st = env.sim.state
            roll, pitch, yaw = env.sim.euler_rpy()

            if contact_frame < 0 and info["distance"] < 0.14:
                contact_frame = f_idx
            if grasp_lock_frame < 0 and info["box_grasped"]:
                grasp_lock_frame = f_idx
            if lift_start_frame < 0 and info["box_grasped"] and (st.pos[2] - env.grasp_z) >= 0.10:
                lift_start_frame = f_idx
            if hold_complete_frame < 0 and info["success"]:
                hold_complete_frame = f_idx

            rows.append(
                [
                    r_idx,
                    f_idx,
                    round(float(st.t), 4),
                    round(float(st.pos[0]), 5),
                    round(float(st.pos[1]), 5),
                    round(float(st.pos[2]), 5),
                    round(float(roll), 5),
                    round(float(pitch), 5),
                    round(float(yaw), 5),
                    round(float(st.gripper), 4),
                    int(info["box_grasped"]),
                    round(float(st.payload_kg), 4),
                    round(float(env.box_pos[0]), 5),
                    round(float(env.box_pos[1]), 5),
                    round(float(env.box_pos[2]), 5),
                    round(float(rew), 5),
                ]
            )
            if term or trunc:
                break

        rounds_meta.append(
            {
                "roundId": r_idx,
                "seed": sd,
                "dt": env.DT_CTRL,
                "payload_mass_kg": round(float(env.box_mass_kg), 4),
                "total_frames": f_idx + 1,
                "success": bool(info["success"]),
                "contactFrame": contact_frame,
                "graspLockFrame": grasp_lock_frame,
                "liftStartFrame": lift_start_frame,
                "settleFrame": hold_complete_frame,
            }
        )
        env.close()

    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "roundId",
                "frameId",
                "sim_time_s",
                "x_m",
                "y_m",
                "z_m",
                "roll_rad",
                "pitch_rad",
                "yaw_rad",
                "gripper_norm",
                "holdingFlag",
                "payload_kg",
                "box_x_m",
                "box_y_m",
                "box_z_m",
                "step_reward",
            ]
        )
        writer.writerows(rows)

    summary = {
        "evidence_tier": "SIMULATED",
        "rounds_count": len(rounds_meta),
        "success_count": sum(1 for m in rounds_meta if m["success"]),
        "rounds": rounds_meta,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    bench_root = REPO_ROOT / "benchmarks"
    flight_summary = run_b492_sitl_acceptance(bench_root / "b492_flight_acceptance")
    grasp_summary = run_stage4_six_rounds(bench_root)
    print("B492 首飞闭环验收 PASS：", json.dumps(flight_summary, ensure_ascii=False))
    print("Stage 4 六轮抓取连播对账生成完成：", json.dumps(grasp_summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
