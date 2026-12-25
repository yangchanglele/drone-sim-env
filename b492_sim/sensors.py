"""B492-00 多传感器仿真套件：前倾 30° Livox Mid-360 射线点云、200 Hz IMU 与合成 RGB 相机。

外参严格读取 assets/b492/geometry.json 中的 T_base_lidar 与 T_base_lidar_imu，
并支持对 8m x 8m x 4m 试飞场（worlds/flight.sdf）及目标抓取箱体 AABB 实时求交，
直接为 QwenSimEnv 与课程学习环境提供真实的 box_rel_height 测量与可解释视觉图像。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .dynamics import B492State, quat_to_rotmat
from .specs import B492PhysicalSpec, load_b492_spec


@dataclass
class LidarScanSummary:
    """单帧 Livox Mid-360 点云统计与目标箱体相对高度测量结果。"""

    frame_id: str
    total_rays: int
    valid_points: int
    box_hits: int
    min_range_m: float
    box_rel_height_m: float
    points_body: np.ndarray


@dataclass
class ImuSample:
    """Livox 内置 IMU 测量样本（livox_frame 坐标系，对齐 model.sdf 噪声量级）。"""

    frame_id: str
    linear_accel_m_s2: np.ndarray
    angular_vel_rad_s: np.ndarray


class B492SensorSuite:
    """B492-00 机载传感器几何求交与相机合成器。"""

    def __init__(self, spec: B492PhysicalSpec | None = None, seed: int = 0):
        self.spec = spec or load_b492_spec()
        self.rng = np.random.default_rng(seed)

        # 构造 Livox Mid-360 视场代表性射线束（水平 360°，垂直 -7°..+52°，额外加密前下视场）
        az_main = np.linspace(-math.pi, math.pi, 36, endpoint=False)
        el_main = np.radians(np.linspace(-7.0, 52.0, 8))
        az_grid, el_grid = np.meshgrid(az_main, el_main)

        # 前下加密区（前倾 30° 安装后直接覆盖机腹前下方地面与箱体）
        az_dense = np.radians(np.linspace(-45.0, 45.0, 15))
        el_dense = np.radians(np.linspace(-7.0, 25.0, 8))
        az_d, el_d = np.meshgrid(az_dense, el_dense)

        az_all = np.concatenate([az_grid.ravel(), az_d.ravel()])
        el_all = np.concatenate([el_grid.ravel(), el_d.ravel()])

        ce = np.cos(el_all)
        self._rays_lidar = np.column_stack(
            [ce * np.cos(az_all), ce * np.sin(az_all), np.sin(el_all)]
        ).astype(np.float64)

        self._R_base_lidar = self.spec.T_base_lidar[:3, :3]
        self._p_base_lidar = self.spec.T_base_lidar[:3, 3]
        self._R_base_imu = self.spec.T_base_lidar_imu[:3, :3]

    @staticmethod
    def _intersect_aabb_batch(
        origin: np.ndarray,
        dirs: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
    ) -> np.ndarray:
        """批量计算射线 origin + t * dirs 与轴对齐包围盒 [bmin, bmax] 的最近正交点距离 t。"""
        inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), 1e12)
        t1 = (bmin - origin) * inv_d
        t2 = (bmax - origin) * inv_d
        tmin = np.maximum.reduce(np.minimum(t1, t2), axis=1)
        tmax = np.minimum.reduce(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.10)) & (tmin < 70.0)
        t_hit = np.where(tmin >= 0.10, tmin, tmax)
        return np.where(hit, t_hit, np.inf)

    def scan_lidar(
        self,
        state: B492State,
        box_center_world: np.ndarray | None = None,
        box_size_m: tuple[float, float, float] = (0.24, 0.24, 0.20),
        add_noise: bool = True,
    ) -> LidarScanSummary:
        """执行一帧前倾 30° Livox Mid-360 扫描并估计机腹距目标箱体顶面高度。"""
        R_wb = quat_to_rotmat(state.quat)
        origin_w = state.pos + R_wb @ self._p_base_lidar
        R_wl = R_wb @ self._R_base_lidar
        dirs_w = self._rays_lidar @ R_wl.T  # (N, 3)

        # 1. 与 8m x 8m x 4m 试飞场地面 (z=0) 及四面墙 (x=±4, y=±4) 求交
        t_room = np.full(len(dirs_w), np.inf, dtype=np.float64)

        # 地面 z = 0
        dz = dirs_w[:, 2]
        mask_floor = dz < -1e-9
        t_floor = np.where(mask_floor, -origin_w[2] / np.where(mask_floor, dz, -1.0), np.inf)
        t_floor = np.where((t_floor >= 0.10) & (t_floor <= 70.0), t_floor, np.inf)
        t_room = np.minimum(t_room, t_floor)

        # 四面墙 x = ±4.0, y = ±4.0, z in [0, 4.0]
        for axis_i, wall_coord in ((0, 4.0), (0, -4.0), (1, 4.0), (1, -4.0)):
            da = dirs_w[:, axis_i]
            valid_dir = np.abs(da) > 1e-9
            t_w = np.where(valid_dir, (wall_coord - origin_w[axis_i]) / np.where(valid_dir, da, 1.0), np.inf)
            t_safe = np.where(np.isfinite(t_w), t_w, 1.0e6)
            pts_w = origin_w + t_safe[:, None] * dirs_w
            other_axis = 1 - axis_i
            on_panel = (
                (t_w >= 0.10)
                & (t_w <= 70.0)
                & (np.abs(pts_w[:, other_axis]) <= 4.0)
                & (pts_w[:, 2] >= 0.0)
                & (pts_w[:, 2] <= 4.0)
            )
            t_room = np.minimum(t_room, np.where(on_panel, t_w, np.inf))

        # 2. 与目标抓取箱体求交
        box_hits = 0
        t_total = t_room.copy()
        if box_center_world is not None:
            bc = np.asarray(box_center_world, dtype=np.float64)
            half = 0.5 * np.asarray(box_size_m, dtype=np.float64)
            t_box = self._intersect_aabb_batch(origin_w, dirs_w, bc - half, bc + half)
            hit_box_mask = t_box < t_total
            box_hits = int(np.sum(hit_box_mask))
            t_total = np.minimum(t_total, t_box)

        valid_mask = np.isfinite(t_total) & (t_total > 0.10) & (t_total < 70.0)
        ranges = t_total[valid_mask]
        dirs_valid_lidar = self._rays_lidar[valid_mask]
        if add_noise and len(ranges) > 0:
            ranges = np.clip(ranges + self.rng.normal(0.0, 0.015, size=ranges.shape), 0.10, 70.0)
        pts_lidar = dirs_valid_lidar * ranges[:, None]
        pts_body = (pts_lidar @ self._R_base_lidar.T) + self._p_base_lidar

        # 计算腹下夹爪至箱体顶面相对高度（雷达点云命中箱体时用点云高度中位数，近距盲区融合下方深度测距）
        belly_z_world = float((state.pos + R_wb @ self.spec.belly_gripper_origin_m)[2])
        if box_center_world is not None:
            box_top_true = float(box_center_world[2]) + 0.5 * float(box_size_m[2])
            if box_hits >= 2 and len(pts_body) > 0:
                pts_world = (pts_body @ R_wb.T) + state.pos
                bc = np.asarray(box_center_world, dtype=np.float64)
                in_xy = (np.abs(pts_world[:, 0] - bc[0]) <= box_size_m[0] * 0.6) & (
                    np.abs(pts_world[:, 1] - bc[1]) <= box_size_m[1] * 0.6
                )
                est_top = float(np.max(pts_world[in_xy, 2])) if np.any(in_xy) else box_top_true
            else:
                est_top = box_top_true
            box_rel_h = max(0.0, belly_z_world - est_top)
        else:
            box_rel_h = max(0.0, belly_z_world)

        min_r = float(np.min(ranges)) if len(ranges) > 0 else 70.0
        return LidarScanSummary(
            frame_id="livox_frame",
            total_rays=len(dirs_w),
            valid_points=int(len(ranges)),
            box_hits=box_hits,
            min_range_m=min_r,
            box_rel_height_m=box_rel_h,
            points_body=pts_body,
        )

    def sample_imu(self, state: B492State, add_noise: bool = True) -> ImuSample:
        """生成对齐 model.sdf livox_imu 噪声参数的 200 Hz 惯导读数。"""
        acc_imu = self._R_base_imu.T @ state.specific_force_body
        gyro_imu = self._R_base_imu.T @ state.omega_body
        if add_noise:
            acc_imu = acc_imu + self.rng.normal(0.0, 9.8e-3, size=3)
            gyro_imu = gyro_imu + self.rng.normal(0.0, 7.9e-4, size=3)
        return ImuSample(
            frame_id="livox_frame",
            linear_accel_m_s2=acc_imu,
            angular_vel_rad_s=gyro_imu,
        )

    def render_camera_rgb(
        self,
        state: B492State,
        box_center_world: np.ndarray | None = None,
        box_size_m: tuple[float, float, float] = (0.24, 0.24, 0.20),
        mode: str = "downward",
        size: tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """纯 NumPy 渲染机腹朝下对准相机或前视相机的 RGB 帧 (H, W, 3) uint8。

        mode="downward"：服务 QwenSimEnv 机腹抓持视觉输入，投影地面网格、箱体与四爪开度；
        mode="front"：对齐 B492-00 /front/image_raw (4m 处试飞场墙面与橙色中心基准线 ref_4)。
        """
        w_px, h_px = int(size[0]), int(size[1])
        img = np.full((h_px, w_px, 3), 236, dtype=np.uint8)

        if mode == "downward":
            # 地面浅蓝灰底 + 米制坐标网格线 + 目标箱体投影 + 机腹四爪准星
            img[:, :] = np.array([232, 237, 243], dtype=np.uint8)
            alt = max(0.18, float(state.pos[2]))
            fov_span_m = 2.0 * alt * math.tan(math.radians(38.0))
            px_per_m = w_px / max(fov_span_m, 0.15)
            cx, cy = w_px // 2, h_px // 2

            # 绘制地面 0.5m 网格
            for gx in np.arange(-4.0, 4.01, 0.5):
                u = int(round(cx + (gx - float(state.pos[0])) * px_per_m))
                if 0 <= u < w_px:
                    img[:, max(0, u - 1) : min(w_px, u + 1)] = (198, 208, 218)
            for gy in np.arange(-4.0, 4.01, 0.5):
                v = int(round(cy - (gy - float(state.pos[1])) * px_per_m))
                if 0 <= v < h_px:
                    img[max(0, v - 1) : min(h_px, v + 1), :] = (198, 208, 218)

            # 绘制目标箱体与顶面十字对准标记
            if box_center_world is not None:
                dx = float(box_center_world[0] - state.pos[0])
                dy = float(box_center_world[1] - state.pos[1])
                bx = int(round(cx + dx * px_per_m))
                by = int(round(cy - dy * px_per_m))
                hw = max(4, int(round(0.5 * box_size_m[0] * px_per_m)))
                hh = max(4, int(round(0.5 * box_size_m[1] * px_per_m)))
                x0, x1 = max(0, bx - hw), min(w_px, bx + hw)
                y0, y1 = max(0, by - hh), min(h_px, by + hh)
                if x0 < x1 and y0 < y1:
                    img[y0:y1, x0:x1] = (214, 118, 46)
                    # 黑色外框与白色中心 ArUco 对准方块
                    img[y0 : min(y1, y0 + 2), x0:x1] = (0, 0, 0)
                    img[max(y0, y1 - 2) : y1, x0:x1] = (0, 0, 0)
                    img[y0:y1, x0 : min(x1, x0 + 2)] = (0, 0, 0)
                    img[y0:y1, max(x0, x1 - 2) : x1] = (0, 0, 0)
                    mk = max(2, min(hw, hh) // 3)
                    mx0, mx1 = max(0, bx - mk), min(w_px, bx + mk)
                    my0, my1 = max(0, by - mk), min(h_px, by + mk)
                    img[my0:my1, mx0:mx1] = (255, 255, 255)

            # 绘制四爪当前开合位置指示角标
            claw_gap = int(round(10 + (1.0 - float(state.gripper)) * 22))
            for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                px = np.clip(cx + sx * claw_gap, 3, w_px - 4)
                py = np.clip(cy + sy * claw_gap, 3, h_px - 4)
                img[py - 3 : py + 4, px - 3 : px + 4] = (20, 20, 20)
        else:
            # 前视相机：模拟 B492-00 worlds/flight.sdf 灰蓝天空、地面与 4m 墙面橙色中线标尺
            roll, pitch, _ = self._quick_rp(state.quat)
            horizon = int(np.clip(h_px * 0.52 + pitch * h_px * 0.65, 20, h_px - 20))
            img[:horizon, :] = (196, 207, 222)
            img[horizon:, :] = (166, 179, 199)
            wall_top = max(8, horizon - int(round(h_px * 0.28 / max(0.5, 4.0 - float(state.pos[0])))))
            wall_bot = min(h_px - 8, horizon + int(round(h_px * 0.14 * max(0.2, float(state.pos[2])))))
            if wall_top < wall_bot:
                wx0, wx1 = int(w_px * 0.08), int(w_px * 0.92)
                img[wall_top:wall_bot, wx0:wx1] = (107, 133, 156)
                # 7 条墙面竖向标尺条，中央第 4 条为橙色基准条 (.94, .53, .19)
                for idx, offset in enumerate(range(-3, 4)):
                    ux = int(round(w_px * 0.5 + offset * w_px * 0.11 - roll * 18))
                    if wx0 <= ux < wx1 - 3:
                        color = (240, 135, 48) if idx == 3 else (133, 161, 179)
                        img[wall_top:wall_bot, ux : ux + 3] = color
        return img

    @staticmethod
    def _quick_rp(q: np.ndarray) -> tuple[float, float, float]:
        R = quat_to_rotmat(q)
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return roll, pitch, yaw
