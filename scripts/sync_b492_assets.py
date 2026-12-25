"""从本地 B492-00 目录或 B492-00.zip 按 SHA-256 校验同步大体积网格(.glb)与 mid360.csv 扫描表。

用法：
  python scripts/sync_b492_assets.py --b492-source <PATH_TO_B492_DIR_OR_ZIP>
  或设置环境变量 B492_SOURCE_PATH 后直接运行。

设计目的：
  保持 Git 仓库纯文本轻量干净、零大体积二进制污染，同时在需要启动 Gazebo GUI 3D 渲染与
  Livox Mid-360 插件时一键校验恢复原始网格与扫描表。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_JSON = REPO_ROOT / "assets" / "b492" / "geometry.json"

MESH_FILES = (
    "fuselage.glb",
    "leg_0.glb",
    "leg_1.glb",
    "leg_2.glb",
    "leg_3.glb",
    "rotor_0.glb",
    "rotor_1.glb",
    "rotor_2.glb",
    "rotor_3.glb",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_from_source(source_path: Path) -> dict[str, str | int | bool]:
    expected_fuselage_sha = json.loads(GEOMETRY_JSON.read_text(encoding="utf-8"))["glb_sha256"]
    mesh_dst = REPO_ROOT / "models" / "kz_b492_t30" / "meshes"
    pattern_dst = REPO_ROOT / "assets" / "b492" / "scan_patterns"
    mesh_dst.mkdir(parents=True, exist_ok=True)
    pattern_dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path, "r") as zf:
            names = set(zf.namelist())
            for mf in MESH_FILES:
                cand = f"B492-00/models/kz_b492_t30/meshes/{mf}"
                if cand not in names:
                    raise FileNotFoundError(f"压缩包缺少 {cand}")
                (mesh_dst / mf).write_bytes(zf.read(cand))
                copied += 1
            csv_cand = "B492-00/runtime/lidar/share/livox_gz_sim/scan_patterns/mid360.csv"
            if csv_cand in names:
                (pattern_dst / "mid360.csv").write_bytes(zf.read(csv_cand))
                copied += 1
    elif source_path.is_dir():
        root = source_path / "B492-00" if (source_path / "B492-00" / "models").is_dir() else source_path
        src_meshes = root / "models" / "kz_b492_t30" / "meshes"
        for mf in MESH_FILES:
            f_src = src_meshes / mf
            if not f_src.is_file():
                raise FileNotFoundError(f"目录缺少 {f_src}")
            shutil.copy2(f_src, mesh_dst / mf)
            copied += 1
        csv_src = root / "runtime" / "lidar" / "share" / "livox_gz_sim" / "scan_patterns" / "mid360.csv"
        if csv_src.is_file():
            shutil.copy2(csv_src, pattern_dst / "mid360.csv")
            copied += 1
    else:
        raise FileNotFoundError(f"未找到有效 B492-00 目录或 ZIP：{source_path}")

    actual_sha = sha256_file(mesh_dst / "fuselage.glb")
    if actual_sha != expected_fuselage_sha:
        raise ValueError(f"fuselage.glb SHA-256 不匹配：期望 {expected_fuselage_sha}，实际 {actual_sha}")

    return {
        "copied_files": copied,
        "fuselage_sha256_verified": True,
        "meshes_dir": str(mesh_dst.relative_to(REPO_ROOT)),
        "mid360_csv_present": (pattern_dst / "mid360.csv").is_file(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="校验并同步本地 B492-00 网格与 Livox Mid-360 扫描表")
    parser.add_argument(
        "--b492-source",
        default=os.environ.get("B492_SOURCE_PATH", ""),
        help="本地 B492-00 解压目录或 B492-00.zip 路径（也可通过环境变量 B492_SOURCE_PATH 指定）",
    )
    parser.add_argument("--status-only", action="store_true", help="仅检查当前仓库已同步状态与 ROS 2 环境")
    args = parser.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from b492_sim.ros2_gz_bridge import probe_ros2_gz_environment

    mesh_dst = REPO_ROOT / "models" / "kz_b492_t30" / "meshes"
    present_meshes = [m for m in MESH_FILES if (mesh_dst / m).is_file()]
    status = {
        "geometry_json_present": GEOMETRY_JSON.is_file(),
        "synced_meshes_count": len(present_meshes),
        "mid360_csv_present": (REPO_ROOT / "assets" / "b492" / "scan_patterns" / "mid360.csv").is_file(),
        "ros2_gz_probe": probe_ros2_gz_environment(),
    }

    if args.status_only or not args.b492_source:
        print(json.dumps(status, ensure_ascii=False, indent=2))
        if not args.b492_source and not args.status_only:
            print("提示：传入 --b492-source <B492-00目录或ZIP> 可同步 3D GLB 网格与 mid360.csv。")
        return 0

    sync_res = sync_from_source(Path(args.b492_source))
    status["sync_result"] = sync_res
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
