"""运沙船多站/单站点云配准核心引擎（支持装沙前与装沙后）。

核心特性：
1. 单点云直通模式：当仅输入 1 个 PCD 文件时，默认跳过配准、100% 无损复制为结果点云，
   并生成预览图与完整日志（适用于已拼好的空仓点云或 SLAM 装沙整船点云）。
2. 装沙前多点位（及长距装沙多点位，如 Share 雷达）：
   使用经过盲测验证的 v2.1 4-DOF 全自动配准引擎（自适应去码头 + 5 通道 BEV + 360° FFT
   Top-3 峰值 + 高程冲突惩罚 + 三阶段 Huber 4-DOF Point-to-Plane ICP + 三角闭环投票与 PGO）。
3. 装沙后短距湿沙多点位（如 Geo 云台积水反光导致单站 R90 仅 4–6 m）：
   使用「对侧舱壁直墙锁维 + 0.15 m 微起伏/反射强度 1D 单向搜索 + 自动 180° 对侧掉头 +
   左右舷跨舱闭环 + 4-DOF ICP 精修与全局 PGO」专用引擎。
4. 完整兼容 Windows 中文路径（纯 ASCII 临时中转 Open3D I/O）。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable

import numpy as np
import open3d as o3d
import scipy.ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


AXIS_VECTORS: dict[str, tuple[float, float]] = {
    "+X": (1.0, 0.0),
    "-X": (-1.0, 0.0),
    "+Y": (0.0, 1.0),
    "-Y": (0.0, -1.0),
}

RIGHT_HAND_LEFT: dict[str, str] = {
    "+X": "+Y",
    "+Y": "-X",
    "-X": "-Y",
    "-Y": "+X",
    "AUTO": "AUTO",
}

HULL_STRUCTURE_OPTIONS: dict[str, str] = {
    "周期隔仓 / V型斗（防错齿）": "periodic_hopper",
    "平底 / 通仓 / 横梁仓": "flat_or_beam",
}

TARGET_PRESETS: dict[str, dict[str, Any]] = {
    "自动检测船宽 (免预设，推荐)": {
        "width_m": 9.0,
        "length_m": 50.0,
        "structure": "periodic_hopper",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": True,
    },
    "标准运沙船 (宽~9m × 长~50m)": {
        "width_m": 9.0,
        "length_m": 50.0,
        "structure": "periodic_hopper",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
    "大型运沙船 (宽~14m × 长~75m)": {
        "width_m": 14.0,
        "length_m": 75.0,
        "structure": "periodic_hopper",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
    "小型运沙船 (宽~5.5m × 长~28m)": {
        "width_m": 5.5,
        "length_m": 28.0,
        "structure": "flat_or_beam",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
    "超宽 / 特种船 (宽~18m × 长~90m)": {
        "width_m": 18.0,
        "length_m": 90.0,
        "structure": "flat_or_beam",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
    "货车车厢 / 小型料斗 (宽~2.6m × 长~7m)": {
        "width_m": 2.6,
        "length_m": 7.0,
        "structure": "flat_or_beam",
        "auto_clean_dock": False,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
    "自定义规格": {
        "width_m": 9.0,
        "length_m": 50.0,
        "structure": "periodic_hopper",
        "auto_clean_dock": True,
        "loop_order_constraint": True,
        "auto_detect_width": False,
    },
}

DEFAULT_TARGET_PRESET = "自动检测船宽 (免预设，推荐)"


def normalize_target_spec(target_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize user-provided vessel/container dimensions into scale-aware geometric priors.

    For standard barges (width_m=9.0, length_m=50.0, periodic_hopper), every derived
    window reproduces the battle-tested barge parameters; when auto_detect_width=True,
    the fleet non-horizontal wall detector measures true ship width automatically.
    """
    raw = dict(target_spec or {})
    preset = str(raw.get("preset") or DEFAULT_TARGET_PRESET)
    base = TARGET_PRESETS.get(preset, TARGET_PRESETS[DEFAULT_TARGET_PRESET])
    auto_detect_width = bool(raw.get("auto_detect_width", base.get("auto_detect_width", False)))
    width_auto_detected = bool(raw.get("width_auto_detected", False))

    try:
        W = float(raw.get("width_m", base["width_m"]))
    except (TypeError, ValueError):
        W = float(base["width_m"])
    try:
        L = float(raw.get("length_m", base["length_m"]))
    except (TypeError, ValueError):
        L = float(base["length_m"])
    W = max(1.2, min(40.0, W))
    L = max(3.0, min(200.0, L))

    structure = str(raw.get("structure") or base["structure"])
    if structure in HULL_STRUCTURE_OPTIONS:
        structure = HULL_STRUCTURE_OPTIONS[structure]
    if structure not in {"periodic_hopper", "flat_or_beam"}:
        structure = "periodic_hopper"

    is_compact = W < 4.5
    strip_res = 0.20 if not is_compact else 0.10
    bev_cell = 0.50 if not is_compact else 0.25

    opp_min = max(1.0, min(W * 0.61, W - 0.9))
    opp_max = max(W + 1.2, W * 1.53)
    opp_default = W
    opp_y_max = max(4.0, min(24.0, 0.30 * L))
    opp_min_dy = max(0.8, min(2.5, 0.16 * L))
    opp_outlier_tol = max(0.45, min(1.8, 0.115 * W))

    min_abs_dy = max(0.6, min(2.5, 0.05 * L))
    dy_max_same = max(8.0, min(65.0, 0.68 * L))
    dy_max_flip = max(5.0, min(52.0, 0.56 * L))
    corridor_dy_max = max(6.0, min(26.0, 0.27 * L))

    rx_guard = max(0.55, min(2.0, 0.145 * W))
    ry_guard = max(0.75, min(2.6, 0.030 * L))
    if structure == "flat_or_beam":
        ry_guard = min(3.2, ry_guard * 1.25)

    return {
        "preset": preset,
        "width_m": round(W, 2),
        "length_m": round(L, 2),
        "structure": structure,
        "auto_detect_width": auto_detect_width,
        "width_auto_detected": width_auto_detected,
        "is_compact": is_compact,
        "strip_res": strip_res,
        "bev_cell": bev_cell,
        "opp_min": round(opp_min, 2),
        "opp_max": round(opp_max, 2),
        "opp_default": round(opp_default, 2),
        "opp_y_max": round(opp_y_max, 2),
        "opp_min_dy": round(opp_min_dy, 2),
        "opp_outlier_tol": round(opp_outlier_tol, 2),
        "min_abs_dy": round(min_abs_dy, 2),
        "dy_max_same": round(dy_max_same, 2),
        "dy_max_flip": round(dy_max_flip, 2),
        "corridor_dy_max": round(corridor_dy_max, 2),
        "strip_pad": round(max(0.35, min(1.25, 0.12 * W)), 2),
        "strip_y_max": round(max(10.0, min(85.0, 0.84 * L)), 2),
        "dx_refine_range": round(max(0.40, min(1.30, 0.09 * W)), 2),
        "z_conf_cut_strip": 0.85 if not is_compact else 0.45,
        "z_conf_cut_bev": 1.10 if not is_compact else 0.55,
        "hi_z_cut_strip": 0.55 if not is_compact else 0.25,
        "min_ov_cells": 110 if not is_compact else 95,
        "ov_cap_cells": 350 if not is_compact else 380,
        "min_slice_cells": 8 if not is_compact else 6,
        "nms_dy": 1.4 if not is_compact else max(0.6, min(1.4, 0.12 * L)),
        "rx_guard": round(rx_guard, 2),
        "ry_guard": round(ry_guard, 2),
        "min_sep_m": round(min(1.8, max(0.7, 0.55 * W)), 2),
        "short_r90_cut": round(min(7.5, max(2.2, 0.35 * L)), 2),
    }


def is_pure_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def read_tensor_cloud_safe(path: Path, stage_dir: Path) -> o3d.t.geometry.PointCloud:
    src = path.resolve()
    ext = src.suffix.lower() or ".pcd"
    if ext == ".pcd" and is_pure_ascii(str(src)):
        return o3d.t.io.read_point_cloud(str(src))
    tmp = stage_dir / f"in_{abs(hash(str(src))) % 1000000}_{time.time_ns() % 100000}{ext}"
    shutil.copy2(src, tmp)
    try:
        return o3d.t.io.read_point_cloud(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)


def write_tensor_pcd_safe(cloud: o3d.t.geometry.PointCloud, out_path: Path, stage_dir: Path, compressed: bool = True) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_pure_ascii(str(out_path)):
        ok = o3d.t.io.write_point_cloud(str(out_path), cloud, write_ascii=False, compressed=compressed)
        if not ok:
            raise IOError(f"写入 PCD 失败: {out_path}")
        return
    tmp = stage_dir / f"out_t_{time.time_ns() % 1000000}.pcd"
    try:
        ok = o3d.t.io.write_point_cloud(str(tmp), cloud, write_ascii=False, compressed=compressed)
        if not ok or not tmp.exists():
            raise IOError(f"写入 PCD 失败: {out_path}")
        shutil.copy2(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def write_legacy_pcd_safe(pcd: o3d.geometry.PointCloud, out_path: Path, stage_dir: Path, compressed: bool = True) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_pure_ascii(str(out_path)):
        ok = o3d.io.write_point_cloud(str(out_path), pcd, write_ascii=False, compressed=compressed)
        if not ok:
            raise IOError(f"写入 PCD 失败: {out_path}")
        return
    tmp = stage_dir / f"out_l_{time.time_ns() % 1000000}.pcd"
    try:
        ok = o3d.io.write_point_cloud(str(tmp), pcd, write_ascii=False, compressed=compressed)
        if not ok or not tmp.exists():
            raise IOError(f"写入 PCD 失败: {out_path}")
        shutil.copy2(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def make_T_4dof(dx: float, dy: float, dz: float, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = dx
    T[1, 3] = dy
    T[2, 3] = dz
    return T


def decompose_4dof(T: np.ndarray) -> tuple[float, float, float, float]:
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    return float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), yaw


def transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def _extract_intensity_and_colors(
    cloud: o3d.t.geometry.PointCloud,
    finite: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Case-insensitive extraction of intensity/reflectivity and RGB colors."""
    point_keys = list(cloud.point)
    lower_map = {k.lower(): k for k in point_keys}
    inten_all = None
    inten_key = ""
    for cand in ("intensity", "reflectivity", "scalar_intensity", "scalar_reflectivity"):
        if cand in lower_map:
            k = lower_map[cand]
            arr = cloud.point[k].numpy().ravel()[finite].astype(np.float32)
            fin_a = np.isfinite(arr)
            if fin_a.any() and float(np.std(arr[fin_a])) > 1e-6:
                inten_all = np.where(fin_a, arr, 0.0).astype(np.float32)
                inten_key = k
                break
    colors_all = None
    if "colors" in lower_map:
        k = lower_map["colors"]
        cols = cloud.point[k].numpy()[finite].astype(np.float32)
        if cols.ndim == 2 and cols.shape[1] >= 3:
            colors_all = np.where(np.isfinite(cols), cols, 0.0).astype(np.float32)
    return inten_all, colors_all, inten_key


def _estimate_safe_z_walk(
    xc: np.ndarray,
    yc: np.ndarray,
    zc: np.ndarray,
    W: float,
    L: float,
    is_compact: bool = False,
) -> tuple[float, int]:
    """Estimate walkway/rail height near sensor without overhead-structure pollution."""
    nw_x_lo = -max(0.45, min(0.95, 0.12 * W))
    nw_x_hi = max(0.35, min(0.75, 0.10 * W))
    nw_y_lim = max(2.2, min(4.2, 0.10 * L))
    base_m = (xc >= nw_x_lo) & (xc <= nw_x_hi) & (np.abs(yc) < nw_y_lim)

    # On barges, the operator stands on the walkway below the LiDAR optical center (z < 0).
    # Restricting to [-2.8, -0.10] prevents overhead wheelhouses/A-frames/gantries from pulling z_walk > 0!
    if not is_compact:
        sub = zc[base_m & (zc >= -2.8) & (zc <= -0.10)]
        if len(sub) < 40:
            base_wide = (xc >= nw_x_lo - 0.3) & (xc <= nw_x_hi + 0.3) & (np.abs(yc) < min(8.0, 0.16 * L))
            sub = zc[base_wide & (zc >= -3.0) & (zc <= -0.05)]
        if len(sub) >= 30:
            lo_b = float(np.percentile(sub, 5))
            hi_b = float(np.percentile(sub, 95))
            if hi_b - lo_b > 0.25:
                edges = np.arange(lo_b - 0.06, hi_b + 0.18, 0.12)
                if len(edges) >= 3:
                    hist, _ = np.histogram(sub, bins=edges)
                    pk = int(np.argmax(hist))
                    c_lo, c_hi = edges[pk] - 0.12, edges[pk] + 0.24
                    in_pk = sub[(sub >= c_lo) & (sub <= c_hi)]
                    if len(in_pk) >= 15:
                        return float(np.median(in_pk)), int(len(sub))
            return float(np.median(sub)), int(len(sub))

    sub_c = zc[base_m & (zc >= -3.0) & (zc <= 0.8)]
    if len(sub_c) >= 30:
        return float(np.median(sub_c)), int(len(sub_c))
    sub_any = zc[base_m]
    if len(sub_any) >= 20:
        return float(np.percentile(sub_any, 35)), int(len(sub_any))
    return float(np.percentile(zc, 75)), 0


def resolve_sensor_axes(
    pts: np.ndarray,
    forward_axis: str,
    left_axis: str,
    width_hint: float = 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    if forward_axis in AXIS_VECTORS:
        v_fwd = np.array(AXIS_VECTORS[forward_axis], dtype=np.float64)
    else:
        r_xy = np.hypot(pts[:, 0], pts[:, 1])
        near = pts[(r_xy >= 1.2) & (r_xy <= max(14.0, width_hint * 1.6))]
        if len(near) < 200:
            v_fwd = np.array([1.0, 0.0], dtype=np.float64)
        else:
            z_p10, z_p85 = np.percentile(near[:, 2], [10, 85])
            if (z_p85 - z_p10) > 2.4 and z_p10 < -2.0:
                z_cut = float(np.percentile(near[:, 2], 40))
                low_pts = near[(near[:, 2] <= z_cut) & (near[:, 2] < -1.2)]
                if len(low_pts) < 100:
                    low_pts = near
                mean_dir = np.median(low_pts[:, :2], axis=0)
                norm = float(np.linalg.norm(mean_dir))
                v_fwd = mean_dir / norm if norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
            else:
                best_sc = -1e9
                best_v = np.array([1.0, 0.0], dtype=np.float64)
                w_lo = max(1.0, width_hint * 0.50)
                w_hi = max(width_hint + 1.5, width_hint * 1.45)
                for deg in range(0, 360, 45):
                    rad = math.radians(deg)
                    vf = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
                    vl = np.array([-vf[1], vf[0]], dtype=np.float64)
                    f_c = near[:, 0] * vf[0] + near[:, 1] * vf[1]
                    l_c = near[:, 0] * vl[0] + near[:, 1] * vl[1]
                    in_hold = (f_c > 0.5) & (f_c < w_hi) & (np.abs(l_c) < max(5.0, width_hint * 1.2)) & (near[:, 2] > -2.0) & (near[:, 2] < 2.0)
                    in_wall = (f_c > w_lo) & (f_c < w_hi) & (np.abs(l_c) < max(5.0, width_hint * 1.2)) & (near[:, 2] > -1.8) & (near[:, 2] < 1.0)
                    water_drop = (f_c > 0.5) & (f_c < min(4.5, w_lo)) & (near[:, 2] < -1.8)
                    sc = float(in_hold.sum()) + 2.0 * float(in_wall.sum()) - 3.0 * float(water_drop.sum())
                    if sc > best_sc:
                        best_sc = sc
                        best_v = vf
                v_fwd = best_v

    default_left = np.array([-v_fwd[1], v_fwd[0]], dtype=np.float64)
    if left_axis in AXIS_VECTORS:
        cand_left = np.array(AXIS_VECTORS[left_axis], dtype=np.float64)
        if abs(float(np.dot(cand_left, v_fwd))) < 0.5:
            v_left = cand_left - float(np.dot(cand_left, v_fwd)) * v_fwd
            v_left /= max(float(np.linalg.norm(v_left)), 1e-6)
        else:
            v_left = default_left
    else:
        v_left = default_left
    return v_fwd, v_left


# ==============================================================================
# 1. Single-File Passthrough (No Registration, Direct Result + Preview)
# ==============================================================================

def _save_single_preview(pts: np.ndarray, title: str, out_img: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    rng = np.random.default_rng(42)
    idx = rng.choice(len(pts), min(len(pts), 120000), replace=False)
    p = pts[idx]
    # PCA align XY for clean preview
    z_lo, z_hi = np.percentile(p[:, 2], [2, 98])
    m = (p[:, 2] >= z_lo - 1.5) & (p[:, 2] <= z_hi + 2.5)
    pm = p[m] if m.sum() > 500 else p
    c = np.median(pm[:, :2], axis=0)
    d = pm[:, :2] - c
    _, vecs = np.linalg.eigh(np.cov(d.T))
    pl = d @ vecs[:, 1]
    ps = d @ vecs[:, 0]
    span_l = float(np.percentile(pl, 99) - np.percentile(pl, 1))
    span_s = float(np.percentile(ps, 99) - np.percentile(ps, 1))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=120)
    axes[0].scatter(pl[::2], ps[::2], c=np.clip(pm[::2, 2], z_lo, z_hi), s=0.35, cmap="turbo")
    axes[0].set_title(f"{title}（单点云直通未配准 · 总点数 {len(pts):,} · 跨度 {span_l:.1f}m × {span_s:.1f}m）", fontsize=11)
    axes[0].set_aspect("equal", "box")
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(pl[::2], pm[::2, 2], c=ps[::2], s=0.35, cmap="viridis")
    axes[1].set_title("侧视高程剖面 (X-Z)", fontsize=10.5)
    axes[1].set_xlabel("船长主轴 (m)")
    axes[1].set_ylabel("Z (m)")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_img), dpi=120)
    plt.close(fig)


def _auto_crop_whole_vessel_cloud(pts: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Whole-vessel automatic dock/shoreline/outlier cropping for single-file passthrough clouds.

    Works on arbitrary vessel widths (4m~22m+) without assuming radar origin is on the walkway:
    1. Isolates the dominant 2D connected hull component on a 0.65m XY occupancy grid (strips
       disconnected shore/dock walls, neighboring ships, and sky/water flying noise).
    2. Checks transverse 1D density valleys along the ship's cross-axis to sever touching docks
       beyond a >=1.0m water gap while always keeping >=2.0m outside both hull side walls/walkways.
    3. Clips extreme vertical outliers (underwater multipath ghosts and high crane booms).
    """
    n_tot = len(pts)
    if n_tot < 5000:
        return np.ones(n_tot, dtype=bool), {"kept_pct": 100.0, "skipped": True}

    # Fast subsampled working view (<= 250k pts)
    stride = max(1, n_tot // 250000)
    sub = pts[::stride]

    # Step 1: 2D connected component isolation (0.65m grid)
    cell = 0.65
    x0, y0 = float(np.percentile(sub[:, 0], 0.2)) - 2.0, float(np.percentile(sub[:, 1], 0.2)) - 2.0
    x1, y1 = float(np.percentile(sub[:, 0], 99.8)) + 2.0, float(np.percentile(sub[:, 1], 99.8)) + 2.0
    nx = int(math.ceil((x1 - x0) / cell)) + 1
    ny = int(math.ceil((y1 - y0) / cell)) + 1
    keep = np.ones(n_tot, dtype=bool)
    if 8 <= nx <= 1200 and 8 <= ny <= 1200:
        in_box = (sub[:, 0] >= x0) & (sub[:, 0] <= x1) & (sub[:, 1] >= y0) & (sub[:, 1] <= y1)
        sb = sub[in_box]
        ix = np.clip(np.floor((sb[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor((sb[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
        occ = np.zeros((nx, ny), dtype=np.int32)
        np.add.at(occ, (ix, iy), 1)
        occ_b = occ >= 3
        lbl, ncomp = ndi.label(occ_b, structure=np.ones((3, 3), dtype=np.int32))
        if ncomp > 0:
            # Weight each component by total point mass (so the dense vessel hull always beats sparse wide shoreline!)
            masses = ndi.sum(occ, lbl, range(1, ncomp + 1))
            best_cid = 1 + int(np.argmax(masses))
            hull_mask = ndi.binary_dilation(lbl == best_cid, iterations=3)
            # Map full cloud onto hull_mask
            ix_all = np.floor((pts[:, 0] - x0) / cell).astype(np.int32)
            iy_all = np.floor((pts[:, 1] - y0) / cell).astype(np.int32)
            valid_g = (ix_all >= 0) & (ix_all < nx) & (iy_all >= 0) & (iy_all < ny)
            keep = np.zeros(n_tot, dtype=bool)
            keep[valid_g] = hull_mask[ix_all[valid_g], iy_all[valid_g]]

    if int(keep.sum()) < 5000:
        keep = np.ones(n_tot, dtype=bool)

    # Step 2: Principal vessel axes for span telemetry + vertical flying-noise / underwater-ghost clip
    # Note: Do NOT cut via 1D transverse density valley here — wide empty holds with floor water holes
    # naturally have a low-density gap right down the middle of the ship! 2D connected component isolation
    # in Step 1 already separates disconnected docks/shorelines while keeping both sides of wide holds intact.
    core = pts[keep]
    c_sub = core[::max(1, len(core) // 180000)]
    mu = np.median(c_sub[:, :2], axis=0)
    xy0 = c_sub[:, :2] - mu
    r_trim = np.hypot(xy0[:, 0], xy0[:, 1])
    m_pca = r_trim <= float(np.percentile(r_trim, 95))
    _, vecs = np.linalg.eigh(xy0[m_pca].T @ xy0[m_pca])
    u_long = vecs[:, 1]
    u_cross = np.array([-u_long[1], u_long[0]], dtype=np.float64)

    # Step 3: Vertical flying-noise / underwater-ghost clip
    if int(keep.sum()) >= 5000:
        z_k = pts[keep, 2]
        zp05, zp995 = np.percentile(z_k, [0.5, 99.5])
        z_lo_c = max(float(zp05) - 1.0, float(np.median(z_k)) - 14.0)
        z_hi_c = float(zp995) + 4.0
        keep &= (pts[:, 2] >= z_lo_c) & (pts[:, 2] <= z_hi_c)

    # Safety guard: ensure vessel geometry remained intact
    n_kept = int(keep.sum())
    if n_kept < 5000:
        return np.ones(n_tot, dtype=bool), {"kept_pct": 100.0, "fallback": True}
    pk = pts[keep][::max(1, n_kept // 50000)]
    pl_k = (pk[:, 0] - mu[0]) * u_long[0] + (pk[:, 1] - mu[1]) * u_long[1]
    pc_k = (pk[:, 0] - mu[0]) * u_cross[0] + (pk[:, 1] - mu[1]) * u_cross[1]
    span_l = float(np.percentile(pl_k, 99) - np.percentile(pl_k, 1))
    span_w = float(np.percentile(pc_k, 99) - np.percentile(pc_k, 1))
    if span_l < 3.5 or span_w < 1.2:
        return np.ones(n_tot, dtype=bool), {"kept_pct": 100.0, "fallback": True}
    return keep, {
        "kept_pct": round(n_kept / max(n_tot, 1) * 100.0, 1),
        "span_l_m": round(span_l, 2),
        "span_w_m": round(span_w, 2),
        "removed_pts": int(n_tot - n_kept),
    }


def run_single_file_passthrough(
    scan_path: Path,
    stage: str,
    output_path: Path,
    report_img_path: Path,
    log_fn: Callable[[str], None],
    auto_clean_dock: bool = True,
    export_voxel: float = 0.05,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stage_cn = "装沙前" if stage == "before" else "装沙后"
    log_fn(
        f"[单点云直通模式] 仅输入 1 个点云，跳过多站配准：{scan_path.name} "
        f"| 自动去码头裁剪={auto_clean_dock} | 导出体素={export_voxel}m"
    )
    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        cloud = read_tensor_cloud_safe(scan_path, stage_dir)
        if "positions" not in cloud.point:
            raise ValueError(f"点云缺少 positions 字段: {scan_path.name}")
        pts_all = cloud.point.positions.numpy().astype(np.float64)
        finite = np.isfinite(pts_all).all(axis=1)
        n_raw = int(finite.sum())
        if n_raw < 50:
            raise ValueError(f"点云有效点过少 ({n_raw}): {scan_path.name}")

        pts_fin = pts_all[finite]
        inten_fin, cols_fin, inten_key = _extract_intensity_and_colors(cloud, finite)
        has_int = inten_fin is not None
        has_rgb = cols_fin is not None

        crop_meta: dict[str, Any] = {"kept_pct": 100.0, "disabled": not auto_clean_dock}
        did_crop = False
        if auto_clean_dock:
            keep_mask, crop_meta = _auto_crop_whole_vessel_cloud(pts_fin)
            if int(keep_mask.sum()) < len(pts_fin):
                did_crop = True
            pts_use = pts_fin[keep_mask]
            inten_use = inten_fin[keep_mask] if inten_fin is not None else None
            cols_use = cols_fin[keep_mask] if cols_fin is not None else None
            log_fn(
                f"  [整船自动裁剪] {len(pts_fin):,} -> {len(pts_use):,} 点 "
                f"(保留 {crop_meta.get('kept_pct', 100.0)}%，船体跨度≈{crop_meta.get('span_l_m', 0):.1f}m × {crop_meta.get('span_w_m', 0):.1f}m)"
            )
        else:
            pts_use, inten_use, cols_use = pts_fin, inten_fin, cols_fin

        output_path.parent.mkdir(parents=True, exist_ok=True)
        do_voxel = float(export_voxel) > 1e-4
        if (not did_crop) and (not do_voxel) and (n_raw == len(pts_all)):
            if scan_path.resolve() != output_path.resolve():
                shutil.copy2(scan_path, output_path)
            pts_out = pts_use
        else:
            tpc = o3d.t.geometry.PointCloud()
            tpc.point.positions = o3d.core.Tensor(pts_use.astype(np.float32))
            if inten_use is not None:
                tpc.point["intensity"] = o3d.core.Tensor(inten_use.reshape(-1, 1).astype(np.float32))
            if cols_use is not None and cols_use.ndim == 2 and cols_use.shape[1] >= 3:
                c_arr = cols_use[:, :3].astype(np.float32)
                if float(np.nanmax(c_arr)) > 1.5:
                    c_arr = c_arr / 255.0
                tpc.point.colors = o3d.core.Tensor(np.clip(c_arr, 0.0, 1.0))
            if do_voxel:
                n_before_v = len(pts_use)
                tpc = tpc.voxel_down_sample(float(export_voxel))
                pts_out = tpc.point.positions.numpy().astype(np.float64)
                log_fn(f"  [体素精简 {export_voxel}m] {n_before_v:,} -> {len(pts_out):,} 点")
            else:
                pts_out = pts_use
            write_tensor_pcd_safe(tpc, output_path, stage_dir, compressed=True)

        _save_single_preview(pts_out, f"{stage_cn}结果预览", report_img_path)

    pmin, pmax = pts_out.min(axis=0), pts_out.max(axis=0)
    elapsed = time.perf_counter() - t0
    log_fn(
        f"[直通完成] 原始 {n_raw:,} -> 输出 {len(pts_out):,} 点 | intensity={has_int}, rgb={has_rgb} | "
        f"范围 X[{pmin[0]:.2f},{pmax[0]:.2f}] Y[{pmin[1]:.2f},{pmax[1]:.2f}] Z[{pmin[2]:.2f},{pmax[2]:.2f}] | "
        f"耗时 {elapsed:.1f}s"
    )
    return {
        "mode": "single_passthrough",
        "method": "single_file_passthrough",
        "station_count": 1,
        "raw_point_count": n_raw,
        "point_count": int(len(pts_out)),
        "auto_clean_dock": bool(auto_clean_dock),
        "export_voxel": float(export_voxel),
        "crop_meta": crop_meta,
        "has_intensity": has_int,
        "has_colors": has_rgb,
        "bounds_min": pmin.round(3).tolist(),
        "bounds_max": pmax.round(3).tolist(),
        "qc_passed": True,
        "elapsed_seconds": round(elapsed, 2),
        "output_pcd": str(output_path),
        "report_png": str(report_img_path),
        "stations": [{"order": 1, "name": scan_path.name, "path": str(scan_path.resolve()), "n_raw": n_raw}],
    }


# ==============================================================================
# 2. v2.1 General 4-DOF Multi-Station Registration Engine (Empty & Long-Range Loaded)
# ==============================================================================

def auto_remove_dock_environment(
    pts: np.ndarray,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    target_spec: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    spec = normalize_target_spec(target_spec)
    W, L = spec["width_m"], spec["length_m"]

    v_fwd, v_left = resolve_sensor_axes(pts, forward_axis, left_axis, width_hint=W)
    f_raw = pts[:, 0] * v_fwd[0] + pts[:, 1] * v_fwd[1]
    l_raw = pts[:, 0] * v_left[0] + pts[:, 1] * v_left[1]
    r_xy = np.hypot(f_raw, l_raw)

    near_r = max(6.0, min(32.0, 1.9 * W))
    near_f_max = max(W + 2.5, W * 2.45)
    near_mask = (r_xy < near_r) & (f_raw > -1.5) & (f_raw < near_f_max)
    near_pts_z = pts[near_mask, 2]
    near_fl = np.column_stack([f_raw[near_mask], l_raw[near_mask]])
    if len(near_fl) < 500:
        return np.ones(len(pts), dtype=bool), {"fallback": True, "kept_pct": 100.0, "est_width_m": 0.0}

    z_hold_cut = float(np.percentile(near_pts_z, 55))
    hold_fl = near_fl[near_pts_z <= z_hold_cut]
    if len(hold_fl) < 300:
        hold_fl = near_fl

    cell = 0.40 if W >= 4.5 else 0.20
    ix = np.floor(hold_fl[:, 0] / cell).astype(np.int32)
    iy = np.floor(hold_fl[:, 1] / cell).astype(np.int32)
    keys = (ix + 1000).astype(np.int64) * 2000 + (iy + 1000).astype(np.int64)
    _, uniq_i = np.unique(keys, return_index=True)
    grid_fl = hold_fl[uniq_i]

    u_cross_fl = np.array([1.0, 0.0], dtype=np.float64)
    u_long_fl = np.array([0.0, 1.0], dtype=np.float64)
    if len(grid_fl) >= 30:
        centered = grid_fl - np.mean(grid_fl, axis=0)
        vals, vecs = np.linalg.eigh(centered.T @ centered)
        if vals[1] / max(vals[0], 1e-6) >= 1.35:
            cand_long = vecs[:, 1]
            cand_cross = np.array([cand_long[1], -cand_long[0]], dtype=np.float64)
            if float(np.dot(cand_cross, np.median(hold_fl, axis=0))) < 0:
                cand_cross = -cand_cross
                cand_long = -cand_long
            if cand_cross[0] >= math.cos(math.radians(72.0)):
                u_cross_fl = cand_cross
                u_long_fl = cand_long

    c_coord = f_raw * u_cross_fl[0] + l_raw * u_cross_fl[1]
    l_coord = f_raw * u_long_fl[0] + l_raw * u_long_fl[1]

    bin_w = 0.25 if W >= 4.5 else 0.15
    c_min_scan = -12.0 if W >= 4.5 else -5.0
    c_max_scan = max(28.0 if W >= 8.0 else W * 2.8 + 4.0, W * 2.2 + 8.0)
    n_bins = int((c_max_scan - c_min_scan) / bin_w)
    band_l = max(5.0, min(28.0, 0.36 * L))
    band = np.abs(l_coord) < band_l
    c_band = c_coord[band]
    z_band = pts[band, 2]

    b_idx = np.floor((c_band - c_min_scan) / bin_w).astype(np.int32)
    valid_b = (b_idx >= 0) & (b_idx < n_bins)
    counts = np.bincount(b_idx[valid_b], minlength=n_bins).astype(np.float64)
    bin_centers = c_min_scan + (np.arange(n_bins) + 0.5) * bin_w
    smooth = np.convolve(counts, [0.25, 0.5, 0.25], mode="same")

    core_hi = max(1.6, min(W * 0.68, W - 0.5))
    core_mask = (bin_centers >= 0.5) & (bin_centers <= core_hi)
    core_vals = smooth[core_mask]
    core_ref = float(np.median(core_vals[core_vals > 0])) if np.any(core_vals > 0) else float(np.max(smooth))
    valley_mod = max(300.0 if W >= 4.5 else 120.0, 0.08 * core_ref)
    valley_deep = max(250.0 if W >= 4.5 else 90.0, 0.035 * core_ref)

    x_right = min(c_max_scan - 1.5, max(24.0 if W >= 8.0 else W + 3.5, W * 2.0 + 4.0))
    start_right_m = max(1.2, W * 0.39)
    deep_valley_x = max(1.8, W * 0.56)
    start_right = max(0, min(n_bins - 1, int((start_right_m - c_min_scan) / bin_w)))
    consec = 0
    for bi in range(start_right, n_bins):
        cx = float(bin_centers[bi])
        if cx >= deep_valley_x and counts[bi] < valley_deep:
            x_right = cx + 0.20
            break
        if smooth[bi] < valley_mod:
            consec += 1
            if consec >= 2:
                x_right = float(bin_centers[bi - consec + 1]) + 0.35
                break
        else:
            consec = 0

    x_left_floor = -1.8 if W >= 4.5 else -1.0
    x_left = -1.6 if W >= 4.5 else -0.9
    start_left = max(0, min(n_bins - 1, int((-0.25 - c_min_scan) / bin_w)))
    walk_pts = z_band[(c_band >= -0.8) & (c_band <= 0.2)]
    near_walk_z = float(np.percentile(walk_pts, 50)) if len(walk_pts) >= 20 else -1.5
    for bi in range(start_left, -1, -1):
        cx = float(bin_centers[bi])
        if cx < x_left_floor:
            x_left = x_left_floor + 0.2
            break
        if smooth[bi] < valley_mod:
            x_left = cx + 0.15
            break
        in_bin = (c_band >= cx - bin_w * 0.5) & (c_band < cx + bin_w * 0.5)
        if in_bin.sum() >= 30:
            z_med = float(np.median(z_band[in_bin]))
            if cx < -0.75 and z_med < near_walk_z - 1.1:
                x_left = cx + 0.20
                break
    x_left = max(x_left_floor, min(-0.6, x_left))

    max_l_keep = max(14.0, L * 1.36)
    extra_far = np.clip((np.abs(l_coord) - 20.0) * 0.08, 0.0, 2.2)
    keep = (c_coord >= x_left - extra_far) & (c_coord <= x_right + extra_far) & (np.abs(l_coord) <= max_l_keep)

    if keep.sum() < max(500, int(0.35 * len(pts))):
        keep = (f_raw >= -2.0) & (f_raw <= max(24.0, W * 2.2 + 4.0)) & (np.abs(l_raw) <= max_l_keep)

    z_floor = float(np.percentile(pts[keep, 2], 10)) if keep.sum() > 200 else float(np.percentile(pts[:, 2], 10))
    keep &= (pts[:, 2] <= z_floor + 11.0) & (pts[:, 2] >= z_floor - 2.0)

    meta = {
        "forward_axis": forward_axis,
        "left_axis": left_axis,
        "x_left": round(x_left, 2),
        "x_right": round(x_right, 2),
        "est_width_m": round(x_right - x_left, 2),
        "kept_pct": round(float(keep.mean() * 100.0), 1),
    }
    return keep, meta


def _load_station_4dof(
    path: Path,
    idx: int,
    stage_dir: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    bev_cell: float = 0.50,
    target_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = normalize_target_spec(target_spec)
    cloud = read_tensor_cloud_safe(path, stage_dir)
    if "positions" not in cloud.point:
        raise ValueError(f"点云缺少 positions 字段: {path.name}")
    pts_all = cloud.point.positions.numpy().astype(np.float64)
    finite = np.isfinite(pts_all).all(axis=1)
    pts_all = pts_all[finite]
    if len(pts_all) < 50:
        raise ValueError(f"点云有效点过少 ({len(pts_all)}): {path.name}")

    inten_all, colors_all, inten_key = _extract_intensity_and_colors(cloud, finite)

    if auto_clean_dock:
        keep_mask, clean_meta = auto_remove_dock_environment(
            pts_all, forward_axis=forward_axis, left_axis=left_axis, target_spec=spec
        )
        pts = pts_all[keep_mask]
        inten = inten_all[keep_mask] if inten_all is not None else None
        colors = colors_all[keep_mask] if colors_all is not None else None
    else:
        clean_meta = {"kept_pct": 100.0, "est_width_m": 0.0, "disabled": True}
        pts, inten, colors = pts_all, inten_all, colors_all

    if inten is not None:
        tex_vals = inten
    elif colors is not None and colors.ndim == 2 and colors.shape[1] >= 3:
        tex_vals = (0.299 * colors[:, 0] + 0.587 * colors[:, 1] + 0.114 * colors[:, 2]).astype(np.float32)
    else:
        tex_vals = np.zeros(len(pts), dtype=np.float32)

    pcd_full = o3d.geometry.PointCloud()
    pcd_full.points = o3d.utility.Vector3dVector(pts)
    pts_v35 = np.asarray(pcd_full.voxel_down_sample(0.35).points, dtype=np.float64)

    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    pcd_34 = o3d.geometry.PointCloud()
    pcd_34.points = o3d.utility.Vector3dVector(pts[r_xy <= 34.0])
    pcd_v15 = pcd_34.voxel_down_sample(0.15)
    pcd_v15.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))
    pts_v15 = np.asarray(pcd_v15.points, dtype=np.float64)
    nrm_v15 = np.asarray(pcd_v15.normals, dtype=np.float64)

    pcd_22 = o3d.geometry.PointCloud()
    pcd_22.points = o3d.utility.Vector3dVector(pts[r_xy <= 22.0])
    pcd_v08 = pcd_22.voxel_down_sample(0.08)
    pcd_v08.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))
    pts_v08 = np.asarray(pcd_v08.points, dtype=np.float64)
    nrm_v08 = np.asarray(pcd_v08.normals, dtype=np.float64)

    z_floor = float(np.percentile(pts_v35[:, 2], 12))
    ix = np.floor(pts[:, 0] / bev_cell).astype(np.int32)
    iy = np.floor(pts[:, 1] / bev_cell).astype(np.int32)
    off = 10000
    keys = (ix + off).astype(np.int64) * 20000 + (iy + off).astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    z_s = pts[order, 2]
    t_s = tex_vals[order]
    uniq_idx = np.flatnonzero(np.concatenate([[True], keys_s[1:] != keys_s[:-1]]))
    counts = np.diff(np.concatenate([uniq_idx, [len(keys_s)]]))
    z_max = np.maximum.reduceat(z_s, uniq_idx)
    z_min = np.minimum.reduceat(z_s, uniq_idx)
    z_mean = np.add.reduceat(z_s, uniq_idx) / counts
    t_mean = np.add.reduceat(t_s, uniq_idx) / counts
    t_hi = float(np.percentile(t_mean, 95))
    ch_tex = np.clip(t_mean / t_hi, 0.0, 1.5) if t_hi > 1e-6 else np.zeros_like(z_max)

    ux = (keys_s[uniq_idx] // 20000 - off).astype(np.float64) * bev_cell + bev_cell * 0.5
    uy = (keys_s[uniq_idx] % 20000 - off).astype(np.float64) * bev_cell + bev_cell * 0.5

    ch_occ = np.ones_like(z_max)
    ch_high = np.clip((z_max - z_floor) / 4.5, 0.0, 2.0)
    ch_tall = np.clip((z_max - (z_floor + 3.0)) / 2.5, 0.0, 2.5)
    ch_vert = np.clip((z_max - z_min) / 1.5, 0.0, 1.5)

    rng = np.random.default_rng(42 + idx)
    vis_idx = rng.choice(len(pts), min(len(pts), 60000), replace=False)
    bev_xy = np.column_stack([ux, uy])
    return {
        "order_idx": idx,
        "name": path.name,
        "path": str(path.resolve()),
        "n_raw": len(pts_all),
        "n_clean": len(pts),
        "clean_meta": clean_meta,
        "pts_clean": pts.astype(np.float32),
        "intensity_clean": inten,
        "colors_clean": colors,
        "intensity_field": inten_key,
        "z_floor": z_floor,
        "pts_v35": pts_v35,
        "tree_v35": cKDTree(pts_v35),
        "pts_v15": pts_v15,
        "nrm_v15": nrm_v15,
        "tree_v15": cKDTree(pts_v15),
        "pts_v08": pts_v08,
        "nrm_v08": nrm_v08,
        "tree_v08": cKDTree(pts_v08),
        "bev_xy": bev_xy,
        "bev_tree_xy": cKDTree(bev_xy),
        "bev_zmean": z_mean.astype(np.float64),
        "bev_feats": np.column_stack([ch_occ, ch_high, ch_tall, ch_vert, ch_tex]).astype(np.float32),
        "bev_cell": bev_cell,
        "pts_vis": pts[vis_idx],
    }


def _splat_bev_grid(xy: np.ndarray, feats: np.ndarray, origin_xy: np.ndarray, cell: float, G: int) -> np.ndarray:
    gx = np.floor((xy[:, 0] - origin_xy[0]) / cell).astype(np.int32)
    gy = np.floor((xy[:, 1] - origin_xy[1]) / cell).astype(np.int32)
    valid = (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G)
    gx, gy, f = gx[valid], gy[valid], feats[valid]
    grid = np.zeros((feats.shape[1], G, G), dtype=np.float32)
    for c in range(feats.shape[1]):
        np.maximum.at(grid[c], (gx, gy), f[:, c])
    return grid


def _height_conflict_ratio(src: dict[str, Any], tgt: dict[str, Any], T: np.ndarray, z_thresh: float = 1.1) -> float:
    s_xy = src["bev_xy"] @ T[:2, :2].T + T[:2, 3]
    q_rad = max(0.30, float(src.get("bev_cell", 0.50)) * 1.10)
    dists, idxs = tgt["bev_tree_xy"].query(s_xy, distance_upper_bound=q_rad)
    valid = np.isfinite(dists)
    if int(valid.sum()) < 25:
        return 1.0
    diff = np.abs((src["bev_zmean"][valid] + float(T[2, 3])) - tgt["bev_zmean"][idxs[valid]])
    return float((diff > z_thresh).mean())


def _coarse_4dof_bev_fft(
    src: dict[str, Any],
    tgt: dict[str, Any],
    angle_step: float = 3.0,
    top_k: int = 12,
    min_sep_m: float = 1.8,
    z_conf_cut: float = 1.1,
) -> list[dict[str, Any]]:
    cell = float(src["bev_cell"])
    G = 256
    half = G * cell * 0.5
    origin = np.array([-half, -half], dtype=np.float64)

    tgt_center = np.median(tgt["bev_xy"], axis=0)
    src_center = np.median(src["bev_xy"], axis=0)
    tgt_rel = tgt["bev_xy"] - tgt_center
    src_rel = src["bev_xy"] - src_center

    ch_weights = np.array([0.8, 1.5, 3.0, 1.6, 0.7], dtype=np.float32)
    tgt_grid = _splat_bev_grid(tgt_rel, tgt["bev_feats"], origin, cell, G)
    tgt_fft = [np.fft.rfft2(tgt_grid[c]) for c in range(len(ch_weights))]

    raw_peaks: list[tuple[float, float, float, float]] = []
    for deg in np.arange(0.0, 360.0, angle_step):
        rad = math.radians(float(deg))
        ca, sa = math.cos(rad), math.sin(rad)
        rot_xy = np.column_stack([
            src_rel[:, 0] * ca - src_rel[:, 1] * sa,
            src_rel[:, 0] * sa + src_rel[:, 1] * ca,
        ])
        src_grid = _splat_bev_grid(rot_xy, src["bev_feats"], origin, cell, G)
        corr_sum = None
        for c, w in enumerate(ch_weights):
            prod = tgt_fft[c] * np.conj(np.fft.rfft2(src_grid[c]))
            corr_sum = prod * w if corr_sum is None else corr_sum + prod * w
        corr = np.fft.irfft2(corr_sum, s=(G, G))

        corr_work = corr.copy()
        r_sc_x = src_center[0] * ca - src_center[1] * sa
        r_sc_y = src_center[0] * sa + src_center[1] * ca
        for _p in range(3):
            flat_idx = int(np.argmax(corr_work))
            score = float(corr_work.ravel()[flat_idx])
            if score <= 0:
                break
            ix, iy = divmod(flat_idx, G)
            for ox in range(-9, 10):
                for oy in range(-9, 10):
                    corr_work[(ix + ox) % G, (iy + oy) % G] = -1e9
            sx = ix - G if ix > G // 2 else ix
            sy = iy - G if iy > G // 2 else iy
            dx = float(tgt_center[0] - r_sc_x + sx * cell)
            dy = float(tgt_center[1] - r_sc_y + sy * cell)
            raw_peaks.append((score, float(deg), dx, dy))

    raw_peaks.sort(key=lambda x: x[0], reverse=True)
    selected: list[tuple[float, float, float, float]] = []
    nms_d = max(1.0, min(2.2, min_sep_m * 1.2))
    for cand in raw_peaks:
        _, deg, dx, dy = cand
        if math.hypot(dx, dy) < min_sep_m and abs((deg + 180.0) % 360.0 - 180.0) < 25.0:
            continue
        if any(
            abs((deg - odeg + 180.0) % 360.0 - 180.0) < 12.0 and math.hypot(dx - odx, dy - ody) < nms_d
            for _, odeg, odx, ody in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= top_k:
            break

    dz_prior = tgt["z_floor"] - src["z_floor"]
    s35, t35 = src["pts_v35"], tgt["pts_v35"]
    s35_tree, t35_tree = src["tree_v35"], tgt["tree_v35"]
    s_high = s35[:, 2] > (src["z_floor"] + 2.2)
    t_high = t35[:, 2] > (tgt["z_floor"] + 2.2)

    candidates = []
    for _, deg, dx, dy in selected:
        T0 = make_T_4dof(dx, dy, dz_prior, math.radians(deg))
        sp = transform_pts(s35, T0)
        dists, idxs = t35_tree.query(sp, distance_upper_bound=1.2)
        valid = np.isfinite(dists)
        if valid.sum() >= 30:
            dz_corr = float(np.median(t35[idxs[valid], 2] - sp[valid, 2]))
            T0[2, 3] += dz_corr
            sp[:, 2] += dz_corr

        d_st, _ = t35_tree.query(sp, distance_upper_bound=0.75)
        fit_st = float(np.isfinite(d_st).mean())
        tp_inv = transform_pts(t35, np.linalg.inv(T0))
        d_ts, _ = s35_tree.query(tp_inv, distance_upper_bound=0.75)
        fit_ts = float(np.isfinite(d_ts).mean())

        tall_st = float(np.isfinite(d_st[s_high]).mean()) if s_high.sum() > 10 else fit_st
        tall_ts = float(np.isfinite(d_ts[t_high]).mean()) if t_high.sum() > 10 else fit_ts
        h_conf = _height_conflict_ratio(src, tgt, T0, z_thresh=z_conf_cut)
        comb = 0.5 * (fit_st + fit_ts) + 0.35 * 0.5 * (tall_st + tall_ts) - 1.4 * h_conf
        candidates.append({"T": T0, "coarse_score": comb, "h_conflict": h_conf, "yaw_deg": deg})

    candidates.sort(key=lambda x: x["coarse_score"], reverse=True)
    return candidates


def icp_4dof_point_to_plane(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    tgt_nrm: np.ndarray,
    tgt_tree: cKDTree,
    T_init: np.ndarray,
    max_dist: float,
    iters: int = 25,
    huber_k: float = 0.15,
) -> tuple[np.ndarray, float, float]:
    dx, dy, dz, yaw = decompose_4dof(T_init)
    T = make_T_4dof(dx, dy, dz, yaw)
    for _ in range(iters):
        sp = transform_pts(src_pts, T)
        dists, idxs = tgt_tree.query(sp, distance_upper_bound=max_dist)
        valid = np.isfinite(dists)
        if int(valid.sum()) < 40:
            break
        p = sp[valid]
        q = tgt_pts[idxs[valid]]
        n = tgt_nrm[idxs[valid]]
        r = np.einsum("ij,ij->i", n, p - q)
        w = np.where(np.abs(r) <= huber_k, 1.0, huber_k / np.maximum(np.abs(r), 1e-9))
        j_yaw = -n[:, 0] * p[:, 1] + n[:, 1] * p[:, 0]
        J = np.column_stack([n[:, 0], n[:, 1], n[:, 2], j_yaw])
        JW = J * w[:, None]
        H = JW.T @ J + np.diag([1e-5, 1e-5, 1e-5, 1e-4])
        step = np.linalg.solve(H, -(JW.T @ r))
        T = make_T_4dof(float(step[0]), float(step[1]), float(step[2]), float(step[3])) @ T
        dx, dy, dz, yaw = decompose_4dof(T)
        T = make_T_4dof(dx, dy, dz, yaw)
        if np.linalg.norm(step[:3]) < 1e-4 and abs(step[3]) < 1e-5:
            break

    sp = transform_pts(src_pts, T)
    dists, _ = tgt_tree.query(sp, distance_upper_bound=max_dist)
    valid = np.isfinite(dists)
    rmse = float(np.sqrt(np.mean(dists[valid] ** 2))) if valid.sum() > 0 else 999.0
    return T, float(valid.mean()), rmse


def _register_pair_4dof(
    src: dict[str, Any],
    tgt: dict[str, Any],
    min_sep_m: float = 1.8,
    z_conf_cut: float = 1.1,
) -> dict[str, Any]:
    cands = _coarse_4dof_bev_fft(src, tgt, top_k=12, min_sep_m=min_sep_m, z_conf_cut=z_conf_cut)
    best = None
    for cand in cands[:4]:
        T = cand["T"]
        T, _, _ = icp_4dof_point_to_plane(src["pts_v15"], tgt["pts_v15"], tgt["nrm_v15"], tgt["tree_v15"], T, 1.0, 20, 0.25)
        T, _, _ = icp_4dof_point_to_plane(src["pts_v15"], tgt["pts_v15"], tgt["nrm_v15"], tgt["tree_v15"], T, 0.45, 20, 0.12)
        T, _, rmse_08 = icp_4dof_point_to_plane(src["pts_v08"], tgt["pts_v08"], tgt["nrm_v08"], tgt["tree_v08"], T, 0.25, 25, 0.06)

        dx, dy, _, yaw = decompose_4dof(T)
        if math.hypot(dx, dy) < min_sep_m and abs(math.degrees(yaw)) < 25.0:
            continue

        sp15 = transform_pts(src["pts_v15"], T)
        d_st15, _ = tgt["tree_v15"].query(sp15, distance_upper_bound=0.25)
        tp15 = transform_pts(tgt["pts_v15"], np.linalg.inv(T))
        d_ts15, _ = src["tree_v15"].query(tp15, distance_upper_bound=0.25)
        fit_bi = 0.5 * (float(np.isfinite(d_st15).mean()) + float(np.isfinite(d_ts15).mean()))
        inliers = np.concatenate([d_st15[np.isfinite(d_st15)], d_ts15[np.isfinite(d_ts15)]])
        rmse_bi = float(np.sqrt(np.mean(inliers ** 2))) if len(inliers) > 50 else 9.99

        sp35 = transform_pts(src["pts_v35"], T)
        d_st35, _ = tgt["tree_v35"].query(sp35, distance_upper_bound=0.55)
        tp35 = transform_pts(tgt["pts_v35"], np.linalg.inv(T))
        d_ts35, _ = src["tree_v35"].query(tp35, distance_upper_bound=0.55)
        s_hi = src["pts_v35"][:, 2] > (src["z_floor"] + 2.2)
        t_hi = tgt["pts_v35"][:, 2] > (tgt["z_floor"] + 2.2)
        tall_bi = 0.5 * (
            (float(np.isfinite(d_st35[s_hi]).mean()) if s_hi.sum() > 10 else fit_bi)
            + (float(np.isfinite(d_ts35[t_hi]).mean()) if t_hi.sum() > 10 else fit_bi)
        )
        h_conf = _height_conflict_ratio(src, tgt, T, z_thresh=z_conf_cut)
        score = fit_bi + 0.5 * tall_bi - 1.5 * rmse_bi - 1.6 * h_conf
        res = {"T": T, "fit_bi": fit_bi, "tall_bi": tall_bi, "rmse_bi": rmse_bi, "rmse_08": rmse_08, "h_conflict": h_conf, "score": score}
        if best is None or res["score"] > best["score"]:
            best = res
    if best is None:
        T = cands[0]["T"] if cands else np.eye(4, dtype=np.float64)
        best = {"T": T, "fit_bi": 0.0, "tall_bi": 0.0, "rmse_bi": 9.99, "rmse_08": 9.99, "h_conflict": 1.0, "score": -9.9}
    return best


def _solve_4dof_pose_graph(n_nodes: int, edges: list[dict[str, Any]]) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    edge_map: dict[tuple[int, int], dict[str, Any]] = {}
    for e in edges:
        edge_map[(e["i"], e["j"])] = e
        edge_map[(e["j"], e["i"])] = {**e, "i": e["j"], "j": e["i"], "T": np.linalg.inv(e["T"])}

    for e in edges:
        i, j, Tij = e["i"], e["j"], e["T"]
        votes = 0
        for k in range(n_nodes):
            if k in (i, j) or (i, k) not in edge_map or (k, j) not in edge_map:
                continue
            Terr = np.linalg.inv(Tij) @ (edge_map[(k, j)]["T"] @ edge_map[(i, k)]["T"])
            ex, ey, ez, eyaw = decompose_4dof(Terr)
            if math.hypot(ex, ey) < 0.45 and abs(ez) < 0.25 and abs(math.degrees(eyaw)) < 2.0:
                votes += 1
        e["cycle_votes"] = votes
        e["trust"] = e["score"] + 0.35 * votes

    visited = {0}
    poses: list[np.ndarray | None] = [None] * n_nodes
    poses[0] = np.eye(4, dtype=np.float64)
    while len(visited) < n_nodes:
        best_e = max(
            (e for e in edges if (e["i"] in visited) ^ (e["j"] in visited)),
            key=lambda x: x["trust"],
            default=None,
        )
        if best_e is None:
            raise RuntimeError("站点位姿图不连通，无法拼接全部站点")
        u, v = best_e["i"], best_e["j"]
        if u in visited:
            poses[v] = poses[u] @ np.linalg.inv(best_e["T"])
            visited.add(v)
        else:
            poses[u] = poses[v] @ best_e["T"]
            visited.add(u)

    inlier_edges = []
    for e in edges:
        T_pred = np.linalg.inv(poses[e["j"]]) @ poses[e["i"]]
        ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ T_pred)
        e["used_in_pgo"] = math.hypot(ex, ey) < 0.65 and abs(ez) < 0.35 and abs(math.degrees(eyaw)) < 3.0
        if e["used_in_pgo"]:
            inlier_edges.append(e)

    if len(inlier_edges) >= n_nodes - 1:
        x0 = np.array([val for k in range(1, n_nodes) for val in decompose_4dof(poses[k])], dtype=np.float64)

        def residuals(vec: np.ndarray) -> np.ndarray:
            P = [np.eye(4, dtype=np.float64)] + [
                make_T_4dof(vec[o], vec[o + 1], vec[o + 2], vec[o + 3]) for o in range(0, len(vec), 4)
            ]
            res_list = []
            for e in inlier_edges:
                w = max(0.3, e["fit_bi"])
                ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(P[e["j"]]) @ P[e["i"]])
                res_list.extend([ex * w, ey * w, ez * w, eyaw * 10.0 * w])
            return np.array(res_list, dtype=np.float64)

        sol = least_squares(residuals, x0, loss="huber", f_scale=0.15, max_nfev=200)
        opt_poses = [np.eye(4, dtype=np.float64)] + [
            make_T_4dof(sol.x[o], sol.x[o + 1], sol.x[o + 2], sol.x[o + 3]) for o in range(0, len(sol.x), 4)
        ]
    else:
        opt_poses = [p for p in poses if p is not None]

    for e in inlier_edges:
        ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(opt_poses[e["j"]]) @ opt_poses[e["i"]])
        e["final_err_xy"] = math.hypot(ex, ey)
        e["final_err_yaw_deg"] = abs(math.degrees(eyaw))

    return opt_poses, edges


# ==============================================================================
# 2.5 Bounded Damped 6-DOF Micro-Tilt Polish + Automatic Fallback Protection
# ==============================================================================

def _rodrigues(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _euler_zyx_from_R(R: np.ndarray) -> tuple[float, float, float]:
    """Return (roll_x, pitch_y, yaw_z) in radians from R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-R[0, 1]), float(R[1, 1]))
    return roll, pitch, yaw


def _R_from_euler_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _clamp_local_delta(
    dR: np.ndarray,
    dt: np.ndarray,
    max_tilt_rad: float,
    max_yaw_rad: float = math.radians(2.0),
    max_shift_m: float = 0.35,
    max_dz_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    roll, pitch, yaw = _euler_zyx_from_R(dR)
    tilt = math.hypot(roll, pitch)
    if tilt > max_tilt_rad and tilt > 1e-12:
        sc = max_tilt_rad / tilt
        roll *= sc
        pitch *= sc
    yaw = max(-max_yaw_rad, min(max_yaw_rad, yaw))
    dR_c = _R_from_euler_zyx(roll, pitch, yaw)

    dt_c = dt.copy()
    dt_c[2] = max(-max_dz_m, min(max_dz_m, float(dt_c[2])))
    n_xy = math.hypot(float(dt_c[0]), float(dt_c[1]))
    if n_xy > max_shift_m and n_xy > 1e-12:
        dt_c[0] *= max_shift_m / n_xy
        dt_c[1] *= max_shift_m / n_xy
    return dR_c, dt_c, roll, pitch, yaw


def _compose_station_pose(T0: np.ndarray, pivot: np.ndarray, dR: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """World pose applying (dR, dt) around world pivot c_k after initial pose T0."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = dR @ T0[:3, :3]
    T[:3, 3] = dR @ (T0[:3, 3] - pivot) + pivot + dt
    return T


def _build_bev_zmean_3d(
    pts_world: np.ndarray,
    cell: float = 0.50,
    nrm_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, cKDTree]:
    """Build 2.5D BEV cell z-mean + single-surface mask (excluding tall vertical walls & multi-layer overhangs)."""
    ix = np.floor(pts_world[:, 0] / cell).astype(np.int32)
    iy = np.floor(pts_world[:, 1] / cell).astype(np.int32)
    off = 20000
    keys = (ix + off).astype(np.int64) * 40000 + (iy + off).astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    z_s = pts_world[order, 2]
    uniq_idx = np.flatnonzero(np.concatenate([[True], keys_s[1:] != keys_s[:-1]]))
    counts = np.diff(np.concatenate([uniq_idx, [len(keys_s)]]))
    z_mean = np.add.reduceat(z_s, uniq_idx) / counts
    z_span = np.maximum.reduceat(z_s, uniq_idx) - np.minimum.reduceat(z_s, uniq_idx)
    # Single-layer non-vertical surface: small vertical span within 0.5m cell (not a tall wall or overhang+floor)
    single_surf = z_span <= 0.85
    if nrm_world is not None and len(nrm_world) == len(pts_world):
        hz_s = (np.abs(nrm_world[order, 2]) >= 0.55).astype(np.float64)
        hz_frac = np.add.reduceat(hz_s, uniq_idx) / counts
        single_surf &= (hz_frac >= 0.45)
    ux = (keys_s[uniq_idx] // 40000 - off).astype(np.float64) * cell + cell * 0.5
    uy = (keys_s[uniq_idx] % 40000 - off).astype(np.float64) * cell + cell * 0.5
    xy = np.column_stack([ux, uy])
    return xy, z_mean.astype(np.float64), single_surf, cKDTree(xy)


def _compute_longitudinal_sag(pts_all: np.ndarray) -> tuple[float, float]:
    """Measure hull longitudinal straightness (anti-banana-bend) along side walkways/coamings.

    Returns (sag_rms_cm, quad_sag_cm). A rigid tilted barge has 0 sag; a bent/bowed barge
    shows large quadratic arch/sag along its length.
    """
    if len(pts_all) < 300:
        return 0.0, 0.0
    stride = max(1, len(pts_all) // 80000)
    p = pts_all[::stride]
    xy_c = p[:, :2] - np.median(p[:, :2], axis=0)
    _, evecs = np.linalg.eigh(xy_c.T @ xy_c)
    u_l, u_s = evecs[:, 1], evecs[:, 0]
    pl = xy_c @ u_l
    ps = xy_c @ u_s
    z = p[:, 2]

    l_lo, l_hi = np.percentile(pl, [10, 90])
    l_span = float(l_hi - l_lo)
    if l_span < 8.0:
        return 0.0, 0.0

    half_w = float(np.percentile(np.abs(ps), 95))
    mid_m = (pl >= l_lo) & (pl <= l_hi)
    outer_m = mid_m & (np.abs(ps) >= 0.55 * half_w)
    if int(outer_m.sum()) < 250:
        outer_m = mid_m

    def _fit_profile(mask: np.ndarray) -> tuple[float, float] | None:
        if int(mask.sum()) < 160:
            return None
        pl_m, z_m = pl[mask], z[mask]
        edges = np.linspace(l_lo, l_hi, 17)
        xs, zs = [], []
        for b in range(len(edges) - 1):
            bm = (pl_m >= edges[b]) & (pl_m < edges[b + 1])
            if int(bm.sum()) >= 15:
                xs.append(float(np.median(pl_m[bm])))
                zs.append(float(np.percentile(z_m[bm], 75)))
        if len(xs) < 5:
            return None
        xa = np.array(xs, dtype=np.float64)
        za = np.array(zs, dtype=np.float64)
        xc = xa - np.mean(xa)
        span_x = float(xa.max() - xa.min())
        if span_x < 6.0:
            return None
        c_lin = np.polyfit(xc, za, 1)
        rms_cm = float(np.sqrt(np.mean((za - np.polyval(c_lin, xc)) ** 2)) * 100.0)
        c_quad = np.polyfit(xc, za, 2)
        quad_cm = float(abs(c_quad[0]) * ((0.5 * span_x) ** 2) * 100.0)
        return rms_cm, quad_cm

    res_all = _fit_profile(outer_m)
    res_pos = _fit_profile(outer_m & (ps >= 0.0))
    res_neg = _fit_profile(outer_m & (ps < 0.0))

    cands = [r for r in (res_pos, res_neg) if r is not None]
    if len(cands) == 2:
        return max(cands[0][0], cands[1][0]), max(cands[0][1], cands[1][1])
    if res_all is not None:
        return res_all
    return 0.0, 0.0


def _eval_multiview_quality(
    eval_clouds: list[tuple[np.ndarray, np.ndarray]],
    poses: list[np.ndarray],
) -> dict[str, float]:
    """Evaluate 3-tier registration quality identically on before/after poses."""
    n = len(eval_clouds)
    pts_w = [transform_pts(pts, poses[k]) for k, (pts, _) in enumerate(eval_clouds)]
    nrm_w = [nrm @ poses[k][:3, :3].T for k, (_, nrm) in enumerate(eval_clouds)]
    trees = [cKDTree(pw) for pw in pts_w]

    # 1. Inter-station surface tightness: Euclidean median + point-to-plane median/p75
    inter_d: list[np.ndarray] = []
    p2pl_d: list[np.ndarray] = []
    for k in range(n):
        others_p = np.vstack([pts_w[m] for m in range(n) if m != k])
        others_n = np.vstack([nrm_w[m] for m in range(n) if m != k])
        tree_o = cKDTree(others_p)
        d_nn, idx_nn = tree_o.query(pts_w[k], distance_upper_bound=0.50)
        ok = np.isfinite(d_nn)
        if int(ok.sum()) > 20:
            inter_d.append(d_nn[ok])
            ok_pl = ok & (d_nn < 0.40)
            if int(ok_pl.sum()) > 20:
                pk = pts_w[k][ok_pl]
                nk = nrm_w[k][ok_pl]
                qo = others_p[idx_nn[ok_pl]]
                no = others_n[idx_nn[ok_pl]]
                ndot = np.abs(np.einsum("ij,ij->i", nk, no))
                same_surf = ndot > 0.70
                if int(same_surf.sum()) > 15:
                    res = np.abs(np.einsum("ij,ij->i", no[same_surf], pk[same_surf] - qo[same_surf]))
                    p2pl_d.append(res)

    med_inter_cm = float(np.median(np.concatenate(inter_d)) * 100.0) if inter_d else 999.0
    if p2pl_d:
        all_pl = np.concatenate(p2pl_d)
        med_p2pl_cm = float(np.median(all_pl) * 100.0)
        p75_p2pl_cm = float(np.percentile(all_pl, 75) * 100.0)
    else:
        med_p2pl_cm = 999.0
        p75_p2pl_cm = 999.0

    # 2. Longitudinal straightness (anti-banana-bend)
    sag_rms_cm, quad_sag_cm = _compute_longitudinal_sag(np.vstack(pts_w))

    # 3. Global 3D-aware height conflict ratio across all overlapping station pairs:
    #    Ignores tall vertical walls & multi-layer overhanging beams (e.g. mid-hold portal girders),
    #    and confirms remaining 2.5D height mismatches against 3D KDTree so true 3D overhangs never false-alarm.
    bevs = [_build_bev_zmean_3d(pw, cell=0.50, nrm_world=nw) for pw, nw in zip(pts_w, nrm_w)]
    max_hconf_pct = 0.0
    for i in range(n):
        xy_i, zm_i, ss_i, _ = bevs[i]
        for j in range(i + 1, n):
            xy_j, zm_j, ss_j, tree_j = bevs[j]
            d_ov, idx_ov = tree_j.query(xy_i, distance_upper_bound=0.55)
            valid = np.isfinite(d_ov) & ss_i
            if int(valid.sum()) < 60:
                continue
            jj = idx_ov[valid]
            both_ss = ss_j[jj]
            if int(both_ss.sum()) < 45:
                continue
            vi = np.flatnonzero(valid)[both_ss]
            vj = jj[both_ss]
            cand_conf = np.abs(zm_i[vi] - zm_j[vj]) > 1.1
            if np.any(cand_conf):
                ci = vi[cand_conf]
                cj = vj[cand_conf]
                # 3D confirmation: if station j actually has 3D points matching station i's layer (or vice versa),
                # it is a true multi-layer 3D overhang rather than a registration height conflict!
                p3_i = np.column_stack([xy_i[ci, 0], xy_i[ci, 1], zm_i[ci]])
                p3_j = np.column_stack([xy_j[cj, 0], xy_j[cj, 1], zm_j[cj]])
                d3_ij, _ = trees[j].query(p3_i, distance_upper_bound=0.55)
                d3_ji, _ = trees[i].query(p3_j, distance_upper_bound=0.55)
                real_conf = (~np.isfinite(d3_ij)) & (~np.isfinite(d3_ji))
                hc = float(real_conf.sum()) / float(len(vi)) * 100.0
            else:
                hc = 0.0
            if hc > max_hconf_pct:
                max_hconf_pct = hc

    return {
        "med_inter_cm": round(med_inter_cm, 3),
        "med_p2pl_cm": round(med_p2pl_cm, 3),
        "p75_p2pl_cm": round(p75_p2pl_cm, 3),
        "sag_rms_cm": round(sag_rms_cm, 3),
        "quad_sag_cm": round(quad_sag_cm, 3),
        "max_hconf_pct": round(max_hconf_pct, 2),
    }


def polish_multiview_bounded_tilt(
    eval_clouds: list[tuple[np.ndarray, np.ndarray]],
    poses_4dof: list[np.ndarray],
    max_tilt_deg: float = 1.5,
    tilt_damping: float = 0.25,
    max_iters: int = 10,
    huber_k: float = 0.06,
    log_fn: Callable[[str], None] = print,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Joint multi-station bounded damped 6-DOF micro-tilt polish with 3-metric automatic fallback.

    Keeps Roll/Pitch within +/- max_tilt_deg with a gravity-horizontal spring prior, then compares
    3 hard metrics (surface point-to-plane tightness, longitudinal straightness, height conflict)
    against the 4-DOF baseline. Automatically rolls back 100% lossless to poses_4dof if any gate fails.
    """
    t0 = time.perf_counter()
    n = len(eval_clouds)
    poses_backup = [p.copy() for p in poses_4dof]
    if n < 2 or max_tilt_deg <= 0.0:
        return poses_backup, {"enabled": False, "accepted": False, "reason": "站数不足或上限为 0"}

    before_q = _eval_multiview_quality(eval_clouds, poses_backup)
    pivots = [np.median(transform_pts(pts, poses_backup[k]), axis=0) for k, (pts, _) in enumerate(eval_clouds)]

    max_tilt_rad = math.radians(max_tilt_deg)
    dR_list = [np.eye(3, dtype=np.float64) for _ in range(n)]
    dt_list = [np.zeros(3, dtype=np.float64) for _ in range(n)]
    euler_list = [(0.0, 0.0, 0.0) for _ in range(n)]

    # Pre-transform 4-DOF aligned points & normals to avoid redundant multiplications
    pts_init = [transform_pts(pts, poses_backup[k]) for k, (pts, _) in enumerate(eval_clouds)]
    nrm_init = [nrm @ poses_backup[k][:3, :3].T for k, (_, nrm) in enumerate(eval_clouds)]

    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        d_th = 0.35 if it < 4 else 0.22
        pts_w = [pivots[k] + (pts_init[k] - pivots[k]) @ dR_list[k].T + dt_list[k] for k in range(n)]
        nrm_w = [nrm_init[k] @ dR_list[k].T for k in range(n)]
        trees = [cKDTree(pw) for pw in pts_w]
        bmins = [pw.min(axis=0) - d_th for pw in pts_w]
        bmaxs = [pw.max(axis=0) + d_th for pw in pts_w]

        H = np.zeros((6 * n, 6 * n), dtype=np.float64)
        g = np.zeros(6 * n, dtype=np.float64)
        corr_cnt = np.zeros(n, dtype=np.float64)

        def _accum_dir(src_k: int, tgt_k: int) -> None:
            d_nn, idx_nn = trees[tgt_k].query(pts_w[src_k], distance_upper_bound=d_th)
            ok = np.isfinite(d_nn)
            if int(ok.sum()) < 25:
                return
            p_s = pts_w[src_k][ok]
            n_s = nrm_w[src_k][ok]
            q_t = pts_w[tgt_k][idx_nn[ok]]
            n_t = nrm_w[tgt_k][idx_nn[ok]]
            ndot = np.abs(np.einsum("ij,ij->i", n_s, n_t))
            same = ndot > 0.72
            if int(same.sum()) < 20:
                return
            p_s = p_s[same]
            q_t = q_t[same]
            n_t = n_t[same]
            if len(p_s) > 3500:
                st = max(1, len(p_s) // 3500)
                p_s, q_t, n_t = p_s[::st], q_t[::st], n_t[::st]

            r = np.einsum("ij,ij->i", n_t, p_s - q_t)
            # Skip severely misaligned outlier station pairs so bad bridges cannot drag good stations into tilt
            if float(np.median(np.abs(r))) > 0.24:
                return
            w = np.where(np.abs(r) <= huber_k, 1.0, huber_k / np.maximum(np.abs(r), 1e-9))

            Js = np.hstack([n_t, np.cross(p_s - pivots[src_k], n_t)])
            Jt = -np.hstack([n_t, np.cross(q_t - pivots[tgt_k], n_t)])
            JsW = Js * w[:, None]
            JtW = Jt * w[:, None]

            si = slice(6 * src_k, 6 * src_k + 6)
            ti = slice(6 * tgt_k, 6 * tgt_k + 6)
            H[si, si] += JsW.T @ Js
            H[ti, ti] += JtW.T @ Jt
            cross_block = JsW.T @ Jt
            H[si, ti] += cross_block
            H[ti, si] += cross_block.T
            g[si] += JsW.T @ r
            g[ti] += JtW.T @ r
            corr_cnt[src_k] += len(p_s)
            corr_cnt[tgt_k] += len(p_s)

        for i in range(n):
            for j in range(i + 1, n):
                if np.any(bmaxs[i] < bmins[j]) or np.any(bmaxs[j] < bmins[i]):
                    continue
                _accum_dir(i, j)
                _accum_dir(j, i)

        pos_cnt = corr_cnt[corr_cnt > 0]
        if len(pos_cnt) == 0:
            break
        m_ref = max(float(np.median(pos_cnt)), 100.0)

        # Gravity-horizontal spring prior on cumulative Roll & Pitch + zero-mean tilt gauge + gentle 4-DOF anchor
        mean_roll = float(np.mean([e[0] for e in euler_list]))
        mean_pitch = float(np.mean([e[1] for e in euler_list]))
        lam_gauge = tilt_damping * m_ref * 2.5
        for k in range(n):
            roll_k, pitch_k, yaw_k = euler_list[k]
            mk = max(corr_cnt[k], m_ref)
            lam_rp = tilt_damping * mk * 4.0
            lam_t = 0.02 * mk
            lam_y = 0.25 * mk
            base = 6 * k
            H[base + 0, base + 0] += lam_t
            H[base + 1, base + 1] += lam_t
            H[base + 2, base + 2] += lam_t
            H[base + 3, base + 3] += lam_rp
            H[base + 4, base + 4] += lam_rp
            H[base + 5, base + 5] += lam_y
            g[base + 0] += lam_t * dt_list[k][0]
            g[base + 1] += lam_t * dt_list[k][1]
            g[base + 2] += lam_t * dt_list[k][2]
            g[base + 3] += lam_rp * roll_k + lam_gauge * mean_roll
            g[base + 4] += lam_rp * pitch_k + lam_gauge * mean_pitch
            g[base + 5] += lam_y * yaw_k
            for d_i in range(6):
                H[base + d_i, base + d_i] += 1e-3 * m_ref
        # Weak coupling keeping fleet-average roll/pitch centered at 0 (prevents whole-ship rigid tilt drift)
        if n >= 2:
            c_g = lam_gauge / float(n)
            for ki in range(n):
                for kj in range(n):
                    H[6 * ki + 3, 6 * kj + 3] += c_g
                    H[6 * ki + 4, 6 * kj + 4] += c_g

        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            step, _, _, _ = np.linalg.lstsq(H, -g, rcond=None)

        max_dt_step = 0.0
        max_dw_step = 0.0
        for k in range(n):
            ds = step[6 * k : 6 * k + 6]
            dt_new = dt_list[k] + ds[:3]
            dR_new = _rodrigues(ds[3:6]) @ dR_list[k]
            dR_c, dt_c, roll_k, pitch_k, yaw_k = _clamp_local_delta(dR_new, dt_new, max_tilt_rad=max_tilt_rad)
            dR_list[k] = dR_c
            dt_list[k] = dt_c
            euler_list[k] = (roll_k, pitch_k, yaw_k)
            max_dt_step = max(max_dt_step, float(np.linalg.norm(ds[:3])))
            max_dw_step = max(max_dw_step, float(np.linalg.norm(ds[3:6])))

        if max_dt_step < 3e-4 and max_dw_step < 8e-5:
            break

    cand_poses = [_compose_station_pose(poses_backup[k], pivots[k], dR_list[k], dt_list[k]) for k in range(n)]
    after_q = _eval_multiview_quality(eval_clouds, cand_poses)

    per_station_deg = [
        {
            "station": k + 1,
            "roll_deg": round(math.degrees(euler_list[k][0]), 3),
            "pitch_deg": round(math.degrees(euler_list[k][1]), 3),
            "yaw_deg": round(math.degrees(euler_list[k][2]), 3),
            "tilt_deg": round(math.degrees(math.hypot(euler_list[k][0], euler_list[k][1])), 3),
            "dz_cm": round(float(dt_list[k][2] * 100.0), 2),
        }
        for k in range(n)
    ]
    max_applied_tilt = max((s["tilt_deg"] for s in per_station_deg), default=0.0)

    # 3-Metric Automatic Fallback Protection Gate
    p2pl_gain_cm = before_q["med_p2pl_cm"] - after_q["med_p2pl_cm"]
    p2pl_gain_pct = (p2pl_gain_cm / max(before_q["med_p2pl_cm"], 1e-6)) * 100.0
    inter_delta_cm = after_q["med_inter_cm"] - before_q["med_inter_cm"]
    sag_rms_delta_cm = after_q["sag_rms_cm"] - before_q["sag_rms_cm"]
    quad_sag_delta_cm = after_q["quad_sag_cm"] - before_q["quad_sag_cm"]
    hconf_delta_pct = after_q["max_hconf_pct"] - before_q["max_hconf_pct"]

    reasons: list[str] = []
    if max_applied_tilt < 0.03:
        reasons.append(f"最大倾角变化极小 ({max_applied_tilt:.2f}° < 0.03°)，无需微调")
    if not (p2pl_gain_cm >= 0.20 and p2pl_gain_pct >= 5.0 and inter_delta_cm <= 0.15):
        reasons.append(
            f"站间面贴合改善未达放行门槛 (面距 {before_q['med_p2pl_cm']:.2f}->{after_q['med_p2pl_cm']:.2f}cm, "
            f"改善 {p2pl_gain_cm:+.2f}cm/{p2pl_gain_pct:+.1f}%, 点距 {before_q['med_inter_cm']:.2f}->{after_q['med_inter_cm']:.2f}cm)"
        )
    if sag_rms_delta_cm > 1.5 or quad_sag_delta_cm > 2.5:
        reasons.append(
            f"整船纵向平直度变差/香蕉弯风险 (线残差 {before_q['sag_rms_cm']:.1f}->{after_q['sag_rms_cm']:.1f}cm, "
            f"拱度 {before_q['quad_sag_cm']:.1f}->{after_q['quad_sag_cm']:.1f}cm)"
        )
    if hconf_delta_pct > 0.5:
        reasons.append(f"全局高度冲突增加 ({before_q['max_hconf_pct']:.1f}%->{after_q['max_hconf_pct']:.1f}%)")

    accepted = len(reasons) == 0
    final_poses = cand_poses if accepted else poses_backup
    elapsed = time.perf_counter() - t0

    if accepted:
        log_fn(
            f"  [微倾角精修 · 已采用] ±{max_tilt_deg:.1f}° 阻尼 6-DOF ({iters_run}轮, {elapsed:.2f}s) | "
            f"最大倾角 {max_applied_tilt:.2f}° | 面距 {before_q['med_p2pl_cm']:.2f}->{after_q['med_p2pl_cm']:.2f}cm "
            f"(-{p2pl_gain_cm:.2f}cm / -{p2pl_gain_pct:.1f}%) | 点距 {before_q['med_inter_cm']:.2f}->{after_q['med_inter_cm']:.2f}cm | "
            f"平直拱度 {before_q['quad_sag_cm']:.1f}->{after_q['quad_sag_cm']:.1f}cm | 冲突 {after_q['max_hconf_pct']:.1f}%"
        )
    else:
        reason_str = "；".join(reasons)
        log_fn(
            f"  [微倾角精修 · 自动回退 4-DOF] ({iters_run}轮, {elapsed:.2f}s) 最大试调 {max_applied_tilt:.2f}° | "
            f"原因：{reason_str} -> 已 100% 无损保留 4-DOF 结果"
        )

    info = {
        "enabled": True,
        "accepted": accepted,
        "rolled_back": not accepted,
        "rollback_reason": "" if accepted else "；".join(reasons),
        "max_tilt_limit_deg": round(max_tilt_deg, 2),
        "max_applied_tilt_deg": round(max_applied_tilt, 3),
        "iters": iters_run,
        "elapsed_seconds": round(elapsed, 2),
        "before": before_q,
        "after_candidate": after_q,
        "p2pl_gain_cm": round(p2pl_gain_cm, 3),
        "p2pl_gain_pct": round(p2pl_gain_pct, 2),
        "per_station": per_station_deg,
    }
    return final_poses, info


def _save_multiview_report_plot(
    vis_parts: list[np.ndarray],
    names: list[str],
    cam_xy: list[tuple[float, float]],
    title_top: str,
    out_img: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    n = len(vis_parts)
    vis_labels = np.concatenate([np.full(len(pv), k, dtype=np.int32) for k, pv in enumerate(vis_parts)])
    merged_vis = np.vstack(vis_parts)

    xy_mean = np.mean(merged_vis[:, :2], axis=0)
    xy_c = merged_vis[:, :2] - xy_mean
    _, evecs = np.linalg.eigh(xy_c[::10].T @ xy_c[::10])
    u_l, u_s = evecs[:, 1], evecs[:, 0]
    pl = xy_c @ u_l
    ps = xy_c @ u_s
    span_l = float(np.percentile(pl, 99) - np.percentile(pl, 1))
    span_s = float(np.percentile(ps, 99) - np.percentile(ps, 1))

    fig = plt.figure(figsize=(17, 10.5), dpi=120)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.2, 1.0])
    cmap = plt.get_cmap("tab10")

    ax1 = fig.add_subplot(gs[0, :])
    for k in range(n):
        mk = vis_labels == k
        ax1.scatter(pl[mk][::3], ps[mk][::3], s=0.35, color=cmap(k % 10), alpha=0.65, label=f"#{k+1} {names[k][:18]}")
        cam = np.array(cam_xy[k], dtype=np.float64) - xy_mean
        cx, cy = float(cam @ u_l), float(cam @ u_s)
        ax1.scatter([cx], [cy], s=75, color=cmap(k % 10), edgecolors="black", linewidths=1.3, marker="^", zorder=10)
        ax1.text(cx, cy + 1.1, f"#{k+1}", fontsize=8.5, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85))
    ax1.set_title(f"{title_top} · 跨度 {span_l:.1f}m × {span_s:.1f}m", fontsize=11.5)
    ax1.set_aspect("equal", "box")
    ax1.legend(loc="upper right", ncol=min(n, 5), markerscale=8, fontsize=8)
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, :])
    z_lo, z_hi = np.percentile(merged_vis[:, 2], [1, 99])
    ax2.scatter(pl[::2], ps[::2], c=np.clip(merged_vis[::2, 2], z_lo, z_hi), cmap="turbo", s=0.35, alpha=0.8)
    ax2.set_title("高程着色俯视图（检查覆盖完整度与连续性）", fontsize=10.5)
    ax2.set_aspect("equal", "box")
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 0])
    for k in range(n):
        mk = vis_labels == k
        ax3.scatter(pl[mk][::5], merged_vis[mk, 2][::5], s=0.3, color=cmap(k % 10), alpha=0.55)
    ax3.set_title("纵向侧视图（验证锁水平零弯曲）", fontsize=10)
    ax3.set_xlabel("船长方向 (m)")
    ax3.set_ylabel("Z (m)")
    ax3.grid(True, alpha=0.25)

    ax4 = fig.add_subplot(gs[2, 1])
    sm = np.abs(pl) < 2.5
    for k in range(n):
        mk = (vis_labels == k) & sm
        if mk.sum() > 0:
            ax4.scatter(ps[mk], merged_vis[mk, 2], s=1.0, color=cmap(k % 10), alpha=0.75)
    ax4.set_title("船中横截面切片 (±2.5m，检查两侧船壁无重影)", fontsize=10)
    ax4.set_xlabel("船宽方向 (m)")
    ax4.set_ylabel("Z (m)")
    ax4.set_aspect("equal", "box")
    ax4.grid(True, alpha=0.25)

    plt.tight_layout()
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_img), dpi=120)
    plt.close(fig)


def _export_merged_stations(
    pts_list: list[np.ndarray],
    inten_list: list[np.ndarray | None],
    color_list: list[np.ndarray | None],
    output_path: Path,
    stage_dir: Path,
    export_voxel: float = 0.05,
) -> int:
    merged_xyz = np.vstack(pts_list)
    has_all_int = all(x is not None for x in inten_list)
    has_all_col = all(x is not None for x in color_list)

    if export_voxel > 0:
        # Fast voxel downsampling preserving colors or intensity
        if has_all_col:
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(merged_xyz)
            cols = np.vstack(color_list).astype(np.float64)
            if cols.max() > 1.5:
                cols /= 255.0
            pc.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
            pc = pc.voxel_down_sample(export_voxel)
            write_legacy_pcd_safe(pc, output_path, stage_dir, compressed=True)
            return len(pc.points)
        if has_all_int:
            tc = o3d.t.geometry.PointCloud()
            tc.point.positions = o3d.core.Tensor(merged_xyz.astype(np.float32))
            tc.point["intensity"] = o3d.core.Tensor(np.concatenate(inten_list).astype(np.float32).reshape(-1, 1))
            tc = tc.voxel_down_sample(export_voxel)
            write_tensor_pcd_safe(tc, output_path, stage_dir, compressed=True)
            return len(tc.point.positions)
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(merged_xyz)
        pc = pc.voxel_down_sample(export_voxel)
        write_legacy_pcd_safe(pc, output_path, stage_dir, compressed=True)
        return len(pc.points)

    tc = o3d.t.geometry.PointCloud()
    tc.point.positions = o3d.core.Tensor(merged_xyz.astype(np.float32))
    if has_all_int:
        tc.point["intensity"] = o3d.core.Tensor(np.concatenate(inten_list).astype(np.float32).reshape(-1, 1))
    if has_all_col:
        cols = np.vstack(color_list).astype(np.float32)
        if cols.max() > 1.5:
            cols /= 255.0
        tc.point["colors"] = o3d.core.Tensor(np.clip(cols, 0.0, 1.0))
    write_tensor_pcd_safe(tc, output_path, stage_dir, compressed=True)
    return len(merged_xyz)


def run_4dof_multiview_registration(
    scan_paths: list[Path],
    stage: str,
    output_path: Path,
    report_img_path: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    use_parallel: bool = True,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    target_spec: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = normalize_target_spec(target_spec)
    spec = _resolve_auto_fleet_spec(scan_paths, spec, forward_axis, left_axis, log_fn=log_fn)
    n = len(scan_paths)
    stage_cn = "装沙前" if stage == "before" else "装沙后"
    tilt_str = f"±{max_tilt_deg:.1f}°(带自动回退)" if enable_tilt_polish else "关闭"
    log_fn(
        f"[{stage_cn} 4-DOF 通用多站配准] 共 {n} 站 | 规格={spec['preset']} (宽≈{spec['width_m']}m × 长≈{spec['length_m']}m) | "
        f"朝向={forward_axis}/{left_axis} | 去码头={auto_clean_dock} | 微倾角精修={tilt_str}"
    )

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        stations: list[dict[str, Any]] = []
        for idx, p in enumerate(scan_paths):
            st = _load_station_4dof(
                p,
                idx,
                stage_dir,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                bev_cell=spec["bev_cell"],
                target_spec=spec,
            )
            stations.append(st)
            cm = st["clean_meta"]
            log_fn(
                f"  [加载 #{idx+1}/{n}] {p.name} | {st['n_raw']:,} -> {st['n_clean']:,} 点 "
                f"({cm.get('kept_pct', 100.0)}%) | 估宽 {cm.get('est_width_m', 0.0):.1f}m"
            )

        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        max_workers = min(len(pairs), max(1, (os.cpu_count() or 4) - 1), 6) if use_parallel else 1
        log_fn(f"  开始两两 4-DOF 配准，共 {len(pairs)} 对（并发线程={max_workers}）...")

        edges: list[dict[str, Any]] = []
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(_register_pair_4dof, stations[i], stations[j], spec["min_sep_m"], spec["z_conf_cut_bev"]): (i, j)
                    for i, j in pairs
                }
                for fut in as_completed(futs):
                    i, j = futs[fut]
                    r = fut.result()
                    edges.append({"i": i, "j": j, **r})
                    dx, dy, dz, yaw = decompose_4dof(r["T"])
                    log_fn(
                        f"    [#{i+1}->#{j+1}] fit={r['fit_bi']:.3f} tall={r['tall_bi']:.3f} "
                        f"rmse={r['rmse_bi']*100:.1f}cm | d=({dx:+.1f},{dy:+.1f},{dz:+.2f})m yaw={math.degrees(yaw):+.1f}°"
                    )
        else:
            for i, j in pairs:
                r = _register_pair_4dof(stations[i], stations[j], spec["min_sep_m"], spec["z_conf_cut_bev"])
                edges.append({"i": i, "j": j, **r})

        edges.sort(key=lambda e: (e["i"], e["j"]))
        poses, edges = _solve_4dof_pose_graph(n, edges)

        used = [e for e in edges if e.get("used_in_pgo")]

        # Detect unclosed cut-edges (bridges) in the PGO inlier graph:
        # A bridge edge belongs to ZERO cycles, so its PGO loop residual is identically 0.00 cm
        # even if two station clusters collapsed on top of each other!
        bridge_indices: set[int] = set()
        if n >= 3 and len(used) >= n - 1:
            for drop_idx in range(len(used)):
                adj: dict[int, list[int]] = {k: [] for k in range(n)}
                for k_idx, oe in enumerate(used):
                    if k_idx == drop_idx:
                        continue
                    adj[oe["i"]].append(oe["j"])
                    adj[oe["j"]].append(oe["i"])
                seen = {0}
                stack = [0]
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
                if len(seen) < n:
                    bridge_indices.add(drop_idx)
        n_bridges = len(bridge_indices)
        cycle_edges = [e for idx_e, e in enumerate(used) if idx_e not in bridge_indices]
        eval_edges = cycle_edges if cycle_edges else used

        mean_loop_xy_cm = float(np.mean([e["final_err_xy"] for e in eval_edges]) * 100.0) if eval_edges else 999.0
        max_loop_xy_cm = float(np.max([e["final_err_xy"] for e in eval_edges]) * 100.0) if eval_edges else 999.0
        mean_loop_yaw = float(np.mean([e["final_err_yaw_deg"] for e in eval_edges])) if eval_edges else 99.0

        # Global height-conflict check in final PGO frame (catches folded bow-wall landing inside hold!)
        max_hconf = 0.0
        q_rad = max(0.30, spec["bev_cell"] * 1.10)
        for i in range(n):
            for j in range(i + 1, n):
                T_ij_fin = np.linalg.inv(poses[j]) @ poses[i]
                s_xy = stations[i]["bev_xy"] @ T_ij_fin[:2, :2].T + T_ij_fin[:2, 3]
                d_ov, _ = stations[j]["bev_tree_xy"].query(s_xy, distance_upper_bound=q_rad)
                if int(np.isfinite(d_ov).sum()) >= 60:
                    hc = _height_conflict_ratio(stations[i], stations[j], T_ij_fin, z_thresh=spec["z_conf_cut_bev"])
                    if hc > max_hconf:
                        max_hconf = hc

        # Inter-station median surface distance
        inter_d = []
        for k in range(n):
            p_k = transform_pts(stations[k]["pts_v15"], poses[k])
            others = [transform_pts(stations[m]["pts_v15"], poses[m]) for m in range(n) if m != k]
            d_nn, _ = cKDTree(np.vstack(others)).query(p_k, distance_upper_bound=0.50)
            ok = np.isfinite(d_nn)
            if ok.sum() > 20:
                inter_d.append(d_nn[ok])
        med_inter_cm = float(np.median(np.concatenate(inter_d)) * 100.0) if inter_d else 999.0

        cam_pos = np.array([p[:2, 3] for p in poses])
        min_sep = min(
            (float(np.linalg.norm(cam_pos[i] - cam_pos[j])) for i in range(n) for j in range(i + 1, n)),
            default=0.0,
        )
        min_sep_lim = spec["min_sep_m"]
        # Slightly relaxed loop threshold on flat loaded-sand holds (16cm) vs empty holds (12cm)
        xy_limit = 16.0 if stage == "after" else 12.0
        qc_warnings: list[str] = []
        if n_bridges > 0:
            qc_warnings.append(
                f"检测到 {n_bridges} 条无闭环桥接边（站点分裂为未形成三角闭环的多段），"
                f"可能缺少船中过渡站位导致船体折叠/重影，请务必核查配准图或补充船中点位！"
            )
        if max_hconf > 0.15:
            qc_warnings.append(
                f"检测到站点间存在明显高程冲突（最大冲突率 {max_hconf*100:.1f}%），可能发生端墙误叠入货舱内部，请核查配准图！"
            )
        if mean_loop_xy_cm >= xy_limit:
            qc_warnings.append(f"闭环 XY 误差偏大（{mean_loop_xy_cm:.2f}cm >= {xy_limit:.0f}cm）")
        if min_sep < min_sep_lim:
            qc_warnings.append(f"最近两站距离过近（{min_sep:.1f}m < {min_sep_lim:.1f}m），可能存在重复站或折叠")

        qc_passed = (
            (mean_loop_xy_cm < xy_limit)
            and (mean_loop_yaw < 0.9)
            and (min_sep >= min_sep_lim)
            and (n_bridges == 0)
            and (max_hconf <= 0.15)
        )
        log_fn(
            f"  [全局平差 PGO] 闭环一致边 {len(used)}/{len(edges)} (无闭环桥接边 {n_bridges}) | 平均闭环 XY={mean_loop_xy_cm:.2f}cm "
            f"(最大 {max_loop_xy_cm:.2f}cm) | 偏航={mean_loop_yaw:.3f}° | 站间中位={med_inter_cm:.2f}cm | "
            f"最大高程冲突={max_hconf*100:.1f}% | 最近站距={min_sep:.1f}m | 质检={'通过' if qc_passed else '⚠️ 建议复核图'}"
        )
        for w_msg in qc_warnings:
            log_fn(f"  [⚠️ 质检告警] {w_msg}")

        # Optional Stage 4.5: Bounded Damped 6-DOF Micro-Tilt Polish with Automatic Fallback Protection
        # Only skip when 4-DOF topology itself is broken/folded (bridges > 0 or severe >38% height conflict).
        # Moderate height conflict (15%–38%) with clean loop closure is often caused by real 0.8°–1.2° MEMS tilt!
        tilt_info: dict[str, Any] = {"enabled": bool(enable_tilt_polish), "accepted": False, "rolled_back": False}
        if enable_tilt_polish and n >= 2:
            if n_bridges > 0 or max_hconf > 0.38 or mean_loop_xy_cm > 35.0:
                tilt_info["rollback_reason"] = "4-DOF 拓扑质检严重异常（存在桥接边或严重折叠），跳过微倾角精修"
                log_fn("  [微倾角精修 · 跳过] 4-DOF 存在无闭环桥接边或严重折叠，保留 4-DOF 供人工核查")
            else:
                eval_clouds = [(st["pts_v15"], st["nrm_v15"]) for st in stations]
                poses, tilt_info = polish_multiview_bounded_tilt(
                    eval_clouds=eval_clouds,
                    poses_4dof=poses,
                    max_tilt_deg=max_tilt_deg,
                    log_fn=log_fn,
                )
                if tilt_info.get("accepted"):
                    med_inter_cm = float(tilt_info["after_candidate"]["med_inter_cm"])
                    max_hconf = float(tilt_info["after_candidate"]["max_hconf_pct"]) / 100.0
                    # Re-evaluate QC warnings/pass status after tilt polish removes tilt-induced height conflicts
                    qc_warnings = []
                    if n_bridges > 0:
                        qc_warnings.append(
                            f"检测到 {n_bridges} 条无闭环桥接边（站点分裂为未形成三角闭环的多段），"
                            f"可能缺少船中过渡站位导致船体折叠/重影，请务必核查配准图或补充船中点位！"
                        )
                    if max_hconf > 0.15:
                        qc_warnings.append(
                            f"检测到站点间存在明显高程冲突（最大冲突率 {max_hconf*100:.1f}%），可能发生端墙误叠入货舱内部，请核查配准图！"
                        )
                    if mean_loop_xy_cm >= xy_limit:
                        qc_warnings.append(f"闭环 XY 误差偏大（{mean_loop_xy_cm:.2f}cm >= {xy_limit:.0f}cm）")
                    if min_sep < min_sep_lim:
                        qc_warnings.append(f"最近两站距离过近（{min_sep:.1f}m < {min_sep_lim:.1f}m），可能存在重复站或折叠")
                    qc_passed = (
                        (mean_loop_xy_cm < xy_limit)
                        and (mean_loop_yaw < 0.9)
                        and (min_sep >= min_sep_lim)
                        and (n_bridges == 0)
                        and (max_hconf <= 0.15)
                    )
                    log_fn(
                        f"  [精修后最终质检] 站间中位={med_inter_cm:.2f}cm | 最大高程冲突={max_hconf*100:.1f}% | "
                        f"质检={'通过' if qc_passed else '⚠️ 建议复核图'}"
                    )

        pts_out = [transform_pts(st["pts_clean"], poses[k]) for k, st in enumerate(stations)]
        int_out = [st["intensity_clean"] for st in stations]
        col_out = [st["colors_clean"] for st in stations]
        n_exported = _export_merged_stations(pts_out, int_out, col_out, output_path, stage_dir, export_voxel=export_voxel)

        vis_parts = [transform_pts(st["pts_vis"], poses[k]) for k, st in enumerate(stations)]
        cam_xy = [(float(p[0, 3]), float(p[1, 3])) for p in poses]
        polish_tag = (
            f" · 微倾角精修(max {tilt_info.get('max_applied_tilt_deg', 0):.2f}°)"
            if tilt_info.get("accepted")
            else (" · 自动回退4-DOF" if tilt_info.get("rolled_back") else "")
        )
        _save_multiview_report_plot(
            vis_parts,
            [st["name"] for st in stations],
            cam_xy,
            f"{stage_cn} 多站配准（{n} 站 · 闭环 {mean_loop_xy_cm:.1f}cm · 站间中位 {med_inter_cm:.1f}cm{polish_tag}）",
            report_img_path,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"[完成] 写出 {output_path.name}（{n_exported:,} 点），总耗时 {elapsed:.1f}s")
    return {
        "mode": "4dof_general",
        "method": "4dof_bev_fft_pgo_v2_2_bounded_tilt" if tilt_info.get("accepted") else "4dof_bev_fft_pgo_v2_1",
        "station_count": n,
        "point_count": int(n_exported),
        "used_edges": len(used),
        "total_edges": len(edges),
        "mean_loop_xy_cm": round(mean_loop_xy_cm, 2),
        "max_loop_xy_cm": round(max_loop_xy_cm, 2),
        "mean_loop_yaw_deg": round(mean_loop_yaw, 3),
        "med_inter_cm": round(med_inter_cm, 2),
        "min_station_sep_m": round(min_sep, 2),
        "bridge_edges": n_bridges,
        "max_height_conflict_pct": round(max_hconf * 100.0, 2),
        "tilt_polish": tilt_info,
        "target_spec": spec,
        "qc_passed": qc_passed,
        "warnings": qc_warnings,
        "elapsed_seconds": round(elapsed, 2),
        "output_pcd": str(output_path),
        "report_png": str(report_img_path),
        "stations": [
            {
                "order": k + 1,
                "name": st["name"],
                "path": st["path"],
                "pose_4x4": poses[k].tolist(),
                "pose_raw_to_world_4x4": poses[k].tolist(),
            }
            for k, st in enumerate(stations)
        ],
    }


# ==============================================================================
# 3. Loaded Wet-Sand Dedicated Corridor-Locked 1D + 2-Side Loop-Closure Engine
# ==============================================================================

def _rgb_to_lab_ab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized sRGB -> CIE Lab chromaticity (a*, b*), invariant to brightness/exposure drift."""
    c = np.asarray(rgb, dtype=np.float64)
    if c.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if float(np.nanmax(c)) > 1.5:
        c = c / 255.0
    c = np.clip(c, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    X = (lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375) / 0.95047
    Y = lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750
    Z = (lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041) / 1.08883
    eps = 0.008856
    fx = np.where(X > eps, np.cbrt(X), 7.787 * X + 16.0 / 116.0)
    fy = np.where(Y > eps, np.cbrt(Y), 7.787 * Y + 16.0 / 116.0)
    fz = np.where(Z > eps, np.cbrt(Z), 7.787 * Z + 16.0 / 116.0)
    return (500.0 * (fx - fy)).astype(np.float32), (200.0 * (fy - fz)).astype(np.float32)


def _build_wall_elevation_texture(
    pts_c: np.ndarray,
    inten: np.ndarray | None,
    colors: np.ndarray | None,
    half_w: float,
    flip180: bool = False,
    wres: float = 0.10,
    y_max_lim: float = 42.0,
) -> dict[str, Any] | None:
    """Build 2D opposite inner-wall elevation texture (Z x Y) with pure along-Y 1D high-pass filtering.

    Eliminates horizontal Z-banding, range attenuation, and exposure drift so unique rust stains,
    weld seams, and paint blotches lock longitudinal dy on featureless flat-walled barges.
    Intensity is primary (immune to moving sunlight shadows); Lab (a*, b*) chroma is auxiliary.
    """
    if inten is None and colors is None:
        return None
    p = pts_c.astype(np.float64, copy=True)
    if flip180:
        p[:, 0] = -p[:, 0]
        p[:, 1] = -p[:, 1]
    wall_side = -1 if flip180 else 1
    x_wall = float(wall_side * half_w)

    # Primary band: vertical coaming / upper inner wall near walkway
    z_lo, z_hi = -0.75, 0.65
    m = (
        (np.abs(p[:, 0] - x_wall) <= 0.42)
        & (np.abs(p[:, 1]) < y_max_lim)
        & (p[:, 2] >= z_lo) & (p[:, 2] < z_hi)
    )
    # Fallback for sloped-wall hulls with minimal vertical coaming: unwrap 45-deg inner plate too
    if int(m.sum()) < 1000:
        z_lo, z_hi = -2.20, 0.65
        slope_shift = np.minimum(0.0, p[:, 2] + 0.45)
        x_exp = x_wall + wall_side * slope_shift
        m = (
            (np.abs(p[:, 0] - x_exp) <= 0.38)
            & (np.abs(p[:, 1]) < y_max_lim)
            & (p[:, 2] >= z_lo) & (p[:, 2] < z_hi)
        )
    if int(m.sum()) < 300:
        return None

    q = p[m]
    y_min = float(math.floor(float(q[:, 1].min()) / wres) * wres)
    y_max = float(math.ceil(float(q[:, 1].max()) / wres) * wres)
    ny = int(round((y_max - y_min) / wres)) + 1
    nz = int(math.ceil((z_hi - z_lo) / wres))
    if ny < 25 or nz < 3:
        return None

    iy = np.clip(np.floor((q[:, 1] - y_min) / wres).astype(np.int32), 0, ny - 1)
    iz = np.clip(np.floor((q[:, 2] - z_lo) / wres).astype(np.int32), 0, nz - 1)
    flat = iz * ny + iy
    cnts = np.bincount(flat, minlength=nz * ny)
    ok_flat = cnts > 0
    n_valid = int(ok_flat.sum())
    if n_valid < 300:
        return None
    valid = ok_flat.reshape(nz, ny)

    def _agg(vals: np.ndarray) -> np.ndarray:
        img = np.full(nz * ny, np.nan, dtype=np.float32)
        sums = np.bincount(flat, weights=vals.astype(np.float64), minlength=nz * ny)
        img[ok_flat] = (sums[ok_flat] / cnts[ok_flat]).astype(np.float32)
        return img.reshape(nz, ny)

    def _y_highpass(img: np.ndarray, sigma_y: float = 10.0) -> tuple[np.ndarray, float]:
        ok = np.isfinite(img)
        if int(ok.sum()) < 100:
            return np.zeros_like(img), 0.0
        w = ok.astype(np.float32)
        v = np.where(ok, img, 0.0)
        num = ndi.gaussian_filter1d(v, sigma=sigma_y, axis=1)
        den = ndi.gaussian_filter1d(w, sigma=sigma_y, axis=1)
        bg = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0)
        hp = np.where(ok, img - bg, 0.0)
        hp = ndi.gaussian_filter(hp, sigma=0.65)
        hp = np.where(ok, hp, 0.0)
        vals = hp[ok]
        mad = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826
        if mad < 1e-5:
            return np.zeros_like(img), 0.0
        hp = np.clip(hp / (3.0 * mad), -1.0, 1.0).astype(np.float32)
        return hp, mad

    hp_i = None
    if inten is not None:
        iv = inten[m]
        if float(np.std(iv)) > 1.0:
            h_img, i_mad = _y_highpass(_agg(iv), sigma_y=10.0)
            if i_mad > 0.3:
                hp_i = h_img

    hp_a = hp_b = None
    if colors is not None and colors.ndim == 2 and colors.shape[1] >= 3:
        cv = colors[m]
        if float(np.std(cv)) > 1.0:
            a_ch, b_ch = _rgb_to_lab_ab(cv)
            ha, ma_mad = _y_highpass(_agg(a_ch), sigma_y=10.0)
            hb, mb_mad = _y_highpass(_agg(b_ch), sigma_y=10.0)
            if ma_mad > 0.15 or mb_mad > 0.15:
                hp_a, hp_b = ha, hb

    if hp_i is None and hp_a is None:
        return None
    return {
        "wall_side": wall_side,
        "y_min": y_min,
        "ny": ny,
        "nz": nz,
        "wres": wres,
        "valid": valid,
        "n_valid": n_valid,
        "hp_i": hp_i,
        "hp_a": hp_a,
        "hp_b": hp_b,
    }


def _eval_wall_texture_1d(
    wa: dict[str, Any] | None,
    wb: dict[str, Any] | None,
    dy_min: float,
    dy_max: float,
    min_abs_dy: float = 0.0,
) -> dict[str, Any] | None:
    """Exact masked 2D-elevation 1D-slide NCC via rfft (~1ms/pair) with strict confidence gate.

    Returns dict with 'trusted', 'best_dy', 'best_ncc', 'margin', and O(1) 'lookup(dy)' callable,
    or None if wall texture is unavailable or fails confidence gates (guaranteeing zero degradation).
    """
    if wa is None or wb is None:
        return None
    if wa["wall_side"] != wb["wall_side"] or wa["nz"] != wb["nz"] or abs(wa["wres"] - wb["wres"]) > 1e-6:
        return None
    if min(wa["n_valid"], wb["n_valid"]) < 350:
        return None

    ch_specs: list[tuple[str, float]] = []
    has_i = (wa["hp_i"] is not None) and (wb["hp_i"] is not None)
    has_ab = (wa["hp_a"] is not None) and (wb["hp_a"] is not None) and (wa["hp_b"] is not None) and (wb["hp_b"] is not None)
    if has_i and has_ab:
        ch_specs = [("hp_i", 0.75), ("hp_a", 0.125), ("hp_b", 0.125)]
    elif has_i:
        ch_specs = [("hp_i", 1.0)]
    elif has_ab:
        ch_specs = [("hp_a", 0.5), ("hp_b", 0.5)]
    else:
        return None

    wres = float(wa["wres"])
    nya, nyb = int(wa["ny"]), int(wb["ny"])
    L = 1 << int(math.ceil(math.log2(max(16, nya + nyb))))

    Ma = wa["valid"].astype(np.float64)
    Mb = wb["valid"].astype(np.float64)
    FMa = np.fft.rfft(Ma, n=L, axis=1)
    FMb = np.fft.rfft(Mb, n=L, axis=1)
    N_all = np.fft.irfft(np.sum(FMa * np.conj(FMb), axis=0), n=L)

    col_a = np.any(wa["valid"], axis=0).astype(np.float64)
    col_b = np.any(wb["valid"], axis=0).astype(np.float64)
    ov_cols = np.fft.irfft(np.fft.rfft(col_a, n=L) * np.conj(np.fft.rfft(col_b, n=L)), n=L)

    min_pix = float(np.clip(0.24 * min(wa["n_valid"], wb["n_valid"]), 160, 480))
    min_cols = 5.5 / wres

    sy_lo = int(math.floor((wb["y_min"] + dy_min - wa["y_min"]) / wres))
    sy_hi = int(math.ceil((wb["y_min"] + dy_max - wa["y_min"]) / wres))
    sy_lo = max(sy_lo, -(nyb - 1))
    sy_hi = min(sy_hi, nya - 1)
    if sy_hi < sy_lo:
        return None

    sys_arr = np.arange(sy_lo, sy_hi + 1, dtype=np.int32)
    idx_fft = np.mod(sys_arr, L)
    dys_arr = sys_arr.astype(np.float64) * wres + (wa["y_min"] - wb["y_min"])
    N_sub = N_all[idx_fft]
    cols_sub = ov_cols[idx_fft]
    valid_shift = (
        (N_sub >= min_pix)
        & (cols_sub >= min_cols)
        & (dys_arr >= dy_min - wres)
        & (dys_arr <= dy_max + wres)
        & (np.abs(dys_arr) >= min_abs_dy)
    )
    if not np.any(valid_shift):
        return None

    ncc_acc = np.zeros(len(sys_arr), dtype=np.float64)
    w_tot = 0.0
    for ch_key, w_ch in ch_specs:
        A = wa[ch_key].astype(np.float64) * Ma
        B = wb[ch_key].astype(np.float64) * Mb
        FA = np.fft.rfft(A, n=L, axis=1)
        FB = np.fft.rfft(B, n=L, axis=1)
        FAA = np.fft.rfft(A * A, n=L, axis=1)
        FBB = np.fft.rfft(B * B, n=L, axis=1)

        sA = np.fft.irfft(np.sum(FA * np.conj(FMb), axis=0), n=L)[idx_fft]
        sB = np.fft.irfft(np.sum(FMa * np.conj(FB), axis=0), n=L)[idx_fft]
        sAA = np.fft.irfft(np.sum(FAA * np.conj(FMb), axis=0), n=L)[idx_fft]
        sBB = np.fft.irfft(np.sum(FMa * np.conj(FBB), axis=0), n=L)[idx_fft]
        sAB = np.fft.irfft(np.sum(FA * np.conj(FB), axis=0), n=L)[idx_fft]

        N_safe = np.maximum(N_sub, 1.0)
        cov = sAB - (sA * sB) / N_safe
        varA = np.maximum(sAA - (sA * sA) / N_safe, 1e-8)
        varB = np.maximum(sBB - (sB * sB) / N_safe, 1e-8)
        ncc_ch = np.clip(cov / np.sqrt(varA * varB), -1.0, 1.0)
        ncc_acc += w_ch * ncc_ch
        w_tot += w_ch

    if w_tot <= 0.0:
        return None
    # Overlap-support weighting prevents tiny edge overlaps from beating full-overlap true peaks
    w_sup = np.minimum(1.0, np.sqrt(np.maximum(N_sub, 0.0) / 750.0))
    raw_ncc = ncc_acc / w_tot
    scores = np.where(valid_shift, raw_ncc * w_sup, -2.0)
    bi = int(np.argmax(scores))
    best_ncc = float(scores[bi])
    best_dy = float(dys_arr[bi])
    if best_ncc < 0.30:
        return None

    supp = valid_shift & (np.abs(dys_arr - best_dy) > 1.2)
    second = float(np.max(scores[supp])) if np.any(supp) else 0.0
    margin = best_ncc - second
    trusted = (best_ncc >= 0.30) and (margin >= 0.12)
    if not trusted:
        return None

    y0_off = wa["y_min"] - wb["y_min"]
    n_len = len(scores)

    def _lookup(dy_q: float) -> float:
        k = int(round((dy_q - y0_off) / wres)) - sy_lo
        if 0 <= k < n_len and valid_shift[k]:
            return float(scores[k])
        return 0.0

    return {
        "trusted": True,
        "best_dy": best_dy,
        "best_ncc": best_ncc,
        "margin": margin,
        "weight": min(0.65, 0.35 + 0.90 * margin),
        "lookup": _lookup,
    }


def _build_corridor_strip(
    pts: np.ndarray,
    tex: np.ndarray,
    res: float = 0.15,
    half_w: float = 4.95,
    flip180: bool = False,
    inten: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    wall_half_w: float | None = None,
) -> dict[str, Any]:
    p = pts.copy()
    if flip180:
        p[:, 0] = -p[:, 0]
        p[:, 1] = -p[:, 1]
    nx_w = int(round((2.0 * half_w) / res))
    m = (p[:, 0] >= -half_w) & (p[:, 0] < half_w) & (p[:, 2] > -0.95) & (p[:, 2] < 3.0) & (np.abs(p[:, 1]) < 18.0)
    p = p[m]
    tv = tex[m]
    if len(p) < 50:
        return {"y_min": -1.0, "ny": 10, "nx_w": nx_w, "valid": np.zeros((10, nx_w), dtype=bool),
                "Z_n": np.zeros((10, nx_w)), "I_n": np.zeros((10, nx_w)), "G_n": np.zeros((10, nx_w)),
                "H_n": np.zeros((10, nx_w)), "Z_raw": np.full((10, nx_w), np.nan)}

    y_min = float(np.floor(p[:, 1].min() / res) * res)
    y_max = float(np.ceil(p[:, 1].max() / res) * res)
    ny = int(round((y_max - y_min) / res)) + 1

    ix = np.clip(np.floor((p[:, 0] + half_w) / res).astype(np.int32), 0, nx_w - 1)
    iy = np.clip(np.floor((p[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
    flat = iy * nx_w + ix

    ms = (p[:, 2] > -0.65) & (p[:, 2] < 0.35)
    cnt_s = np.bincount(flat[ms], minlength=ny * nx_w).reshape(ny, nx_w)
    sum_zs = np.bincount(flat[ms], weights=p[ms, 2], minlength=ny * nx_w).reshape(ny, nx_w)
    sum_is = np.bincount(flat[ms], weights=np.log1p(np.maximum(tv[ms], 0.0)), minlength=ny * nx_w).reshape(ny, nx_w)
    cnt_hi = np.bincount(flat[p[:, 2] > 0.35], minlength=ny * nx_w).reshape(ny, nx_w)

    valid = cnt_s >= 2
    Z_s = np.where(valid, sum_zs / np.maximum(cnt_s, 1), np.nan)
    I_s = np.where(valid, sum_is / np.maximum(cnt_s, 1), np.nan)
    zm = float(np.nanmedian(Z_s)) if np.any(valid) else 0.0
    zs = max(float(np.nanstd(Z_s)) if np.any(valid) else 0.03, 0.03)
    im = float(np.nanmedian(I_s)) if np.any(valid) else 0.0
    ist = max(float(np.nanstd(I_s)) if np.any(valid) else 0.15, 0.15)
    Z_n = np.where(valid, np.clip((Z_s - zm) / zs, -3, 3), 0.0)
    I_n = np.where(valid, np.clip((I_s - im) / ist, -3, 3), 0.0)
    Z_fill = np.where(valid, Z_n, 0.0)
    G_n = np.where(valid, np.hypot(ndi.sobel(Z_fill, axis=1) / 8.0, ndi.sobel(Z_fill, axis=0) / 8.0), 0.0)
    H_n = (cnt_hi >= 3).astype(np.float64)
    w_hw = float(wall_half_w) if wall_half_w is not None else max(1.0, half_w - 0.5)
    wall_tex = _build_wall_elevation_texture(pts, inten, colors, half_w=w_hw, flip180=flip180, wres=0.10, y_max_lim=22.0)
    return {
        "y_min": y_min, "ny": ny, "nx_w": nx_w, "valid": valid,
        "Z_n": Z_n, "I_n": I_n, "G_n": G_n, "H_n": H_n, "Z_raw": Z_s,
        "wall_tex": wall_tex,
    }


def _match_corridor_strips(
    st_a: dict[str, Any],
    st_b: dict[str, Any],
    res: float = 0.15,
    dy_min: float = -14.0,
    dy_max: float = 14.0,
    min_abs_dy: float = 0.0,
    dx_range: float = 0.45,
) -> dict[str, Any] | None:
    dys = np.arange(dy_min, dy_max + 1e-6, res)
    dxs = np.arange(-dx_range, dx_range + 1e-6, res)
    va, Za, Ia, Ga, Ha = st_a["valid"], st_a["Z_n"], st_a["I_n"], st_a["G_n"], st_a["H_n"]
    vb, Zb, Ib, Gb, Hb = st_b["valid"], st_b["Z_n"], st_b["I_n"], st_b["G_n"], st_b["H_n"]
    nya, nyb, nx_w = st_a["ny"], st_b["ny"], st_a["nx_w"]
    wtex = _eval_wall_texture_1d(st_a.get("wall_tex"), st_b.get("wall_tex"), dy_min=dy_min, dy_max=dy_max, min_abs_dy=min_abs_dy)
    w_tex_wt = float(wtex["weight"]) if wtex is not None else 0.0
    w_tex_fn = wtex["lookup"] if wtex is not None else None
    best = None
    for dy in dys:
        if abs(dy) < min_abs_dy:
            continue
        sy = int(round((st_b["y_min"] + dy - st_a["y_min"]) / res))
        ia0, ia1 = max(0, sy), min(nya, nyb + sy)
        if ia1 - ia0 < 6:
            continue
        ib0, ib1 = ia0 - sy, ia1 - sy
        tex_bonus = (w_tex_wt * w_tex_fn(float(dy))) if w_tex_fn is not None else 0.0
        for dx in dxs:
            sx = int(round(dx / res))
            xa0, xa1 = max(0, sx), min(nx_w, nx_w + sx)
            xb0, xb1 = xa0 - sx, xa1 - sx
            ov = va[ia0:ia1, xa0:xa1] & vb[ib0:ib1, xb0:xb1]
            nov = int(ov.sum())
            if nov < 70:
                continue
            za_v = Za[ia0:ia1, xa0:xa1][ov]
            zb_v = Zb[ib0:ib1, xb0:xb1][ov]
            ia_v = Ia[ia0:ia1, xa0:xa1][ov]
            ib_v = Ib[ib0:ib1, xb0:xb1][ov]
            ga_v = Ga[ia0:ia1, xa0:xa1][ov]
            gb_v = Gb[ib0:ib1, xb0:xb1][ov]

            za_c = za_v - za_v.mean()
            zb_c = zb_v - zb_v.mean()
            ia_c = ia_v - ia_v.mean()
            ib_c = ib_v - ib_v.mean()
            cz = float(np.dot(za_c, zb_c) / (np.linalg.norm(za_c) * np.linalg.norm(zb_c) + 1e-6))
            ci = float(np.dot(ia_c, ib_c) / (np.linalg.norm(ia_c) * np.linalg.norm(ib_c) + 1e-6))
            cg = float(np.dot(ga_v, gb_v) / (np.linalg.norm(ga_v) * np.linalg.norm(gb_v) + 1e-6))
            ha_s = Ha[ia0:ia1, xa0:xa1]
            hb_s = Hb[ib0:ib1, xb0:xb1]
            hi_ov = float((ha_s * hb_s).sum() / max(min(ha_s.sum(), hb_s.sum()), 10.0))
            w_area = min(1.0, math.sqrt(nov / 320.0))
            sc_val = w_area * (0.45 * cz + 0.45 * ci + 0.10 * cg) + 0.35 * hi_ov + tex_bonus
            if best is None or sc_val > best["score"]:
                dz_vals = st_a["Z_raw"][ia0:ia1, xa0:xa1][ov] - st_b["Z_raw"][ib0:ib1, xb0:xb1][ov]
                dz_med = float(np.nanmedian(dz_vals))
                best = {"dx": float(dx), "dy": float(dy), "dz": dz_med, "nov": nov, "cz": cz, "ci": ci, "score": sc_val}
    return best


def _detect_nonhorizontal_wall_planes(
    xf: np.ndarray,
    yl: np.ndarray,
    zf: np.ndarray,
    z_walk: float,
    x_min: float = 1.5,
    x_max: float = 35.0,
    max_planes: int = 3,
    max_yaw_deg: float = 48.0,
) -> list[dict[str, Any]]:
    """Extract top non-horizontal planes (|nz| < 0.85) in +X forward region.

    Pre-filters out horizontal sand/water/deck points via fast local normals before RANSAC so
    even narrow exposed coaming walls on loaded barges are found immediately on iteration 1.
    Supports both vertical coaming walls (90 deg) and sloped inner hull walls (e.g. 45-60 deg).
    """
    m = (
        (xf >= x_min) & (xf <= x_max)
        & (np.abs(yl) <= 35.0)
        & (zf >= z_walk - 2.8) & (zf <= z_walk + 2.2)
    )
    if int(m.sum()) < 200:
        return []
    sub = np.column_stack([xf[m], yl[m], zf[m]])
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(sub)
    pc = pc.voxel_down_sample(0.14)
    if len(pc.points) < 100:
        return []
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.45, max_nn=16))
    nrms = np.asarray(pc.normals)
    non_horiz = np.flatnonzero(np.abs(nrms[:, 2]) < 0.82)
    if len(non_horiz) < 80:
        return []
    cur_pc = pc.select_by_index(non_horiz)

    nx_min = math.cos(math.radians(max_yaw_deg))
    walls: list[dict[str, Any]] = []
    for _ in range(5):
        if len(walls) >= max_planes or len(cur_pc.points) < 80:
            break
        try:
            model, inliers = cur_pc.segment_plane(
                distance_threshold=0.12, ransac_n=3, num_iterations=320
            )
        except Exception:
            break
        if len(inliers) < 55:
            break
        in_pts = np.asarray(cur_pc.points)[inliers]
        cur_pc = cur_pc.select_by_index(inliers, invert=True)

        a, b, c, d = [float(v) for v in model]
        nrm_len = math.sqrt(a * a + b * b + c * c)
        if nrm_len < 1e-9:
            continue
        a, b, c, d = a / nrm_len, b / nrm_len, c / nrm_len, d / nrm_len
        # Reject horizontal planes (flat sand, standing water, deck floors)
        if abs(c) >= 0.85:
            continue
        nh = math.hypot(a, b)
        if nh < 0.45:
            continue
        if a < 0.0:
            a, b, c, d = -a, -b, -c, -d
        nx_h, ny_h = a / nh, b / nh
        # Respect max_yaw_deg angular bound (prevents end-wall / diagonal corner lock-in)
        if nx_h < nx_min:
            continue
        # Intersect plane with horizontal level at walkway height z_walk
        d_walk = float(-(c * z_walk + d) / nh)
        if d_walk < max(1.2, x_min * 0.85) or d_walk > x_max:
            continue
        t_proj = -ny_h * in_pts[:, 0] + nx_h * in_pts[:, 1]
        span_y = float(np.percentile(t_proj, 98) - np.percentile(t_proj, 2))
        if span_y < 4.0:
            continue
        yaw_fine_rad = -math.atan2(ny_h, nx_h)
        walls.append({
            "d_walk": d_walk,
            "yaw_fine_rad": yaw_fine_rad,
            "span_y": span_y,
            "n_in": int(len(inliers)),
            "nz": abs(c),
            "is_vertical": abs(c) < 0.35,
        })
    return walls


def _resolve_auto_fleet_spec(
    scan_paths: list[Path],
    spec: dict[str, Any],
    forward_axis: str,
    left_axis: str,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """2-step no-preset fleet ship-width detector via non-horizontal opposite wall consensus.

    Step 1: Each sampled station extracts its top non-horizontal planes (vertical or sloped)
            and reports their horizontal intersection distances d_walk at walkway height.
    Step 2: Fleet-wide distinct-station mode locks true ship width W_auto (immune to single-station
            crane/sand-cliff occlusion and one-sided dock walls). Falls back gracefully if no consensus.
    """
    if not spec.get("auto_detect_width") or len(scan_paths) < 2:
        return spec

    n_all = len(scan_paths)
    if n_all <= 8:
        samp_paths = list(scan_paths)
    else:
        idxs = np.linspace(0, n_all - 1, 8).round().astype(int).tolist()
        samp_paths = [scan_paths[i] for i in sorted(set(idxs))]

    cands: list[tuple[int, float, float, int]] = []  # (st_idx, d_walk, span_y, n_in)
    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        for s_idx, p in enumerate(samp_paths):
            try:
                cloud = read_tensor_cloud_safe(p, stage_dir)
                pts = cloud.point.positions.numpy().astype(np.float64)
                pts = pts[np.isfinite(pts).all(axis=1)]
                if len(pts) < 300:
                    continue
                v_fwd, v_left = resolve_sensor_axes(pts, forward_axis, left_axis, width_hint=11.0)
                xf = pts[:, 0] * v_fwd[0] + pts[:, 1] * v_fwd[1]
                yl = pts[:, 0] * v_left[0] + pts[:, 1] * v_left[1]
                zf = pts[:, 2]
                # Pure local no-prior z_walk from tripod vicinity
                m_loc = (np.abs(xf) < 1.8) & (np.abs(yl) < 2.5) & (zf >= -2.8) & (zf <= -0.10)
                if int(m_loc.sum()) > 80:
                    zl = zf[m_loc]
                    bins = np.arange(-2.8, -0.05, 0.10)
                    h, e = np.histogram(zl, bins=bins)
                    bi = int(np.argmax(h))
                    z_walk = float(np.median(zl[(zl >= e[bi] - 0.08) & (zl <= e[bi + 1] + 0.08)]))
                else:
                    z_walk = float(np.percentile(zf[np.abs(xf) < 3.0], 40)) if np.any(np.abs(xf) < 3.0) else -1.1
                walls = _detect_nonhorizontal_wall_planes(xf, yl, zf, z_walk, x_min=1.5, x_max=35.0, max_planes=3)
                for w in walls:
                    cands.append((s_idx, float(w["d_walk"]), float(w["span_y"]), int(w["n_in"])))
            except Exception:
                continue

    min_votes = max(2, int(math.ceil(0.40 * len(samp_paths))))
    best_cluster: list[tuple[int, float, float, int]] = []
    best_key: tuple[int, float, float] = (-1, -1.0, -1e9)
    for _, d0, _, _ in cands:
        near = [c for c in cands if abs(c[1] - d0) <= 0.65]
        by_st: dict[int, tuple[int, float, float, int]] = {}
        for c in near:
            prev = by_st.get(c[0])
            if prev is None or c[3] > prev[3]:
                by_st[c[0]] = c
        votes = len(by_st)
        d_med = float(np.median([v[1] for v in by_st.values()]))
        total_span = float(sum(v[2] for v in by_st.values()))
        # Highest distinct-station votes wins; on tie, prefer nearer wall (barge beats behind dock wall)
        key = (votes, -round(d_med / 1.2, 0), total_span)
        if key > best_key:
            best_key = key
            best_cluster = list(by_st.values())

    votes_best = len(best_cluster)
    if votes_best < min_votes:
        log_fn(
            f"[自动船宽检测] 非水平主壁共识不足 ({votes_best}/{len(samp_paths)} 站 < {min_votes})，"
            f"已回退参考尺寸 宽={spec['width_m']}m × 长={spec['length_m']}m"
        )
        return normalize_target_spec({**spec, "auto_detect_width": False, "width_auto_detected": False})

    w_auto = float(np.clip(np.median([c[1] for c in best_cluster]), 1.8, 35.0))
    if spec.get("preset") == "自动检测船宽 (免预设，推荐)":
        if w_auto >= 7.5:
            l_auto = max(50.0, min(160.0, round(w_auto * 5.5)))
        else:
            l_auto = max(7.0, min(50.0, round(w_auto * 5.0)))
    else:
        l_auto = float(spec["length_m"])

    log_fn(
        f"[自动船宽检测] 非水平大平面全船众数锁定船宽 W={w_auto:.2f}m（命中 {votes_best}/{len(samp_paths)} 站，"
        f"自动适配仓长参考≈{l_auto:.0f}m，垂直/斜舱壁通用）"
    )
    return normalize_target_spec({
        **spec,
        "width_m": round(w_auto, 2),
        "length_m": round(l_auto, 1),
        "auto_detect_width": False,
        "width_auto_detected": True,
    })


def _fit_opposite_wall_ransac(
    xc: np.ndarray,
    yc: np.ndarray,
    zc: np.ndarray,
    z_walk: float,
    spec: dict[str, Any],
    seed: int = 42,
    wide_angle: bool = False,
) -> tuple[float, float, int]:
    """Fit straight opposite coaming wall x = a*y + b in walkway-height horizontal slice,
    with automatic fallback to nearest & largest non-horizontal 3D plane (vertical or sloped wall).

    Returns (yaw_fine_rad, x_opp_m, n_inliers).
    """
    opp_min, opp_max, opp_def = spec["opp_min"], spec["opp_max"], spec["opp_default"]
    opp_y_max, opp_min_dy = spec["opp_y_max"], spec["opp_min_dy"]
    z_band_lo = 1.1 if not spec["is_compact"] else 0.75
    z_band_hi = 0.9 if not spec["is_compact"] else 0.75

    x_lo = opp_min
    x_hi = opp_max * 1.10 if wide_angle else opp_max
    slope_cap = 0.65 if wide_angle else 0.32
    n_trials = 380 if wide_angle else 280

    m_opp = (
        (xc >= x_lo) & (xc <= x_hi)
        & (zc >= z_walk - z_band_lo) & (zc <= z_walk + z_band_hi)
        & (np.abs(yc) < opp_y_max)
    )
    if int(m_opp.sum()) <= 60:
        return 0.0, opp_def, 0

    po = np.column_stack([xc[m_opp], yc[m_opp]])
    if len(po) > 35000:
        st_po = max(1, len(po) // 35000)
        po = po[::st_po]
    rng = np.random.default_rng(seed)
    best_in, best_ab = -1, (0.0, float(np.median(po[:, 0])))
    inl_tol1 = 0.14 if not spec["is_compact"] else 0.09
    inl_tol2 = 0.18 if not spec["is_compact"] else 0.12
    for _ in range(n_trials):
        i1, i2 = rng.choice(len(po), 2, replace=False)
        dy = po[i2, 1] - po[i1, 1]
        if abs(dy) < opp_min_dy:
            continue
        a = (po[i2, 0] - po[i1, 0]) / dy
        if abs(a) > slope_cap:
            continue
        b = po[i1, 0] - a * po[i1, 1]
        x_perp = b / math.hypot(1.0, a)
        if x_perp < opp_min or x_perp > opp_max:
            continue
        nin = int((np.abs(po[:, 0] - (a * po[:, 1] + b)) < inl_tol1).sum())
        if nin > best_in:
            best_in, best_ab = nin, (a, b)

    if best_in < 25:
        yaw_fine, x_opp, n_opp_in = 0.0, opp_def, max(0, best_in)
    else:
        a, b = best_ab
        inl = np.abs(po[:, 0] - (a * po[:, 1] + b)) < inl_tol2
        if int(inl.sum()) > 35:
            a, b = np.polyfit(po[inl, 1], po[inl, 0], 1)
            n_opp_in = int(inl.sum())
        else:
            n_opp_in = max(0, best_in)
        yaw_fine = math.atan(float(a))
        x_opp = float(b * math.cos(yaw_fine))

    # Step 2 non-horizontal 3D plane fallback: rescues sloped walls (45-60 deg) and steeply skewed stations (up to +-48 deg)
    # strictly gated to match W_ref within opp_outlier_tol so diagonal/corner facets at wrong distance are rejected!
    W_ref = float(spec["width_m"])
    w_tol = max(0.85, float(spec["opp_outlier_tol"]))
    if n_opp_in < 100 or abs(x_opp - W_ref) > w_tol:
        walls = _detect_nonhorizontal_wall_planes(
            xc, yc, zc, z_walk,
            x_min=max(1.3, opp_min * 0.85),
            x_max=opp_max * 1.15,
            max_planes=3,
            max_yaw_deg=22.0 if not wide_angle else 30.0,
        )
        near_walls = [w for w in walls if abs(w["d_walk"] - W_ref) <= w_tol and w["span_y"] >= 5.5 and w["n_in"] >= 70]
        if near_walls:
            w_best = max(
                near_walls,
                key=lambda w: (w["n_in"] * w["span_y"]) / (1.0 + 2.0 * abs(w["d_walk"] - W_ref)),
            )
            eff_in = max(n_opp_in + 1, int(w_best["n_in"] * 4))
            return float(w_best["yaw_fine_rad"]), float(w_best["d_walk"]), eff_in

    return yaw_fine, x_opp, n_opp_in


def _solve_global_loop_order(
    st_0: list[dict[str, Any]],
    st_180: list[dict[str, Any]],
    match_fn: Callable[..., dict[str, Any] | None],
    dy_max_same: float,
    dy_max_flip: float,
    min_abs_dy: float,
    length_m: float,
) -> tuple[list[int], int, list[dict[str, Any] | None], int]:
    """Globally optimal loop-partition solver (0, 1, or 2 turnarounds × CW/CCW).

    Eliminates greedy single-step walk_dir lock-in and false-turnaround cascades by
    evaluating all valid O(N^2) loop hypotheses over precomputed adjacent + closing strip matches.
    """
    n = len(st_0)
    if n <= 1:
        return [0] * n, 1, [], 0

    m_sp: list[dict[str, Any] | None] = []
    m_sn: list[dict[str, Any] | None] = []
    m_fl: list[dict[str, Any] | None] = []
    for i in range(n - 1):
        m_sp.append(match_fn(st_0[i], st_0[i + 1], dy_min=min_abs_dy, dy_max=dy_max_same, min_abs_dy=min_abs_dy))
        m_sn.append(match_fn(st_0[i], st_0[i + 1], dy_min=-dy_max_same, dy_max=-min_abs_dy, min_abs_dy=min_abs_dy))
        m_fl.append(match_fn(st_0[i], st_180[i + 1], dy_min=-dy_max_flip, dy_max=dy_max_flip, min_abs_dy=0.0))

    # Precompute closing pair (0, n-1) for loop-closure sanity bonus when n >= 4
    m_close_same = None
    m_close_flip = None
    if n >= 4:
        m_close_same = match_fn(st_0[0], st_0[n - 1], dy_min=-dy_max_same, dy_max=dy_max_same, min_abs_dy=min_abs_dy)
        m_close_flip = match_fn(st_0[0], st_180[n - 1], dy_min=-dy_max_flip, dy_max=dy_max_flip, min_abs_dy=0.0)

    def _orient_match(m: dict[str, Any] | None, negate_xy: bool) -> dict[str, Any] | None:
        if m is None:
            return None
        if not negate_xy:
            return dict(m)
        out = dict(m)
        out["dx"] = -float(m["dx"])
        out["dy"] = -float(m["dy"])
        return out

    # Enumerate all legal loop side assignments (0, 1, or 2 turnarounds; side[0] = 0)
    cut_candidates: list[tuple[int, ...]] = [()]
    for c1 in range(1, n):
        cut_candidates.append((c1,))
    if n >= 4:
        for c1 in range(1, n - 1):
            for c2 in range(c1 + 1, n):
                cut_candidates.append((c1, c2))

    best_obj = -1e18
    best_solution: tuple[list[int], int, list[dict[str, Any] | None], int] | None = None

    for cuts in cut_candidates:
        n_turns = len(cuts)
        side = [0] * n
        cur_s = 0
        cut_set = set(cuts)
        for k in range(1, n):
            if k in cut_set:
                cur_s = 1 - cur_s
            side[k] = cur_s

        # Regularization matching proven v3.3 margins so single-side scans never falsely flip
        turn_pen = 0.0 if n_turns == 0 else (0.05 if n_turns == 1 else 0.17)

        for d0 in (1, -1):
            total_sc = -turn_pen
            step_res: list[dict[str, Any] | None] = []
            y_cur = 0.0
            ys = [0.0]
            for i in range(n - 1):
                if side[i] == side[i + 1]:
                    # In st_0 frame, both Port (side=0) and Stbd (side=1) advance along the SAME st_0 sign!
                    base_m = m_sp[i] if d0 > 0 else m_sn[i]
                    r = _orient_match(base_m, negate_xy=(side[i] == 1))
                else:
                    # 0->1 uses st_0[i]->st_180[i+1]; 1->0 is symmetric with negated (dx, dy)
                    r = _orient_match(m_fl[i], negate_xy=(side[i] == 1))

                step_res.append(r)
                if r is not None:
                    total_sc += float(r["score"])
                    y_cur += float(r["dy"])
                else:
                    total_sc -= 0.45
                    eff_dir = d0 if side[i] == 0 else -d0
                    y_cur += eff_dir * max(2.0, min(8.0, 0.16 * length_m))
                ys.append(y_cur)

            # Geometric sanity: total hull span shouldn't wildly exceed length_m on a round-trip loop
            span_y = max(ys) - min(ys)
            if span_y > 1.50 * length_m:
                total_sc -= 0.60 * (span_y / max(length_m, 1.0) - 1.50)

            # Closing-pair consistency bonus for n >= 4 round-trip loops
            if n >= 4 and n_turns >= 1:
                mc = m_close_flip if side[n - 1] != side[0] else m_close_same
                if mc is not None and float(mc["score"]) > 0.25:
                    dy_close_est = ys[-1] - ys[0]
                    tol_c = max(4.5, 0.18 * length_m)
                    if abs(dy_close_est - float(mc["dy"])) <= tol_c:
                        total_sc += 0.22 * float(mc["score"])
                    elif abs(dy_close_est) > 0.65 * length_m:
                        total_sc -= 0.12

            if total_sc > best_obj:
                best_obj = total_sc
                best_solution = (side, d0, step_res, n_turns)

    assert best_solution is not None
    return best_solution


def _compute_2d_bridge_edges(n: int, edges: list[dict[str, Any]]) -> set[int]:
    """Return indices of cut-edges (bridges) in an undirected graph of n nodes."""
    bridges: set[int] = set()
    if n < 3 or len(edges) < n - 1:
        return bridges
    for drop_idx in range(len(edges)):
        adj: dict[int, list[int]] = {k: [] for k in range(n)}
        for k_idx, oe in enumerate(edges):
            if k_idx == drop_idx:
                continue
            adj[oe["i"]].append(oe["j"])
            adj[oe["j"]].append(oe["i"])
        seen = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) < n:
            bridges.add(drop_idx)
    return bridges


def run_after_corridor_loop_registration(
    scan_paths: list[Path],
    output_path: Path,
    report_img_path: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    target_spec: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = normalize_target_spec(target_spec)
    spec = _resolve_auto_fleet_spec(scan_paths, spec, forward_axis, left_axis, log_fn=log_fn)
    W, L = spec["width_m"], spec["length_m"]
    n = len(scan_paths)
    res = 0.15 if not spec["is_compact"] else 0.10
    tilt_str = f"±{max_tilt_deg:.1f}°(带自动回退)" if enable_tilt_polish else "关闭"
    log_fn(
        f"[装沙后专用·走廊锁维+双侧闭环配准] 共 {n} 站 | 规格={spec['preset']} (宽≈{W}m × 长≈{L}m) | "
        f"朝向={forward_axis}/{left_axis} | 去码头={auto_clean_dock} | 微倾角精修={tilt_str}"
    )

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        scans: list[dict[str, Any]] = []
        wall_dists = []

        for idx, p in enumerate(scan_paths):
            cloud = read_tensor_cloud_safe(p, stage_dir)
            pts_all = cloud.point.positions.numpy().astype(np.float64)
            finite = np.isfinite(pts_all).all(axis=1)
            pts_all = pts_all[finite]
            if len(pts_all) < 50:
                raise ValueError(f"点云有效点过少 ({len(pts_all)}): {p.name}")
            inten_all, cols_all, inten_key = _extract_intensity_and_colors(cloud, finite)

            # Note: On short-range wet sand (R90 < 7.5m), specular water puddles inside the hold create
            # an internal density valley that would cause transverse dock-cutting to chop off the opposite wall!
            # Corridor mode therefore preserves full cross-hold returns for opposite-wall RANSAC, then crops cleanly
            # outside [-half_w - 1.5, +half_w + 1.5] after locking the wall.
            clean_meta = {"kept_pct": 100.0, "est_width_m": 0.0, "disabled": True}
            pts_raw, inten, cols = pts_all, inten_all, cols_all

            if inten is not None:
                tex = inten.astype(np.float64)
            elif cols is not None and cols.ndim == 2 and cols.shape[1] >= 3:
                tex = (0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]).astype(np.float64)
            else:
                tex = np.zeros(len(pts_raw), dtype=np.float64)

            v_fwd, v_left = resolve_sensor_axes(pts_raw, forward_axis, left_axis, width_hint=W)
            xf = pts_raw[:, 0] * v_fwd[0] + pts_raw[:, 1] * v_fwd[1]
            yl = pts_raw[:, 0] * v_left[0] + pts_raw[:, 1] * v_left[1]
            zf = pts_raw[:, 2]

            # Estimate sand/walkway reference height and lock opposite coaming straight wall strictly inside [opp_min, opp_max]
            core_hi = max(1.6, min(W * 0.70, W - 0.3))
            m_mid = (xf > 0.4) & (xf < core_hi) & (np.abs(yl) < min(5.0, spec["opp_y_max"])) & (zf >= -3.0) & (zf <= 0.5)
            z_med = float(np.median(zf[m_mid])) if np.any(m_mid) else _estimate_safe_z_walk(xf, yl, zf, W, L, is_compact=spec["is_compact"])[0]
            th, x_wall, best_in = _fit_opposite_wall_ransac(xf, yl, zf, z_med, spec, seed=42 + idx, wide_angle=False)
            c, s = math.cos(th), math.sin(th)
            x_c = xf * c - yl * s
            y_c = xf * s + yl * c
            m_opp_z = (xf > spec["opp_min"]) & (xf < spec["opp_max"]) & (zf > z_med - 0.8) & (zf < z_med + 0.9) & (np.abs(yl) < spec["opp_y_max"])
            z_opp = float(np.percentile(zf[m_opp_z], 70)) if int(m_opp_z.sum()) > 30 else z_med

            R_ax = np.array([
                [v_fwd[0], v_fwd[1], 0.0],
                [v_left[0], v_left[1], 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            R_th = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

            wall_dists.append(x_wall)
            scans.append({
                "idx": idx,
                "name": p.name,
                "path": str(p.resolve()),
                "xf": xf,
                "yl": yl,
                "zf": zf,
                "x_c_raw": x_c,
                "y_c": y_c,
                "z_walk": z_opp,
                "x_wall": x_wall,
                "n_opp_in": best_in,
                "yaw_fix": th,
                "R_ax": R_ax,
                "R_th": R_th,
                "tex": tex,
                "inten": inten,
                "cols": cols,
                "intensity_field": inten_key,
                "n_raw": len(pts_all),
                "n_clean": len(pts_raw),
                "clean_meta": clean_meta,
            })
            log_fn(
                f"  [走廊锁维 #{idx+1}/{n}] {p.name} | 对侧Z={z_opp:.2f}m | 对面舱壁距 {x_wall:.2f}m | 偏航校正 {math.degrees(th):+.2f}° | 内点 {best_in}"
            )

        # Fleet-level z_walk consistency guard: re-slice opposite wall if any station's z_walk drifted
        med_z_walk = float(np.median([sc["z_walk"] for sc in scans]))
        med_inliers = float(np.median([sc["n_opp_in"] for sc in scans]))
        for sc in scans:
            if abs(sc["z_walk"] - med_z_walk) > 0.45 or (sc["n_opp_in"] < 150 and med_inliers > 600):
                th2, xw2, nin2 = _fit_opposite_wall_ransac(
                    sc["xf"], sc["yl"], sc["zf"], med_z_walk, spec, seed=142 + sc["idx"], wide_angle=True
                )
                if nin2 > sc["n_opp_in"] or abs(sc["z_walk"] - med_z_walk) > 0.45:
                    c2, s2 = math.cos(th2), math.sin(th2)
                    sc["z_walk"] = med_z_walk
                    sc["x_c_raw"] = sc["xf"] * c2 - sc["yl"] * s2
                    sc["y_c"] = sc["xf"] * s2 + sc["yl"] * c2
                    sc["x_wall"] = xw2
                    sc["n_opp_in"] = nin2
                    sc["yaw_fix"] = th2
                    sc["R_th"] = np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    log_fn(
                        f"  [走道Z稳健修正 #{sc['idx']+1}] 使用全船中位 z_walk={med_z_walk:.2f}m 重提对侧直墙 "
                        f"-> 距 {xw2:.2f}m, 偏航 {math.degrees(th2):+.2f}°, 内点 {nin2}"
                    )

        good_walls = [sc["x_wall"] for sc in scans if sc["n_opp_in"] >= 80]
        med_opp = float(np.median(good_walls)) if good_walls else float(np.median([sc["x_wall"] for sc in scans]))
        half_w = 0.5 * med_opp
        strip_hw = half_w + min(0.55, spec["strip_pad"])
        opp_tol = spec["opp_outlier_tol"]

        st_0, st_180 = [], []
        for sc in scans:
            if abs(sc["x_wall"] - med_opp) <= opp_tol and sc["n_opp_in"] >= 60:
                xo_use = sc["x_wall"]
                xc_use, yc_use = sc["x_c_raw"], sc["y_c"]
                R_can = sc["R_th"] @ sc["R_ax"]
            else:
                xo_use = med_opp
                xc_use, yc_use = sc["xf"], sc["yl"]
                R_can = sc["R_ax"]
                log_fn(
                    f"  [舱壁稳健回退 #{sc['idx']+1}] 对侧距 {sc['x_wall']:.2f}m 偏离船宽中位 {med_opp:.2f}m，"
                    f"已回退至稳定参考轴"
                )
            sc["xo_use"] = xo_use
            x_centered = xc_use - xo_use + half_w
            z_centered = sc["zf"] - sc["z_walk"]
            T_raw_to_can = np.eye(4, dtype=np.float64)
            T_raw_to_can[:3, :3] = R_can
            T_raw_to_can[:3, 3] = [-xo_use + half_w, 0.0, -sc["z_walk"]]
            sc["T_raw_to_can"] = T_raw_to_can

            pts_c = np.column_stack([x_centered, yc_use, z_centered]).astype(np.float32)
            sc["pts_c"] = pts_c
            st_0.append(_build_corridor_strip(pts_c, sc["tex"], res=res, half_w=strip_hw, flip180=False, inten=sc["inten"], colors=sc["cols"], wall_half_w=half_w))
            st_180.append(_build_corridor_strip(pts_c, sc["tex"], res=res, half_w=strip_hw, flip180=True, inten=sc["inten"], colors=sc["cols"], wall_half_w=half_w))
            # Free intermediate float64 arrays immediately to cut peak RAM
            for k_del in ("xf", "yl", "zf", "x_c_raw", "y_c", "tex"):
                sc.pop(k_del, None)

        # Global optimal loop-partition solver (supports 0, 1, or 2 turnarounds — works from corner OR mid-side!)
        c_dy_max = spec["corridor_dy_max"]
        c_min_dy = spec["min_abs_dy"]
        c_flip_max = min(c_dy_max, max(4.0, 0.16 * L))

        def _cmatch(sa: dict[str, Any], sb: dict[str, Any], dy_min: float, dy_max: float, min_abs_dy: float = 0.0) -> dict[str, Any] | None:
            return _match_corridor_strips(sa, sb, res=res, dy_min=dy_min, dy_max=dy_max, min_abs_dy=min_abs_dy)

        side, d0, step_matches, n_turns = _solve_global_loop_order(
            st_0=st_0,
            st_180=st_180,
            match_fn=_cmatch,
            dy_max_same=c_dy_max,
            dy_max_flip=c_flip_max,
            min_abs_dy=c_min_dy,
            length_m=L,
        )
        log_fn(f"  [全局绕圈求解] 识别换舷次数={n_turns} | 首侧推进方向={'+' if d0 > 0 else '-'} | 侧舷序列={['P' if s == 0 else 'S' for s in side]}")

        poses_init = [(0.0, 0.0, 0.0)]
        raw_edges: list[tuple[int, int, float, float, float, float, bool]] = []
        turn_cnt = 0
        for i in range(n - 1):
            r = step_matches[i]
            eff_dir = d0 if side[i] == 0 else -d0
            if side[i] != side[i + 1]:
                turn_cnt += 1
                tag = f"自动识别 180° 对侧掉头(#{turn_cnt})"
            else:
                tag = f"同侧推进({'+' if eff_dir > 0 else '-'})"
            if r is None:
                step_fb = max(2.0, min(8.0, 0.16 * L)) * eff_dir
                r = {"dx": 0.0, "dy": step_fb, "dz": 0.0, "nov": 0, "cz": 0.0, "ci": 0.0, "score": 0.05}
                tag = "低重叠回退"
            px, py, pz = poses_init[-1]
            poses_init.append((px + r["dx"], py + r["dy"], pz + r["dz"]))
            edge_w = max(0.20, float(r["score"])) if float(r["score"]) >= 0.12 else 0.08
            raw_edges.append((i, i + 1, r["dx"], r["dy"], r["dz"], edge_w, True))
            log_fn(
                f"  [顺序 #{i+1}->#{i+2}] {tag} | dy={r['dy']:+.2f}m, dx={r['dx']:+.2f}m, dz={r['dz']*100:+.1f}cm "
                f"| rZ={r['cz']:+.2f}, rI={r['ci']:+.2f}, sc={r['score']:.3f}"
            )

        # Cross-boat & skip-station loop-closure edges (Port <-> Starboard)
        n_loops = 0
        for i in range(n):
            for j in range(i + 2, n):
                dy_est = poses_init[j][1] - poses_init[i][1]
                is_closing = (i == 0 and j == n - 1)
                if not is_closing and abs(dy_est) > max(12.0, 0.28 * L):
                    continue
                st_i = st_0[i] if side[i] == 0 else st_180[i]
                st_j = st_0[j] if side[j] == 0 else st_180[j]
                win = max(6.0, 0.16 * L) if is_closing else 5.0
                r = _match_corridor_strips(st_i, st_j, res=res, dy_min=dy_est - win, dy_max=dy_est + win, dx_range=0.60)
                if r is not None and r["score"] > 0.42 and r["nov"] >= 80:
                    raw_edges.append((i, j, r["dx"], r["dy"], r["dz"], max(0.25, r["score"]), False))
                    n_loops += 1
                    log_fn(
                        f"  [跨舱闭环 #{i+1}<->#{j+1}] dy={r['dy']:+.2f}m (初值 {dy_est:+.2f}m), "
                        f"dx={r['dx']:+.2f}m, ov={r['nov']*res*res:.1f}m², sc={r['score']:.3f}"
                    )

        # Coarse 3-DOF Corridor PGO
        x0 = np.array(poses_init[1:], dtype=np.float64).ravel()

        def _pgo_res(v: np.ndarray) -> np.ndarray:
            P = np.zeros((n, 3), dtype=np.float64)
            P[1:] = v.reshape(n - 1, 3)
            out = []
            for (i, j, dx, dy, dz, w, _is_seq) in raw_edges:
                sw = math.sqrt(max(w, 0.05))
                out.extend([sw * ((P[j, 0] - P[i, 0]) - dx), sw * ((P[j, 1] - P[i, 1]) - dy), sw * ((P[j, 2] - P[i, 2]) - dz)])
            return np.array(out, dtype=np.float64)

        sol = least_squares(_pgo_res, x0, loss="huber", f_scale=0.20)
        P_opt = np.zeros((n, 3), dtype=np.float64)
        P_opt[1:] = sol.x.reshape(n - 1, 3)

        # Stage 4: Final 4-DOF Huber ICP refinement on every edge + 4-DOF Global PGO
        icp_clouds = []
        for k, sc in enumerate(scans):
            p = sc["pts_c"].astype(np.float64)
            if side[k] == 1:
                p[:, 0] = -p[:, 0]
                p[:, 1] = -p[:, 1]
            m = (np.abs(p[:, 0]) < half_w + 1.2) & (p[:, 2] > -1.2) & (p[:, 2] < 3.2)
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(p[m] if m.sum() > 200 else p)
            pc = pc.voxel_down_sample(0.12)
            pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
            pts12 = np.asarray(pc.points, dtype=np.float64)
            nrm12 = np.asarray(pc.normals, dtype=np.float64)
            icp_clouds.append((pts12, nrm12, cKDTree(pts12)))

        refined_edges = []
        for (i, j, dx, dy, dz, w, is_seq) in raw_edges:
            T_ij_init = make_T_4dof(-dx, -dy, -dz, 0.0)
            pts_i, _, _ = icp_clouds[i]
            pts_j, nrm_j, tree_j = icp_clouds[j]
            T_ref, fit_ref, _ = icp_4dof_point_to_plane(pts_i, pts_j, nrm_j, tree_j, T_ij_init, 0.55, 20, 0.12)
            T_ref, fit_ref, _ = icp_4dof_point_to_plane(pts_i, pts_j, nrm_j, tree_j, T_ref, 0.25, 20, 0.06)
            rx, ry, rz, ryaw = decompose_4dof(np.linalg.inv(T_ij_init) @ T_ref)
            if math.hypot(rx, ry) < 0.65 and abs(math.degrees(ryaw)) < 3.0:
                T_use = T_ref
            else:
                T_use = T_ij_init
            refined_edges.append({"i": i, "j": j, "T": T_use, "fit_bi": max(0.25, w), "score": w, "is_seq": is_seq})

        x0_4d = np.array([val for k in range(1, n) for val in (P_opt[k, 0], P_opt[k, 1], P_opt[k, 2], 0.0)], dtype=np.float64)

        def _pgo4_res(vec: np.ndarray) -> np.ndarray:
            P4 = [np.eye(4, dtype=np.float64)] + [
                make_T_4dof(vec[o], vec[o + 1], vec[o + 2], vec[o + 3]) for o in range(0, len(vec), 4)
            ]
            res_list = []
            for e in refined_edges:
                w = e["fit_bi"]
                ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(P4[e["j"]]) @ P4[e["i"]])
                res_list.extend([ex * w, ey * w, ez * w, eyaw * 12.0 * w])
            return np.array(res_list, dtype=np.float64)

        sol4 = least_squares(_pgo4_res, x0_4d, loss="huber", f_scale=0.12, max_nfev=200)
        poses_4d = [np.eye(4, dtype=np.float64)] + [
            make_T_4dof(sol4.x[o], sol4.x[o + 1], sol4.x[o + 2], sol4.x[o + 3]) for o in range(0, len(sol4.x), 4)
        ]

        # Pass 2: Reject clear outlier non-sequential loop edges (>0.65m or >3.5 deg) and re-solve
        inlier_c = []
        for e in refined_edges:
            ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(poses_4d[e["j"]]) @ poses_4d[e["i"]])
            if e["is_seq"] or (math.hypot(ex, ey) < 0.65 and abs(ez) < 0.35 and abs(math.degrees(eyaw)) < 3.5):
                inlier_c.append(e)
        if len(inlier_c) < len(refined_edges) and len(inlier_c) >= n - 1:
            refined_edges = inlier_c
            x0_4d2 = np.array([val for k in range(1, n) for val in decompose_4dof(poses_4d[k])], dtype=np.float64)
            sol4 = least_squares(_pgo4_res, x0_4d2, loss="huber", f_scale=0.12, max_nfev=200)
            poses_4d = [np.eye(4, dtype=np.float64)] + [
                make_T_4dof(sol4.x[o], sol4.x[o + 1], sol4.x[o + 2], sol4.x[o + 3]) for o in range(0, len(sol4.x), 4)
            ]
            n_loops = sum(1 for e in refined_edges if not e["is_seq"])

        bridge_indices = _compute_2d_bridge_edges(n, refined_edges)
        n_bridges = len(bridge_indices)

        errs_xy, errs_yaw = [], []
        for idx_e, e in enumerate(refined_edges):
            ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(poses_4d[e["j"]]) @ poses_4d[e["i"]])
            e["final_err_xy"] = math.hypot(ex, ey)
            e["final_err_yaw_deg"] = abs(math.degrees(eyaw))
            if idx_e not in bridge_indices:
                errs_xy.append(e["final_err_xy"])
                errs_yaw.append(e["final_err_yaw_deg"])
        if not errs_xy:
            errs_xy = [e["final_err_xy"] for e in refined_edges]
            errs_yaw = [e["final_err_yaw_deg"] for e in refined_edges]
        mean_loop_xy_cm = float(np.mean(errs_xy) * 100.0) if errs_xy else 999.0
        med_loop_xy_cm = float(np.median(errs_xy) * 100.0) if errs_xy else 999.0
        mean_loop_yaw = float(np.mean(errs_yaw)) if errs_yaw else 99.0

        eval_clouds_c = [(pts12, nrm12) for (pts12, nrm12, _) in icp_clouds]
        q_4d = _eval_multiview_quality(eval_clouds_c, poses_4d)
        med_inter_cm = float(q_4d["med_inter_cm"])
        max_hconf = float(q_4d["max_hconf_pct"]) / 100.0

        # Stage 5: Bounded Damped 6-DOF Micro-Tilt Polish with Automatic Fallback Protection
        tilt_info: dict[str, Any] = {"enabled": bool(enable_tilt_polish), "accepted": False, "rolled_back": False}
        if enable_tilt_polish and n >= 2:
            if max_hconf > 0.42 or mean_loop_xy_cm > 35.0:
                tilt_info["rollback_reason"] = "4-DOF 拓扑质检严重异常，跳过微倾角精修"
                log_fn("  [微倾角精修 · 跳过] 4-DOF 存在严重高程冲突或闭环异常，保留 4-DOF 供人工核查")
            else:
                poses_4d, tilt_info = polish_multiview_bounded_tilt(
                    eval_clouds=eval_clouds_c,
                    poses_4dof=poses_4d,
                    max_tilt_deg=max_tilt_deg,
                    log_fn=log_fn,
                )
                if tilt_info.get("accepted"):
                    med_inter_cm = float(tilt_info["after_candidate"]["med_inter_cm"])
                    max_hconf = float(tilt_info["after_candidate"]["max_hconf_pct"]) / 100.0

        # Compute physical camera positions + strict QC gates (preventing zero-loop false pass!)
        cam_xy_arr = []
        raw_to_world_poses = []
        pts_out, int_out, col_out, vis_parts, cam_xy = [], [], [], [], []
        rng_v = np.random.default_rng(42)
        T_flip180 = make_T_4dof(0.0, 0.0, 0.0, math.pi)
        for k, sc in enumerate(scans):
            p = sc["pts_c"].astype(np.float64)
            cam_local = np.array([-sc["xo_use"] + half_w, 0.0, 0.0], dtype=np.float64)
            T_side = T_flip180 if side[k] == 1 else np.eye(4, dtype=np.float64)
            if side[k] == 1:
                p[:, 0] = -p[:, 0]
                p[:, 1] = -p[:, 1]
                cam_local[0] = -cam_local[0]
            raw_to_world_poses.append(poses_4d[k] @ T_side @ sc["T_raw_to_can"])
            m = (np.abs(p[:, 0]) < half_w + 1.5) & (p[:, 2] > -1.3) & (p[:, 2] < 3.5)
            p_sel = p[m] if m.sum() > 200 else p
            p_m = transform_pts(p_sel, poses_4d[k])
            pts_out.append(p_m)
            int_out.append((sc["inten"][m] if m.sum() > 200 else sc["inten"]) if sc["inten"] is not None else None)
            col_out.append((sc["cols"][m] if m.sum() > 200 else sc["cols"]) if sc["cols"] is not None else None)
            vi = rng_v.choice(len(p_m), min(len(p_m), 50000), replace=False)
            vis_parts.append(p_m[vi])
            cam_w = transform_pts(cam_local.reshape(1, 3), poses_4d[k])[0]
            cam_xy.append((float(cam_w[0]), float(cam_w[1])))
            cam_xy_arr.append(cam_w[:2])

        min_sep = min(
            (float(np.linalg.norm(cam_xy_arr[i] - cam_xy_arr[j])) for i in range(n) for j in range(i + 1, n)),
            default=0.0,
        )
        min_sep_lim = spec["min_sep_m"]
        qc_warnings: list[str] = []
        if n >= 4 and n_loops == 0:
            qc_warnings.append("未检测到任何跨舱/跳站闭环边（开环链无法自检累积漂移），请加密站位或核查配准图！")
        if n >= 5 and n_bridges > max(2, n // 3):
            qc_warnings.append(f"检测到较多无闭环桥接边 ({n_bridges} 条)，建议核查配准图！")
        if max_hconf > 0.18:
            qc_warnings.append(f"检测到站点间存在明显高程冲突（最大冲突率 {max_hconf*100:.1f}%），请核查配准图！")
        if med_loop_xy_cm >= 18.0:
            qc_warnings.append(f"闭环中位 XY 误差偏大（{med_loop_xy_cm:.2f}cm >= 18cm）")
        if min_sep < min_sep_lim:
            qc_warnings.append(f"最近两站距离过近（{min_sep:.1f}m < {min_sep_lim:.1f}m），可能存在重复站或折叠")

        qc_passed = (
            (med_loop_xy_cm < 18.0)
            and (mean_loop_yaw < 1.2)
            and (min_sep >= min_sep_lim)
            and (max_hconf <= 0.18)
            and (n < 4 or n_loops >= 1)
        )
        log_fn(
            f"  [全局闭环平差] 共 {len(refined_edges)} 条边（含 {n_loops} 条跨舱闭环，桥接边 {n_bridges}）| "
            f"中位闭环 XY={med_loop_xy_cm:.2f}cm (均值 {mean_loop_xy_cm:.2f}cm) | 偏航={mean_loop_yaw:.3f}° | "
            f"站间中位={med_inter_cm:.2f}cm | 冲突={max_hconf*100:.1f}% | 最近站距={min_sep:.1f}m | 质检={'通过' if qc_passed else '⚠️ 建议复核图'}"
        )
        for w_msg in qc_warnings:
            log_fn(f"  [⚠️ 质检告警] {w_msg}")

        n_exported = _export_merged_stations(pts_out, int_out, col_out, output_path, stage_dir, export_voxel=export_voxel)
        polish_tag = (
            f" · 微倾角精修(max {tilt_info.get('max_applied_tilt_deg', 0):.2f}°)"
            if tilt_info.get("accepted")
            else (" · 自动回退4-DOF" if tilt_info.get("rolled_back") else "")
        )
        _save_multiview_report_plot(
            vis_parts,
            [sc["name"] for sc in scans],
            cam_xy,
            f"装沙后走廊锁维闭环配准（{n} 站 · {n_loops} 跨舱闭环 · 中位误差 {med_loop_xy_cm:.1f}cm{polish_tag}）",
            report_img_path,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"[完成] 写出 {output_path.name}（{n_exported:,} 点），总耗时 {elapsed:.1f}s")
    return {
        "mode": "corridor_loop",
        "method": "loaded_corridor_1d_loop_bounded_tilt" if tilt_info.get("accepted") else "loaded_corridor_1d_loop_4dof_pgo",
        "station_count": n,
        "point_count": int(n_exported),
        "used_edges": len(refined_edges),
        "total_edges": len(refined_edges),
        "loop_edges": n_loops,
        "bridge_edges": n_bridges,
        "mean_loop_xy_cm": round(mean_loop_xy_cm, 2),
        "med_loop_xy_cm": round(med_loop_xy_cm, 2),
        "mean_loop_yaw_deg": round(mean_loop_yaw, 3),
        "med_inter_cm": round(med_inter_cm, 2),
        "min_station_sep_m": round(min_sep, 2),
        "max_height_conflict_pct": round(max_hconf * 100.0, 2),
        "tilt_polish": tilt_info,
        "target_spec": spec,
        "qc_passed": qc_passed,
        "warnings": qc_warnings,
        "elapsed_seconds": round(elapsed, 2),
        "output_pcd": str(output_path),
        "report_png": str(report_img_path),
        "stations": [
            {
                "order": k + 1,
                "name": sc["name"],
                "path": sc["path"],
                "side": "Port" if side[k] == 0 else "Stbd",
                "pose_4x4": poses_4d[k].tolist(),
                "pose_raw_to_world_4x4": raw_to_world_poses[k].tolist(),
            }
            for k, sc in enumerate(scans)
        ],
    }


# ==============================================================================
# 3.5 Sequential Loop-Order Constrained Multi-Station 4-DOF + Bounded Tilt Engine
#     (Clockwise / Counterclockwise Loop Around Barge — Immune to Periodic Hopper Slip)
# ==============================================================================

def _canonicalize_station_hull(
    path: Path,
    idx: int,
    stage_dir: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    target_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load station, remove dock, lock hull cross/long axes via PCA + opposite-wall RANSAC."""
    spec = normalize_target_spec(target_spec)
    W, L = spec["width_m"], spec["length_m"]

    cloud = read_tensor_cloud_safe(path, stage_dir)
    if "positions" not in cloud.point:
        raise ValueError(f"点云缺少 positions 字段: {path.name}")
    pts_all = cloud.point.positions.numpy().astype(np.float64)
    finite = np.isfinite(pts_all).all(axis=1)
    pts_all = pts_all[finite]
    if len(pts_all) < 50:
        raise ValueError(f"点云有效点过少 ({len(pts_all)}): {path.name}")

    inten_all, colors_all, inten_key = _extract_intensity_and_colors(cloud, finite)

    if auto_clean_dock:
        keep_mask, clean_meta = auto_remove_dock_environment(
            pts_all, forward_axis=forward_axis, left_axis=left_axis, target_spec=spec
        )
        pts = pts_all[keep_mask]
        inten = inten_all[keep_mask] if inten_all is not None else None
        colors = colors_all[keep_mask] if colors_all is not None else None
    else:
        clean_meta = {"kept_pct": 100.0, "est_width_m": 0.0, "disabled": True}
        pts, inten, colors = pts_all, inten_all, colors_all

    if inten is not None:
        tex = inten.astype(np.float64)
    elif colors is not None and colors.ndim == 2 and colors.shape[1] >= 3:
        tex = (0.299 * colors[:, 0] + 0.587 * colors[:, 1] + 0.114 * colors[:, 2]).astype(np.float64)
    else:
        tex = np.zeros(len(pts), dtype=np.float64)

    v_fwd, v_left = resolve_sensor_axes(pts, forward_axis, left_axis, width_hint=W)
    f_raw = pts[:, 0] * v_fwd[0] + pts[:, 1] * v_fwd[1]
    l_raw = pts[:, 0] * v_left[0] + pts[:, 1] * v_left[1]
    r_xy = np.hypot(f_raw, l_raw)

    # Step 1: Uniform-grid PCA on nearby hold points to roughly align cross/long hull axes
    near_r = max(6.0, min(32.0, 2.0 * W))
    near_f_max = max(W + 1.5, W * 1.67)
    near = (r_xy < near_r) & (f_raw > -1.0) & (f_raw < near_f_max)
    if int(near.sum()) < 300:
        near = r_xy < max(near_r + 4.0, 22.0)
    z_cut = float(np.percentile(pts[near, 2], 68)) if int(near.sum()) > 100 else float(np.percentile(pts[:, 2], 68))
    hold_m = near & (pts[:, 2] <= z_cut)
    hold_fl = np.column_stack([f_raw[hold_m], l_raw[hold_m]]) if int(hold_m.sum()) >= 200 else np.column_stack([f_raw[near], l_raw[near]])

    pca_cell = 0.40 if not spec["is_compact"] else 0.20
    ix = np.floor(hold_fl[:, 0] / pca_cell).astype(np.int32)
    iy = np.floor(hold_fl[:, 1] / pca_cell).astype(np.int32)
    _, ui = np.unique((ix + 1000).astype(np.int64) * 2000 + (iy + 1000), return_index=True)
    gxy = hold_fl[ui]

    u_cross = np.array([1.0, 0.0], dtype=np.float64)
    u_long = np.array([0.0, 1.0], dtype=np.float64)
    pca_ratio = 1.0
    if len(gxy) >= 25:
        gc = gxy - np.mean(gxy, axis=0)
        vals, vecs = np.linalg.eigh(gc.T @ gc)
        pca_ratio = float(vals[1] / max(vals[0], 1e-6))
        if pca_ratio >= 1.25:
            cand_long = vecs[:, 1]
            cand_cross = np.array([cand_long[1], -cand_long[0]], dtype=np.float64)
            if float(np.dot(cand_cross, np.median(hold_fl, axis=0))) < 0:
                cand_cross = -cand_cross
                cand_long = -cand_long
            if cand_cross[0] >= math.cos(math.radians(72.0)):
                u_cross, u_long = cand_cross, cand_long

    xc = f_raw * u_cross[0] + l_raw * u_cross[1]
    yc = f_raw * u_long[0] + l_raw * u_long[1]
    xc_pca, yc_pca = xc.copy(), yc.copy()
    zc = pts[:, 2]

    R_ax = np.array([
        [v_fwd[0], v_fwd[1], 0.0],
        [v_left[0], v_left[1], 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    R_pca_2d = np.array([
        [u_cross[0], u_cross[1], 0.0],
        [u_long[0], u_long[1], 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    R_raw_to_pca = R_pca_2d @ R_ax

    # Step 2: Safe walkway height (immune to overhead cabins/gantries) + Opposite coaming wall RANSAC
    z_walk, _ = _estimate_safe_z_walk(xc, yc, zc, W, L, is_compact=spec["is_compact"])
    wide_angle = pca_ratio < 1.85
    yaw_fine, x_opp, n_opp_in = _fit_opposite_wall_ransac(
        xc, yc, zc, z_walk, spec, seed=42 + idx, wide_angle=wide_angle
    )
    if n_opp_in >= 35:
        ct, st = math.cos(yaw_fine), math.sin(yaw_fine)
        xc2 = xc * ct - yc * st
        yc2 = xc * st + yc * ct
        xc, yc = xc2, yc2
        R_fine = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        yaw_fine = 0.0
        R_fine = np.eye(3, dtype=np.float64)

    return {
        "order_idx": idx,
        "name": path.name,
        "path": str(path.resolve()),
        "n_raw": len(pts_all),
        "n_clean": len(pts),
        "clean_meta": clean_meta,
        "xc_raw": xc,
        "yc": yc,
        "xc_pca": xc_pca,
        "yc_pca": yc_pca,
        "zc_raw": zc,
        "zc": zc - z_walk,
        "x_opp": x_opp,
        "z_walk": z_walk,
        "n_opp_in": n_opp_in,
        "pca_ratio": round(pca_ratio, 2),
        "yaw_fine_deg": math.degrees(yaw_fine),
        "R_raw_to_pca": R_raw_to_pca,
        "R_fine": R_fine,
        "tex": tex,
        "intensity_clean": inten,
        "colors_clean": colors,
        "intensity_field": inten_key,
    }


def _build_loop_strip(
    pts_c: np.ndarray,
    tex: np.ndarray,
    half_w: float,
    res: float = 0.20,
    flip180: bool = False,
    y_max_lim: float = 42.0,
    hi_z_cut: float = 0.55,
    inten: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    wall_half_w: float | None = None,
) -> dict[str, Any]:
    p = pts_c.copy()
    if flip180:
        p[:, 0] = -p[:, 0]
        p[:, 1] = -p[:, 1]
    nx = max(10, int(round((2.0 * half_w) / res)))
    m = (p[:, 0] >= -half_w) & (p[:, 0] < half_w) & (np.abs(p[:, 1]) < y_max_lim) & (p[:, 2] > -7.5) & (p[:, 2] < 10.5)
    p = p[m]
    tv = tex[m]
    if len(p) < 80:
        return {
            "y_min": -1.0,
            "ny": 10,
            "nx": nx,
            "valid": np.zeros((10, nx), dtype=bool),
            "Z": np.full((10, nx), np.nan),
            "I": np.full((10, nx), np.nan),
            "H": np.zeros((10, nx), dtype=np.float64),
        }

    y_min = float(math.floor(p[:, 1].min() / res) * res)
    y_max = float(math.ceil(p[:, 1].max() / res) * res)
    ny = int(round((y_max - y_min) / res)) + 1

    ix = np.clip(np.floor((p[:, 0] + half_w) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((p[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
    flat = iy * nx + ix

    cnt = np.bincount(flat, minlength=ny * nx).reshape(ny, nx)
    sz = np.bincount(flat, weights=p[:, 2], minlength=ny * nx).reshape(ny, nx)
    si = np.bincount(flat, weights=np.log1p(np.maximum(tv, 0.0)), minlength=ny * nx).reshape(ny, nx)
    hi = np.bincount(flat[p[:, 2] > hi_z_cut], minlength=ny * nx).reshape(ny, nx)

    valid = cnt >= 2
    Z = np.where(valid, sz / np.maximum(cnt, 1), np.nan)
    I = np.where(valid, si / np.maximum(cnt, 1), np.nan)
    w_hw = float(wall_half_w) if wall_half_w is not None else max(1.0, half_w - 0.5)
    wall_tex = _build_wall_elevation_texture(
        pts_c, inten, colors, half_w=w_hw, flip180=flip180, wres=0.10, y_max_lim=y_max_lim
    )
    return {
        "y_min": y_min,
        "ny": ny,
        "nx": nx,
        "valid": valid,
        "Z": Z,
        "I": I,
        "H": (hi >= 3).astype(np.float64),
        "wall_tex": wall_tex,
    }


def _match_loop_strips(
    sa: dict[str, Any],
    sb: dict[str, Any],
    res: float = 0.20,
    dy_min: float = -26.0,
    dy_max: float = 26.0,
    min_abs_dy: float = 0.0,
    dx_refine_range: float = 0.80,
    min_ov_cells: int = 110,
    ov_cap_cells: int = 350,
    min_slice_cells: int = 8,
    z_conf_cut: float = 0.85,
    nms_dy: float = 1.4,
) -> dict[str, Any] | None:
    """Overlap-normalized 1D+dx strip matcher immune to periodic-hopper collapse.

    Returns best match dict where shifting sb by (+dx, +dy, +dz) aligns sb onto sa.
    """
    va, Za, Ia, Ha = sa["valid"], sa["Z"], sa["I"], sa["H"]
    vb, Zb, Ib, Hb = sb["valid"], sb["Z"], sb["I"], sb["H"]
    nya, nyb, nx = sa["ny"], sb["ny"], sa["nx"]
    wtex = _eval_wall_texture_1d(
        sa.get("wall_tex"), sb.get("wall_tex"), dy_min=dy_min, dy_max=dy_max, min_abs_dy=min_abs_dy
    )
    w_tex_wt = float(wtex["weight"]) if wtex is not None else 0.0
    w_tex_fn = wtex["lookup"] if wtex is not None else None

    def _eval_shift(dx: float, dy: float) -> dict[str, Any] | None:
        sy = int(round((sb["y_min"] + dy - sa["y_min"]) / res))
        ia0, ia1 = max(0, sy), min(nya, nyb + sy)
        if ia1 - ia0 < min_slice_cells:
            return None
        ib0, ib1 = ia0 - sy, ia1 - sy
        sx = int(round(dx / res))
        xa0, xa1 = max(0, sx), min(nx, nx + sx)
        if xa1 - xa0 < min_slice_cells:
            return None
        xb0, xb1 = xa0 - sx, xa1 - sx

        ov = va[ia0:ia1, xa0:xa1] & vb[ib0:ib1, xb0:xb1]
        nov = int(ov.sum())
        if nov < min_ov_cells:
            return None

        za = Za[ia0:ia1, xa0:xa1][ov]
        zb = Zb[ib0:ib1, xb0:xb1][ov]
        ia = Ia[ia0:ia1, xa0:xa1][ov]
        ib = Ib[ib0:ib1, xb0:xb1][ov]

        dz = float(np.median(za - zb))
        z_diff = np.abs((za - zb) - dz)
        z_mae = float(np.mean(z_diff))
        z_conf = float((z_diff > z_conf_cut).mean())

        zac, zbc = za - za.mean(), zb - zb.mean()
        cz = float(np.dot(zac, zbc) / (np.linalg.norm(zac) * np.linalg.norm(zbc) + 1e-6))

        ia_std = float(np.std(ia))
        ib_std = float(np.std(ib))
        if ia_std > 1e-3 and ib_std > 1e-3:
            iac, ibc = ia - ia.mean(), ib - ib.mean()
            ci = float(np.dot(iac, ibc) / (np.linalg.norm(iac) * np.linalg.norm(ibc) + 1e-6))
        else:
            ci = 0.0

        ha = Ha[ia0:ia1, xa0:xa1]
        hb = Hb[ib0:ib1, xb0:xb1]
        h_union = float(((ha > 0) | (hb > 0)).sum())
        h_iou = float(((ha > 0) & (hb > 0)).sum()) / h_union if h_union > 15 else 0.0

        # Overlap-normalized quality: caps area bonus once nov >= ov_cap_cells
        # so smaller shift (more identical hoppers overlapping) does NOT beat the true shift!
        w_ov = min(1.0, math.sqrt(nov / float(ov_cap_cells)))
        w_ncc = w_tex_fn(dy) if w_tex_fn is not None else 0.0
        sc = w_ov * (0.40 * cz + 0.50 * ci - 0.80 * z_mae - 1.50 * z_conf) + 0.30 * h_iou + w_tex_wt * w_ncc
        return {
            "dx": float(dx),
            "dy": float(dy),
            "dz": dz,
            "nov": nov,
            "cz": cz,
            "ci": ci,
            "w_ncc": w_ncc,
            "z_mae": z_mae,
            "z_conf": z_conf,
            "h_iou": h_iou,
            "score": sc,
        }

    # Coarse 1D scan along dy at dx in {-coarse_dx, 0.0, +coarse_dx}
    coarse_dx = min(0.40, dx_refine_range * 0.5)
    coarse_hits: list[dict[str, Any]] = []
    dys = np.arange(dy_min, dy_max + 1e-6, res)
    for dy in dys:
        if abs(float(dy)) < min_abs_dy:
            continue
        best_dx = None
        for dx0 in (0.0, -coarse_dx, coarse_dx):
            r = _eval_shift(dx0, float(dy))
            if r is not None and (best_dx is None or r["score"] > best_dx["score"]):
                best_dx = r
        if best_dx is not None:
            coarse_hits.append(best_dx)

    if not coarse_hits:
        return None
    coarse_hits.sort(key=lambda x: x["score"], reverse=True)

    # Non-maximum suppression to retain top-5 distinct peaks, then refine dx/dy
    peaks: list[dict[str, Any]] = []
    for h in coarse_hits:
        if all(abs(h["dy"] - pk["dy"]) >= nms_dy for pk in peaks):
            peaks.append(h)
            if len(peaks) >= 5:
                break
    # Ensure high-confidence inner-wall texture peak is always refined (locks featureless flat-walled barges!)
    if wtex is not None and all(abs(wtex["best_dy"] - pk["dy"]) >= res for pk in peaks):
        r_wt = _eval_shift(0.0, float(wtex["best_dy"]))
        if r_wt is not None:
            peaks.append(r_wt)

    best_refined = peaks[0]
    for pk in peaks:
        for dx in np.arange(-dx_refine_range, dx_refine_range + 1e-6, res):
            for ddy in (-res, 0.0, res):
                dy_cand = pk["dy"] + ddy
                if dy_cand < dy_min - 1e-6 or dy_cand > dy_max + 1e-6 or abs(dy_cand) < min_abs_dy:
                    continue
                r = _eval_shift(float(dx), float(dy_cand))
                if r is not None and r["score"] > best_refined["score"]:
                    best_refined = r
    return best_refined


def run_loop_order_multiview_registration(
    scan_paths: list[Path],
    stage: str,
    output_path: Path,
    report_img_path: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    target_spec: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Sequential clockwise/counterclockwise loop-order multi-station 4-DOF + Bounded Tilt engine.

    Designed for ordered walk-around scans (works for V-bottom barges, flat-bottom barges,
    compact vessels/trucks, short-range pan-tilt and long-range scanners). Prevents periodic-hopper collapse.
    """
    t0 = time.perf_counter()
    spec = normalize_target_spec(target_spec)
    spec = _resolve_auto_fleet_spec(scan_paths, spec, forward_axis, left_axis, log_fn=log_fn)
    n = len(scan_paths)
    stage_cn = "装沙前" if stage == "before" else "装沙后"
    res = spec["strip_res"]
    tilt_str = f"±{max_tilt_deg:.1f}°(带自动回退)" if enable_tilt_polish else "关闭"
    log_fn(
        f"[{stage_cn} 绕圈顺序约束多站配准] 共 {n} 站 | 规格={spec['preset']} (宽≈{spec['width_m']}m × 长≈{spec['length_m']}m) | "
        f"舱壁搜索=[{spec['opp_min']:.1f},{spec['opp_max']:.1f}]m | 朝向={forward_axis}/{left_axis} | 去码头={auto_clean_dock} | 微倾角精修={tilt_str}"
    )

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        scans: list[dict[str, Any]] = []
        for idx, p in enumerate(scan_paths):
            sc = _canonicalize_station_hull(
                p,
                idx,
                stage_dir,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                target_spec=spec,
            )
            scans.append(sc)
            cm = sc["clean_meta"]
            log_fn(
                f"  [加载&摆正 #{idx+1}/{n}] {p.name} | {sc['n_raw']:,} -> {sc['n_clean']:,} 点 ({cm.get('kept_pct', 100.0)}%) | "
                f"走道Z={sc['z_walk']:.2f}m | 对侧舱壁距 {sc['x_opp']:.2f}m (内点 {sc['n_opp_in']}) | 精校偏航 {sc['yaw_fine_deg']:+.2f}°"
            )

        # Fleet-level z_walk consistency guard: rescue any station whose z_walk drifted (e.g. near wheelhouse/A-frame)
        med_z_walk = float(np.median([sc["z_walk"] for sc in scans]))
        med_inliers = float(np.median([sc["n_opp_in"] for sc in scans]))
        for sc in scans:
            if abs(sc["z_walk"] - med_z_walk) > 0.45 or (sc["n_opp_in"] < 150 and med_inliers > 800):
                yf2, xo2, nin2 = _fit_opposite_wall_ransac(
                    sc["xc_pca"], sc["yc_pca"], sc["zc_raw"], med_z_walk, spec,
                    seed=142 + sc["order_idx"], wide_angle=True,
                )
                if nin2 > sc["n_opp_in"] or abs(sc["z_walk"] - med_z_walk) > 0.45:
                    sc["z_walk"] = med_z_walk
                    sc["zc"] = sc["zc_raw"] - med_z_walk
                    if nin2 >= 35:
                        ct2, st2 = math.cos(yf2), math.sin(yf2)
                        sc["xc_raw"] = sc["xc_pca"] * ct2 - sc["yc_pca"] * st2
                        sc["yc"] = sc["xc_pca"] * st2 + sc["yc_pca"] * ct2
                        sc["x_opp"] = xo2
                        sc["n_opp_in"] = nin2
                        sc["yaw_fine_deg"] = math.degrees(yf2)
                        sc["R_fine"] = np.array([[ct2, -st2, 0.0], [st2, ct2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    log_fn(
                        f"  [走道Z稳健修正 #{sc['order_idx']+1}] 检测到异常 z_walk，改用全船中位 {med_z_walk:.2f}m 重提对侧直墙 "
                        f"-> 距 {sc['x_opp']:.2f}m, 偏航 {sc['yaw_fine_deg']:+.2f}°, 内点 {sc['n_opp_in']}"
                    )

        good_opps = [sc["x_opp"] for sc in scans if sc["n_opp_in"] >= 100]
        med_opp = float(np.median(good_opps)) if good_opps else float(np.median([sc["x_opp"] for sc in scans]))
        half_w = 0.5 * med_opp
        strip_hw = half_w + spec["strip_pad"]
        opp_tol = spec["opp_outlier_tol"]

        st_0, st_180 = [], []
        for sc in scans:
            if abs(sc["x_opp"] - med_opp) <= opp_tol and sc["n_opp_in"] >= 80:
                xo_use = sc["x_opp"]
                xc_use, yc_use = sc["xc_raw"], sc["yc"]
                R_can = sc["R_fine"] @ sc["R_raw_to_pca"]
            else:
                xo_use = med_opp
                xc_use, yc_use = sc["xc_pca"], sc["yc_pca"]
                R_can = sc["R_raw_to_pca"]
                log_fn(
                    f"  [舱壁稳健回退 #{sc['order_idx']+1}] 对侧距 {sc['x_opp']:.2f}m 偏离船宽中位 {med_opp:.2f}m，"
                    f"已回退至稳定 PCA 船轴"
                )
            sc["xo_use"] = xo_use
            T_raw_to_can = np.eye(4, dtype=np.float64)
            T_raw_to_can[:3, :3] = R_can
            T_raw_to_can[:3, 3] = [-xo_use + half_w, 0.0, -sc["z_walk"]]
            sc["T_raw_to_can"] = T_raw_to_can

            x_centered = xc_use - xo_use + half_w
            pts_c = np.column_stack([x_centered, yc_use, sc["zc"]]).astype(np.float32)
            sc["pts_c"] = pts_c
            st_0.append(
                _build_loop_strip(
                    pts_c, sc["tex"], half_w=strip_hw, res=res, flip180=False,
                    y_max_lim=spec["strip_y_max"], hi_z_cut=spec["hi_z_cut_strip"],
                    inten=sc["intensity_clean"], colors=sc["colors_clean"], wall_half_w=half_w,
                )
            )
            st_180.append(
                _build_loop_strip(
                    pts_c, sc["tex"], half_w=strip_hw, res=res, flip180=True,
                    y_max_lim=spec["strip_y_max"], hi_z_cut=spec["hi_z_cut_strip"],
                    inten=sc["intensity_clean"], colors=sc["colors_clean"], wall_half_w=half_w,
                )
            )
            for k_del in ("xc_raw", "yc", "xc_pca", "yc_pca", "zc_raw", "zc", "tex"):
                sc.pop(k_del, None)

        match_kw = {
            "res": res,
            "dx_refine_range": spec["dx_refine_range"],
            "min_ov_cells": spec["min_ov_cells"],
            "ov_cap_cells": spec["ov_cap_cells"],
            "min_slice_cells": spec["min_slice_cells"],
            "z_conf_cut": spec["z_conf_cut_strip"],
            "nms_dy": spec["nms_dy"],
        }
        dy_max_same = spec["dy_max_same"]
        dy_max_flip = spec["dy_max_flip"]
        min_abs_dy = spec["min_abs_dy"]

        # Stage 2: Global Optimal Loop-Order Partitioning (Eliminates Greedy walk_dir Lock-In)
        def _lmatch(sa: dict[str, Any], sb: dict[str, Any], dy_min: float, dy_max: float, min_abs_dy: float = 0.0) -> dict[str, Any] | None:
            return _match_loop_strips(sa, sb, dy_min=dy_min, dy_max=dy_max, min_abs_dy=min_abs_dy, **match_kw)

        side, d0, step_matches, n_turnarounds = _solve_global_loop_order(
            st_0=st_0,
            st_180=st_180,
            match_fn=_lmatch,
            dy_max_same=dy_max_same,
            dy_max_flip=dy_max_flip,
            min_abs_dy=min_abs_dy,
            length_m=spec["length_m"],
        )
        log_fn(
            f"  [全局绕圈求解] 识别换舷次数={n_turnarounds} | 首侧推进方向={'+' if d0 > 0 else '-'} | "
            f"侧舷序列={['P' if s == 0 else 'S' for s in side]}"
        )

        poses_init = [(0.0, 0.0, 0.0)]
        raw_edges: list[tuple[int, int, float, float, float, float, bool]] = []
        weak_seq_steps: list[int] = []
        turn_cnt = 0
        for i in range(n - 1):
            r = step_matches[i]
            eff_dir = d0 if side[i] == 0 else -d0
            if side[i] != side[i + 1]:
                turn_cnt += 1
                tag = f"自动识别 180° 对侧掉头(#{turn_cnt})"
            else:
                tag = f"同侧单向推进({'+' if eff_dir > 0 else '-'})"

            is_weak = (
                r is None
                or float(r["score"]) < 0.12
                or float(r.get("z_mae", 0.0)) > 0.42
                or float(r.get("z_conf", 0.0)) > 0.28
            )
            if r is None:
                step_fb = max(2.0, min(10.0, 0.20 * spec["length_m"])) * eff_dir
                r = {"dx": 0.0, "dy": step_fb, "dz": 0.0, "nov": 0, "cz": 0.0, "ci": 0.0, "z_mae": 0.5, "z_conf": 0.0, "score": 0.05}
                tag = "低重叠顺序兜底"
            elif is_weak:
                tag += " [低置信待桥接]"

            px, py, pz = poses_init[-1]
            poses_init.append((px + r["dx"], py + r["dy"], pz + r["dz"]))
            edge_w = max(0.25, float(r["score"])) if not is_weak else 0.06
            raw_edges.append((i, i + 1, r["dx"], r["dy"], r["dz"], edge_w, True))
            if is_weak:
                weak_seq_steps.append(i)
            log_fn(
                f"  [顺序 #{i+1}->#{i+2}] {tag} | dy={r['dy']:+.2f}m, dx={r['dx']:+.2f}m, dz={r['dz']*100:+.1f}cm "
                f"| cZ={r['cz']:+.2f}, cI={r['ci']:+.2f}, mae={r['z_mae']*100:.1f}cm, sc={r['score']:.3f}"
            )

        # Skip-1 bridging across any weak sequential step
        bridged_pairs: set[tuple[int, int]] = set()
        for wi in weak_seq_steps:
            for (u, v) in ((wi, wi + 2), (wi - 1, wi + 1)):
                if 0 <= u < v < n and (u, v) not in bridged_pairs:
                    st_u = st_0[u] if side[u] == 0 else st_180[u]
                    st_v = st_0[v] if side[v] == 0 else st_180[v]
                    r_br = _match_loop_strips(
                        st_u, st_v,
                        dy_min=-dy_max_same, dy_max=dy_max_same,
                        min_abs_dy=(min_abs_dy if side[u] == side[v] else 0.0),
                        **match_kw,
                    )
                    if r_br is not None and r_br["score"] > 0.25 and r_br["z_conf"] < 0.16:
                        raw_edges.append((u, v, r_br["dx"], r_br["dy"], r_br["dz"], max(0.30, r_br["score"]), False))
                        bridged_pairs.add((u, v))
                        log_fn(
                            f"  [弱边跨站搭桥 #{u+1}<->#{v+1}] dy={r_br['dy']:+.2f}m, dx={r_br['dx']:+.2f}m, "
                            f"mae={r_br['z_mae']*100:.1f}cm, sc={r_br['score']:.3f}"
                        )

        # Stage 3: Cross-Hull & Non-Adjacent Loop-Closure Discovery
        n_loops = 0
        loop_max_est = max(7.0, min(42.0, 0.52 * spec["length_m"]))
        loop_win_close = max(4.0, min(22.0, 0.32 * spec["length_m"]))
        loop_win_mid = max(3.5, min(16.0, 0.22 * spec["length_m"]))
        loop_min_ov = 180 if not spec["is_compact"] else 120
        for i in range(n):
            for j in range(i + 2, n):
                if (i, j) in bridged_pairs:
                    continue
                dy_est = poses_init[j][1] - poses_init[i][1]
                # Allow full search on first-to-last loop pair if opposite sides, else generous window
                is_closing_pair = (i == 0 and j == n - 1 and side[i] != side[j])
                if not is_closing_pair and abs(dy_est) > loop_max_est:
                    continue
                st_i = st_0[i] if side[i] == 0 else st_180[i]
                st_j = st_0[j] if side[j] == 0 else st_180[j]
                if is_closing_pair:
                    d_lo = max(-dy_max_flip, dy_est - loop_win_close)
                    d_hi = min(dy_max_flip, dy_est + loop_win_close)
                else:
                    d_lo = max(-dy_max_flip, dy_est - loop_win_mid)
                    d_hi = min(dy_max_flip, dy_est + loop_win_mid)
                min_abs = min_abs_dy if side[i] == side[j] else 0.0
                r = _match_loop_strips(st_i, st_j, dy_min=d_lo, dy_max=d_hi, min_abs_dy=min_abs, **match_kw)
                if r is not None and r["score"] > 0.28 and r["nov"] >= loop_min_ov and r["z_conf"] < 0.14:
                    raw_edges.append((i, j, r["dx"], r["dy"], r["dz"], max(0.25, r["score"]), False))
                    n_loops += 1
                    tag_lp = "跨舱闭环" if side[i] != side[j] else "同侧跳站闭环"
                    log_fn(
                        f"  [{tag_lp} #{i+1}<->#{j+1}] dy={r['dy']:+.2f}m (初值 {dy_est:+.2f}m), "
                        f"dx={r['dx']:+.2f}m, ov={r['nov']*res*res:.1f}m², mae={r['z_mae']*100:.1f}cm, sc={r['score']:.3f}"
                    )

        # Coarse 3-DOF Loop PGO (snaps any minor sequential drift to cross-hull closures)
        x0_3d = np.array(poses_init[1:], dtype=np.float64).ravel()

        def _pgo3_res(v: np.ndarray) -> np.ndarray:
            P = np.zeros((n, 3), dtype=np.float64)
            P[1:] = v.reshape(n - 1, 3)
            out = []
            for (i, j, dx, dy, dz, w, _is_seq) in raw_edges:
                sw = math.sqrt(max(w, 0.2))
                out.extend([sw * ((P[j, 0] - P[i, 0]) - dx), sw * ((P[j, 1] - P[i, 1]) - dy), sw * ((P[j, 2] - P[i, 2]) - dz)])
            return np.array(out, dtype=np.float64)

        sol3 = least_squares(_pgo3_res, x0_3d, loss="huber", f_scale=0.30, max_nfev=250)
        P_opt = np.zeros((n, 3), dtype=np.float64)
        P_opt[1:] = sol3.x.reshape(n - 1, 3)

        # Stage 4: Multi-Scale 4-DOF Huber Point-to-Plane ICP on Every Edge + Robust 4-DOF PGO
        icp_v15: list[tuple[np.ndarray, np.ndarray, cKDTree]] = []
        icp_v08: list[tuple[np.ndarray, np.ndarray, cKDTree]] = []
        for k, sc in enumerate(scans):
            p = sc["pts_c"].astype(np.float64)
            if side[k] == 1:
                p[:, 0] = -p[:, 0]
                p[:, 1] = -p[:, 1]
            r_xy = np.hypot(p[:, 0], p[:, 1])
            pc15 = o3d.geometry.PointCloud()
            pc15.points = o3d.utility.Vector3dVector(p[r_xy <= 36.0])
            pc15 = pc15.voxel_down_sample(0.15)
            pc15.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.60, max_nn=30))
            pts15 = np.asarray(pc15.points, dtype=np.float64)
            nrm15 = np.asarray(pc15.normals, dtype=np.float64)
            icp_v15.append((pts15, nrm15, cKDTree(pts15)))

            pc08 = o3d.geometry.PointCloud()
            pc08.points = o3d.utility.Vector3dVector(p[r_xy <= 24.0])
            pc08 = pc08.voxel_down_sample(0.08)
            pc08.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))
            pts08 = np.asarray(pc08.points, dtype=np.float64)
            nrm08 = np.asarray(pc08.normals, dtype=np.float64)
            icp_v08.append((pts08, nrm08, cKDTree(pts08)))

        refined_edges: list[dict[str, Any]] = []
        for (i, j, dx, dy, dz, w, is_seq) in raw_edges:
            # T_i_to_j maps station i local points into station j local frame: p_j = p_i - (dx, dy, dz)
            T_ij_init = make_T_4dof(-dx, -dy, -dz, 0.0)
            p15_i, _, _ = icp_v15[i]
            p15_j, n15_j, t15_j = icp_v15[j]
            p08_i, _, _ = icp_v08[i]
            p08_j, n08_j, t08_j = icp_v08[j]

            T_ref, _, _ = icp_4dof_point_to_plane(p15_i, p15_j, n15_j, t15_j, T_ij_init, 0.75, 20, 0.18)
            T_ref, _, _ = icp_4dof_point_to_plane(p15_i, p15_j, n15_j, t15_j, T_ref, 0.35, 20, 0.10)
            T_ref, fit08, _ = icp_4dof_point_to_plane(p08_i, p08_j, n08_j, t08_j, T_ref, 0.22, 20, 0.06)

            # Anti-slip guard: prevent ICP from hopping onto an adjacent periodic hopper!
            rx, ry, rz, ryaw = decompose_4dof(np.linalg.inv(T_ij_init) @ T_ref)
            if abs(rx) < spec["rx_guard"] and abs(ry) < spec["ry_guard"] and abs(rz) < 0.6 and abs(math.degrees(ryaw)) < 14.0:
                T_use = T_ref
            else:
                T_use = T_ij_init
            refined_edges.append({
                "i": i,
                "j": j,
                "T": T_use,
                "fit_bi": max(0.35, w, fit08),
                "score": w,
                "is_seq": is_seq,
            })

        def _run_pgo4(edge_subset: list[dict[str, Any]], init_poses: list[np.ndarray]) -> list[np.ndarray]:
            x0 = np.array([val for k in range(1, n) for val in decompose_4dof(init_poses[k])], dtype=np.float64)

            def _res4(vec: np.ndarray) -> np.ndarray:
                P4 = [np.eye(4, dtype=np.float64)] + [
                    make_T_4dof(vec[o], vec[o + 1], vec[o + 2], vec[o + 3]) for o in range(0, len(vec), 4)
                ]
                out = []
                for e in edge_subset:
                    we = e["fit_bi"]
                    ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(P4[e["j"]]) @ P4[e["i"]])
                    out.extend([ex * we, ey * we, ez * we, eyaw * 12.0 * we])
                return np.array(out, dtype=np.float64)

            sol = least_squares(_res4, x0, loss="huber", f_scale=0.14, max_nfev=250)
            return [np.eye(4, dtype=np.float64)] + [
                make_T_4dof(sol.x[o], sol.x[o + 1], sol.x[o + 2], sol.x[o + 3]) for o in range(0, len(sol.x), 4)
            ]

        init_4d = [make_T_4dof(P_opt[k, 0], P_opt[k, 1], P_opt[k, 2], 0.0) for k in range(n)]
        poses_4d = _run_pgo4(refined_edges, init_4d)

        # Pass 2: Reject clear outlier edges (>0.55m non-seq, or >1.2m seq if graph stays connected) and re-solve
        inlier_edges: list[dict[str, Any]] = []
        seq_outliers: list[dict[str, Any]] = []
        for e in refined_edges:
            ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(poses_4d[e["j"]]) @ poses_4d[e["i"]])
            err_xy = math.hypot(ex, ey)
            err_yaw = abs(math.degrees(eyaw))
            if err_xy < 0.55 and abs(ez) < 0.35 and err_yaw < 3.5:
                e["used_in_pgo"] = True
                inlier_edges.append(e)
            elif e["is_seq"] and err_xy < 1.2:
                e["used_in_pgo"] = True
                inlier_edges.append(e)
            elif e["is_seq"]:
                e["used_in_pgo"] = False
                seq_outliers.append(e)
            else:
                e["used_in_pgo"] = False

        # Ensure pose graph remains connected (restore any seq outlier if needed for connectivity)
        def _is_connected(elist: list[dict[str, Any]]) -> bool:
            adj_c: dict[int, list[int]] = {k: [] for k in range(n)}
            for oe in elist:
                adj_c[oe["i"]].append(oe["j"])
                adj_c[oe["j"]].append(oe["i"])
            seen_c = {0}
            stk = [0]
            while stk:
                cur = stk.pop()
                for nb in adj_c[cur]:
                    if nb not in seen_c:
                        seen_c.add(nb)
                        stk.append(nb)
            return len(seen_c) == n

        if seq_outliers and not _is_connected(inlier_edges):
            for e in seq_outliers:
                e["used_in_pgo"] = True
                inlier_edges.append(e)

        if len(inlier_edges) < len(refined_edges) and len(inlier_edges) >= n - 1:
            poses_4d = _run_pgo4(inlier_edges, poses_4d)

        # Bridge (2-edge-connectivity) detection on inlier graph
        bridge_indices: set[int] = set()
        if n >= 3 and len(inlier_edges) >= n - 1:
            for drop_idx in range(len(inlier_edges)):
                adj: dict[int, list[int]] = {k: [] for k in range(n)}
                for k_idx, oe in enumerate(inlier_edges):
                    if k_idx == drop_idx:
                        continue
                    adj[oe["i"]].append(oe["j"])
                    adj[oe["j"]].append(oe["i"])
                seen = {0}
                stack = [0]
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
                if len(seen) < n:
                    bridge_indices.add(drop_idx)
        n_bridges = len(bridge_indices)

        errs_xy, errs_yaw = [], []
        for idx_e, e in enumerate(inlier_edges):
            ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(poses_4d[e["j"]]) @ poses_4d[e["i"]])
            e["final_err_xy"] = math.hypot(ex, ey)
            e["final_err_yaw_deg"] = abs(math.degrees(eyaw))
            if idx_e not in bridge_indices:
                errs_xy.append(e["final_err_xy"])
                errs_yaw.append(e["final_err_yaw_deg"])
        if not errs_xy:
            errs_xy = [e["final_err_xy"] for e in inlier_edges]
            errs_yaw = [e["final_err_yaw_deg"] for e in inlier_edges]

        mean_loop_xy_cm = float(np.mean(errs_xy) * 100.0) if errs_xy else 999.0
        max_loop_xy_cm = float(np.max(errs_xy) * 100.0) if errs_xy else 999.0
        mean_loop_yaw = float(np.mean(errs_yaw)) if errs_yaw else 99.0

        eval_clouds_l = [(p15, n15) for (p15, n15, _) in icp_v15]
        q_4d = _eval_multiview_quality(eval_clouds_l, poses_4d)
        med_inter_cm = float(q_4d["med_inter_cm"])
        max_hconf = float(q_4d["max_hconf_pct"]) / 100.0

        # Compute actual physical camera positions in world frame
        cam_xy_3d = []
        for k, sc in enumerate(scans):
            cam_local = np.array([-sc["xo_use"] + half_w, 0.0, 0.0], dtype=np.float64)
            if side[k] == 1:
                cam_local[0] = -cam_local[0]
            cam_w = transform_pts(cam_local.reshape(1, 3), poses_4d[k])[0]
            cam_xy_3d.append(cam_w[:2])
        min_sep = min(
            (float(np.linalg.norm(cam_xy_3d[i] - cam_xy_3d[j])) for i in range(n) for j in range(i + 1, n)),
            default=0.0,
        )

        used_loops = sum(1 for e in inlier_edges if not e["is_seq"])
        log_fn(
            f"  [绕圈全局平差 PGO] 有效边 {len(inlier_edges)}/{len(refined_edges)}（含 {used_loops} 条闭环边，无闭环桥接边 {n_bridges}）| "
            f"平均闭环 XY={mean_loop_xy_cm:.2f}cm (最大 {max_loop_xy_cm:.2f}cm) | 偏航={mean_loop_yaw:.3f}° | "
            f"站间中位={med_inter_cm:.2f}cm | 最大高程冲突={max_hconf*100:.1f}% | 最近站距={min_sep:.1f}m"
        )

        # Stage 5: Bounded Damped 6-DOF Micro-Tilt Polish with 3-Metric Automatic Fallback Protection
        tilt_info: dict[str, Any] = {"enabled": bool(enable_tilt_polish), "accepted": False, "rolled_back": False}
        if enable_tilt_polish and n >= 2:
            if max_hconf > 0.42 or mean_loop_xy_cm > 35.0:
                tilt_info["rollback_reason"] = "4-DOF 拓扑质检严重异常，跳过微倾角精修"
                log_fn("  [微倾角精修 · 跳过] 4-DOF 存在严重高程冲突或闭环异常，保留 4-DOF 供人工核查")
            else:
                poses_4d, tilt_info = polish_multiview_bounded_tilt(
                    eval_clouds=eval_clouds_l,
                    poses_4dof=poses_4d,
                    max_tilt_deg=max_tilt_deg,
                    log_fn=log_fn,
                )
                if tilt_info.get("accepted"):
                    med_inter_cm = float(tilt_info["after_candidate"]["med_inter_cm"])
                    max_hconf = float(tilt_info["after_candidate"]["max_hconf_pct"]) / 100.0

        # Final QC evaluation
        xy_limit = 18.0 if stage == "after" else 14.0
        min_sep_lim = spec["min_sep_m"]
        qc_warnings: list[str] = []
        if n_bridges > 0 and n >= 4:
            qc_warnings.append(
                f"检测到 {n_bridges} 条无闭环桥接边（部分站点未形成跨舱/跳站闭环），建议核查配准图！"
            )
        if max_hconf > 0.15:
            qc_warnings.append(
                f"检测到站点间存在明显高程冲突（最大冲突率 {max_hconf*100:.1f}%），请核查配准图！"
            )
        if mean_loop_xy_cm >= xy_limit:
            qc_warnings.append(f"闭环 XY 误差偏大（{mean_loop_xy_cm:.2f}cm >= {xy_limit:.0f}cm）")
        if min_sep < min_sep_lim:
            qc_warnings.append(f"最近两站距离过近（{min_sep:.1f}m < {min_sep_lim:.1f}m），可能存在重复站或折叠")

        qc_passed = (
            (mean_loop_xy_cm < xy_limit)
            and (mean_loop_yaw < 1.2)
            and (min_sep >= min_sep_lim)
            and (n_bridges == 0 or n < 4)
            and (max_hconf <= 0.15)
        )
        log_fn(
            f"  [最终质检] 站间中位={med_inter_cm:.2f}cm | 最大高程冲突={max_hconf*100:.1f}% | "
            f"最近站距={min_sep:.1f}m | 质检={'通过' if qc_passed else '⚠️ 建议复核图'}"
        )
        for w_msg in qc_warnings:
            log_fn(f"  [⚠️ 质检告警] {w_msg}")

        pts_out, int_out, col_out, vis_parts, cam_xy, raw_to_world_poses = [], [], [], [], [], []
        rng_v = np.random.default_rng(42)
        T_flip180 = make_T_4dof(0.0, 0.0, 0.0, math.pi)
        for k, sc in enumerate(scans):
            p = sc["pts_c"].astype(np.float64)
            cam_local = np.array([-sc["xo_use"] + half_w, 0.0, 0.0], dtype=np.float64)
            T_side = T_flip180 if side[k] == 1 else np.eye(4, dtype=np.float64)
            if side[k] == 1:
                p[:, 0] = -p[:, 0]
                p[:, 1] = -p[:, 1]
                cam_local[0] = -cam_local[0]
            raw_to_world_poses.append(poses_4d[k] @ T_side @ sc["T_raw_to_can"])
            p_w = transform_pts(p, poses_4d[k])
            pts_out.append(p_w)
            int_out.append(sc["intensity_clean"])
            col_out.append(sc["colors_clean"])
            vi = rng_v.choice(len(p_w), min(len(p_w), 55000), replace=False)
            vis_parts.append(p_w[vi])
            cam_w = transform_pts(cam_local.reshape(1, 3), poses_4d[k])[0]
            cam_xy.append((float(cam_w[0]), float(cam_w[1])))

        n_exported = _export_merged_stations(pts_out, int_out, col_out, output_path, stage_dir, export_voxel=export_voxel)
        polish_tag = (
            f" · 微倾角精修(max {tilt_info.get('max_applied_tilt_deg', 0):.2f}°)"
            if tilt_info.get("accepted")
            else (" · 自动回退4-DOF" if tilt_info.get("rolled_back") else "")
        )
        _save_multiview_report_plot(
            vis_parts,
            [sc["name"] for sc in scans],
            cam_xy,
            f"{stage_cn} 绕圈顺序多站配准（{n} 站 · {used_loops} 闭环 · 闭环 {mean_loop_xy_cm:.1f}cm · 站间中位 {med_inter_cm:.1f}cm{polish_tag}）",
            report_img_path,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"[完成] 写出 {output_path.name}（{n_exported:,} 点），总耗时 {elapsed:.1f}s")
    return {
        "mode": "loop_order_4dof",
        "method": "loop_order_corridor_pgo_bounded_tilt" if tilt_info.get("accepted") else "loop_order_corridor_4dof_pgo",
        "station_count": n,
        "point_count": int(n_exported),
        "used_edges": len(inlier_edges),
        "total_edges": len(refined_edges),
        "loop_edges": used_loops,
        "mean_loop_xy_cm": round(mean_loop_xy_cm, 2),
        "max_loop_xy_cm": round(max_loop_xy_cm, 2),
        "mean_loop_yaw_deg": round(mean_loop_yaw, 3),
        "med_inter_cm": round(med_inter_cm, 2),
        "min_station_sep_m": round(min_sep, 2),
        "bridge_edges": n_bridges,
        "max_height_conflict_pct": round(max_hconf * 100.0, 2),
        "tilt_polish": tilt_info,
        "target_spec": spec,
        "qc_passed": qc_passed,
        "warnings": qc_warnings,
        "elapsed_seconds": round(elapsed, 2),
        "output_pcd": str(output_path),
        "report_png": str(report_img_path),
        "stations": [
            {
                "order": k + 1,
                "name": sc["name"],
                "path": sc["path"],
                "side": "Port" if side[k] == 0 else "Stbd",
                "pose_4x4": poses_4d[k].tolist(),
                "pose_raw_to_world_4x4": raw_to_world_poses[k].tolist(),
            }
            for k, sc in enumerate(scans)
        ],
    }


# ==============================================================================
# 4. Unified Entry Point (Before / After + Auto Single-File Passthrough)
# ==============================================================================

def _probe_median_r90(scan_paths: list[Path]) -> float:
    r90s = []
    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        for p in scan_paths[:min(len(scan_paths), 6)]:
            c = read_tensor_cloud_safe(p, stage_dir)
            pts = c.point.positions.numpy()
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 100:
                r = np.hypot(pts[:, 0], pts[:, 1])
                r = r[r < 35.0]
                if len(r) > 50:
                    r90s.append(float(np.percentile(r, 90)))
    return float(np.median(r90s)) if r90s else 10.0


def register_stage_scans(
    scan_paths: list[Path],
    stage: str,
    output_path: Path,
    report_img_path: Path,
    after_mode: str = "auto",
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    use_parallel: bool = True,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    loop_order_constraint: bool = True,
    target_spec: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Unified multi/single-station registration entry for both 'before' and 'after'."""
    if not scan_paths:
        raise ValueError("未提供任何 PCD 点云文件")
    spec = normalize_target_spec(target_spec)

    # Default: single point cloud skips multi-station registration, while applying auto hull crop & voxel downsample!
    if len(scan_paths) == 1:
        rep = run_single_file_passthrough(
            scan_paths[0],
            stage,
            output_path,
            report_img_path,
            log_fn=log_fn,
            auto_clean_dock=auto_clean_dock,
            export_voxel=export_voxel,
        )
        rep["target_spec"] = spec
        return rep

    spec = _resolve_auto_fleet_spec(scan_paths, spec, forward_axis, left_axis, log_fn=log_fn)

    if stage == "before":
        if loop_order_constraint:
            return run_loop_order_multiview_registration(
                scan_paths=scan_paths,
                stage="before",
                output_path=output_path,
                report_img_path=report_img_path,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                export_voxel=export_voxel,
                enable_tilt_polish=enable_tilt_polish,
                max_tilt_deg=max_tilt_deg,
                target_spec=spec,
                log_fn=log_fn,
            )
        return run_4dof_multiview_registration(
            scan_paths=scan_paths,
            stage="before",
            output_path=output_path,
            report_img_path=report_img_path,
            auto_clean_dock=auto_clean_dock,
            forward_axis=forward_axis,
            left_axis=left_axis,
            export_voxel=export_voxel,
            use_parallel=use_parallel,
            enable_tilt_polish=enable_tilt_polish,
            max_tilt_deg=max_tilt_deg,
            target_spec=spec,
            log_fn=log_fn,
        )

    # stage == "after"
    chosen = after_mode
    if chosen == "auto":
        med_r90 = _probe_median_r90(scan_paths)
        r90_cut = spec["short_r90_cut"]
        if med_r90 < r90_cut:
            chosen = "corridor_loop"
            log_fn(
                f"[自动模式判定] 检测到单站中位视距 R90={med_r90:.1f}m (<{r90_cut:.1f}m，典型湿沙积水短距场景) "
                f"-> 自动启用「走廊锁维双侧闭环配准」"
            )
        elif loop_order_constraint:
            chosen = "loop_order"
            log_fn(
                f"[自动模式判定] 检测到单站中位视距 R90={med_r90:.1f}m (>={r90_cut:.1f}m) 且已启用绕圈顺序约束 "
                f"-> 自动启用「绕圈顺序多站配准」"
            )
        else:
            chosen = "4dof_general"
            log_fn(
                f"[自动模式判定] 检测到单站中位视距 R90={med_r90:.1f}m (>={r90_cut:.1f}m，长距可见端墙) "
                f"-> 自动启用「通用 4-DOF 全自动配准」"
            )

    if chosen == "corridor_loop":
        return run_after_corridor_loop_registration(
            scan_paths=scan_paths,
            output_path=output_path,
            report_img_path=report_img_path,
            auto_clean_dock=auto_clean_dock,
            forward_axis=forward_axis,
            left_axis=left_axis,
            export_voxel=export_voxel,
            enable_tilt_polish=enable_tilt_polish,
            max_tilt_deg=max_tilt_deg,
            target_spec=spec,
            log_fn=log_fn,
        )
    if chosen == "loop_order" or (chosen == "4dof_general" and loop_order_constraint and after_mode == "auto"):
        return run_loop_order_multiview_registration(
            scan_paths=scan_paths,
            stage="after",
            output_path=output_path,
            report_img_path=report_img_path,
            auto_clean_dock=auto_clean_dock,
            forward_axis=forward_axis,
            left_axis=left_axis,
            export_voxel=export_voxel,
            enable_tilt_polish=enable_tilt_polish,
            max_tilt_deg=max_tilt_deg,
            target_spec=spec,
            log_fn=log_fn,
        )
    return run_4dof_multiview_registration(
        scan_paths=scan_paths,
        stage="after",
        output_path=output_path,
        report_img_path=report_img_path,
        auto_clean_dock=auto_clean_dock,
        forward_axis=forward_axis,
        left_axis=left_axis,
        export_voxel=export_voxel,
        use_parallel=use_parallel,
        enable_tilt_polish=enable_tilt_polish,
        max_tilt_deg=max_tilt_deg,
        target_spec=spec,
        log_fn=log_fn,
    )


# ==============================================================================
# 5. P2 Utilities: Fast Single-Station Precheck & Manual Anchor Rescue PGO
# ==============================================================================

def precheck_station_pcd(
    path: Path,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    target_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fast (~0.4s) single-station quality precheck before running full multi-station registration."""
    spec = normalize_target_spec(target_spec)
    W = spec["width_m"]
    with tempfile.TemporaryDirectory() as td:
        sc = _canonicalize_station_hull(
            path=path,
            idx=0,
            stage_dir=Path(td),
            auto_clean_dock=auto_clean_dock,
            forward_axis=forward_axis,
            left_axis=left_axis,
            target_spec=spec,
        )
        r = np.hypot(sc["xc_pca"], sc["yc_pca"])
        r35 = r[r < 35.0]
        r90 = float(np.percentile(r35, 90)) if len(r35) > 50 else 0.0

    msgs: list[str] = []
    status = "ok"
    if sc["n_clean"] < 50_000:
        status = "warn"
        msgs.append(f"有效点数偏少 ({sc['n_clean']:,})")
    if r90 < 4.0 and not spec["is_compact"]:
        status = "warn"
        msgs.append(f"单站有效视距极短 (R90={r90:.1f}m，可能积水反光严重)")
    if not sc.get("intensity_field"):
        if sc.get("colors_clean") is not None:
            msgs.append("无激光强度字段，已降级使用 RGB 灰度")
        else:
            status = "warn"
            msgs.append("无强度且无颜色字段（平底/湿沙易打滑）")
    if sc["n_opp_in"] < 80:
        status = "warn"
        msgs.append(f"对侧直墙内点少 ({sc['n_opp_in']}，可能斜拍或遮挡)")
    elif abs(sc["x_opp"] - W) > max(1.6, 0.35 * W):
        status = "warn"
        msgs.append(f"对侧壁距 {sc['x_opp']:.2f}m 偏离预设船宽 {W:.1f}m")
    if abs(sc["yaw_fine_deg"]) > 28.0:
        status = "warn"
        msgs.append(f"架站偏航角较大 ({sc['yaw_fine_deg']:+.1f}°)")
    if sc["pca_ratio"] < 1.35:
        msgs.append(f"船角/近正方形视野 (PCA比={sc['pca_ratio']:.2f}，已启用宽角墙拟合)")
    if not msgs:
        msgs.append("各项几何与纹理指标正常")

    return {
        "name": path.name,
        "path": str(path.resolve()),
        "status": status,
        "n_raw": int(sc["n_raw"]),
        "n_clean": int(sc["n_clean"]),
        "kept_pct": float(sc["clean_meta"].get("kept_pct", 100.0)),
        "r90_m": round(r90, 2),
        "intensity_field": sc.get("intensity_field", ""),
        "has_colors": sc.get("colors_clean") is not None,
        "z_walk_m": round(float(sc["z_walk"]), 2),
        "x_opp_m": round(float(sc["x_opp"]), 2),
        "n_opp_in": int(sc["n_opp_in"]),
        "pca_ratio": float(sc["pca_ratio"]),
        "yaw_fine_deg": round(float(sc["yaw_fine_deg"]), 2),
        "messages": msgs,
    }


def _solve_4dof_from_point_pairs(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """Solve optimal 4-DOF rigid transform (dx, dy, dz, yaw) mapping src_pts -> tgt_pts."""
    p = np.asarray(src_pts, dtype=np.float64)
    q = np.asarray(tgt_pts, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("每组人工锚点至少需要 2 对 (推荐 3 对) 有效三维坐标点")
    pm = p.mean(axis=0)
    qm = q.mean(axis=0)
    pc = p - pm
    qc = q - qm
    c_val = float(np.sum(pc[:, 0] * qc[:, 0] + pc[:, 1] * qc[:, 1]))
    s_val = float(np.sum(pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0]))
    yaw = math.atan2(s_val, c_val)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = qm - R @ pm
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rerun_multiview_with_manual_anchors(
    report_data: dict[str, Any],
    stage: str,
    output_path: Path,
    report_img_path: Path,
    manual_anchors: list[dict[str, Any]] | None = None,
    drop_station_orders: list[int] | None = None,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Rescue a flagged multi-station registration using manual point-pair anchors and/or station drops.

    Each manual anchor dict: {"src_order": 1-based, "tgt_order": 1-based, "src_pts": [[x,y,z],...], "tgt_pts": [[x,y,z],...]}
    Coordinates in manual_anchors are in each station's RAW PCD coordinate frame (e.g. picked in CloudCompare).
    """
    t0 = time.perf_counter()
    spec = normalize_target_spec(report_data.get("target_spec"))
    stations_in = list(report_data.get("stations") or [])
    drop_set = set(int(x) for x in (drop_station_orders or []))
    kept_meta = [st for st in stations_in if int(st.get("order", 0)) not in drop_set]
    if len(kept_meta) < 2:
        raise ValueError("剔除后剩余站点数不足 2 站，无法执行人工锚点兜底配准")

    order_to_new: dict[int, int] = {int(st["order"]): idx for idx, st in enumerate(kept_meta)}
    anchors = list(manual_anchors or [])
    stage_cn = "装沙前" if stage == "before" else "装沙后"
    log_fn(
        f"[{stage_cn} 人工锚点兜底重算] 保留 {len(kept_meta)}/{len(stations_in)} 站 | "
        f"剔除站={sorted(drop_set)} | 人工硬锚点={len(anchors)} 组"
    )

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        stations: list[dict[str, Any]] = []
        init_poses: list[np.ndarray] = []
        for idx, stm in enumerate(kept_meta):
            p = Path(str(stm["path"]))
            st = _load_station_4dof(
                p, idx, stage_dir,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                bev_cell=spec["bev_cell"],
                target_spec=spec,
            )
            stations.append(st)
            raw_T = stm.get("pose_raw_to_world_4x4") or stm.get("pose_4x4")
            T0 = np.asarray(raw_T, dtype=np.float64) if raw_T is not None else np.eye(4, dtype=np.float64)
            init_poses.append(T0)

        # Re-anchor pose[0] to identity
        T0_inv = np.linalg.inv(init_poses[0])
        init_poses = [T0_inv @ T for T in init_poses]
        n = len(stations)

        # Build edges: (1) high-weight manual anchors refined by tight 4-DOF ICP; (2) healthy existing pairwise ICP edges
        edges: list[dict[str, Any]] = []
        anchor_pairs: set[tuple[int, int]] = set()
        for anc in anchors:
            so, to = int(anc["src_order"]), int(anc["tgt_order"])
            if so not in order_to_new or to not in order_to_new or so == to:
                continue
            i, j = order_to_new[so], order_to_new[to]
            T_man = _solve_4dof_from_point_pairs(np.asarray(anc["src_pts"]), np.asarray(anc["tgt_pts"]))
            T_ref, _, _ = icp_4dof_point_to_plane(
                stations[i]["pts_v15"], stations[j]["pts_v15"], stations[j]["nrm_v15"], stations[j]["tree_v15"], T_man, 0.50, 20, 0.12
            )
            T_ref, fit08, _ = icp_4dof_point_to_plane(
                stations[i]["pts_v08"], stations[j]["pts_v08"], stations[j]["nrm_v08"], stations[j]["tree_v08"], T_ref, 0.22, 25, 0.06
            )
            rx, ry, rz, ryaw = decompose_4dof(np.linalg.inv(T_man) @ T_ref)
            T_use = T_ref if (math.hypot(rx, ry) < 0.80 and abs(math.degrees(ryaw)) < 8.0) else T_man
            edges.append({"i": i, "j": j, "T": T_use, "fit_bi": 6.0, "score": 6.0, "is_manual": True})
            anchor_pairs.add((min(i, j), max(i, j)))
            log_fn(f"  [人工硬锚点 #{so}->#{to}] ICP 精修后偏差 dxy={math.hypot(rx, ry)*100:.1f}cm, dyaw={abs(math.degrees(ryaw)):.2f}°")

        # Keep existing overlapping edges that agree with initial poses and have low height conflict
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in anchor_pairs:
                    continue
                T_init = np.linalg.inv(init_poses[j]) @ init_poses[i]
                T_ref, _, _ = icp_4dof_point_to_plane(
                    stations[i]["pts_v15"], stations[j]["pts_v15"], stations[j]["nrm_v15"], stations[j]["tree_v15"], T_init, 0.55, 18, 0.12
                )
                T_ref, fit08, _ = icp_4dof_point_to_plane(
                    stations[i]["pts_v08"], stations[j]["pts_v08"], stations[j]["nrm_v08"], stations[j]["tree_v08"], T_ref, 0.25, 20, 0.06
                )
                hc = _height_conflict_ratio(stations[i], stations[j], T_ref, z_thresh=spec["z_conf_cut_bev"])
                if fit08 >= 0.22 and hc <= 0.15:
                    edges.append({"i": i, "j": j, "T": T_ref, "fit_bi": float(fit08), "score": float(fit08), "is_manual": False})

        if len(edges) < n - 1:
            raise RuntimeError(f"有效约束边不足 ({len(edges)} < {n - 1})，请增加人工锚点对或减少异常站")

        # Initialize BFS spanning tree prioritizing manual anchors first
        visited = {0}
        bfs_poses: list[np.ndarray | None] = [None] * n
        bfs_poses[0] = np.eye(4, dtype=np.float64)
        while len(visited) < n:
            best_e = max(
                (e for e in edges if (e["i"] in visited) ^ (e["j"] in visited)),
                key=lambda x: (1 if x["is_manual"] else 0, x["score"]),
                default=None,
            )
            if best_e is None:
                raise RuntimeError("人工锚点后位姿图仍不连通，请为孤立站点添加一对人工锚点")
            u, v = best_e["i"], best_e["j"]
            if u in visited:
                bfs_poses[v] = bfs_poses[u] @ np.linalg.inv(best_e["T"])
                visited.add(v)
            else:
                bfs_poses[u] = bfs_poses[v] @ best_e["T"]
                visited.add(u)

        x0 = np.array([val for k in range(1, n) for val in decompose_4dof(bfs_poses[k])], dtype=np.float64)

        def _res_m(vec: np.ndarray) -> np.ndarray:
            P4 = [np.eye(4, dtype=np.float64)] + [
                make_T_4dof(vec[o], vec[o + 1], vec[o + 2], vec[o + 3]) for o in range(0, len(vec), 4)
            ]
            out = []
            for e in edges:
                w = e["fit_bi"]
                ex, ey, ez, eyaw = decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(P4[e["j"]]) @ P4[e["i"]])
                out.extend([ex * w, ey * w, ez * w, eyaw * 12.0 * w])
            return np.array(out, dtype=np.float64)

        sol = least_squares(_res_m, x0, loss="huber", f_scale=0.14, max_nfev=250)
        poses = [np.eye(4, dtype=np.float64)] + [
            make_T_4dof(sol.x[o], sol.x[o + 1], sol.x[o + 2], sol.x[o + 3]) for o in range(0, len(sol.x), 4)
        ]

        eval_clouds = [(st["pts_v15"], st["nrm_v15"]) for st in stations]
        tilt_info: dict[str, Any] = {"enabled": bool(enable_tilt_polish), "accepted": False, "rolled_back": False}
        if enable_tilt_polish and n >= 2:
            poses, tilt_info = polish_multiview_bounded_tilt(eval_clouds, poses, max_tilt_deg=max_tilt_deg, log_fn=log_fn)

        q_fin = _eval_multiview_quality(eval_clouds, poses)
        med_inter_cm = float(q_fin["med_inter_cm"])
        max_hconf = float(q_fin["max_hconf_pct"]) / 100.0
        n_bridges = len(_compute_2d_bridge_edges(n, edges))
        errs_xy = [
            math.hypot(*decompose_4dof(np.linalg.inv(e["T"]) @ np.linalg.inv(poses[e["j"]]) @ poses[e["i"]])[:2])
            for e in edges
        ]
        mean_loop_xy_cm = float(np.mean(errs_xy) * 100.0) if errs_xy else 0.0
        qc_passed = (mean_loop_xy_cm < 18.0) and (max_hconf <= 0.15) and (n_bridges == 0 or n < 4)

        pts_out = [transform_pts(st["pts_clean"].astype(np.float64), poses[k]) for k, st in enumerate(stations)]
        int_out = [st["intensity_clean"] for st in stations]
        col_out = [st["colors_clean"] for st in stations]
        n_exported = _export_merged_stations(pts_out, int_out, col_out, output_path, stage_dir, export_voxel=export_voxel)

        vis_parts = [transform_pts(st["pts_vis"], poses[k]) for k, st in enumerate(stations)]
        cam_xy = [(float(p[0, 3]), float(p[1, 3])) for p in poses]
        _save_multiview_report_plot(
            vis_parts,
            [st["name"] for st in stations],
            cam_xy,
            f"{stage_cn} 人工锚点兜底重算（{n} 站 · {len(anchors)} 锚点 · 站间中位 {med_inter_cm:.1f}cm）",
            report_img_path,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"[兜底完成] 写出 {output_path.name}（{n_exported:,} 点），站间中位 {med_inter_cm:.2f}cm，冲突 {max_hconf*100:.1f}%，耗时 {elapsed:.1f}s")
    return {
        "mode": "manual_anchor_rescue",
        "method": "manual_anchor_4dof_pgo_bounded_tilt" if tilt_info.get("accepted") else "manual_anchor_4dof_pgo",
        "station_count": n,
        "point_count": int(n_exported),
        "used_edges": len(edges),
        "total_edges": len(edges),
        "manual_anchor_count": len(anchors),
        "dropped_orders": sorted(drop_set),
        "mean_loop_xy_cm": round(mean_loop_xy_cm, 2),
        "med_inter_cm": round(med_inter_cm, 2),
        "bridge_edges": n_bridges,
        "max_height_conflict_pct": round(max_hconf * 100.0, 2),
        "tilt_polish": tilt_info,
        "target_spec": spec,
        "qc_passed": qc_passed,
        "warnings": [] if qc_passed else [f"兜底后仍有残留告警：冲突={max_hconf*100:.1f}%, 桥接边={n_bridges}"],
        "elapsed_seconds": round(elapsed, 2),
        "output_pcd": str(output_path),
        "report_png": str(report_img_path),
        "stations": [
            {
                "order": k + 1,
                "name": st["name"],
                "path": st["path"],
                "pose_4x4": poses[k].tolist(),
                "pose_raw_to_world_4x4": poses[k].tolist(),
            }
            for k, st in enumerate(stations)
        ],
    }
