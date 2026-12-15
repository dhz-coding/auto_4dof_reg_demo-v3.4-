"""运沙船前后刚体 6-DOF 配准 + 双向物理孔洞填补 + 2.5D 高程栅格体积计算核心引擎。

设计要点：
1. 前后配准仅使用前后绝对不变的刚体船壳骨架（两侧舱口围板/走道 + 首尾端墙/A型架/驾驶室），
   完全排除舱内区域；使用 6-DOF Huber Point-to-Plane ICP（放开俯仰/横滚角，自动消除空船纵倾与满载吃水沉降），
   并沿整船两侧走道面做 3-DOF 高程精锁平（全船 50 m 高程残差 ~3 cm）。
2. 自动从空仓清晰暴露的内钢壁提取公共货舱内腔 ROI（支持在计算体积界面手动微调）。
3. 体积计算采用 2.5D 规则高程栅格差分积分法（默认 0.10 m），按物理机理分别补洞：
   - 空仓底部死角：左右对称镜像 + 周期 V 型斗模板（自动兼容平底船，线性 TIN 兜底）；
   - 装沙水面黑洞：边缘去毛刺 + 离散拉普拉斯调和方程平滑填补（无过冲，同步输出周边低水位钳制下界）。
4. 同步导出：完整未裁剪原貌前后合并质检 PCD、内腔填补前/填补后分色 PCD、前后配准质检图与 5 行体积诊断报告图。
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

import numpy as np
import open3d as o3d
import scipy.ndimage as ndi
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from barge_multiview_reg import (
    _extract_intensity_and_colors,
    normalize_target_spec,
    read_tensor_cloud_safe,
    write_legacy_pcd_safe,
)


def _apply_T(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return (pts @ T[:3, :3].T) + T[:3, 3]


def _make_T(R: np.ndarray, t: np.ndarray | list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _canonical_pca_transform(pts: np.ndarray, spec: dict[str, Any] | None = None) -> np.ndarray:
    """Straighten boat long axis to X, width to Y, keeping Z up (4-DOF rigid transform)."""
    sp = normalize_target_spec(spec)
    W, L = sp["width_m"], sp["length_m"]
    z_lo, z_hi = np.percentile(pts[:, 2], [1, 99])
    m = (pts[:, 2] >= z_lo - 1.5) & (pts[:, 2] <= z_hi + 2.5)
    xy = pts[m, :2] if m.sum() > 500 else pts[:, :2]
    if len(xy) > 250000:
        idx = np.random.default_rng(0).choice(len(xy), 250000, replace=False)
        xy = xy[idx]
    c = np.median(xy, axis=0)
    d = xy - c
    w_min = max(2.2, min(7.5, 0.85 * W))
    w_max = max(14.0, W * 1.45)
    u_min = max(5.0, min(35.0, 0.70 * L))
    for _ in range(2):
        cov = np.cov(d.T)
        vals, vecs = np.linalg.eigh(cov)
        v_long = vecs[:, np.argmax(vals)]
        v_short = np.array([-v_long[1], v_long[0]])
        u = d @ v_long
        w = d @ v_short
        w_lim = max(w_min, min(w_max, float(np.percentile(np.abs(w), 92)) * 1.4))
        u_lim = max(u_min, float(np.percentile(np.abs(u), 99)) * 1.15)
        keep = (np.abs(w) < w_lim) & (np.abs(u) < u_lim)
        if keep.sum() > 1000:
            c = c + np.median(d[keep], axis=0)
            xy = xy[keep]
            d = xy - c
    cov = np.cov(d.T)
    vals, vecs = np.linalg.eigh(cov)
    v_long = vecs[:, np.argmax(vals)]
    yaw = math.atan2(float(v_long[1]), float(v_long[0]))
    ca, sa = math.cos(-yaw), math.sin(-yaw)
    T = np.eye(4, dtype=np.float64)
    T[:2, :2] = [[ca, -sa], [sa, ca]]
    T[:2, 3] = -T[:2, :2] @ c
    return T


def _refine_empty_hull_yaw(pts: np.ndarray, spec: dict[str, Any] | None = None) -> np.ndarray:
    """Refine XY yaw to <0.1° using the crisp upper side coaming walls of the empty hold."""
    sp = normalize_target_spec(spec)
    W, L = sp["width_m"], sp["length_m"]
    y_outer = max(16.0 if W >= 7.0 else W * 1.2 + 1.0, W * 1.15 + 3.0)
    x_outer = max(75.0 if L >= 40.0 else L * 1.15 + 5.0, L * 0.95 + 20.0)
    y_mid_cap = max(13.5 if W >= 7.0 else W * 1.0 + 0.6, W * 0.95 + 2.0)
    side_min_y = max(0.65, min(2.5, 0.28 * W))

    z_p1, z_p99 = np.percentile(pts[:, 2], [1, 99])
    m = (np.abs(pts[:, 1]) < y_outer) & (pts[:, 2] > z_p1 - 1.0) & (pts[:, 2] < z_p99 + 2.0) & (np.abs(pts[:, 0]) < x_outer)
    p = pts[m] if m.sum() > 1000 else pts
    x_p10, x_p90 = np.percentile(p[:, 0], [12, 88])
    mid = p[(p[:, 0] >= x_p10) & (p[:, 0] <= x_p90) & (np.abs(p[:, 1]) < y_mid_cap)]
    if len(mid) < 500:
        return np.eye(4, dtype=np.float64)

    # Upper inner-to-coaming band of empty hold (crisp parallel walls along full length)
    z_hi = float(np.percentile(mid[:, 2], 72))
    rim = mid[mid[:, 2] >= z_hi]
    slopes = []
    sl_half = max(0.35, min(1.0, 0.04 * L))
    for side in (-1.0, 1.0):
        s_pts = rim[side * rim[:, 1] > side_min_y]
        if len(s_pts) < 100:
            continue
        xs_b, ys_b = [], []
        pad_x = min(1.0, 0.08 * (x_p90 - x_p10))
        for x0 in np.linspace(x_p10 + pad_x, x_p90 - pad_x, 24):
            sl = s_pts[np.abs(s_pts[:, 0] - x0) < sl_half]
            if len(sl) > 20:
                xs_b.append(float(np.median(sl[:, 0])))
                # Inner edge of coaming rim is the sharpest straight rail
                ys_b.append(float(np.percentile(sl[:, 1], 15 if side > 0 else 85)))
        if len(xs_b) >= 6:
            # Robust IRLS line fit y = a*x + b
            A = np.c_[xs_b, np.ones(len(xs_b))]
            y_arr = np.asarray(ys_b, dtype=np.float64)
            c, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
            for _ in range(5):
                w = 1.0 / np.maximum(np.abs(y_arr - A @ c), 0.03)
                c, *_ = np.linalg.lstsq(A * w[:, None], y_arr * w, rcond=None)
            slopes.append(float(c[0]))

    if not slopes:
        return np.eye(4, dtype=np.float64)
    yaw_err = math.atan(float(np.median(slopes)))
    if abs(math.degrees(yaw_err)) > 15.0:
        return np.eye(4, dtype=np.float64)
    ca, sa = math.cos(-yaw_err), math.sin(-yaw_err)
    T = np.eye(4, dtype=np.float64)
    T[:2, :2] = [[ca, -sa], [sa, ca]]
    return T


def _fit_plane_irls(pts: np.ndarray) -> np.ndarray:
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    c, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    for _ in range(6):
        res = pts[:, 2] - A @ c
        w = 1.0 / np.maximum(np.abs(res), 0.02)
        c, *_ = np.linalg.lstsq(A * w[:, None], pts[:, 2] * w, rcond=None)
    return c


def _extract_rigid_hull_skeleton(
    pts: np.ndarray,
    is_after: bool,
    log_fn: Callable[[str], None],
    spec: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract invariant rigid hull skeleton (side coaming rims + bow/stern structures), excluding hold interior."""
    sp = normalize_target_spec(spec)
    W, L = sp["width_m"], sp["length_m"]
    y_outer = max(16.0 if W >= 7.0 else W * 1.2 + 1.0, W * 1.15 + 3.0)
    x_outer = max(75.0 if L >= 40.0 else L * 1.15 + 5.0, L * 0.95 + 20.0)
    y_mid_cap = max(13.5 if W >= 7.0 else W * 1.0 + 0.6, W * 0.95 + 2.0)
    hw_floor = max(0.80, min(2.5, 0.28 * W))
    end_span_min = max(3.0, min(12.0, 0.24 * L))

    z_p1, z_p99 = np.percentile(pts[:, 2], [1, 99])
    m_boat = (np.abs(pts[:, 1]) < y_outer) & (pts[:, 2] > z_p1 - 1.5) & (pts[:, 2] < z_p99 + 4.0) & (np.abs(pts[:, 0]) < x_outer)
    p = pts[m_boat]
    if len(p) < 500:
        p = pts

    # Detect longitudinal hold middle region
    x_p5, x_p95 = np.percentile(p[:, 0], [5, 95])
    x_mid_lo = 0.5 * (x_p5 + x_p95) - 0.32 * (x_p95 - x_p5)
    x_mid_hi = 0.5 * (x_p5 + x_p95) + 0.32 * (x_p95 - x_p5)
    mid = p[(p[:, 0] >= x_mid_lo) & (p[:, 0] <= x_mid_hi) & (np.abs(p[:, 1]) < y_mid_cap)]

    if not is_after:
        mid_rim = mid[mid[:, 2] > np.percentile(mid[:, 2], 70)]
        y_pos = float(np.percentile(mid_rim[mid_rim[:, 1] > 0, 1], 80)) if np.any(mid_rim[:, 1] > 0) else 0.5 * W
        y_neg = float(np.percentile(mid_rim[mid_rim[:, 1] < 0, 1], 20)) if np.any(mid_rim[:, 1] < 0) else -0.5 * W
        # If flat outer walkways exist, median of upper band matches coaming-to-walkway inner rim;
        # if walkways are absent (walkway-free vessel/truck), P80 stays locked on the outer coaming steel rail!
        yp_med = float(np.median(mid_rim[mid_rim[:, 1] > 0, 1])) if np.any(mid_rim[:, 1] > 0) else 0.5 * W
        yn_med = float(np.median(mid_rim[mid_rim[:, 1] < 0, 1])) if np.any(mid_rim[:, 1] < 0) else -0.5 * W
        if 0.5 * (yp_med - yn_med) >= 0.45 * W:
            y_pos, y_neg = yp_med, yn_med
    else:
        y_abs_85 = float(np.percentile(np.abs(mid[:, 1]), 85))
        mid_rim = mid[(np.abs(mid[:, 1]) > max(hw_floor, y_abs_85 * 0.88)) & (np.abs(mid[:, 1]) < max(W * 0.85, y_abs_85 * 1.35))]
        if len(mid_rim) < 200:
            mid_rim = mid
        y_pos = float(np.median(mid_rim[mid_rim[:, 1] > 0, 1])) if np.any(mid_rim[:, 1] > 0) else 0.5 * W
        y_neg = float(np.median(mid_rim[mid_rim[:, 1] < 0, 1])) if np.any(mid_rim[:, 1] < 0) else -0.5 * W
    y_mid = 0.5 * (y_pos + y_neg)
    half_w = max(hw_floor, 0.5 * (y_pos - y_neg))

    # Fit linear pitch trend of upper side rims (crucial for tilted empty barge!)
    rim_band = 0.85 if W >= 4.5 else 0.35
    side_rim = p[(np.abs(np.abs(p[:, 1] - y_mid) - half_w) < rim_band) & (p[:, 0] >= x_mid_lo - 4.0) & (p[:, 0] <= x_mid_hi + 4.0)]
    xs_fit, zs_fit = [], []
    for x0 in np.linspace(x_mid_lo - min(2.0, 0.1 * L), x_mid_hi + min(2.0, 0.1 * L), 21):
        sl = side_rim[np.abs(side_rim[:, 0] - x0) < min(1.3, max(0.35, 0.05 * L))]
        if len(sl) > 20:
            xs_fit.append(float(np.median(sl[:, 0])))
            zs_fit.append(float(np.percentile(sl[:, 2], 85)))
    if len(xs_fit) >= 3:
        slope, intercept = np.polyfit(xs_fit, zs_fit, 1)
    else:
        slope, intercept = 0.0, float(np.median(mid_rim[:, 2]))

    # Detect bow & stern high end structures from the TWO OUTER ENDS inward
    # (1D connected clustering prevents mid-hold transverse portal beams / gantries near X≈0
    # from being mistaken for a bow or stern bulkhead and slicing the ship in half!)
    center_strip = p[np.abs(p[:, 1] - y_mid) < max(0.5, half_w - min(1.2, 0.25 * half_w))]
    z_rim_ctr = slope * center_strip[:, 0] + intercept
    if is_after:
        z_ref = float(np.median(center_strip[(center_strip[:, 0] > x_mid_lo) & (center_strip[:, 0] < x_mid_hi), 2]))
        high_end = center_strip[center_strip[:, 2] > np.maximum(z_ref + 0.45, z_rim_ctr + 0.25)]
    else:
        high_end = center_strip[center_strip[:, 2] > z_rim_ctr + 0.35]

    x_p2, x_p98 = np.percentile(p[:, 0], [2, 98])
    total_span = max(1.0, float(x_p98 - x_p2))
    x_mid_h = 0.5 * float(x_p2 + x_p98)
    x_left_end, x_right_end = float(x_p5), float(x_p95)
    if len(high_end) >= 30:
        x_lo_h, x_hi_h = float(p[:, 0].min()), float(p[:, 0].max())
        bin_w = max(0.25, min(0.60, total_span / 100.0))
        edges = np.arange(x_lo_h, x_hi_h + bin_w, bin_w)
        if len(edges) >= 4:
            cnt, _ = np.histogram(high_end[:, 0], bins=edges)
            occ = ndi.binary_closing(cnt >= 15, iterations=2)
            lbl, ncl = ndi.label(occ)
            min_cl_pts = max(50, int(0.03 * len(high_end)))
            clusters: list[tuple[float, float, int]] = []
            for cid in range(1, ncl + 1):
                idxs = np.where(lbl == cid)[0]
                if len(idxs) == 0:
                    continue
                npts = int(cnt[idxs].sum())
                if npts >= min_cl_pts:
                    clusters.append((float(edges[idxs[0]]), float(edges[idxs[-1] + 1]), npts))
            left_cands = [
                c for c in clusters
                if c[0] <= float(x_p2) + 0.25 * total_span and c[1] < x_mid_h - 0.10 * total_span
            ]
            right_cands = [
                c for c in clusters
                if c[1] >= float(x_p98) - 0.25 * total_span and c[0] > x_mid_h + 0.10 * total_span
            ]
            if left_cands:
                lc = min(left_cands, key=lambda c: c[0])
                lh = high_end[(high_end[:, 0] >= lc[0]) & (high_end[:, 0] <= lc[1]), 0]
                if len(lh) >= 15:
                    x_left_end = float(np.percentile(lh, 95))
            if right_cands:
                rc = max(right_cands, key=lambda c: c[1])
                rh = high_end[(high_end[:, 0] >= rc[0]) & (high_end[:, 0] <= rc[1]), 0]
                if len(rh) >= 15:
                    x_right_end = float(np.percentile(rh, 5))
    # Guard if one end had no tall structure
    if x_right_end - x_left_end < end_span_min:
        x_left_end, x_right_end = float(x_p5), float(x_p95)

    z_pred_all = slope * p[:, 0] + intercept
    in_side = (
        (np.abs(p[:, 1] - y_mid) >= half_w - 0.85)
        & (np.abs(p[:, 1] - y_mid) <= half_w + 1.50)
        & (p[:, 0] >= x_left_end - 10.0)
        & (p[:, 0] <= x_right_end + 10.0)
        & (p[:, 2] > z_pred_all - 1.00)
    )
    in_ends = (
        ((p[:, 0] <= x_left_end + 1.2) & (p[:, 0] >= x_left_end - 15.0))
        | ((p[:, 0] >= x_right_end - 1.2) & (p[:, 0] <= x_right_end + 12.0))
    ) & (p[:, 2] > z_pred_all - 1.60)

    rigid = p[in_side | in_ends]
    tag = "装沙后" if is_after else "装沙前"
    log_fn(
        f"  [{tag}刚体骨架] 侧围板半宽={half_w:.2f}m | 纵倾={math.degrees(math.atan(slope)):+.2f}° | "
        f"首尾端墙 X=[{x_left_end:.1f}, {x_right_end:.1f}] | 骨架点数={len(rigid):,}"
    )
    info = {
        "y_mid": y_mid,
        "half_w": half_w,
        "x_left": x_left_end,
        "x_right": x_right_end,
        "x_center": 0.5 * (x_left_end + x_right_end),
        "pitch_rad": math.atan(float(slope)),
        "slope": float(slope),
        "intercept": float(intercept),
        "z_at_center": float(slope * 0.5 * (x_left_end + x_right_end) + intercept),
    }
    return rigid, info


def _to_o3d_with_normals(pts: np.ndarray, voxel: float = 0.08) -> o3d.geometry.PointCloud:
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts)
    if voxel > 0:
        pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
    return pc


# ==============================================================================
# Step 3: Rigid-Hull 6-DOF Before <-> After Registration + Walkway Z-Lock
# ==============================================================================

def run_rigid_hull_before_after_alignment(
    before_path: Path,
    after_path: Path,
    output_dir: Path,
    target_spec: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Align empty-hold (before) and loaded-sand (after) clouds via 6-DOF rigid-hull ICP + walkway Z-lock."""
    t0 = time.perf_counter()
    spec = normalize_target_spec(target_spec)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_fn(f"=== 开始刚体船壳 6-DOF 前后配准（参考规格：宽≈{spec['width_m']}m × 长≈{spec['length_m']}m） ===")
    log_fn(f"  装沙前点云：{before_path}")
    log_fn(f"  装沙后点云：{after_path}")

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        bp_t = read_tensor_cloud_safe(before_path, stage_dir)
        ap_t = read_tensor_cloud_safe(after_path, stage_dir)

        b_raw_full = bp_t.point.positions.numpy().astype(np.float64)
        bf = np.isfinite(b_raw_full).all(axis=1)
        b_raw_full = b_raw_full[bf]
        b_int_raw, _, _ = _extract_intensity_and_colors(bp_t, bf)
        b_int_full = b_int_raw.astype(np.float64) if b_int_raw is not None else None

        a_raw_full = ap_t.point.positions.numpy().astype(np.float64)
        af = np.isfinite(a_raw_full).all(axis=1)
        a_raw_full = a_raw_full[af]
        a_int_raw, _, _ = _extract_intensity_and_colors(ap_t, af)
        a_int_full = a_int_raw.astype(np.float64) if a_int_raw is not None else None

        log_fn(f"  加载完成：装沙前 {len(b_raw_full):,} 点，装沙后 {len(a_raw_full):,} 点 ({time.perf_counter()-t0:.1f}s)")

        # Downsample very dense clouds (>1.5M pts) to 0.04m for fast registration & DEM while keeping full BEFORE!
        if len(a_raw_full) > 1_500_000:
            pc_tmp = o3d.geometry.PointCloud()
            pc_tmp.points = o3d.utility.Vector3dVector(a_raw_full)
            a_work = np.asarray(pc_tmp.voxel_down_sample(0.04).points, dtype=np.float64)
        else:
            a_work = a_raw_full
        if len(b_raw_full) > 1_500_000:
            pc_tmp = o3d.geometry.PointCloud()
            pc_tmp.points = o3d.utility.Vector3dVector(b_raw_full)
            b_work = np.asarray(pc_tmp.voxel_down_sample(0.04).points, dtype=np.float64)
        else:
            b_work = b_raw_full

        # 1) Canonicalize & level EMPTY HULL (BEFORE) FIRST so the shared coordinate frame is ALWAYS
        #    dead-straight (<0.1° yaw error), Y-centered on the keel, and horizontally leveled at Z=0,
        #    even when the loaded (AFTER) scan is partial, wet-sand noisy, or has asymmetric dock clutter!
        Tb_pca = _canonical_pca_transform(b_work, spec=spec)
        b_pca = _apply_T(b_work, Tb_pca)
        Tb_yaw = _refine_empty_hull_yaw(b_pca, spec=spec)
        Tb = Tb_yaw @ Tb_pca
        b_can0 = _apply_T(b_work, Tb)

        _, b_info0 = _extract_rigid_hull_skeleton(b_can0, is_after=False, log_fn=log_fn, spec=spec)
        hw0 = b_info0["half_w"]
        ym0 = b_info0["y_mid"]
        xl0, xr0 = b_info0["x_left"], b_info0["x_right"]
        z_rim0 = b_info0["z_at_center"]
        slp0 = float(b_info0.get("slope", 0.0))
        itc0 = float(b_info0.get("intercept", z_rim0))

        # Level BEFORE to Z = 0: Tier 1 bilateral flat outer walkways; Tier 2 walkway-free coaming top rim crest!
        # Use the linear pitch trend (slp0*x + itc0) instead of a constant z_rim0 so even long/tilted hulls
        # keep full bow-to-stern walkway coverage during leveling!
        def _flat_walk_mask(pts: np.ndarray, xl_: float, xr_: float, ym_: float, hw_: float, slp_: float, itc_: float, z_tol_: float = 0.85) -> tuple[np.ndarray, float, float, bool]:
            z_line = slp_ * pts[:, 0] + itc_
            for lo_off, hi_off in ((0.25, 0.95), (0.05, 0.95)):
                m = (
                    (pts[:, 0] > xl_ + 1.5) & (pts[:, 0] < xr_ - 1.5)
                    & (np.abs(pts[:, 1] - ym_) > hw_ + lo_off) & (np.abs(pts[:, 1] - ym_) < hw_ + hi_off)
                    & (pts[:, 2] > z_line - z_tol_) & (pts[:, 2] < z_line + z_tol_)
                )
                n_pos = int((m & (pts[:, 1] > ym_)).sum())
                n_neg = int((m & (pts[:, 1] < ym_)).sum())
                if n_pos >= 150 and n_neg >= 150:
                    return m, hw_ + lo_off, hw_ + hi_off, True
            return np.zeros(len(pts), dtype=bool), hw_ + 0.05, hw_ + 0.95, False

        bw_m, walk_y_lo0, walk_y_hi0, has_bilat_walk = _flat_walk_mask(b_can0, xl0, xr0, ym0, hw0, slp0, itc0, z_tol_=0.95)
        lvl_pts: np.ndarray | None = None
        if has_bilat_walk:
            lvl_pts = b_can0[bw_m]
        else:
            # Tier 2 walkway-free fallback: sample upper crest (P90) of left & right coaming top rails
            rim_samples = []
            x_step_l = max(0.5, min(2.0, (xr0 - xl0) / 14.0))
            for x0 in np.arange(xl0 + 0.8, xr0 - 0.8, x_step_l):
                z_exp = slp0 * x0 + itc0
                for sgn in (-1.0, 1.0):
                    mr = (
                        (np.abs(b_can0[:, 0] - x0) < x_step_l * 0.6)
                        & (sgn * (b_can0[:, 1] - ym0) > max(0.3, hw0 - 0.35))
                        & (sgn * (b_can0[:, 1] - ym0) < hw0 + 0.40)
                        & (b_can0[:, 2] > z_exp - 1.1) & (b_can0[:, 2] < z_exp + 1.1)
                    )
                    if int(mr.sum()) >= 15:
                        sub_r = b_can0[mr]
                        z_hi_r = float(np.percentile(sub_r[:, 2], 88))
                        rim_samples.append([float(np.median(sub_r[:, 0])), float(np.median(sub_r[:, 1])), z_hi_r])
            if len(rim_samples) >= 6:
                lvl_pts = np.asarray(rim_samples, dtype=np.float64)
                log_fn(f"  [空仓调平 · 无宽走道回退] 未检出双侧平走道，改用两侧舱口围板顶缘（{len(rim_samples)} 断面）精准调平")

        if lvl_pts is not None and len(lvl_pts) >= 6:
            cb = _fit_plane_irls(lvl_pts)
            n_vec = np.array([-cb[0], -cb[1], 1.0], dtype=np.float64)
            n_vec /= np.linalg.norm(n_vec)
            v = np.cross(n_vec, [0.0, 0.0, 1.0])
            s = float(np.linalg.norm(v))
            c_dot = float(n_vec[2])
            if s > 1e-9:
                vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R_lvl_b = np.eye(3) + vx + vx @ vx * ((1.0 - c_dot) / (s * s))
            else:
                R_lvl_b = np.eye(3)
            z0_b = float(np.median((lvl_pts @ R_lvl_b.T)[:, 2]))
        else:
            R_lvl_b = np.eye(3)
            z0_b = z_rim0

        b_lvl = b_can0 @ R_lvl_b.T
        b_lvl[:, 2] -= z0_b

        # Center Y=0 on BEFORE empty-hold keel / inner midline (guard against asymmetric floor water holes)
        b_hold_mid0 = b_lvl[(b_lvl[:, 0] > xl0 + 2.0) & (b_lvl[:, 0] < xr0 - 2.0) & (np.abs(b_lvl[:, 1] - ym0) < hw0 + 0.5)]
        z_deep_cut = float(np.percentile(b_hold_mid0[:, 2], 8)) if len(b_hold_mid0) > 200 else -3.0
        keel_pts = b_hold_mid0[b_hold_mid0[:, 2] < z_deep_cut + 0.35]
        y_keel = float(np.median(keel_pts[:, 1])) if len(keel_pts) > 100 else ym0
        if abs(y_keel - ym0) > 0.60:
            y_keel = ym0

        T_before_final = _make_T(R_lvl_b, [0.0, -y_keel, -z0_b]) @ Tb
        b_pts = _apply_T(b_work, T_before_final)

        # Canonical PCA for AFTER (initial pose only; AFTER will be rigidly aligned ONTO leveled BEFORE)
        Ta = _canonical_pca_transform(a_work, spec=spec)
        a_can = _apply_T(a_work, Ta)

        # 2) Rigid hull skeleton extraction (BEFORE is already straight & horizontal; AFTER is in its PCA frame)
        b_rigid, b_info = _extract_rigid_hull_skeleton(b_pts, is_after=False, log_fn=lambda _msg: None, spec=spec)
        a_rigid, a_info = _extract_rigid_hull_skeleton(a_can, is_after=True, log_fn=log_fn, spec=spec)

        tgt_o3d = _to_o3d_with_normals(b_rigid, 0.08)
        src_o3d = _to_o3d_with_normals(a_rigid, 0.08)

        # 3) Test 0° and 180° bow-stern orientation (plus end-anchored starts if lengths differ substantially)
        len_b = max(1.0, b_info["x_right"] - b_info["x_left"])
        len_a = max(1.0, a_info["x_right"] - a_info["x_left"])
        if min(len_a, len_b) < 0.85 * max(len_a, len_b):
            half_diff = 0.5 * (len_b - len_a)
            x_shifts = [0.0, -half_diff, +half_diff]
            # Deduplicate shifts within 3m
            uniq_shifts: list[float] = []
            for xs_ in x_shifts:
                if all(abs(xs_ - u) > 3.0 for u in uniq_shifts):
                    uniq_shifts.append(xs_)
        else:
            uniq_shifts = [0.0]

        best_res = None
        for flip_deg in (0.0, 180.0):
            best_for_flip = None
            for dx_extra in uniq_shifts:
                T_c0 = _make_T(np.eye(3), [-a_info["x_center"], -a_info["y_mid"], -a_info["z_at_center"]])
                th_a = a_info["pitch_rad"]
                T_la = _make_T([[math.cos(th_a), 0, math.sin(th_a)], [0, 1, 0], [-math.sin(th_a), 0, math.cos(th_a)]], [0, 0, 0])
                rad = math.radians(flip_deg)
                T_yaw = _make_T([[math.cos(rad), -math.sin(rad), 0], [math.sin(rad), math.cos(rad), 0], [0, 0, 1]], [0, 0, 0])
                T_c1 = _make_T(np.eye(3), [b_info["x_center"] + dx_extra, b_info["y_mid"], b_info["z_at_center"]])

                T_cur = T_c1 @ T_yaw @ T_la @ T_c0
                est = o3d.pipelines.registration.TransformationEstimationPointToPlane(
                    o3d.pipelines.registration.HuberLoss(k=0.10)
                )
                for dist, iters in [(1.5, 40), (0.6, 40), (0.25, 50), (0.12, 60), (0.08, 60)]:
                    res = o3d.pipelines.registration.registration_icp(
                        src_o3d, tgt_o3d, dist, T_cur, est,
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters),
                    )
                    T_cur = res.transformation
                ev_c = o3d.pipelines.registration.evaluate_registration(src_o3d, tgt_o3d, 0.10, T_cur)
                ev_rev = o3d.pipelines.registration.evaluate_registration(tgt_o3d, src_o3d, 0.10, np.linalg.inv(T_cur))
                # Bidirectional fitness + bow-stern asymmetric high-structure check prevents 180° flip on symmetric hulls
                fit_bi = 0.5 * (ev_c.fitness + ev_rev.fitness)
                a_rig_t = _apply_T(a_rigid, T_cur)
                xc_b = b_info["x_center"]
                b_hi_l = float((b_rigid[b_rigid[:, 0] < xc_b, 2] > 0.6).mean()) if np.any(b_rigid[:, 0] < xc_b) else 0.0
                b_hi_r = float((b_rigid[b_rigid[:, 0] >= xc_b, 2] > 0.6).mean()) if np.any(b_rigid[:, 0] >= xc_b) else 0.0
                a_hi_l = float((a_rig_t[a_rig_t[:, 0] < xc_b, 2] > 0.6).mean()) if np.any(a_rig_t[:, 0] < xc_b) else 0.0
                a_hi_r = float((a_rig_t[a_rig_t[:, 0] >= xc_b, 2] > 0.6).mean()) if np.any(a_rig_t[:, 0] >= xc_b) else 0.0
                asym_bonus = 0.0
                if abs(b_hi_l - b_hi_r) > 0.04 and abs(a_hi_l - a_hi_r) > 0.04:
                    same_asym = ((b_hi_l - b_hi_r) * (a_hi_l - a_hi_r)) > 0
                    asym_bonus = 0.06 if same_asym else -0.06
                comb_score = fit_bi + asym_bonus - 0.4 * ev_c.inlier_rmse
                if best_for_flip is None or comb_score > best_for_flip[3]:
                    best_for_flip = (ev_c, T_cur, flip_deg, comb_score, fit_bi)

            ev_f, T_f, _, sc_f, fbi_f = best_for_flip
            log_fn(f"  [6-DOF 朝向检验 {flip_deg:5.1f}°] 双向fitness@10cm={fbi_f:.4f} (单向 {ev_f.fitness:.4f}), RMSE={ev_f.inlier_rmse*100:.2f}cm, 综合分={sc_f:.4f}")
            if best_res is None or sc_f > best_res[3]:
                best_res = best_for_flip

        ev, T_a2b, best_flip, _, _ = best_res
        R6 = T_a2b[:3, :3]
        pitch_deg = math.degrees(math.asin(-np.clip(R6[2, 0], -1.0, 1.0)))
        roll_deg = math.degrees(math.atan2(R6[2, 1], R6[2, 2]))
        yaw_deg = math.degrees(math.atan2(R6[1, 0], R6[0, 0]))
        log_fn(
            f"  [6-DOF 刚体配准成功] 最佳朝向={best_flip:.0f}° | fitness@10cm={ev.fitness:.4f} | "
            f"RMSE={ev.inlier_rmse*100:.2f}cm | 姿态补偿 roll={roll_deg:+.2f}°, pitch={pitch_deg:+.2f}°, yaw={yaw_deg:+.2f}°"
        )

        a_pts = _apply_T(a_can, T_a2b)

        # 4) Multi-Tier Walkway-Independent Rigid Horizontal Z-Lock Refinement (dpitch, droll, dz)
        #    Tier 1: Bilateral clean outer walkways (auto-rejects patches cluttered by pipes/people/sand via IQR)
        #    Tier 2: Coaming top rail / rigid upper hull crest (works with ZERO outer walkways — trucks, narrow gunwales!)
        #    Tier 3: Rigid skeleton horizontal ICP inliers (dz-only fallback, zero roll/pitch extrapolation)
        hw = b_info["half_w"]
        xl, xr = b_info["x_left"], b_info["x_right"]
        span_len = max(1.0, xr - xl)
        x_step = max(0.6, min(2.0, span_len / 18.0))
        x_half = x_step * 0.65
        x_margin = min(2.0, 0.12 * span_len)

        def _collect_z_patches(
            y_lo: float, y_hi: float, pct: float, max_iqr: float, z_lim: float = 0.55
        ) -> tuple[list[list[float]], list[float], int, int]:
            px_l, dz_l = [], []
            n_neg, n_pos = 0, 0
            for x0 in np.arange(xl + x_margin, xr - x_margin + 1e-6, x_step):
                for side_s in (-1.0, 1.0):
                    ma = (
                        (np.abs(a_pts[:, 0] - x0) < x_half)
                        & (side_s * a_pts[:, 1] > y_lo) & (side_s * a_pts[:, 1] < y_hi)
                        & (np.abs(a_pts[:, 2]) < z_lim)
                    )
                    mb = (
                        (np.abs(b_pts[:, 0] - x0) < x_half)
                        & (side_s * b_pts[:, 1] > y_lo) & (side_s * b_pts[:, 1] < y_hi)
                        & (np.abs(b_pts[:, 2]) < z_lim)
                    )
                    if int(ma.sum()) >= 18 and int(mb.sum()) >= 18:
                        za_pts = a_pts[ma, 2]
                        zb_pts = b_pts[mb, 2]
                        # Clutter/pipe/person filter: clean flat deck/rail has tight vertical dispersion
                        iqr_a = float(np.percentile(za_pts, 75) - np.percentile(za_pts, 25))
                        iqr_b = float(np.percentile(zb_pts, 75) - np.percentile(zb_pts, 25))
                        if iqr_a > max_iqr or iqr_b > max_iqr:
                            continue
                        za = float(np.percentile(za_pts, pct))
                        zb = float(np.percentile(zb_pts, pct))
                        if abs(zb - za) > 0.45:
                            continue
                        px_l.append([float(x0), float(np.median(b_pts[mb, 1])), 1.0])
                        dz_l.append(zb - za)
                        if side_s < 0:
                            n_neg += 1
                        else:
                            n_pos += 1
            return px_l, dz_l, n_neg, n_pos

        z_lock_mode = "rigid_icp_fallback"
        patch_x: list[list[float]] = []
        patch_dz: list[float] = []
        n_neg_p, n_pos_p = 0, 0
        eval_band: tuple[float, float, float, float] | None = None  # (y_lo, y_hi, pct, max_iqr)

        # Tier 1: Try bilateral clean outer walkways ONLY when genuine outer deck exists beyond the coaming edge!
        # Check whether points actually extend >0.35m outside the inner hold coaming rail (walkway-free vessels/trucks don't).
        b_mid_chk = b_pts[(b_pts[:, 0] > xl + x_margin) & (b_pts[:, 0] < xr - x_margin) & (np.abs(b_pts[:, 2]) < 0.55)]
        y_outer_p98 = float(np.percentile(np.abs(b_mid_chk[:, 1]), 98)) if len(b_mid_chk) > 200 else hw
        has_outer_deck = (not spec["is_compact"]) and (y_outer_p98 > hw + 0.50)
        if has_outer_deck:
            for lo_off, hi_off in ((0.25, 0.95), (0.05, 0.95)):
                px1, dz1, nn1, np1 = _collect_z_patches(hw + lo_off, hw + hi_off, pct=25.0, max_iqr=0.18)
                if nn1 >= 3 and np1 >= 3:
                    patch_x, patch_dz, n_neg_p, n_pos_p = px1, dz1, nn1, np1
                    z_lock_mode = "walkway_bilateral"
                    eval_band = (hw + lo_off, hw + hi_off, 25.0, 0.18)
                    break

        # Tier 2: Walkway-free fallback -> Coaming top rail / upper rigid rim crest (outermost steel wall edge!)
        if z_lock_mode == "rigid_icp_fallback":
            b_rim_cand = b_pts[(b_pts[:, 0] > xl + x_margin) & (b_pts[:, 0] < xr - x_margin) & (np.abs(b_pts[:, 2]) < 0.55)]
            hw_outer = max(hw, float(np.percentile(np.abs(b_rim_cand[:, 1]), 94))) if len(b_rim_cand) > 200 else hw
            rim_lo = max(0.35, hw_outer - 0.25)
            rim_hi = hw_outer + 0.35
            px2, dz2, nn2, np2 = _collect_z_patches(rim_lo, rim_hi, pct=88.0, max_iqr=0.30)
            if len(px2) >= 5:
                patch_x, patch_dz, n_neg_p, n_pos_p = px2, dz2, nn2, np2
                z_lock_mode = "coaming_rim_bilateral" if (nn2 >= 2 and np2 >= 2) else "coaming_rim_single_side"
                eval_band = (rim_lo, rim_hi, 88.0, 0.30)

        R_corr = np.eye(3)
        dz_corr = 0.0
        bilateral_ok = (n_neg_p >= 2 and n_pos_p >= 2)
        if len(patch_x) >= 5:
            px_arr = np.asarray(patch_x, dtype=np.float64)
            pdz_arr = np.asarray(patch_dz, dtype=np.float64)
            x_span_ov = float(px_arr[:, 0].max() - px_arr[:, 0].min())
            min_pitch_span = max(3.5, min(18.0, 0.40 * span_len))

            if bilateral_ok and x_span_ov >= min_pitch_span:
                cc, *_ = np.linalg.lstsq(px_arr, pdz_arr, rcond=None)
                for _ in range(6):
                    w = 1.0 / np.maximum(np.abs(pdz_arr - px_arr @ cc), 0.015)
                    cc, *_ = np.linalg.lstsq(px_arr * w[:, None], pdz_arr * w, rcond=None)
                dp_rad = -math.atan(float(cc[0]))
                dr_rad = math.atan(float(cc[1]))
                dz_corr = float(cc[2])
            elif (not bilateral_ok) and x_span_ov >= min_pitch_span:
                # Single-side observed: lock pitch & Z only (NEVER extrapolate roll from one side!)
                Axz = px_arr[:, [0, 2]]
                cc2, *_ = np.linalg.lstsq(Axz, pdz_arr, rcond=None)
                for _ in range(6):
                    w = 1.0 / np.maximum(np.abs(pdz_arr - Axz @ cc2), 0.015)
                    cc2, *_ = np.linalg.lstsq(Axz * w[:, None], pdz_arr * w, rcond=None)
                dp_rad = -math.atan(float(cc2[0]))
                dr_rad = 0.0
                dz_corr = float(cc2[1])
            elif bilateral_ok:
                # Short longitudinal overlap: lock roll & Z only (never extrapolate pitch!)
                A2 = px_arr[:, 1:3]
                cc2, *_ = np.linalg.lstsq(A2, pdz_arr, rcond=None)
                for _ in range(6):
                    w = 1.0 / np.maximum(np.abs(pdz_arr - A2 @ cc2), 0.015)
                    cc2, *_ = np.linalg.lstsq(A2 * w[:, None], pdz_arr * w, rcond=None)
                dp_rad = 0.0
                dr_rad = math.atan(float(cc2[0]))
                dz_corr = float(cc2[1])
            else:
                dp_rad, dr_rad = 0.0, 0.0
                dz_corr = float(np.median(pdz_arr))

            if abs(math.degrees(dp_rad)) < 2.0 and abs(math.degrees(dr_rad)) < 2.0 and abs(dz_corr) < 0.45:
                Ry = np.array([[math.cos(dp_rad), 0, math.sin(dp_rad)], [0, 1, 0], [-math.sin(dp_rad), 0, math.cos(dp_rad)]])
                Rx = np.array([[1, 0, 0], [0, math.cos(dr_rad), -math.sin(dr_rad)], [0, math.sin(dr_rad), math.cos(dr_rad)]])
                R_corr = Ry @ Rx
                a_pts = a_pts @ R_corr.T
                a_pts[:, 2] += dz_corr
                log_fn(
                    f"  [刚体高程精锁平 · {z_lock_mode}] 干净断面={len(patch_x)} (左{n_neg_p}/右{n_pos_p}), 跨度={x_span_ov:.1f}m | "
                    f"dpitch={math.degrees(dp_rad):+.3f}°, droll={math.degrees(dr_rad):+.3f}°, dz={dz_corr*100:+.2f}cm"
                )
        else:
            log_fn("  [刚体高程精锁平 · rigid_icp_fallback] 未检出足够双侧走道/围板断面，保留 6-DOF 刚体 ICP 高程结果")

        # Measure final bow-to-stern vertical RMS residual on 5m cross-sections of the matched rigid reference surface
        diffs_chk: list[float] = []
        if eval_band is not None:
            ey_lo, ey_hi, epct, _eiqr = eval_band
            sec_step = max(1.5, min(5.0, span_len / 8.0))
            for x0 in np.arange(xl + min(3.0, 0.12 * span_len), xr - min(2.0, 0.10 * span_len), sec_step):
                ma = (np.abs(a_pts[:, 0] - x0) < sec_step * 0.5) & (np.abs(a_pts[:, 1]) > ey_lo) & (np.abs(a_pts[:, 1]) < ey_hi) & (np.abs(a_pts[:, 2]) < 0.50)
                mb = (np.abs(b_pts[:, 0] - x0) < sec_step * 0.5) & (np.abs(b_pts[:, 1]) > ey_lo) & (np.abs(b_pts[:, 1]) < ey_hi) & (np.abs(b_pts[:, 2]) < 0.50)
                if int(ma.sum()) >= 25 and int(mb.sum()) >= 25:
                    diffs_chk.append(float(np.percentile(a_pts[ma, 2], epct) - np.percentile(b_pts[mb, 2], epct)))
        rim_z_rms_cm = float(math.sqrt(np.mean(np.square(diffs_chk))) * 100.0) if len(diffs_chk) >= 3 else float(ev.inlier_rmse * 100.0)
        log_fn(f"  [刚体高程检验 · {z_lock_mode}] 首中尾高程 RMS 残差 = {rim_z_rms_cm:.2f} cm（有效比对断面 {len(diffs_chk)} 处）")

        # 5) Auto-Detect Common Inner Cargo-Hold ROI from straight, leveled BEFORE empty steel hull!
        #    a) Side-wall Y boundaries: use longitudinal persistence along X (immune to mid-hold transverse
        #       portal girders / beams that span Y at Z≈0 in a single narrow X slice!).
        x_in_lo = xl + min(4.0, 0.12 * span_len)
        x_in_hi = xr - min(4.0, 0.12 * span_len)
        if x_in_hi <= x_in_lo + 2.0:
            x_in_lo, x_in_hi = xl + 0.5, xr - 0.5
        b_wall_y = b_pts[
            (b_pts[:, 0] >= x_in_lo) & (b_pts[:, 0] <= x_in_hi)
            & (np.abs(b_pts[:, 1]) <= hw + 1.5)
            & (b_pts[:, 2] >= -0.10) & (b_pts[:, 2] <= 0.35)
        ]
        y_res = 0.05
        y_lo_scan, y_hi_scan = -(hw + 1.2), hw + 1.2
        ys_scan = np.arange(y_lo_scan, y_hi_scan + 1e-6, y_res)
        ny_s = len(ys_scan)
        n_xsec = 20
        y_wall_L = -(hw - 0.1)
        y_wall_R = hw - 0.1
        if len(b_wall_y) > 200 and ny_s > 20:
            ix_s = np.clip(
                np.floor((b_wall_y[:, 0] - x_in_lo) / max(x_in_hi - x_in_lo, 1e-3) * n_xsec).astype(np.int32),
                0, n_xsec - 1,
            )
            iy_s = np.clip(np.round((b_wall_y[:, 1] - y_lo_scan) / y_res).astype(np.int32), 0, ny_s - 1)
            occ_xy = np.zeros((n_xsec, ny_s), dtype=np.int32)
            np.add.at(occ_xy, (ix_s, iy_s), 1)
            # Dilate slightly along Y (+-1 bin = +-5cm) so razor-thin vertical walls stay continuous
            occ_bin = ndi.binary_dilation(occ_xy >= 2, structure=np.ones((1, 3)))
            persist_y = occ_bin.mean(axis=0)  # fraction of ship length occupied by wall/rim at each Y
            # Walk OUTWARD from hold center so the FIRST persistent longitudinal wall (>=45% of hold length)
            # locks the exact inner vertical coaming face (ignoring 1-slice transverse beams AND outer walkways!)
            y_inner_guard = max(1.0, hw * 0.45)
            j_center_l = int(np.searchsorted(ys_scan, -y_inner_guard, side="right")) - 1
            j_center_r = int(np.searchsorted(ys_scan, y_inner_guard, side="left"))
            found_L = False
            for j in range(max(0, j_center_l), -1, -1):
                if persist_y[j] >= 0.45:
                    y_wall_L = float(ys_scan[j])
                    found_L = True
                    break
            found_R = False
            for j in range(min(ny_s - 1, j_center_r), ny_s):
                if persist_y[j] >= 0.45:
                    y_wall_R = float(ys_scan[j])
                    found_R = True
                    break
            # Fallback if sparse scan had <45% longitudinal coverage
            if not found_L:
                cand_l = np.where((ys_scan < -y_inner_guard) & (persist_y >= 0.20))[0]
                if len(cand_l):
                    y_wall_L = float(ys_scan[cand_l[-1]])
            if not found_R:
                cand_r = np.where((ys_scan > y_inner_guard) & (persist_y >= 0.20))[0]
                if len(cand_r):
                    y_wall_R = float(ys_scan[cand_r[0]])

        #    b) Bow/stern end-wall X boundaries: detect transverse bulkheads directly in upper-interior wall band
        #       (immune to large empty-floor water holes that truncate floor-based masks AND immune to stray
        #       deep points outside thin end bulkheads!).
        y_in_lo = y_wall_L + min(0.40, 0.10 * (y_wall_R - y_wall_L))
        y_in_hi = y_wall_R - min(0.40, 0.10 * (y_wall_R - y_wall_L))
        b_in_y = b_pts[(b_pts[:, 1] >= y_in_lo) & (b_pts[:, 1] <= y_in_hi)]
        z_floor_p10 = float(np.percentile(b_in_y[:, 2], 10)) if len(b_in_y) > 200 else -3.0
        z_end_lo = max(-1.80, min(-0.50, z_floor_p10 + 0.35))
        z_end_hi = -0.15

        x_lo_scan, x_hi_scan = xl - 5.0, xr + 5.0
        x_res = 0.15
        xs_end = np.arange(x_lo_scan, x_hi_scan + 1e-6, x_res)
        nx_e = len(xs_end)
        n_ysec = 16
        b_end_band = b_in_y[
            (b_in_y[:, 0] >= x_lo_scan) & (b_in_y[:, 0] <= x_hi_scan)
            & (b_in_y[:, 2] >= z_end_lo) & (b_in_y[:, 2] <= z_end_hi)
        ]

        x_wall_bow, x_wall_stern = float(xl), float(xr)
        end_detected = False
        if len(b_end_band) > 150 and nx_e > 20:
            ix_e = np.clip(np.round((b_end_band[:, 0] - x_lo_scan) / x_res).astype(np.int32), 0, nx_e - 1)
            iy_e = np.clip(
                np.floor((b_end_band[:, 1] - y_in_lo) / max(y_in_hi - y_in_lo, 1e-3) * n_ysec).astype(np.int32),
                0, n_ysec - 1,
            )
            occ_end = np.zeros((nx_e, n_ysec), dtype=np.int32)
            np.add.at(occ_end, (ix_e, iy_e), 1)
            occ_end_bin = ndi.binary_dilation(occ_end >= 2, structure=np.ones((3, 1)))
            span_y_frac = occ_end_bin.mean(axis=1)  # fraction of hold width occupied at each X slice

            # Find transverse wall clusters spanning >=40% of hold width
            wall_x_mask = span_y_frac >= 0.40
            wlbl, wn = ndi.label(wall_x_mask)
            # Candidate end-wall segments: (x_outer_edge, x_inner_edge_from_L, x_inner_edge_from_R, peak_frac)
            wall_segs: list[tuple[float, float, float]] = []
            for cid in range(1, wn + 1):
                idxs = np.where(wlbl == cid)[0]
                if len(idxs) == 0:
                    continue
                x_left_edge = float(xs_end[idxs[0]])
                x_right_edge = float(xs_end[idxs[-1]])
                pk = float(span_y_frac[idxs].max())
                wall_segs.append((x_left_edge, x_right_edge, pk))

            # Pick the transverse bulkheads closest to the hull skeleton's bow/stern ends (xl, xr),
            # avoiding both mid-hold portal beams AND exterior bow/stern deck superstructures!
            if len(wall_segs) >= 2:
                x_win = max(3.5, min(6.0, 0.20 * span_len))
                left_cands = [s for s in wall_segs if abs(s[0] - xl) <= x_win and s[2] >= 0.45]
                right_cands = [s for s in wall_segs if abs(s[1] - xr) <= x_win and s[2] >= 0.45]
                if left_cands and right_cands:
                    # Pick segment closest to xl (bow bulkhead) and closest to xr (stern bulkhead)
                    best_L = min(left_cands, key=lambda s: abs(0.5 * (s[0] + s[1]) - xl))
                    best_R = min(right_cands, key=lambda s: abs(0.5 * (s[0] + s[1]) - xr))
                    cand_bow = best_L[0]
                    cand_stern = best_R[1]
                    if cand_stern - cand_bow >= max(3.0, 0.55 * span_len):
                        x_wall_bow, x_wall_stern = cand_bow, cand_stern
                        end_detected = True

        # Graceful fallback to deep-basin scan ONLY if transverse end bulkheads weren't both detected
        if not end_detected:
            b_ctr_x = b_in_y[(b_in_y[:, 0] > xl - 5.0) & (b_in_y[:, 0] < xr + 5.0) & (b_in_y[:, 2] < 0.8)]
            xs_scan = np.arange(xl - 4.0, xr + 4.01, 0.10)
            z_prof_x = np.array([
                float(np.percentile(b_ctr_x[np.abs(b_ctr_x[:, 0] - x) < 0.08, 2], 20)) if np.sum(np.abs(b_ctr_x[:, 0] - x) < 0.08) > 10 else np.nan
                for x in xs_scan
            ])
            deep_mask = np.isfinite(z_prof_x) & (z_prof_x < -0.70)
            deep_closed = ndi.binary_closing(deep_mask, iterations=2)
            dlbl, dn = ndi.label(deep_closed)
            if dn > 0:
                dsizes = ndi.sum(deep_closed, dlbl, range(1, dn + 1))
                best_cid = 1 + int(np.argmax(dsizes))
                basin_idx = np.where(dlbl == best_cid)[0]
                i_lo, i_hi = int(basin_idx[0]), int(basin_idx[-1])
                while i_lo > 0 and np.isfinite(z_prof_x[i_lo - 1]) and z_prof_x[i_lo - 1] < -0.45:
                    i_lo -= 1
                while i_hi < len(xs_scan) - 1 and np.isfinite(z_prof_x[i_hi + 1]) and z_prof_x[i_hi + 1] < -0.45:
                    i_hi += 1
                x_wall_bow = float(xs_scan[i_lo])
                x_wall_stern = float(xs_scan[i_hi])

        roi_bounds = {
            "x_min": round(x_wall_bow + 0.10, 3),
            "x_max": round(x_wall_stern - 0.10, 3),
            "y_min": round(y_wall_L + 0.08, 3),
            "y_max": round(y_wall_R - 0.08, 3),
        }
        roi_len = roi_bounds["x_max"] - roi_bounds["x_min"]
        roi_wid = roi_bounds["y_max"] - roi_bounds["y_min"]

        # Check longitudinal coverage of AFTER inside the empty-hold ROI (catches missing bow/stern halves!)
        a_in_roi = a_pts[
            (a_pts[:, 0] >= roi_bounds["x_min"]) & (a_pts[:, 0] <= roi_bounds["x_max"])
            & (a_pts[:, 1] >= roi_bounds["y_min"]) & (a_pts[:, 1] <= roi_bounds["y_max"])
            & (a_pts[:, 2] > -10.0) & (a_pts[:, 2] < 4.0)
        ]
        x_bins_cov = np.arange(roi_bounds["x_min"], roi_bounds["x_max"], 1.0)
        if len(x_bins_cov) > 0 and len(a_in_roi) > 0:
            cov_hits = sum(int(np.sum((a_in_roi[:, 0] >= xb) & (a_in_roi[:, 0] < xb + 1.0)) >= 30) for xb in x_bins_cov)
            after_x_coverage_pct = round(cov_hits / len(x_bins_cov) * 100.0, 1)
        else:
            after_x_coverage_pct = 0.0

        alignment_warnings: list[str] = []
        if rim_z_rms_cm > 8.0:
            alignment_warnings.append(f"走道高程残差偏大 ({rim_z_rms_cm:.2f}cm > 8cm)，请检查前后配准质检图")
        if after_x_coverage_pct < 75.0:
            alignment_warnings.append(
                f"装沙点云仅覆盖货舱长度的 {after_x_coverage_pct:.1f}%（存在整段船头或船尾缺失），"
                f"请先检查装沙多站配准是否遗漏过渡站位或发生船体折叠！"
            )
        log_fn(
            f"  [自动公共货舱 ROI] X=[{roi_bounds['x_min']:.2f}, {roi_bounds['x_max']:.2f}] (长 {roi_len:.2f}m) | "
            f"Y=[{roi_bounds['y_min']:.2f}, {roi_bounds['y_max']:.2f}] (宽 {roi_wid:.2f}m) | 面积 {roi_len*roi_wid:.1f}m² | "
            f"装沙船长覆盖率={after_x_coverage_pct:.1f}%"
        )
        for w_msg in alignment_warnings:
            log_fn(f"  [⚠️ 告警] {w_msg}")

        # Build exact composite 4x4 transform from raw AFTER -> canonical leveled BEFORE frame
        T_after_final = _make_T(R_corr, [0.0, 0.0, dz_corr]) @ T_a2b @ Ta

        # Save fast binary NPZ for Step 4 Volume Calculation (< 6s!)
        npz_path = output_dir / "aligned_pair_canonical.npz"
        np.savez_compressed(
            npz_path,
            a_pts=a_pts.astype(np.float32),
            b_pts=b_pts.astype(np.float32),
            T_after_final=T_after_final,
            T_before_final=T_before_final,
        )

        # Save individual aligned PCDs
        before_aligned_pcd = output_dir / "before_aligned.pcd"
        after_aligned_pcd = output_dir / "after_aligned.pcd"
        pc_b = o3d.geometry.PointCloud()
        pc_b.points = o3d.utility.Vector3dVector(b_pts)
        write_legacy_pcd_safe(pc_b, before_aligned_pcd, stage_dir, compressed=True)

        pc_a = o3d.geometry.PointCloud()
        pc_a.points = o3d.utility.Vector3dVector(a_pts)
        write_legacy_pcd_safe(pc_a, after_aligned_pcd, stage_dir, compressed=True)

        # Save uncropped full-ship visual QC merged PCD (warm red-orange BEFORE + cool cyan-blue intensity-shaded AFTER!)
        b_full_fin = _apply_T(b_raw_full, T_before_final)
        a_full_fin = _apply_T(a_raw_full, T_after_final)

        pc_a_qc = o3d.geometry.PointCloud()
        pc_a_qc.points = o3d.utility.Vector3dVector(a_full_fin)
        if a_int_full is not None and len(a_int_full) == len(a_full_fin):
            p2, p98 = np.percentile(a_int_full, [2, 98])
            sh_a = 0.35 + 0.65 * np.clip((a_int_full - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
        else:
            sh_a = 0.40 + 0.60 * np.clip((a_full_fin[:, 2] + 4.5) / 6.5, 0.0, 1.0)
        pc_a_qc.colors = o3d.utility.Vector3dVector(np.c_[0.10 * sh_a, 0.75 * sh_a, 1.00 * sh_a])
        if len(a_full_fin) > 1_200_000:
            pc_a_qc = pc_a_qc.voxel_down_sample(0.03)
        a_qc_xyz = np.asarray(pc_a_qc.points)
        a_qc_rgb = np.asarray(pc_a_qc.colors)

        if b_int_full is not None and len(b_int_full) == len(b_full_fin):
            p2, p98 = np.percentile(b_int_full, [2, 98])
            sh_b = 0.38 + 0.62 * np.clip((b_int_full - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
        else:
            sh_b = 0.40 + 0.60 * np.clip((b_full_fin[:, 2] + 4.5) / 6.5, 0.0, 1.0)
        b_qc_rgb = np.c_[1.00 * sh_b, 0.28 * sh_b, 0.14 * sh_b]

        merged_qc_pcd = output_dir / "before_after_merged_qc.pcd"
        pc_m = o3d.geometry.PointCloud()
        pc_m.points = o3d.utility.Vector3dVector(np.vstack([b_full_fin, a_qc_xyz]))
        pc_m.colors = o3d.utility.Vector3dVector(np.clip(np.vstack([b_qc_rgb, a_qc_rgb]), 0.0, 1.0))
        write_legacy_pcd_safe(pc_m, merged_qc_pcd, stage_dir, compressed=True)

        # Save 3-panel visual alignment QC PNG
        report_png = output_dir / "before_after_alignment_check.png"
        _save_alignment_qc_plot(
            a_pts, b_pts, roi_bounds,
            ev.fitness, ev.inlier_rmse * 100.0, rim_z_rms_cm,
            roll_deg, pitch_deg, yaw_deg, report_png,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"=== 前后刚体配准完成（耗时 {elapsed:.1f}s）===")
    log_fn(f"  原貌合并质检点云：{merged_qc_pcd}")
    log_fn(f"  配准质检图：{report_png}")

    return {
        "status": "success",
        "elapsed_seconds": round(elapsed, 2),
        "best_flip_deg": float(best_flip),
        "fitness_10cm": round(float(ev.fitness), 4),
        "rmse_cm": round(float(ev.inlier_rmse * 100.0), 2),
        "rim_z_rms_cm": round(rim_z_rms_cm, 2),
        "z_lock_mode": z_lock_mode,
        "euler_deg": {"roll": round(roll_deg, 3), "pitch": round(pitch_deg, 3), "yaw": round(yaw_deg, 3)},
        "roi_bounds": roi_bounds,
        "roi_length_m": round(roi_len, 2),
        "roi_width_m": round(roi_wid, 2),
        "roi_area_m2": round(roi_len * roi_wid, 2),
        "after_x_coverage_pct": after_x_coverage_pct,
        "warnings": alignment_warnings,
        "T_before_final": T_before_final.tolist(),
        "T_after_final": T_after_final.tolist(),
        "output_path": str(merged_qc_pcd),
        "aligned_npz_path": str(npz_path),
        "before_aligned_path": str(before_aligned_pcd),
        "after_aligned_path": str(after_aligned_pcd),
        "report_png": str(report_png),
    }


def _save_alignment_qc_plot(
    a_pts: np.ndarray,
    b_pts: np.ndarray,
    roi: dict[str, float],
    fitness: float,
    rmse_cm: float,
    rim_z_rms_cm: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    out_png: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    xl, xr = roi["x_min"], roi["x_max"]
    yl, yr = roi["y_min"], roi["y_max"]
    am = a_pts[(np.abs(a_pts[:, 1]) < yr + 3.0) & (a_pts[:, 0] > xl - 14.0) & (a_pts[:, 0] < xr + 12.0) & (a_pts[:, 2] > -5.5) & (a_pts[:, 2] < 5.5)]
    bm = b_pts[(np.abs(b_pts[:, 1]) < yr + 3.0) & (b_pts[:, 0] > xl - 14.0) & (b_pts[:, 0] < xr + 12.0) & (b_pts[:, 2] > -5.5) & (b_pts[:, 2] < 5.5)]

    fig, axes = plt.subplots(3, 1, figsize=(16, 12.5), dpi=130)

    sa = max(1, len(am) // 90000)
    sb = max(1, len(bm) // 90000)
    axes[0].scatter(am[::sa, 0], am[::sa, 1], s=0.35, c="#1f77b4", alpha=0.45, label="装沙后（6-DOF 对齐）")
    axes[0].scatter(bm[::sb, 0], bm[::sb, 1], s=0.35, c="#d62728", alpha=0.45, label="装沙前（空仓基准）")
    axes[0].add_patch(Rectangle((xl, yl), xr - xl, yr - yl, fill=False, edgecolor="#00e676", lw=2.0, ls="--", label="自动公共货舱 ROI"))
    axes[0].set_title(
        f"前后刚体船壳 6-DOF 配准俯视图 | fitness@10cm={fitness:.3f}, RMSE={rmse_cm:.2f}cm, 走道高程 RMS={rim_z_rms_cm:.2f}cm "
        f"| 补偿 roll={roll_deg:+.2f}°, pitch={pitch_deg:+.2f}°",
        fontsize=11, fontweight="bold",
    )
    axes[0].set_aspect("equal", "box")
    axes[0].legend(markerscale=10, loc="upper right")
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(bm[::sb, 0], bm[::sb, 2], s=0.35, c="#d62728", alpha=0.45, label="装沙前空仓")
    axes[1].scatter(am[::sa, 0], am[::sa, 2], s=0.35, c="#1f77b4", alpha=0.45, label="装沙后沙面")
    axes[1].set_title("侧视叠合图 (X-Z)：检查船头结构、50m 舱口围板与船尾端墙是否水平锁死", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("船长 X (m)")
    axes[1].set_ylabel("相对走道面高程 Z (m)")
    axes[1].legend(markerscale=10, loc="upper right")
    axes[1].grid(True, alpha=0.25)

    xc = 0.5 * (xl + xr)
    acs = am[np.abs(am[:, 0] - xc) < 1.5]
    bcs = bm[np.abs(bm[:, 0] - xc) < 1.5]
    axes[2].scatter(bcs[:, 1], bcs[:, 2], s=1.0, c="#d62728", alpha=0.6, label="装沙前中舱切片")
    axes[2].scatter(acs[::max(1, len(acs) // 8000), 1], acs[::max(1, len(acs) // 8000), 2], s=1.0, c="#1f77b4", alpha=0.6, label="装沙后中舱切片")
    axes[2].axvline(yl, color="#00c853", ls="--", lw=1.5)
    axes[2].axvline(yr, color="#00c853", ls="--", lw=1.5, label="公共内腔 Y 边界")
    axes[2].set_title(f"船中横截面叠合 (X={xc:.1f}±1.5m)：检查两侧围板走道与沙面扣合精度", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("船宽 Y (m)")
    axes[2].set_ylabel("Z (m)")
    axes[2].set_aspect("equal", "box")
    axes[2].legend(markerscale=6, loc="lower right")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=130)
    plt.close(fig)


# ==============================================================================
# Step 4: Dual Physics-Aware Hole Filling + 2.5D DEM Cut-Fill Volume Calculation
# ==============================================================================

def _rasterize_robust(
    pts: np.ndarray,
    x_min: float,
    y_min: float,
    nx: int,
    ny: int,
    res: float,
    z_lo: float,
    z_hi: float,
    pct: float = 50.0,
    min_pts: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    m = (
        (pts[:, 0] >= x_min) & (pts[:, 0] < x_min + nx * res)
        & (pts[:, 1] >= y_min) & (pts[:, 1] < y_min + ny * res)
        & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    )
    p = pts[m]
    grid = np.full(nx * ny, np.nan, dtype=np.float64)
    if len(p) == 0:
        return grid.reshape(nx, ny), m
    ix = np.clip(np.floor((p[:, 0] - x_min) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((p[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
    flat = ix * ny + iy
    order = np.argsort(flat)
    flat_s = flat[order]
    z_s = p[order, 2]
    uniq, idx, counts = np.unique(flat_s, return_index=True, return_counts=True)
    for u, i0, c in zip(uniq, idx, counts):
        if c >= min_pts:
            grid[u] = float(np.percentile(z_s[i0:i0 + c], pct))
    return grid.reshape(nx, ny), m


def _clean_dem(Z: np.ndarray, max_dev: float = 0.35, min_comp_cells: int = 20, erode_holes: int = 0) -> np.ndarray:
    Z = Z.copy()
    valid = ~np.isnan(Z)
    lbl, ncomp = ndi.label(valid)
    if ncomp > 0:
        sizes = ndi.sum(valid, lbl, range(1, ncomp + 1))
        for cid, sz in enumerate(sizes, 1):
            if sz < min_comp_cells:
                Z[lbl == cid] = np.nan
    valid = ~np.isnan(Z)
    Z0 = np.where(valid, Z, 0.0)
    w = valid.astype(np.float64)
    k = np.ones((7, 7), dtype=np.float64)
    s_z = ndi.convolve(Z0, k, mode="constant", cval=0.0)
    s_w = ndi.convolve(w, k, mode="constant", cval=0.0)
    local_mean = np.where(s_w > 5, s_z / np.maximum(s_w, 1.0), Z)
    Z[valid & (np.abs(Z - local_mean) > max_dev)] = np.nan
    if erode_holes > 0:
        holes = np.isnan(Z)
        hlbl, hn = ndi.label(holes)
        big_holes = np.zeros_like(holes)
        if hn > 0:
            hsizes = ndi.sum(holes, hlbl, range(1, hn + 1))
            for cid, sz in enumerate(hsizes, 1):
                if sz >= 40:
                    big_holes |= (hlbl == cid)
        if np.any(big_holes):
            Z[ndi.binary_dilation(big_holes, iterations=erode_holes)] = np.nan
    return Z


def _fill_linear_tin(Z: np.ndarray, XX: np.ndarray, YY: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(Z)
    if not np.any(valid):
        raise ValueError("公共货舱 ROI 内无有效点云，请检查前后配准结果或 ROI 边界")
    out = Z.copy()
    miss = ~valid
    if np.any(miss):
        interp = LinearNDInterpolator(np.c_[XX[valid], YY[valid]], Z[valid])
        out[miss] = interp(XX[miss], YY[miss])
        if np.isnan(out).any():
            _, idx = ndi.distance_transform_edt(np.isnan(out), return_indices=True)
            out = out[tuple(idx)]
    return out


def _fill_harmonic(Z: np.ndarray) -> np.ndarray:
    """Fast vectorized harmonic (Laplace) hole filler — never hangs even at grid_res=0.05m / 150k+ missing cells!"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg

    out = Z.copy()
    nx, ny = Z.shape
    miss = np.isnan(out)
    if not np.any(miss):
        return out
    valid = ~miss
    if not np.any(valid):
        return np.zeros_like(out)

    miss_idx = np.argwhere(miss)
    n_miss = len(miss_idx)
    id_map = np.full((nx, ny), -1, dtype=np.int32)
    id_map[miss_idx[:, 0], miss_idx[:, 1]] = np.arange(n_miss, dtype=np.int32)

    ii = miss_idx[:, 0]
    jj = miss_idx[:, 1]
    k_all = np.arange(n_miss, dtype=np.int32)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    deg = np.zeros(n_miss, dtype=np.float64)
    b = np.zeros(n_miss, dtype=np.float64)

    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ni = ii + di
        nj = jj + dj
        in_b = (ni >= 0) & (ni < nx) & (nj >= 0) & (nj < ny)
        k_in = k_all[in_b]
        ni_in, nj_in = ni[in_b], nj[in_b]
        deg[k_in] += 1.0
        nk = id_map[ni_in, nj_in]
        is_unk = nk >= 0
        if np.any(is_unk):
            rows_list.append(k_in[is_unk])
            cols_list.append(nk[is_unk])
            vals_list.append(np.full(int(is_unk.sum()), -1.0, dtype=np.float64))
        is_kno = ~is_unk
        if np.any(is_kno):
            np.add.at(b, k_in[is_kno], out[ni_in[is_kno], nj_in[is_kno]])

    rows_list.append(k_all)
    cols_list.append(k_all)
    vals_list.append(deg)

    A = coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_miss, n_miss),
    ).tocsr()

    if n_miss <= 12000:
        sol = spsolve(A, b)
    else:
        _, nn_idx = ndi.distance_transform_edt(miss, return_indices=True)
        x0 = out[tuple(nn_idx)][ii, jj]
        try:
            sol, _ = cg(A, b, x0=x0, rtol=1e-4, maxiter=500)
        except TypeError:
            sol, _ = cg(A, b, x0=x0, tol=1e-4, maxiter=500)

    out[ii, jj] = sol
    return out


def run_dual_fill_volume_calculation(
    aligned_npz_path: Path | None,
    before_aligned_path: Path | None,
    after_aligned_path: Path | None,
    roi_bounds: dict[str, float],
    output_dir: Path,
    grid_res: float = 0.10,
    before_fill_mode: str = "auto",
    after_fill_mode: str = "harmonic",
    rim_z_rms_cm: float = 0.0,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Compute sand volume inside common ROI using dual physics-aware hole filling & 2.5D DEM integration."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_fn("=== 开始双向物理补洞与 2.5D 栅格体积计算 ===")

    with tempfile.TemporaryDirectory() as td:
        stage_dir = Path(td)
        if aligned_npz_path and aligned_npz_path.is_file():
            data = np.load(aligned_npz_path)
            a_pts = data["a_pts"].astype(np.float64)
            b_pts = data["b_pts"].astype(np.float64)
        else:
            if not (before_aligned_path and after_aligned_path and before_aligned_path.is_file() and after_aligned_path.is_file()):
                raise FileNotFoundError("找不到前后配准生成的对齐点云文件，请先重新执行前后配准")
            b_pts = read_tensor_cloud_safe(before_aligned_path, stage_dir).point.positions.numpy().astype(np.float64)
            a_pts = read_tensor_cloud_safe(after_aligned_path, stage_dir).point.positions.numpy().astype(np.float64)

        x_min, x_max = float(roi_bounds["x_min"]), float(roi_bounds["x_max"])
        y_min, y_max = float(roi_bounds["y_min"]), float(roi_bounds["y_max"])
        if x_max <= x_min + 1.0 or y_max <= y_min + 1.0:
            raise ValueError(f"货舱 ROI 边界无效：X=[{x_min}, {x_max}], Y=[{y_min}, {y_max}]")

        res = float(grid_res)
        xs = np.arange(x_min + res / 2.0, x_max, res)
        ys = np.arange(y_min + res / 2.0, y_max, res)
        nx, ny = len(xs), len(ys)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        cell_area = res * res
        plan_area = nx * ny * cell_area
        log_fn(f"  公共货舱 ROI：X=[{x_min:.2f}, {x_max:.2f}] ({x_max-x_min:.2f}m) × Y=[{y_min:.2f}, {y_max:.2f}] ({y_max-y_min:.2f}m)")
        log_fn(f"  栅格配置：{res:.2f}m × {res:.2f}m，共 {nx}×{ny} = {nx*ny:,} 格，平面面积 {plan_area:.2f} m²")

        # 1) Rasterize & Fill BEFORE first so empty hull floor Zb_sel serves as the physical lower bound for AFTER!
        #    Supports deep large vessels down to -14m (no hardcoded -7m truncation).
        #    Use pct=50.0 (unbiased median, matching Za_raw) to avoid systematic downward bias on 45-deg sloped walls/hoppers;
        #    z_hi=0.60 and _clean_dem below already filter overhead beams and floating outliers.
        Zb_raw, mb_roi = _rasterize_robust(b_pts, x_min, y_min, nx, ny, res, z_lo=-14.0, z_hi=0.60, pct=50.0, min_pts=1)
        Zb_clean = _clean_dem(Zb_raw, max_dev=0.45, min_comp_cells=10, erode_holes=0)
        obs_b = float((~np.isnan(Zb_clean)).mean() * 100.0)

        # --- BEFORE Hole Filling: Linear TIN vs Symmetry + Periodic V-Hopper Template ---
        Zb_tin = _fill_linear_tin(Zb_clean, XX, YY)

        # Only apply lateral symmetry & periodic V-hopper fill in the interior away from sloped bow/stern end walls
        in_x_interior = (xs >= x_min + 1.8) & (xs <= x_max - 1.8)
        Zb_sym = Zb_clean.copy()
        y_mirror_j = np.round((-ys - ys[0]) / res).astype(np.int32)
        valid_m = (y_mirror_j >= 0) & (y_mirror_j < ny)
        Zb_flip = np.full_like(Zb_clean, np.nan)
        Zb_flip[:, valid_m] = Zb_clean[:, y_mirror_j[valid_m]]
        both_sym = (~np.isnan(Zb_clean)) & (~np.isnan(Zb_flip)) & in_x_interior[:, None]
        sym_err = float(np.median(np.abs(Zb_clean[both_sym] - Zb_flip[both_sym]))) if both_sym.sum() > 50 else 9.9
        if sym_err < 0.25:
            can_sym = np.isnan(Zb_sym) & (~np.isnan(Zb_flip)) & in_x_interior[:, None]
            Zb_sym[can_sym] = Zb_flip[can_sym]

        # Adaptive periodic V-hopper lag window (scales to vessel length instead of hardcoded 2.5..5.5m)
        roi_len_m = float(x_max - x_min)
        j_ctr = np.abs(ys) < 0.65
        prof = np.nanmean(Zb_tin[:, j_ctr], axis=1) if np.any(j_ctr) else np.nanmean(Zb_tin, axis=1)
        prof0 = prof - np.mean(prof)
        ac = np.correlate(prof0, prof0, mode="full")[nx - 1:]
        ac_norm = ac / max(float(ac[0]), 1e-6)
        lo_lag = max(5, int(round(max(1.5, 0.03 * roi_len_m) / res)))
        hi_lag = min(nx // 3, int(round(min(8.0, 0.18 * roi_len_m) / res)))
        Zb_per = Zb_sym.copy()
        period_m = 0.0
        if hi_lag > lo_lag + 2 and float(np.std(prof0)) > 0.25:
            p_lag = lo_lag + int(np.argmax(ac_norm[lo_lag:hi_lag]))
            if ac_norm[p_lag] > 0.35:
                period_m = p_lag * res
                for i, j in np.argwhere(np.isnan(Zb_per)):
                    if not in_x_interior[i]:
                        continue
                    vals = [
                        Zb_sym[i + k * p_lag, j]
                        for k in (-3, -2, -1, 1, 2, 3)
                        if 0 <= i + k * p_lag < nx and in_x_interior[i + k * p_lag] and not np.isnan(Zb_sym[i + k * p_lag, j])
                    ]
                    if len(vals) >= 2:
                        Zb_per[i, j] = float(np.median(vals))
                log_fn(f"  [空仓周期 V 斗检测] 检出节距 {period_m:.2f}m（自相关 {ac_norm[p_lag]:.2f}），已启用对称+周期模板补洞")
        Zb_template = _fill_linear_tin(Zb_per, XX, YY)
        Zb_sel = Zb_tin if before_fill_mode == "linear_tin" else Zb_template

        # 2) Adaptive Physical-Floor-Anchored AFTER Rasterization (supports half-loaded barges AND tall dry-sand peaks!)
        in_xy_a = (
            (a_pts[:, 0] >= x_min) & (a_pts[:, 0] < x_min + nx * res)
            & (a_pts[:, 1] >= y_min) & (a_pts[:, 1] < y_min + ny * res)
        )
        a_sub = a_pts[in_xy_a]
        if len(a_sub) > 0:
            ix_a = np.clip(np.floor((a_sub[:, 0] - x_min) / res).astype(np.int32), 0, nx - 1)
            iy_a = np.clip(np.floor((a_sub[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
            zb_at_a = Zb_sel[ix_a, iy_a]
            # Physical sand surface must lie >= empty floor - 0.25m (rejects underwater multipath ghosts)
            # and <= reasonable upper ceiling (rejects overhead crane booms / gantry beams)
            above_floor = a_sub[:, 2] >= (zb_at_a - 0.25)
            cand_z = a_sub[above_floor & (a_sub[:, 2] <= 6.5), 2]
            if len(cand_z) > 50:
                z_a_p95 = float(np.percentile(cand_z, 95))
                z_a_hi = min(6.5, max(2.0, z_a_p95 + 1.35))
            else:
                z_a_hi = 3.0
            keep_a_sub = above_floor & (a_sub[:, 2] <= z_a_hi)
            a_phys = a_sub[keep_a_sub]
            ma_roi = np.zeros(len(a_pts), dtype=bool)
            ma_roi[np.flatnonzero(in_xy_a)[keep_a_sub]] = True
            Za_raw, _ = _rasterize_robust(a_phys, x_min, y_min, nx, ny, res, z_lo=-14.0, z_hi=z_a_hi, pct=50.0, min_pts=2)
            # Recover sparse 1-point cells on valid half-loaded / steep sand slopes if needed
            if np.isnan(Za_raw).mean() > 0.35:
                Za_1pt, _ = _rasterize_robust(a_phys, x_min, y_min, nx, ny, res, z_lo=-14.0, z_hi=z_a_hi, pct=50.0, min_pts=1)
                Za_raw = np.where(np.isnan(Za_raw), Za_1pt, Za_raw)
        else:
            Za_raw = np.full((nx, ny), np.nan, dtype=np.float64)
            ma_roi = np.zeros(len(a_pts), dtype=bool)

        Za_clean = _clean_dem(Za_raw, max_dev=0.35, min_comp_cells=30, erode_holes=1)
        obs_a = float((~np.isnan(Za_clean)).mean() * 100.0)
        log_fn(f"  实测覆盖率：空仓 {obs_b:.2f}%（空洞 {100-obs_b:.2f}%）| 装沙 {obs_a:.2f}%（水面空洞 {100-obs_a:.2f}%）")

        # --- AFTER Hole Filling: Harmonic vs Water-Clamped vs Linear TIN ---
        Za_harm = _fill_harmonic(Za_clean)
        Za_water = Za_harm.copy()
        holes_a = np.isnan(Za_clean)
        hlbl, hn = ndi.label(holes_a)
        major_holes = []
        for cid in range(1, hn + 1):
            comp = hlbl == cid
            sz = int(comp.sum())
            if sz >= int(round(0.5 / cell_area)):
                ring = ndi.binary_dilation(comp, iterations=2) & (~holes_a)
                if ring.sum() > 5:
                    z_ring = Za_clean[ring]
                    Za_water[comp] = np.minimum(Za_harm[comp], float(np.percentile(z_ring, 25)))
                    major_holes.append({
                        "area_m2": round(sz * cell_area, 2),
                        "x_range": [round(float(XX[comp].min()), 1), round(float(XX[comp].max()), 1)],
                        "y_range": [round(float(YY[comp].min()), 1), round(float(YY[comp].max()), 1)],
                    })
        if major_holes:
            log_fn(f"  [装沙水面空洞] 检出 {len(major_holes)} 处主要积水洞（面积>=0.5m²），最大 {max(h['area_m2'] for h in major_holes):.2f} m²")
        Za_tin = _fill_linear_tin(Za_clean, XX, YY)

        # Select primary filled DEMs according to user mode (Zb_sel already chosen above)
        if after_fill_mode == "water_clamped":
            Za_sel = Za_water
        elif after_fill_mode == "linear_tin":
            Za_sel = Za_tin
        else:
            Za_sel = Za_harm
        Za_sel = np.maximum(Za_sel, Zb_sel)

        def _vol(za: np.ndarray, zb: np.ndarray) -> tuple[float, np.ndarray]:
            dz = np.maximum(0.0, za - zb)
            return float(dz.sum() * cell_area), dz

        vol_primary, dZ_sel = _vol(Za_sel, Zb_sel)
        v_models = {
            "sym_periodic__harmonic": round(_vol(Za_harm, Zb_template)[0], 2),
            "sym_periodic__water_clamped": round(_vol(Za_water, Zb_template)[0], 2),
            "linear_tin__harmonic": round(_vol(Za_harm, Zb_tin)[0], 2),
            "sym_periodic__linear_tin": round(_vol(Za_tin, Zb_template)[0], 2),
            "linear_tin__water_clamped": round(_vol(Za_water, Zb_tin)[0], 2),
        }
        v_vals = list(v_models.values())
        v_spread_pm = 0.5 * (max(v_vals) - min(v_vals))
        v_z_unc = (rim_z_rms_cm / 100.0) * plan_area if rim_z_rms_cm > 0 else 0.0

        both_obs = (~np.isnan(Zb_clean)) & (~np.isnan(Za_clean))
        v_obs_only = float(np.maximum(0.0, Za_clean[both_obs] - Zb_clean[both_obs]).sum() * cell_area)
        v_filled_part = vol_primary - v_obs_only

        volume_warnings: list[str] = []
        max_hole_m2 = max((h["area_m2"] for h in major_holes), default=0.0)
        if rim_z_rms_cm > 8.0:
            volume_warnings.append(f"前后配准刚体高程残差偏大 ({rim_z_rms_cm:.2f}cm)，高程误差带达 ±{v_z_unc:.1f}m³，建议先复核前后配准图")
        if obs_a < 65.0:
            volume_warnings.append(f"装沙实测覆盖率仅 {obs_a:.1f}%（缺失 {100.0-obs_a:.1f}%），可能存在装沙多站配准缺失/折叠，方量不可直接用于结算")
        if max_hole_m2 > max(80.0, 0.20 * plan_area):
            volume_warnings.append(f"装沙表面存在超大单块空洞（{max_hole_m2:.1f}m²，占舱面积 {max_hole_m2/max(plan_area,1.0)*100:.1f}%），请核查装沙点云完整性")
        volume_trust_ok = (rim_z_rms_cm <= 10.0) and (obs_a >= 65.0) and (max_hole_m2 <= max(85.0, 0.22 * plan_area))

        log_fn("-" * 64)
        log_fn(f"  【最终沙方量】 {vol_primary:.2f} m³ （平均沙厚 {dZ_sel.mean():.2f}m，最深 {dZ_sel.max():.2f}m）")
        log_fn(f"  双实测区贡献：{v_obs_only:.2f} m³ ({both_obs.mean()*100:.1f}%) | 补洞区贡献：{v_filled_part:.2f} m³ ({(1-both_obs.mean())*100:.1f}%)")
        log_fn(f"  5 种补洞模型范围：{min(v_vals):.2f} ~ {max(v_vals):.2f} m³ (±{v_spread_pm:.2f} m³ = ±{v_spread_pm/max(vol_primary,1e-6)*100:.2f}%)")
        if v_z_unc > 0:
            log_fn(f"  走道高程锁平误差带：±{rim_z_rms_cm:.2f}cm × {plan_area:.0f}m² = ±{v_z_unc:.1f} m³ (±{v_z_unc/max(vol_primary,1e-6)*100:.2f}%)")
        for w_msg in volume_warnings:
            log_fn(f"  [⚠️ 质量告警] {w_msg}")
        log_fn("-" * 64)

        # Export color-coded ROI unfilled & filled PCDs
        def _sample_holes(Z_f: np.ndarray, hmask: np.ndarray, fine_res: float = 0.05) -> np.ndarray:
            if not np.any(hmask):
                return np.empty((0, 3), dtype=np.float64)
            interp_z = RegularGridInterpolator((xs, ys), Z_f, bounds_error=False, fill_value=None)
            xf = np.arange(x_min + fine_res / 2.0, x_max, fine_res)
            yf = np.arange(y_min + fine_res / 2.0, y_max, fine_res)
            XF, YF = np.meshgrid(xf, yf, indexing="ij")
            ix = np.clip(np.floor((XF - x_min) / res).astype(np.int32), 0, nx - 1)
            iy = np.clip(np.floor((YF - y_min) / res).astype(np.int32), 0, ny - 1)
            in_h = hmask[ix, iy]
            xy_h = np.c_[XF[in_h], YF[in_h]]
            return np.c_[xy_h, interp_z(xy_h)]

        def _filter_obs_pts(pts: np.ndarray, m_roi: np.ndarray, Z_c: np.ndarray, max_dz: float) -> np.ndarray:
            p = pts[m_roi]
            if len(p) == 0:
                return p
            ix = np.clip(np.floor((p[:, 0] - x_min) / res).astype(np.int32), 0, nx - 1)
            iy = np.clip(np.floor((p[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
            zc = Z_c[ix, iy]
            return p[(~np.isnan(zc)) & (np.abs(p[:, 2] - zc) <= max_dz)]

        def _save_colored_pcd(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(xyz)
            pc.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))
            write_legacy_pcd_safe(pc, path, stage_dir, compressed=True)

        b_obs_pts = _filter_obs_pts(b_pts, mb_roi, Zb_clean, 0.40)
        a_obs_pts = _filter_obs_pts(a_pts, ma_roi, Za_clean, 0.30)
        b_hole_pts = _sample_holes(Zb_sel, np.isnan(Zb_clean), fine_res=0.05)
        a_hole_pts = _sample_holes(Za_sel, np.isnan(Za_clean), fine_res=0.05)

        p_b_unf = output_dir / "01_before_roi_unfilled.pcd"
        p_a_unf = output_dir / "02_after_roi_unfilled.pcd"
        p_b_fil = output_dir / "03_before_roi_filled.pcd"
        p_a_fil = output_dir / "04_after_roi_filled.pcd"
        p_comb  = output_dir / "05_combined_roi_filled.pcd"

        _save_colored_pcd(p_b_unf, b_obs_pts, np.tile([0.22, 0.72, 0.38], (len(b_obs_pts), 1)))
        _save_colored_pcd(p_a_unf, a_obs_pts, np.tile([0.20, 0.62, 0.95], (len(a_obs_pts), 1)))

        bf_xyz = np.vstack([b_obs_pts, b_hole_pts]) if len(b_hole_pts) else b_obs_pts
        bf_rgb = np.vstack([
            np.tile([0.22, 0.72, 0.38], (len(b_obs_pts), 1)),
            np.tile([1.00, 0.15, 0.15], (len(b_hole_pts), 1)),
        ]) if len(b_hole_pts) else np.tile([0.22, 0.72, 0.38], (len(b_obs_pts), 1))
        _save_colored_pcd(p_b_fil, bf_xyz, bf_rgb)

        af_xyz = np.vstack([a_obs_pts, a_hole_pts]) if len(a_hole_pts) else a_obs_pts
        af_rgb = np.vstack([
            np.tile([0.20, 0.62, 0.95], (len(a_obs_pts), 1)),
            np.tile([1.00, 0.68, 0.05], (len(a_hole_pts), 1)),
        ]) if len(a_hole_pts) else np.tile([0.20, 0.62, 0.95], (len(a_obs_pts), 1))
        _save_colored_pcd(p_a_fil, af_xyz, af_rgb)
        _save_colored_pcd(p_comb, np.vstack([bf_xyz, af_xyz]), np.vstack([bf_rgb, af_rgb]))

        # Save 5-row Volume Diagnostic Report PNG
        report_png = output_dir / "volume_diagnostic_report.png"
        _save_volume_diagnostic_plot(
            xs, ys, roi_bounds,
            Zb_clean, Zb_tin, Zb_sel,
            Za_clean, Za_harm, Za_water, Za_sel,
            dZ_sel, both_obs, obs_b, obs_a,
            vol_primary, v_spread_pm, rim_z_rms_cm, report_png,
        )

    elapsed = time.perf_counter() - t0
    log_fn(f"=== 体积计算与报告导出完成（耗时 {elapsed:.1f}s）===")
    return {
        "status": "success",
        "elapsed_seconds": round(elapsed, 2),
        "volume_m3": round(vol_primary, 3),
        "direct_observed_volume_m3": round(v_obs_only, 3),
        "filled_contribution_volume_m3": round(v_filled_part, 3),
        "fill_model_variants_m3": v_models,
        "fill_spread_pm_m3": round(v_spread_pm, 2),
        "fill_spread_pct": round(v_spread_pm / max(vol_primary, 1e-6) * 100.0, 2),
        "rim_z_rms_cm": round(rim_z_rms_cm, 2),
        "rim_z_uncertainty_m3": round(v_z_unc, 2),
        "mean_thickness_m": round(float(dZ_sel.mean()), 3),
        "max_thickness_m": round(float(dZ_sel.max()), 3),
        "roi_bounds": roi_bounds,
        "roi_area_m2": round(plan_area, 2),
        "grid_res_m": res,
        "before_fill_mode": before_fill_mode,
        "after_fill_mode": after_fill_mode,
        "before_observed_pct": round(obs_b, 2),
        "after_observed_pct": round(obs_a, 2),
        "mutually_observed_pct": round(float(both_obs.mean() * 100.0), 2),
        "major_water_holes": major_holes,
        "volume_trust_ok": volume_trust_ok,
        "warnings": volume_warnings,
        "outputs": {
            "report_png": str(report_png),
            "before_roi_unfilled": str(p_b_unf),
            "after_roi_unfilled": str(p_a_unf),
            "before_roi_filled": str(p_b_fil),
            "after_roi_filled": str(p_a_fil),
            "combined_roi_filled": str(p_comb),
        },
    }


def _save_volume_diagnostic_plot(
    xs: np.ndarray,
    ys: np.ndarray,
    roi: dict[str, float],
    Zb_clean: np.ndarray,
    Zb_tin: np.ndarray,
    Zb_sel: np.ndarray,
    Za_clean: np.ndarray,
    Za_harm: np.ndarray,
    Za_water: np.ndarray,
    Za_sel: np.ndarray,
    dZ_sel: np.ndarray,
    both_obs: np.ndarray,
    obs_b: float,
    obs_a: float,
    vol_primary: float,
    v_spread_pm: float,
    rim_z_rms_cm: float,
    out_png: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    ext = [roi["x_min"], roi["x_max"], roi["y_min"], roi["y_max"]]
    nx, ny = Zb_clean.shape
    zb_lo = float(np.nanpercentile(Zb_sel, 1)) - 0.1
    za_lo, za_hi = float(np.nanpercentile(Za_sel, 2)) - 0.1, float(np.nanpercentile(Za_sel, 98)) + 0.1

    fig = plt.figure(figsize=(18.5, 16), dpi=130)
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1.05, 1.15], hspace=0.38, wspace=0.14)

    def _map(ax, Z, title, vmin, vmax, cmap="turbo", lbl="Z (m)"):
        im = ax.imshow(Z.T, origin="lower", extent=ext, aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cb.set_label(lbl, fontsize=9)

    _map(fig.add_subplot(gs[0, 0]), Zb_clean, f"1a. 空仓原始高程图（实测 {obs_b:.1f}%，白=底部死角）", zb_lo, 0.1)
    _map(fig.add_subplot(gs[0, 1]), Zb_sel, "1b. 空仓填补后高程图", zb_lo, 0.1)
    _map(fig.add_subplot(gs[1, 0]), Za_clean, f"2a. 装沙原始高程图（实测 {obs_a:.1f}%，白=积水反射洞）", za_lo, za_hi)
    _map(fig.add_subplot(gs[1, 1]), Za_sel, "2b. 装沙填补后高程图", za_lo, za_hi)
    _map(fig.add_subplot(gs[2, 0]), dZ_sel, f"3a. 沙层厚度热力图 ΔZ（总方量 {vol_primary:.1f} m³）", 0.0, float(dZ_sel.max()) + 0.1, cmap="viridis", lbl="ΔZ (m)")

    ax_m = fig.add_subplot(gs[2, 1])
    mask_rgb = np.ones((nx, ny, 3), dtype=np.float32) * 0.92
    mask_rgb[both_obs] = [0.75, 0.90, 0.78]
    mask_rgb[np.isnan(Zb_clean)] = [0.90, 0.30, 0.25]
    mask_rgb[np.isnan(Za_clean)] = [0.20, 0.50, 0.92]
    mask_rgb[np.isnan(Zb_clean) & np.isnan(Za_clean)] = [0.65, 0.25, 0.75]
    ax_m.imshow(np.transpose(mask_rgb, (1, 0, 2)), origin="lower", extent=ext, aspect="equal")
    ax_m.set_title(f"3b. 覆盖与补洞掩码（绿=双实测 {both_obs.mean()*100:.1f}%，红=空仓补洞，蓝=装沙水洞）", fontsize=10.5, fontweight="bold")
    ax_m.set_xlabel("X (m)")
    ax_m.set_ylabel("Y (m)")

    ax_l = fig.add_subplot(gs[3, :])
    j0 = int(np.argmin(np.abs(ys)))
    ax_l.plot(xs, Zb_tin[:, j0], "--", color="#ff9800", lw=1.3, label="空仓线性 TIN")
    ax_l.plot(xs, Zb_sel[:, j0], "-", color="#d62728", lw=1.8, label="空仓选定填补")
    ax_l.plot(xs, Zb_clean[:, j0], "o", color="#7f0000", ms=2.0, alpha=0.55, label="空仓实测点")
    ax_l.plot(xs, Za_harm[:, j0], "-", color="#1f77b4", lw=1.8, label="装沙拉普拉斯调和")
    ax_l.plot(xs, Za_water[:, j0], ":", color="#00bcd4", lw=2.0, label="装沙低水位钳制")
    ax_l.plot(xs, Za_clean[:, j0], "o", color="#003366", ms=2.0, alpha=0.55, label="装沙实测点")
    ax_l.fill_between(xs, Zb_sel[:, j0], Za_sel[:, j0], color="#4caf50", alpha=0.14)
    ax_l.set_title("4. 货舱中轴纵剖面 (Y=0m)：空仓底斗修复与装沙水洞填补对比", fontsize=10.5, fontweight="bold")
    ax_l.set_xlabel("船长 X (m)")
    ax_l.set_ylabel("相对走道面高程 Z (m)")
    ax_l.set_xlim(roi["x_min"], roi["x_max"])
    ax_l.grid(True, alpha=0.25)
    ax_l.legend(ncol=3, fontsize=8.5, loc="lower left")

    ix_b = int(np.argmax(np.isnan(Zb_clean).sum(axis=1)))
    ix_a = int(np.argmax(np.isnan(Za_clean).sum(axis=1)))
    for idx_p, (ix_c, tag) in enumerate([
        (ix_b, f"空仓最大死角切片 (X={xs[ix_b]:.1f}m)"),
        (ix_a, f"装沙最大水洞切片 (X={xs[ix_a]:.1f}m)"),
    ]):
        ax_c = fig.add_subplot(gs[4, idx_p])
        ax_c.plot(ys, Zb_tin[ix_c, :], "--", color="#ff9800", lw=1.4, label="空仓 TIN")
        ax_c.plot(ys, Zb_sel[ix_c, :], "-", color="#d62728", lw=2.0, label="空仓填补")
        ax_c.plot(ys, Zb_clean[ix_c, :], "o", color="#7f0000", ms=2.8, label="空仓实测")
        ax_c.plot(ys, Za_harm[ix_c, :], "-", color="#1f77b4", lw=2.0, label="装沙调和")
        ax_c.plot(ys, Za_water[ix_c, :], ":", color="#00bcd4", lw=2.1, label="装沙低水位")
        ax_c.plot(ys, Za_clean[ix_c, :], "o", color="#003366", ms=2.8, label="装沙实测")
        ax_c.fill_between(ys, Zb_sel[ix_c, :], Za_sel[ix_c, :], color="#4caf50", alpha=0.14)
        ax_c.set_title(f"5{chr(97+idx_p)}. 横剖面验证：{tag}", fontsize=10.5, fontweight="bold")
        ax_c.set_xlabel("船宽 Y (m)")
        ax_c.set_ylabel("Z (m)")
        ax_c.grid(True, alpha=0.25)
        ax_c.legend(ncol=2, fontsize=8)

    fig.suptitle(
        f"船舱砂石体积计算诊断报告（{roi['x_max']-roi['x_min']:.1f}m × {roi['y_max']-roi['y_min']:.1f}m）\n"
        f"最终沙方量 = {vol_primary:.1f} m³  |  补洞模型敏感度：±{v_spread_pm:.1f} m³  |  走道高程锁平 RMS：{rim_z_rms_cm:.2f} cm",
        fontsize=13, fontweight="bold", y=0.995,
    )
    plt.savefig(str(out_png), dpi=130, bbox_inches="tight")
    plt.close(fig)
