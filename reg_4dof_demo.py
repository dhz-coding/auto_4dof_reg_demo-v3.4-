"""运沙船激光雷达四阶段全自动配准与体积测量系统（auto_4dof_reg_demo v3.0）

四标签页标准工作流：
1. 装沙前配准（空仓）：输入船号 + 选 1 个或多个 PCD（左侧目录按点击顺序加入队列，也支持直接选文件）。
   - 仅选 1 个点云时默认跳过配准，直接作为结果保存并生成日志与记录；
   - 多站时执行 v2.1 4-DOF 全自动配准（自适应去码头 + 5 通道 BEV + 360° FFT + 4-DOF ICP + PGO）。
2. 装沙后配准：输入船号 + 选 1 个或多个 PCD。
   - 仅选 1 个点云（如 SLAM 装沙整船）时默认跳过配准，直接作为结果保存并生成日志与记录；
   - 多站时支持 auto 自动识别（长距如 Share 自动 4-DOF / 短距湿沙如 Geo 自动走廊锁维双侧闭环）。
3. 前后配准：分别选择一条已完成的「装沙前配准」和「装沙后配准」记录，执行刚体船壳 6-DOF 配准
   + 走道面 3-DOF 锁平，生成原貌合并质检点云、公共货舱 ROI、质检图、日志与前后配准记录。
4. 计算体积：选择一条已完成的「前后配准」记录，执行双向物理孔洞填补（空仓底斗死角 + 装沙积水洞）
   与 2.5D 高程栅格差分积分，输出最终方量（m³）、误差带、填补前后 ROI 点云、5 行诊断报告图与日志。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from barge_before_after_volume import (
    run_dual_fill_volume_calculation,
    run_rigid_hull_before_after_alignment,
)
from barge_multiview_reg import (
    DEFAULT_TARGET_PRESET,
    HULL_STRUCTURE_OPTIONS,
    RIGHT_HAND_LEFT,
    TARGET_PRESETS,
    normalize_target_spec,
    precheck_station_pcd,
    register_stage_scans,
    rerun_multiview_with_manual_anchors,
)


APP_ROOT = Path(__file__).resolve().parent
RECORDS_ROOT = APP_ROOT / "records"
REGISTRY_PATH = RECORDS_ROOT / "records.json"
TASKS_ROOT = RECORDS_ROOT / "tasks"


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_name(value: str) -> str:
    value = value.strip()
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    cleaned = "".join(ch if ch in allowed else "_" for ch in value)
    return cleaned or "ship"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def open_in_explorer(path: Path | str) -> None:
    try:
        p = Path(str(path))
        target = p if p.is_dir() else p.parent
        if target.exists():
            os.startfile(str(target))
    except Exception:
        pass


_PCD_TIME_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})[_T](\d{2}-\d{2}-\d{2})(?!\d)")


def infer_collection_time(files: list[Path]) -> str:
    cands = []
    for p in files:
        m = _PCD_TIME_RE.search(p.stem)
        if m:
            try:
                cands.append((datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H-%M-%S"), p.name.lower()))
            except ValueError:
                pass
    if cands:
        return max(cands)[0].strftime("%Y-%m-%d %H:%M:%S")
    existing = [p for p in files if p.is_file()]
    if existing:
        latest = max(existing, key=lambda x: x.stat().st_mtime)
        return datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return now_text()


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", path.name.lower())]


def validate_pcd_files(paths: list[str | Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"点云文件不存在：{p}")
        if p.is_dir():
            for df in sorted((x for x in p.iterdir() if x.is_file() and x.suffix.lower() == ".pcd"), key=natural_sort_key):
                k = str(df).lower()
                if k not in seen:
                    seen.add(k)
                    out.append(df)
        elif p.is_file() and p.suffix.lower() == ".pcd":
            k = str(p).lower()
            if k not in seen:
                seen.add(k)
                out.append(p)
        else:
            raise ValueError(f"不支持的非 PCD 文件：{p}")
    if not out:
        raise FileNotFoundError("未找到任何有效的 .pcd 文件")
    return out


def make_record_id(ship_id: str, stage: str) -> str:
    return f"{safe_name(ship_id)}_{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def _replace_prefix(val: Any, old: str, new: str) -> Any:
    if isinstance(val, str):
        return val.replace(old, new)
    if isinstance(val, list):
        return [_replace_prefix(v, old, new) for v in val]
    if isinstance(val, dict):
        return {k: _replace_prefix(v, old, new) for k, v in val.items()}
    return val


def _relocate_record(record: dict[str, Any], task_dir: Path, bucket: str) -> Path:
    dest = TASKS_ROOT / safe_name(str(record["ship_id"])) / bucket / task_dir.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if task_dir.resolve() != dest.resolve():
        shutil.move(str(task_dir), str(dest))
    updated = _replace_prefix(record, str(task_dir), str(dest))
    record.clear()
    record.update(updated)
    return dest


# ==============================================================================
# JSON Record Registry (before / after / before_after / volume)
# ==============================================================================

_PATH_KEYS = {
    "task_directory",
    "output_path",
    "report_png",
    "report_path",
    "log_path",
    "output_pcd",
    "aligned_npz_path",
    "before_aligned_path",
    "after_aligned_path",
    "before_output_path",
    "after_output_path",
    "before_roi_unfilled",
    "after_roi_unfilled",
    "before_roi_filled",
    "after_roi_filled",
    "combined_roi_filled",
}


def _to_portable_paths(obj: Any) -> Any:
    """Convert paths inside APP_ROOT to portable relative POSIX strings for records.json."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in _PATH_KEYS and isinstance(v, str) and v:
                try:
                    rel = Path(v).resolve().relative_to(APP_ROOT.resolve())
                    out[k] = rel.as_posix()
                    continue
                except Exception:
                    pass
            out[k] = _to_portable_paths(v)
        return out
    if isinstance(obj, list):
        return [_to_portable_paths(v) for v in obj]
    return obj


def _from_portable_paths(obj: Any) -> Any:
    """Resolve relative paths stored under APP_ROOT back to absolute local paths."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in _PATH_KEYS and isinstance(v, str) and v:
                p = Path(v)
                if not p.is_absolute():
                    out[k] = str((APP_ROOT / p).resolve())
                    continue
            out[k] = _from_portable_paths(v)
        return out
    if isinstance(obj, list):
        return [_from_portable_paths(v) for v in obj]
    return obj


class RecordStore:
    def __init__(self, path: Path | None = None):
        self.path = path or REGISTRY_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"version": 3, "records": []}
        self.load()
        self.reconcile_missing_outputs()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if self.path.exists():
                try:
                    with self.path.open("r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
                        self._data = _from_portable_paths(loaded)
                except (OSError, json.JSONDecodeError):
                    self._data = {"version": 3, "records": []}
            return self._data

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            payload = _to_portable_paths(self._data)
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            tmp.replace(self.path)

    @property
    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._data.setdefault("records", [])

    def add(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(rec)
            self.save()

    def update(self, record_id: str, **changes: Any) -> dict[str, Any] | None:
        with self._lock:
            for r in self.records:
                if r.get("record_id") == record_id:
                    r.update(changes)
                    self.save()
                    return r
            return None

    @staticmethod
    def _has_result(rec: dict[str, Any]) -> bool:
        stage = rec.get("stage")
        if stage == "volume":
            return True
        if stage == "before_after":
            for k in ("aligned_npz_path", "output_path", "before_aligned_path"):
                v = rec.get(k)
                if v:
                    try:
                        p = Path(str(v))
                        if p.is_file() and p.stat().st_size > 0:
                            return True
                    except OSError:
                        pass
            return False
        v = rec.get("output_path")
        if not v:
            return False
        try:
            p = Path(str(v))
            return p.is_file() and p.stat().st_size > 0
        except OSError:
            return False

    def reconcile_missing_outputs(self) -> None:
        with self._lock:
            changed = False
            for r in self.records:
                if r.get("stage") in {"before", "after", "before_after"} and r.get("status") == "success":
                    if not self._has_result(r):
                        r["status"] = "stale"
                        r["stale_at"] = now_text()
                        r["stale_reason"] = "结果文件不存在或为空"
                        changed = True
            if changed:
                self.save()

    def successful(self, stage: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.records if r.get("stage") == stage and r.get("status") == "success" and self._has_result(r)]

    def ship_ids(self, stage: str | None = None) -> list[str]:
        with self._lock:
            items = self.successful(stage) if stage else [r for r in self.records if r.get("status") == "success"]
            return sorted({str(r.get("ship_id", "")).strip() for r in items if str(r.get("ship_id", "")).strip()})


# ==============================================================================
# Task Execution Wrappers (Thread-Safe Per-Task Logger + Record Persistence)
# ==============================================================================

class _TaskLogger:
    """Thread-safe per-task logger writing to task log file and UI callback without mutating sys.stdout."""

    def __init__(self, fh, cb: Callable[[str], None] | None):
        self.fh = fh
        self.cb = cb
        self._lock = threading.Lock()

    def __call__(self, msg: Any = "") -> None:
        line = f"{msg}\n"
        with self._lock:
            self.fh.write(line)
            self.fh.flush()
        if self.cb:
            self.cb(line)


def run_stage_registration_task(
    store: RecordStore,
    ship_id: str,
    stage: str,
    input_paths: list[str | Path],
    collection_time: str = "",
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    after_mode: str = "auto",
    export_voxel: float = 0.05,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    loop_order_constraint: bool = True,
    target_spec: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if stage not in {"before", "after"}:
        raise ValueError(f"不支持的阶段：{stage}")
    ship_id = ship_id.strip()
    if not ship_id:
        raise ValueError("船号不能为空")

    spec = normalize_target_spec(target_spec)
    scan_paths = validate_pcd_files(input_paths)
    record_id = make_record_id(ship_id, stage)
    task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)

    output_path = task_dir / f"{stage}_full.pcd"
    report_img = task_dir / f"{stage}_report.png"
    report_json = task_dir / "registration_report.json"
    log_path = task_dir / "registration.log"

    record: dict[str, Any] = {
        "record_id": record_id,
        "ship_id": ship_id,
        "stage": stage,
        "status": "running",
        "station_count": len(scan_paths),
        "target_spec": spec,
        "input_directory": str(scan_paths[0].parent),
        "input_files": [str(p) for p in scan_paths],
        "collection_time": collection_time.strip() or infer_collection_time(scan_paths),
        "started_at": now_text(),
        "task_directory": str(task_dir),
        "output_path": str(output_path),
        "report_png": str(report_img),
        "report_path": str(report_json),
        "log_path": str(log_path),
    }
    store.add(record)

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            emit = _TaskLogger(lf, log)
            stage_cn = "装沙前（空仓）" if stage == "before" else "装沙后"
            emit(f"================ {stage_cn}配准任务 ================")
            emit(f"任务 ID ：{record_id}")
            emit(f"船号    ：{ship_id}")
            emit(f"测量规格：{spec['preset']} | 宽≈{spec['width_m']}m × 长≈{spec['length_m']}m | 舱型={spec['structure']}")
            emit(f"采集时间：{record['collection_time']}")
            emit(f"输入文件：共 {len(scan_paths)} 个")
            for i, sp in enumerate(scan_paths, 1):
                emit(f"  [{i}] {sp}")

            report = register_stage_scans(
                scan_paths=scan_paths,
                stage=stage,
                output_path=output_path,
                report_img_path=report_img,
                after_mode=after_mode,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                export_voxel=export_voxel,
                use_parallel=True,
                enable_tilt_polish=enable_tilt_polish,
                max_tilt_deg=max_tilt_deg,
                loop_order_constraint=loop_order_constraint,
                target_spec=spec,
                log_fn=emit,
            )
            write_json(report_json, report)

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("任务完成，但未生成结果点云文件")

        record.update(
            status="success",
            completed_at=now_text(),
            mode=report.get("mode", "unknown"),
            qc_passed=bool(report.get("qc_passed", True)),
            point_count=int(report.get("point_count", 0)),
            report=report,
        )
        _relocate_record(record, task_dir, "success")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        return record
    except Exception as exc:
        record.update(status="failed", completed_at=now_text(), error=f"{type(exc).__name__}: {exc}")
        _relocate_record(record, task_dir, "failed")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        raise


def run_before_after_task(
    store: RecordStore,
    before_record: dict[str, Any],
    after_record: dict[str, Any],
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    before_path = Path(str(before_record["output_path"]))
    after_path = Path(str(after_record["output_path"]))
    if not before_path.is_file():
        raise FileNotFoundError(f"装沙前结果点云不存在：{before_path}")
    if not after_path.is_file():
        raise FileNotFoundError(f"装沙后结果点云不存在：{after_path}")

    ship_id = str(after_record.get("ship_id") or before_record.get("ship_id") or "ship").strip()
    record_id = make_record_id(ship_id, "before_after")
    task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "before_after.log"
    report_json = task_dir / "before_after_report.json"

    record: dict[str, Any] = {
        "record_id": record_id,
        "ship_id": ship_id,
        "before_ship_id": str(before_record.get("ship_id", "")),
        "after_ship_id": str(after_record.get("ship_id", "")),
        "stage": "before_after",
        "status": "running",
        "before_record_id": before_record.get("record_id"),
        "after_record_id": after_record.get("record_id"),
        "before_output_path": str(before_path),
        "after_output_path": str(after_path),
        "collection_time": after_record.get("collection_time", now_text()),
        "started_at": now_text(),
        "task_directory": str(task_dir),
        "log_path": str(log_path),
        "report_path": str(report_json),
    }
    store.add(record)

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            emit = _TaskLogger(lf, log)
            emit("================ 前后刚体 6-DOF 配准任务 ================")
            emit(f"任务 ID   ：{record_id}")
            emit(f"船号      ：{ship_id}（装沙前:{record['before_ship_id']} ↔ 装沙后:{record['after_ship_id']}）")
            emit(f"装沙前记录：{before_record.get('record_id')}")
            emit(f"装沙后记录：{after_record.get('record_id')}")

            ba_spec = (
                before_record.get("target_spec")
                or (before_record.get("report") or {}).get("target_spec")
                or after_record.get("target_spec")
                or (after_record.get("report") or {}).get("target_spec")
            )
            ba = run_rigid_hull_before_after_alignment(
                before_path=before_path,
                after_path=after_path,
                output_dir=task_dir,
                target_spec=ba_spec,
                log_fn=emit,
            )
            write_json(report_json, ba)

        record.update(
            status="success",
            completed_at=now_text(),
            output_path=ba["output_path"],
            aligned_npz_path=ba["aligned_npz_path"],
            before_aligned_path=ba["before_aligned_path"],
            after_aligned_path=ba["after_aligned_path"],
            report_png=ba["report_png"],
            fitness_10cm=ba["fitness_10cm"],
            rmse_cm=ba["rmse_cm"],
            rim_z_rms_cm=ba["rim_z_rms_cm"],
            euler_deg=ba["euler_deg"],
            roi_bounds=ba["roi_bounds"],
            roi_length_m=ba["roi_length_m"],
            roi_width_m=ba["roi_width_m"],
            roi_area_m2=ba["roi_area_m2"],
            report=ba,
        )
        _relocate_record(record, task_dir, "success")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        return record
    except Exception as exc:
        record.update(status="failed", completed_at=now_text(), error=f"{type(exc).__name__}: {exc}")
        _relocate_record(record, task_dir, "failed")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        raise


def run_volume_from_before_after_task(
    store: RecordStore,
    ba_record: dict[str, Any],
    grid_res: float = 0.10,
    before_fill_mode: str = "auto",
    after_fill_mode: str = "harmonic",
    roi_override: dict[str, float] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    ship_id = str(ba_record.get("ship_id", "ship")).strip()
    record_id = make_record_id(ship_id, "volume")
    task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "volume.log"
    report_json = task_dir / "volume_report.json"

    roi_bounds = dict(roi_override) if roi_override else dict(ba_record.get("roi_bounds") or {})
    if not {"x_min", "x_max", "y_min", "y_max"}.issubset(roi_bounds):
        raise ValueError("该前后配准记录缺少公共货舱 ROI 参数，请重新执行前后配准")

    npz_p = Path(str(ba_record["aligned_npz_path"])) if ba_record.get("aligned_npz_path") else None
    b_al_p = Path(str(ba_record["before_aligned_path"])) if ba_record.get("before_aligned_path") else None
    a_al_p = Path(str(ba_record["after_aligned_path"])) if ba_record.get("after_aligned_path") else None

    record: dict[str, Any] = {
        "record_id": record_id,
        "ship_id": ship_id,
        "stage": "volume",
        "status": "running",
        "before_after_record_id": ba_record.get("record_id"),
        "before_record_id": ba_record.get("before_record_id"),
        "after_record_id": ba_record.get("after_record_id"),
        "collection_time": ba_record.get("collection_time", now_text()),
        "started_at": now_text(),
        "task_directory": str(task_dir),
        "log_path": str(log_path),
        "report_path": str(report_json),
    }
    store.add(record)

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            emit = _TaskLogger(lf, log)
            emit("================ 货舱砂石体积计算任务 ================")
            emit(f"任务 ID     ：{record_id}")
            emit(f"船号        ：{ship_id}")
            emit(f"前后配准记录：{ba_record.get('record_id')}")
            emit(f"计算参数    ：栅格={grid_res}m | 空仓补洞={before_fill_mode} | 装沙补洞={after_fill_mode}")

            vol = run_dual_fill_volume_calculation(
                aligned_npz_path=npz_p,
                before_aligned_path=b_al_p,
                after_aligned_path=a_al_p,
                roi_bounds=roi_bounds,
                output_dir=task_dir,
                grid_res=grid_res,
                before_fill_mode=before_fill_mode,
                after_fill_mode=after_fill_mode,
                rim_z_rms_cm=float(ba_record.get("rim_z_rms_cm", 0.0)),
                log_fn=emit,
            )
            write_json(report_json, vol)

        record.update(
            status="success",
            completed_at=now_text(),
            volume_m3=vol["volume_m3"],
            mean_thickness_m=vol["mean_thickness_m"],
            max_thickness_m=vol["max_thickness_m"],
            before_observed_pct=vol["before_observed_pct"],
            after_observed_pct=vol["after_observed_pct"],
            fill_spread_pm_m3=vol["fill_spread_pm_m3"],
            rim_z_uncertainty_m3=vol["rim_z_uncertainty_m3"],
            report_png=vol["outputs"]["report_png"],
            output_path=vol["outputs"]["combined_roi_filled"],
            outputs=vol["outputs"],
            report=vol,
        )
        _relocate_record(record, task_dir, "success")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        return record
    except Exception as exc:
        record.update(status="failed", completed_at=now_text(), error=f"{type(exc).__name__}: {exc}")
        _relocate_record(record, task_dir, "failed")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        raise


def run_manual_anchor_rescue_task(
    store: RecordStore,
    base_record: dict[str, Any],
    manual_anchors: list[dict[str, Any]] | None = None,
    drop_station_orders: list[int] | None = None,
    auto_clean_dock: bool = True,
    forward_axis: str = "+X",
    left_axis: str = "+Y",
    export_voxel: float = 0.05,
    enable_tilt_polish: bool = True,
    max_tilt_deg: float = 1.5,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    stage = str(base_record.get("stage", "before"))
    ship_id = str(base_record.get("ship_id", "ship")).strip()
    rep_in = dict(base_record.get("report") or {})
    record_id = make_record_id(ship_id, stage)
    task_dir = TASKS_ROOT / safe_name(ship_id) / "running" / record_id
    task_dir.mkdir(parents=True, exist_ok=True)

    output_path = task_dir / f"{stage}_full.pcd"
    report_img = task_dir / f"{stage}_report.png"
    report_json = task_dir / "registration_report.json"
    log_path = task_dir / "registration.log"

    record: dict[str, Any] = {
        "record_id": record_id,
        "ship_id": ship_id,
        "stage": stage,
        "status": "running",
        "rescued_from_record_id": base_record.get("record_id"),
        "target_spec": base_record.get("target_spec") or rep_in.get("target_spec"),
        "input_directory": base_record.get("input_directory", ""),
        "input_files": base_record.get("input_files", []),
        "collection_time": base_record.get("collection_time", now_text()),
        "started_at": now_text(),
        "task_directory": str(task_dir),
        "output_path": str(output_path),
        "report_png": str(report_img),
        "report_path": str(report_json),
        "log_path": str(log_path),
    }
    store.add(record)

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            emit = _TaskLogger(lf, log)
            emit("================ 人工锚点 / 剔除异常站兜底重算 ================")
            emit(f"新任务 ID：{record_id} | 原记录：{base_record.get('record_id')}")
            report = rerun_multiview_with_manual_anchors(
                report_data=rep_in,
                stage=stage,
                output_path=output_path,
                report_img_path=report_img,
                manual_anchors=manual_anchors,
                drop_station_orders=drop_station_orders,
                auto_clean_dock=auto_clean_dock,
                forward_axis=forward_axis,
                left_axis=left_axis,
                export_voxel=export_voxel,
                enable_tilt_polish=enable_tilt_polish,
                max_tilt_deg=max_tilt_deg,
                log_fn=emit,
            )
            write_json(report_json, report)

        record.update(
            status="success",
            completed_at=now_text(),
            station_count=int(report.get("station_count", 0)),
            mode=report.get("mode", "manual_anchor_rescue"),
            qc_passed=bool(report.get("qc_passed", True)),
            point_count=int(report.get("point_count", 0)),
            report=report,
        )
        _relocate_record(record, task_dir, "success")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        return record
    except Exception as exc:
        record.update(status="failed", completed_at=now_text(), error=f"{type(exc).__name__}: {exc}")
        _relocate_record(record, task_dir, "failed")
        ch = dict(record)
        ch.pop("record_id", None)
        store.update(record_id, **ch)
        raise

class TextLog:
    def __init__(self, widget: tk.Text):
        self.widget = widget
        self.q: queue.Queue[str] = queue.Queue()
        self.widget.after(100, self.flush)

    def write(self, val: str) -> None:
        self.q.put(val)

    def flush(self) -> None:
        try:
            while True:
                val = self.q.get_nowait()
                self.widget.insert("end", val)
                self.widget.see("end")
        except queue.Empty:
            pass
        try:
            if self.widget.winfo_exists():
                self.widget.after(100, self.flush)
        except tk.TclError:
            pass


class RegistrationTab(ttk.Frame):
    """Tab 1 (装沙前) & Tab 2 (装沙后)：保留左侧目录按点击顺序加入右侧队列 + 直接选文件 + 单文件直通。"""

    def __init__(self, parent: ttk.Notebook, store: RecordStore, stage: str, on_done: Callable[[], None]):
        super().__init__(parent, padding=12)
        self.store = store
        self.stage = stage
        self.on_done = on_done

        self.ship_var = tk.StringVar()
        self.time_var = tk.StringVar(value=now_text())
        self.dir_var = tk.StringVar()
        self.hint_var = tk.StringVar(value="提示：仅加入 1 个点云时跳过多站配准，按下方「自适应去码头」和「导出体素」自动裁剪精简后保存。")
        self.clean_dock_var = tk.BooleanVar(value=True)
        self.loop_order_var = tk.BooleanVar(value=True)
        self.tilt_polish_var = tk.BooleanVar(value=True)
        self.max_tilt_var = tk.StringVar(value="1.5")
        self.fwd_var = tk.StringVar(value="+X")
        self.left_var = tk.StringVar(value="+Y")
        self.after_mode_var = tk.StringVar(value="auto")
        self.voxel_var = tk.StringVar(value="0.05")
        self.preset_var = tk.StringVar(value=DEFAULT_TARGET_PRESET)
        self.width_var = tk.StringVar(value="自动")
        self.length_var = tk.StringVar(value="自动")
        self.structure_var = tk.StringVar(value=next(iter(HULL_STRUCTURE_OPTIONS.keys())))

        self.dir_files: list[Path] = []
        self.queue_files: list[Path] = []
        self.last_task_dir: Path | None = None
        self.last_record: dict[str, Any] | None = None
        self._build()

    def _build(self) -> None:
        stage_cn = "装沙前配准（空仓基准）" if self.stage == "before" else "装沙后配准（装沙点云）"
        ttk.Label(self, text=stage_cn, font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")

        # Top row: ship_id + collection_time
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(6, 6))
        ttk.Label(top, text="船号 *", width=8).pack(side="left")
        ttk.Entry(top, textvariable=self.ship_var, width=22).pack(side="left", padx=(0, 14))
        ttk.Label(top, text="采集时间", width=9).pack(side="left")
        ttk.Entry(top, textvariable=self.time_var, width=22).pack(side="left", padx=(0, 14))
        ttk.Button(top, text="直接选择 PCD 文件（单选/多选）…", command=self._add_files_dialog).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="浏览源目录…", command=self._choose_dir).pack(side="left")

        # Dual pane file picker (Left = source folder click-to-append, Right = ordered queue)
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=False, pady=(2, 4))

        left_f = ttk.LabelFrame(paned, text="源目录 PCD（单击文件名按顺序加入右侧队列）", padding=6)
        right_f = ttk.LabelFrame(paned, text="已选待处理队列（1 个=默认不配准直通，多站=按此顺序配准）", padding=6)
        paned.add(left_f, weight=1)
        paned.add(right_f, weight=1)

        l_bar = ttk.Frame(left_f)
        l_bar.pack(fill="x", pady=(0, 4))
        ttk.Entry(l_bar, textvariable=self.dir_var, state="readonly").pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(l_bar, text="全部加入 →", command=self._add_all_from_dir).pack(side="right")

        l_wrap = ttk.Frame(left_f)
        l_wrap.pack(fill="both", expand=True)
        self.dir_lb = tk.Listbox(l_wrap, height=7, font=("Consolas", 9))
        l_sb = ttk.Scrollbar(l_wrap, orient="vertical", command=self.dir_lb.yview)
        self.dir_lb.configure(yscrollcommand=l_sb.set)
        self.dir_lb.pack(side="left", fill="both", expand=True)
        l_sb.pack(side="right", fill="y")
        self.dir_lb.bind("<<ListboxSelect>>", self._on_dir_click)

        r_bar = ttk.Frame(right_f)
        r_bar.pack(fill="x", pady=(0, 4))
        ttk.Button(r_bar, text="上移", width=6, command=lambda: self._move_q(-1)).pack(side="left", padx=2)
        ttk.Button(r_bar, text="下移", width=6, command=lambda: self._move_q(1)).pack(side="left", padx=2)
        ttk.Button(r_bar, text="移除", width=6, command=self._remove_q).pack(side="left", padx=2)
        ttk.Button(r_bar, text="清空", width=6, command=self._clear_q).pack(side="left", padx=2)

        r_wrap = ttk.Frame(right_f)
        r_wrap.pack(fill="both", expand=True)
        self.q_lb = tk.Listbox(r_wrap, height=7, selectmode="extended", font=("Consolas", 9))
        r_sb = ttk.Scrollbar(r_wrap, orient="vertical", command=self.q_lb.yview)
        self.q_lb.configure(yscrollcommand=r_sb.set)
        self.q_lb.pack(side="left", fill="both", expand=True)
        r_sb.pack(side="right", fill="y")

        ttk.Label(self, textvariable=self.hint_var, foreground="#1565c0").pack(anchor="w", pady=(2, 4))

        # Target specification bar (default auto-detects vessel width via non-horizontal walls; manual override kept)
        spec_f = ttk.LabelFrame(self, text="测量物描述（默认自动检测船宽与方向，免填尺寸；极端遮挡可手选预设或填船宽兜底）", padding=6)
        spec_f.pack(fill="x", pady=(0, 6))
        spec_r = ttk.Frame(spec_f)
        spec_r.pack(fill="x")
        ttk.Label(spec_r, text="测量物预设：").pack(side="left")
        preset_cb = ttk.Combobox(
            spec_r,
            textvariable=self.preset_var,
            values=list(TARGET_PRESETS.keys()),
            width=31,
            state="readonly",
        )
        preset_cb.pack(side="left", padx=(0, 10))
        preset_cb.bind("<<ComboboxSelected>>", self._on_preset_changed)

        ttk.Label(spec_r, text="大致宽(m)：").pack(side="left")
        wid_cb = ttk.Combobox(
            spec_r,
            textvariable=self.width_var,
            values=["自动", "2.6", "4.0", "5.5", "7.0", "9.0", "11.0", "14.0", "16.0", "18.0", "22.0"],
            width=6,
        )
        wid_cb.pack(side="left", padx=(0, 10))
        wid_cb.bind("<<ComboboxSelected>>", self._mark_custom_preset)
        wid_cb.bind("<KeyRelease>", self._mark_custom_preset)

        ttk.Label(spec_r, text="大致长(m)：").pack(side="left")
        len_cb = ttk.Combobox(
            spec_r,
            textvariable=self.length_var,
            values=["自动", "7", "15", "28", "40", "50", "65", "75", "90", "110"],
            width=6,
        )
        len_cb.pack(side="left", padx=(0, 10))
        len_cb.bind("<<ComboboxSelected>>", self._mark_custom_preset)
        len_cb.bind("<KeyRelease>", self._mark_custom_preset)

        ttk.Label(spec_r, text="舱内结构：").pack(side="left")
        struct_cb = ttk.Combobox(
            spec_r,
            textvariable=self.structure_var,
            values=list(HULL_STRUCTURE_OPTIONS.keys()),
            width=24,
            state="readonly",
        )
        struct_cb.pack(side="left")

        # Parameter bar
        opt = ttk.LabelFrame(self, text="多站配准参数（已预填稳健默认值，单点云直通时自动忽略）", padding=6)
        opt.pack(fill="x", pady=(0, 6))
        opt_r1 = ttk.Frame(opt)
        opt_r1.pack(fill="x", pady=(0, 4))
        ttk.Label(opt_r1, text="面向货舱轴：").pack(side="left")
        fwd_cb = ttk.Combobox(opt_r1, textvariable=self.fwd_var, values=["+X", "+Y", "-X", "-Y", "AUTO"], width=6, state="readonly")
        fwd_cb.pack(side="left", padx=(0, 8))
        fwd_cb.bind("<<ComboboxSelected>>", lambda _e: self.left_var.set(RIGHT_HAND_LEFT.get(self.fwd_var.get(), "+Y")))
        ttk.Label(opt_r1, text="左手沿船轴：").pack(side="left")
        ttk.Combobox(opt_r1, textvariable=self.left_var, values=["+Y", "-Y", "+X", "-X", "AUTO"], width=6, state="readonly").pack(side="left", padx=(0, 12))
        ttk.Checkbutton(opt_r1, text="自适应去码头", variable=self.clean_dock_var).pack(side="left", padx=(0, 12))
        ttk.Label(opt_r1, text="导出体素(m)：").pack(side="left")
        ttk.Combobox(opt_r1, textvariable=self.voxel_var, values=["0.05", "0.03", "0.0"], width=6, state="readonly").pack(side="left", padx=(0, 12))
        if self.stage == "after":
            ttk.Label(opt_r1, text="装沙算法：").pack(side="left")
            ttk.Combobox(opt_r1, textvariable=self.after_mode_var, values=["auto", "4dof_general", "corridor_loop"], width=13, state="readonly").pack(side="left")

        opt_r2 = ttk.Frame(opt)
        opt_r2.pack(fill="x")
        ttk.Checkbutton(opt_r2, text="绕圈顺序约束（按队列顺序绕船，防错齿）", variable=self.loop_order_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(opt_r2, text="微倾角精修（±阻尼6-DOF + 自动回退）", variable=self.tilt_polish_var).pack(side="left", padx=(0, 8))
        ttk.Label(opt_r2, text="倾角上限(±°)：").pack(side="left")
        ttk.Combobox(opt_r2, textvariable=self.max_tilt_var, values=["1.0", "1.5", "2.0"], width=5, state="readonly").pack(side="left")

        # Action row
        act = ttk.Frame(self)
        act.pack(fill="x", pady=(0, 6))
        self.open_btn = ttk.Button(act, text="打开本次输出目录", command=lambda: self.last_task_dir and open_in_explorer(self.last_task_dir), state="disabled")
        self.open_btn.pack(side="left", padx=(0, 6))
        self.precheck_btn = ttk.Button(act, text="入队快速体检", command=self._precheck_queue)
        self.precheck_btn.pack(side="left", padx=(0, 6))
        self.rescue_btn = ttk.Button(act, text="异常站人工兜底…", command=self._open_manual_rescue, state="disabled")
        self.rescue_btn.pack(side="left")
        self.start_btn = ttk.Button(act, text="开始装沙前配准" if self.stage == "before" else "开始装沙后配准", command=self._start)
        self.start_btn.pack(side="right", ipadx=16, ipady=4)

        # Log area
        log_wrap = ttk.Frame(self)
        log_wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_wrap, height=11, wrap="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.logger = TextLog(self.log_text)

    def _choose_dir(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="选择包含 PCD 点云的源目录")
        if not folder:
            return
        p_dir = Path(folder).resolve()
        self.dir_var.set(str(p_dir))
        self.dir_files = sorted(
            (x for x in p_dir.iterdir() if x.is_file() and x.suffix.lower() == ".pcd"),
            key=natural_sort_key,
        )
        self.dir_lb.delete(0, "end")
        for f in self.dir_files:
            sz_mb = f.stat().st_size / 1e6
            self.dir_lb.insert("end", f"{f.name}   ({sz_mb:.1f} MB)")

    def _on_dir_click(self, _event=None) -> None:
        sel = self.dir_lb.curselection()
        if not sel:
            return
        p = self.dir_files[sel[0]]
        if str(p).lower() not in {str(x).lower() for x in self.queue_files}:
            self.queue_files.append(p)
            self._refresh_queue()

    def _add_all_from_dir(self) -> None:
        existing = {str(x).lower() for x in self.queue_files}
        for p in self.dir_files:
            if str(p).lower() not in existing:
                self.queue_files.append(p)
                existing.add(str(p).lower())
        self._refresh_queue()

    def _add_files_dialog(self) -> None:
        chosen = filedialog.askopenfilenames(
            parent=self,
            title="选择一个或多个 PCD 点云文件",
            filetypes=[("PCD 点云", "*.pcd"), ("所有文件", "*.*")],
        )
        if not chosen:
            return
        existing = {str(x).lower() for x in self.queue_files}
        for raw in chosen:
            p = Path(raw).resolve()
            if str(p).lower() not in existing:
                self.queue_files.append(p)
                existing.add(str(p).lower())
        self._refresh_queue()

    def _move_q(self, delta: int) -> None:
        sel = list(self.q_lb.curselection())
        if len(sel) != 1:
            return
        i, j = sel[0], sel[0] + delta
        if 0 <= j < len(self.queue_files):
            self.queue_files[i], self.queue_files[j] = self.queue_files[j], self.queue_files[i]
            self._refresh_queue()
            self.q_lb.selection_set(j)

    def _remove_q(self) -> None:
        for i in sorted(self.q_lb.curselection(), reverse=True):
            del self.queue_files[i]
        self._refresh_queue()

    def _clear_q(self) -> None:
        self.queue_files.clear()
        self._refresh_queue()

    def _refresh_queue(self) -> None:
        self.q_lb.delete(0, "end")
        for idx, p in enumerate(self.queue_files, 1):
            self.q_lb.insert("end", f"[{idx:02d}] {p.name}")
        n = len(self.queue_files)
        if n == 0:
            self.hint_var.set("提示：仅加入 1 个点云时跳过多站配准，按下方「自适应去码头」和「导出体素」自动裁剪精简后保存。")
        elif n == 1:
            self.hint_var.set("当前已选 1 个点云：跳过多站配准，将自动执行整船去码头裁剪与导出体素精简（可在下方开关）！")
            self.time_var.set(infer_collection_time(self.queue_files))
        else:
            mode_txt = "4-DOF 全自动多站配准" if self.stage == "before" else f"装沙多站配准 ({self.after_mode_var.get()})"
            self.hint_var.set(f"当前已选 {n} 个点云：将按队列顺序执行「{mode_txt}」并产生日志与记录。")
            self.time_var.set(infer_collection_time(self.queue_files))

    def _on_preset_changed(self, _event=None) -> None:
        preset = self.preset_var.get()
        cfg = TARGET_PRESETS.get(preset)
        if not cfg or preset == "自定义规格":
            if self.width_var.get().strip() == "自动":
                self.width_var.set("9.0")
            if self.length_var.get().strip() == "自动":
                self.length_var.set("50")
            return
        if cfg.get("auto_detect_width"):
            self.width_var.set("自动")
            self.length_var.set("自动")
        else:
            w_val = cfg["width_m"]
            l_val = cfg["length_m"]
            self.width_var.set(f"{w_val:g}")
            self.length_var.set(f"{l_val:g}")
        rev_struct = {v: k for k, v in HULL_STRUCTURE_OPTIONS.items()}
        self.structure_var.set(rev_struct.get(cfg["structure"], next(iter(HULL_STRUCTURE_OPTIONS.keys()))))
        self.clean_dock_var.set(bool(cfg["auto_clean_dock"]))
        self.loop_order_var.set(bool(cfg["loop_order_constraint"]))

    def _mark_custom_preset(self, _event=None) -> None:
        w_txt = self.width_var.get().strip()
        l_txt = self.length_var.get().strip()
        if w_txt == "自动" and l_txt == "自动":
            self.preset_var.set(DEFAULT_TARGET_PRESET)
            return
        self.preset_var.set("自定义规格")

    def _build_target_spec(self) -> dict[str, Any] | None:
        preset = self.preset_var.get()
        w_txt = self.width_var.get().strip()
        l_txt = self.length_var.get().strip()
        is_auto = (w_txt in ("", "自动", "auto", "AUTO")) or bool(
            (TARGET_PRESETS.get(preset) or {}).get("auto_detect_width", False)
        )
        if is_auto:
            width_m = 9.0
            if l_txt in ("", "自动", "auto", "AUTO"):
                length_m = 50.0
            else:
                try:
                    length_m = float(l_txt)
                    if length_m < 3.0 or length_m > 200.0:
                        raise ValueError("out of range")
                except ValueError:
                    messagebox.showwarning("测量物尺寸无效", "大致长需在 3~200 m 之间，或填「自动」。", parent=self)
                    return None
        else:
            try:
                width_m = float(w_txt)
                length_m = 50.0 if l_txt in ("", "自动", "auto", "AUTO") else float(l_txt)
                if width_m < 1.2 or width_m > 40.0 or length_m < 3.0 or length_m > 200.0:
                    raise ValueError("out of range")
            except ValueError:
                messagebox.showwarning(
                    "测量物尺寸无效",
                    "请填写有效的参考尺寸：大致宽需在 1.2~40 m 之间（或填「自动」），大致长需在 3~200 m 之间。",
                    parent=self,
                )
                return None
        return normalize_target_spec({
            "preset": preset,
            "width_m": width_m,
            "length_m": length_m,
            "auto_detect_width": is_auto,
            "structure": HULL_STRUCTURE_OPTIONS.get(self.structure_var.get(), "periodic_hopper"),
        })

    def _precheck_queue(self) -> None:
        if not self.queue_files:
            messagebox.showwarning("队列为空", "请先向右侧队列加入至少 1 个 PCD 点云文件。", parent=self)
            return
        target_spec = self._build_target_spec()
        if target_spec is None:
            return
        files_copy = list(self.queue_files)
        clean_dock = bool(self.clean_dock_var.get())
        fwd = self.fwd_var.get()
        left = self.left_var.get()
        self.precheck_btn.configure(state="disabled")
        self.logger.write(f"\n>>> 开始入队快速体检（共 {len(files_copy)} 站）...\n")

        def worker() -> None:
            results = []
            try:
                for idx, fp in enumerate(files_copy, 1):
                    r = precheck_station_pcd(
                        fp, auto_clean_dock=clean_dock, forward_axis=fwd, left_axis=left, target_spec=target_spec
                    )
                    results.append(r)
                    tag = "OK " if r["status"] == "ok" else "WARN"
                    int_s = r["intensity_field"] or ("RGB" if r["has_colors"] else "无纹理")
                    self.logger.write(
                        f"  [{tag}] #{idx:02d} {r['name']} | 点={r['n_clean']:,}({r['kept_pct']}%) | "
                        f"R90={r['r90_m']:.1f}m | 纹理={int_s} | z_walk={r['z_walk_m']:.2f}m | "
                        f"壁距={r['x_opp_m']:.2f}m(内点 {r['n_opp_in']}) | 偏航={r['yaw_fine_deg']:+.1f}° | "
                        f"{'；'.join(r['messages'])}\n"
                    )
                if len(results) >= 3:
                    zw_vals = [x["z_walk_m"] for x in results]
                    xo_vals = [x["x_opp_m"] for x in results]
                    med_zw = sorted(zw_vals)[len(zw_vals) // 2]
                    med_xo = sorted(xo_vals)[len(xo_vals) // 2]
                    for idx, r in enumerate(results, 1):
                        if abs(r["z_walk_m"] - med_zw) > 0.45:
                            self.logger.write(f"  [提示] #{idx:02d} z_walk={r['z_walk_m']:.2f}m 偏离中位 {med_zw:.2f}m（配准时将自动触发全船中位修正）\n")
                        if abs(r["x_opp_m"] - med_xo) > target_spec["opp_outlier_tol"]:
                            self.logger.write(f"  [提示] #{idx:02d} 对侧壁距={r['x_opp_m']:.2f}m 偏离中位 {med_xo:.2f}m（配准时将自动触发 PCA 回退）\n")
                n_warn = sum(1 for r in results if r["status"] != "ok")
                self.logger.write(f">>> 体检完成：正常 {len(results)-n_warn} 站，提示/告警 {n_warn} 站。\n")
            except Exception as exc:
                self.logger.write(f"\n[体检失败] {type(exc).__name__}: {exc}\n")
            finally:
                self.after(0, lambda: self.precheck_btn.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()

    def _open_manual_rescue(self) -> None:
        rec = self.last_record
        if not rec or int(rec.get("station_count") or 0) < 2:
            messagebox.showinfo("提示", "请先完成一次多站配准后，再使用异常站人工兜底功能。", parent=self)
            return
        rep = rec.get("report") or {}
        st_list = list(rep.get("stations") or [])
        if len(st_list) < 2:
            messagebox.showwarning("无法兜底", "该记录缺少单站位姿元数据。", parent=self)
            return

        win = tk.Toplevel(self)
        win.title("异常站人工锚点 / 剔除站兜底重算")
        win.geometry("680x500")
        win.transient(self.winfo_toplevel())

        ttk.Label(
            win,
            text="适用于极少数质检红灯（桥接边 / 高程冲突）：可剔除坏站，或从 CloudCompare 点选 3 对点作为硬锚点重跑全局 PGO。",
            wraplength=640,
            foreground="#444",
        ).pack(anchor="w", padx=12, pady=(10, 6))

        st_box = tk.Text(win, height=7, font=("Consolas", 9))
        st_box.pack(fill="x", padx=12, pady=(0, 8))
        for st in st_list:
            st_box.insert("end", f"#{st.get('order')}: {st.get('name')}  ({st.get('side', '-')})\n")
        st_box.configure(state="disabled")

        r_drop = ttk.Frame(win)
        r_drop.pack(fill="x", padx=12, pady=(0, 8))
        ttk.Label(r_drop, text="剔除异常站编号（逗号分隔，可留空，如 6）：").pack(side="left")
        drop_var = tk.StringVar()
        ttk.Entry(r_drop, textvariable=drop_var, width=22).pack(side="left", padx=6)

        ttk.Label(
            win,
            text="人工对应点硬锚点（可选，JSON 列表或留空；坐标取自各站原始 PCD）：\n"
                 '格式示例：[{"src_order": 6, "tgt_order": 5, "src_pts": [[x1,y1,z1],[x2,y2,z2],[x3,y3,z3]], "tgt_pts": [[u1,v1,w1],[u2,v2,w2],[u3,v3,w3]]}]',
            foreground="#555",
            wraplength=640,
        ).pack(anchor="w", padx=12)
        anc_text = tk.Text(win, height=9, font=("Consolas", 9))
        anc_text.pack(fill="both", expand=True, padx=12, pady=(4, 8))

        def _run_rescue() -> None:
            drop_orders: list[int] = []
            raw_drop = drop_var.get().strip()
            if raw_drop:
                try:
                    drop_orders = [int(tok.strip()) for tok in raw_drop.replace("，", ",").split(",") if tok.strip()]
                except ValueError:
                    messagebox.showwarning("格式错误", "剔除站编号必须是整数（逗号分隔）。", parent=win)
                    return
            anchors: list[dict[str, Any]] = []
            raw_anc = anc_text.get("1.0", "end").strip()
            if raw_anc:
                try:
                    parsed = json.loads(raw_anc)
                    if not isinstance(parsed, list):
                        raise ValueError("must be list")
                    anchors = parsed
                except Exception as exc:
                    messagebox.showwarning("JSON 格式错误", f"人工锚点解析失败：{exc}", parent=win)
                    return
            if not drop_orders and not anchors:
                messagebox.showwarning("未填写兜底条件", "请至少填写剔除站编号或一组人工锚点。", parent=win)
                return

            win.destroy()
            self.start_btn.configure(state="disabled")
            self.rescue_btn.configure(state="disabled")
            self.logger.write(f"\n>>> 启动人工兜底重算：剔除={drop_orders}，人工锚点={len(anchors)} 组...\n")
            voxel = float(self.voxel_var.get())
            enable_tilt = bool(self.tilt_polish_var.get())
            max_tilt = float(self.max_tilt_var.get())
            clean_dock = bool(self.clean_dock_var.get())
            fwd = self.fwd_var.get()
            left = self.left_var.get()

            def worker() -> None:
                try:
                    new_rec = run_manual_anchor_rescue_task(
                        store=self.store,
                        base_record=rec,
                        manual_anchors=anchors,
                        drop_station_orders=drop_orders,
                        auto_clean_dock=clean_dock,
                        forward_axis=fwd,
                        left_axis=left,
                        export_voxel=voxel,
                        enable_tilt_polish=enable_tilt,
                        max_tilt_deg=max_tilt,
                        log=self.logger.write,
                    )
                    self.after(0, lambda: self._finished(new_rec, None))
                except Exception as exc:
                    self.after(0, lambda: self._finished(None, exc))

            threading.Thread(target=worker, daemon=True).start()

        btn_f = ttk.Frame(win)
        btn_f.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Button(btn_f, text="取消", command=win.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(btn_f, text="执行兜底重算", command=_run_rescue).pack(side="right", ipadx=12)

    def _start(self) -> None:
        ship_id = self.ship_var.get().strip()
        if not ship_id:
            messagebox.showwarning("缺少船号", "请先填写船号。", parent=self)
            return
        if not self.queue_files:
            messagebox.showwarning("缺少文件", "请至少选择 1 个 PCD 文件。", parent=self)
            return
        target_spec = self._build_target_spec()
        if target_spec is None:
            return

        files_copy = list(self.queue_files)
        voxel = float(self.voxel_var.get())
        loop_order = bool(self.loop_order_var.get())
        enable_tilt = bool(self.tilt_polish_var.get())
        max_tilt = float(self.max_tilt_var.get())
        self.start_btn.configure(state="disabled")
        dim_txt = "自动检测船宽" if target_spec.get("auto_detect_width") else f"宽≈{target_spec['width_m']}m × 长≈{target_spec['length_m']}m"
        self.logger.write(
            f"\n>>> 启动任务：船号={ship_id}，输入文件={len(files_copy)} 个，"
            f"规格={target_spec['preset']} ({dim_txt})...\n"
        )

        def worker() -> None:
            try:
                rec = run_stage_registration_task(
                    store=self.store,
                    ship_id=ship_id,
                    stage=self.stage,
                    input_paths=files_copy,
                    collection_time=self.time_var.get().strip(),
                    auto_clean_dock=self.clean_dock_var.get(),
                    forward_axis=self.fwd_var.get(),
                    left_axis=self.left_var.get(),
                    after_mode=self.after_mode_var.get(),
                    export_voxel=voxel,
                    enable_tilt_polish=enable_tilt,
                    max_tilt_deg=max_tilt,
                    loop_order_constraint=loop_order,
                    target_spec=target_spec,
                    log=self.logger.write,
                )
                self.after(0, lambda: self._finished(rec, None))
            except Exception as exc:
                self.after(0, lambda: self._finished(None, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _finished(self, rec: dict[str, Any] | None, err: Exception | None) -> None:
        self.start_btn.configure(state="normal")
        if err is not None:
            self.logger.write(f"\n[失败] {type(err).__name__}: {err}\n")
            messagebox.showerror("执行失败", str(err), parent=self)
            return
        assert rec is not None
        self.last_task_dir = Path(str(rec["task_directory"]))
        self.last_record = rec
        self.open_btn.configure(state="normal")
        self.rescue_btn.configure(state="normal" if int(rec.get("station_count") or 0) >= 2 else "disabled")
        mode_desc = "单点云直通（未配准）" if rec.get("mode") == "single_passthrough" else f"多站配准（{rec.get('station_count')} 站）"
        rep = rec.get("report") or {}
        warns = list(rep.get("warnings") or [])
        qc_ok = bool(rec.get("qc_passed", True))
        tp = rep.get("tilt_polish") or {}
        tilt_line = ""
        if tp.get("enabled"):
            if tp.get("accepted"):
                b_pl = (tp.get("before") or {}).get("med_p2pl_cm", 0.0)
                a_pl = (tp.get("after_candidate") or {}).get("med_p2pl_cm", 0.0)
                tilt_line = f"\n微倾角精修：已采用（最大倾角 {tp.get('max_applied_tilt_deg', 0):.2f}°，面距 {b_pl:.2f}→{a_pl:.2f} cm）"
            elif tp.get("rolled_back"):
                tilt_line = f"\n微倾角精修：已触发自动回退 4-DOF（{tp.get('rollback_reason', '未通过门禁')}）"
        self.logger.write(f"\n[完成] {mode_desc}，质检={'通过' if qc_ok else '告警'}，日志：{rec['log_path']}\n")
        msg = (
            f"船号：{rec['ship_id']}\n模式：{mode_desc}{tilt_line}\n结果点云：{rec['output_path']}\n"
            f"质检图：{rec.get('report_png', '')}\n日志文件：{rec['log_path']}"
        )
        if not qc_ok or warns:
            warn_txt = "\n".join(f"• {w}" for w in warns) if warns else "• 闭环或高程质检未通过，请打开质检图复核！"
            messagebox.showwarning("任务完成（⚠️ 质检告警）", f"{msg}\n\n⚠️ 质量告警：\n{warn_txt}", parent=self)
        else:
            messagebox.showinfo("任务完成", msg, parent=self)
        self.on_done()


class BeforeAfterTab(ttk.Frame):
    """Tab 3：前后配准界面（分别选择一次装沙前配准和一次装沙后配准）。"""

    def __init__(self, parent: ttk.Notebook, store: RecordStore, on_done: Callable[[], None]):
        super().__init__(parent, padding=12)
        self.store = store
        self.on_done = on_done
        self.filter_ship_var = tk.StringVar(value="全部船号")
        self.before_by_iid: dict[str, dict[str, Any]] = {}
        self.after_by_iid: dict[str, dict[str, Any]] = {}
        self.last_task_dir: Path | None = None
        self._build()
        self.refresh()

    def _build(self) -> None:
        ttk.Label(self, text="前后配准（刚体船壳 6-DOF 对齐 + 走道面锁平）", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
        ttk.Label(
            self,
            text="左侧选择一条「装沙前配准」记录，右侧选择一条「装沙后配准」记录；系统自动补偿空船纵倾/横倾并生成公共货舱 ROI 与原貌合并质检点云。",
            foreground="#555",
        ).pack(anchor="w", pady=(2, 8))

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text="按船号筛选：").pack(side="left")
        self.ship_cb = ttk.Combobox(bar, textvariable=self.filter_ship_var, width=18, state="readonly")
        self.ship_cb.pack(side="left", padx=(4, 10))
        self.ship_cb.bind("<<ComboboxSelected>>", lambda _e: self.refresh(keep_filter=True))
        ttk.Button(bar, text="刷新记录", command=self.refresh).pack(side="left")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)

        lb = ttk.LabelFrame(paned, text="① 选择装沙前配准记录（空仓）", padding=6)
        rb = ttk.LabelFrame(paned, text="② 选择装沙后配准记录（装沙）", padding=6)
        paned.add(lb, weight=1)
        paned.add(rb, weight=1)

        cols = ("ship_id", "mode", "collection_time", "completed_at")
        heads = {"ship_id": "船号", "mode": "方式", "collection_time": "采集时间", "completed_at": "完成时间"}
        widths = {"ship_id": 90, "mode": 85, "collection_time": 145, "completed_at": 145}

        self.before_tree = ttk.Treeview(lb, columns=cols, show="headings", selectmode="browse", height=10)
        for c in cols:
            self.before_tree.heading(c, text=heads[c])
            self.before_tree.column(c, width=widths[c], anchor="w")
        bsb = ttk.Scrollbar(lb, orient="vertical", command=self.before_tree.yview)
        self.before_tree.configure(yscrollcommand=bsb.set)
        self.before_tree.pack(side="left", fill="both", expand=True)
        bsb.pack(side="right", fill="y")

        self.after_tree = ttk.Treeview(rb, columns=cols, show="headings", selectmode="browse", height=10)
        for c in cols:
            self.after_tree.heading(c, text=heads[c])
            self.after_tree.column(c, width=widths[c], anchor="w")
        asb = ttk.Scrollbar(rb, orient="vertical", command=self.after_tree.yview)
        self.after_tree.configure(yscrollcommand=asb.set)
        self.after_tree.pack(side="left", fill="both", expand=True)
        asb.pack(side="right", fill="y")
        self.after_tree.bind("<<TreeviewSelect>>", self._on_after_select)

        act = ttk.Frame(self)
        act.pack(fill="x", pady=(8, 6))
        self.open_btn = ttk.Button(act, text="打开前后配准输出目录", command=lambda: self.last_task_dir and open_in_explorer(self.last_task_dir), state="disabled")
        self.open_btn.pack(side="left")
        self.start_btn = ttk.Button(act, text="开始前后配准", command=self._start)
        self.start_btn.pack(side="right", ipadx=16, ipady=4)

        lw = ttk.Frame(self)
        lw.pack(fill="both", expand=True)
        self.log_text = tk.Text(lw, height=11, wrap="none", font=("Consolas", 9))
        lsb = ttk.Scrollbar(lw, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=lsb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        lsb.pack(side="right", fill="y")
        self.logger = TextLog(self.log_text)

    @staticmethod
    def _mode_lbl(rec: dict[str, Any]) -> str:
        if rec.get("mode") == "single_passthrough" or rec.get("station_count") == 1:
            return "单云直通"
        cnt = rec.get("station_count") or len(rec.get("input_files") or [])
        return f"{cnt}站配准"

    def refresh(self, keep_filter: bool = False) -> None:
        self.store.load()
        self.store.reconcile_missing_outputs()
        ships = sorted(set(self.store.ship_ids("before")) | set(self.store.ship_ids("after")))
        self.ship_cb["values"] = ["全部船号"] + ships
        if not keep_filter or self.filter_ship_var.get() not in (["全部船号"] + ships):
            self.filter_ship_var.set("全部船号")

        flt = self.filter_ship_var.get()
        for t in (self.before_tree, self.after_tree):
            for it in t.get_children():
                t.delete(it)
        self.before_by_iid.clear()
        self.after_by_iid.clear()

        bs = sorted(self.store.successful("before"), key=lambda r: r.get("completed_at", ""), reverse=True)
        as_ = sorted(self.store.successful("after"), key=lambda r: r.get("completed_at", ""), reverse=True)
        if flt != "全部船号":
            bs = [r for r in bs if str(r.get("ship_id", "")) == flt]
            as_ = [r for r in as_ if str(r.get("ship_id", "")) == flt]

        for i, rec in enumerate(bs):
            iid = f"b_{i}"
            self.before_by_iid[iid] = rec
            self.before_tree.insert("", "end", iid=iid, values=(rec.get("ship_id", ""), self._mode_lbl(rec), rec.get("collection_time", ""), rec.get("completed_at", "")))
        for i, rec in enumerate(as_):
            iid = f"a_{i}"
            self.after_by_iid[iid] = rec
            self.after_tree.insert("", "end", iid=iid, values=(rec.get("ship_id", ""), self._mode_lbl(rec), rec.get("collection_time", ""), rec.get("completed_at", "")))

    def _on_after_select(self, _event=None) -> None:
        sel = self.after_tree.selection()
        if not sel:
            return
        target_ship = str(self.after_by_iid[sel[0]].get("ship_id", ""))
        cur_b = self.before_tree.selection()
        if cur_b and str(self.before_by_iid[cur_b[0]].get("ship_id", "")) == target_ship:
            return
        for iid, rec in self.before_by_iid.items():
            if str(rec.get("ship_id", "")) == target_ship:
                self.before_tree.selection_set(iid)
                self.before_tree.see(iid)
                break

    def _start(self) -> None:
        sb = self.before_tree.selection()
        sa = self.after_tree.selection()
        if not sb or not sa:
            messagebox.showwarning("选择不完整", "请在左侧选一条装沙前记录，并在右侧选一条装沙后记录。", parent=self)
            return
        rec_b, rec_a = self.before_by_iid[sb[0]], self.after_by_iid[sa[0]]
        if str(rec_b.get("ship_id")) != str(rec_a.get("ship_id")):
            if not messagebox.askyesno("船号不一致", f"装沙前船号「{rec_b.get('ship_id')}」与装沙后船号「{rec_a.get('ship_id')}」不同，确认继续配准？", parent=self):
                return

        self.start_btn.configure(state="disabled")
        self.logger.write(f"\n>>> 启动前后配准：{rec_b.get('record_id')}  <-->  {rec_a.get('record_id')}\n")

        def worker() -> None:
            try:
                res = run_before_after_task(self.store, rec_b, rec_a, log=self.logger.write)
                self.after(0, lambda: self._finished(res, None))
            except Exception as exc:
                self.after(0, lambda: self._finished(None, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _finished(self, rec: dict[str, Any] | None, err: Exception | None) -> None:
        self.start_btn.configure(state="normal")
        if err is not None:
            self.logger.write(f"\n[失败] {type(err).__name__}: {err}\n")
            messagebox.showerror("前后配准失败", str(err), parent=self)
            return
        assert rec is not None
        self.last_task_dir = Path(str(rec["task_directory"]))
        self.open_btn.configure(state="normal")
        eul = rec.get("euler_deg", {})
        rep = rec.get("report") or {}
        warns = list(rep.get("warnings") or [])
        cov_x = rep.get("after_x_coverage_pct")
        cov_str = f"（装沙船长覆盖率 {cov_x:.1f}%）" if cov_x is not None else ""
        self.logger.write(f"\n[成功] 前后配准记录已保存：{rec['record_id']}\n")
        msg = (
            f"船号：{rec['ship_id']}\n"
            f"刚体船壳 RMSE：{rec.get('rmse_cm', 0):.2f} cm（走道高程 RMS：{rec.get('rim_z_rms_cm', 0):.2f} cm）\n"
            f"姿态补偿：roll={eul.get('roll', 0):+.2f}°, pitch={eul.get('pitch', 0):+.2f}°\n"
            f"公共货舱 ROI：{rec.get('roi_length_m', 0):.2f}m × {rec.get('roi_width_m', 0):.2f}m {cov_str}\n"
            f"原貌合并质检点云：{rec['output_path']}\n质检图：{rec.get('report_png', '')}"
        )
        if warns:
            warn_txt = "\n".join(f"• {w}" for w in warns)
            messagebox.showwarning("前后配准完成（⚠️ 质量告警）", f"{msg}\n\n⚠️ 质量告警：\n{warn_txt}", parent=self)
        else:
            messagebox.showinfo("前后配准完成", msg, parent=self)
        self.on_done()


class VolumeTab(ttk.Frame):
    """Tab 4：计算体积界面（选择已完成的前后配准记录进行双向补洞与体积计算）。"""

    def __init__(self, parent: ttk.Notebook, store: RecordStore, on_done: Callable[[], None]):
        super().__init__(parent, padding=12)
        self.store = store
        self.on_done = on_done

        self.filter_ship_var = tk.StringVar(value="全部船号")
        self.grid_res_var = tk.StringVar(value="0.10")
        self.before_fill_var = tk.StringVar(value="auto")
        self.after_fill_var = tk.StringVar(value="harmonic")
        self.xmin_var = tk.StringVar()
        self.xmax_var = tk.StringVar()
        self.ymin_var = tk.StringVar()
        self.ymax_var = tk.StringVar()

        self.records_by_iid: dict[str, dict[str, Any]] = {}
        self.last_task_dir: Path | None = None
        self._build()
        self.refresh()

    def _build(self) -> None:
        ttk.Label(self, text="计算体积（选择前后配准记录 → 双向物理补洞 → 2.5D 栅格积分）", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
        ttk.Label(
            self,
            text="选中一条已完成的前后配准记录，自动带出公共货舱 ROI（可微调）；系统自动填补空仓底部死角与装沙水面反射洞并输出误差带。",
            foreground="#555",
        ).pack(anchor="w", pady=(2, 8))

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text="按船号筛选：").pack(side="left")
        self.ship_cb = ttk.Combobox(bar, textvariable=self.filter_ship_var, width=18, state="readonly")
        self.ship_cb.pack(side="left", padx=(4, 10))
        self.ship_cb.bind("<<ComboboxSelected>>", lambda _e: self.refresh(keep_filter=True))
        ttk.Button(bar, text="刷新记录", command=self.refresh).pack(side="left")

        tw = ttk.Frame(self)
        tw.pack(fill="both", expand=True)
        cols = ("ship_id", "collection_time", "completed_at", "rmse_cm", "rim_z_rms_cm", "roi_size", "record_id")
        heads = {
            "ship_id": "船号",
            "collection_time": "装沙采集时间",
            "completed_at": "前后配准时间",
            "rmse_cm": "船壳RMSE",
            "rim_z_rms_cm": "走道高程RMS",
            "roi_size": "公共货舱尺寸",
            "record_id": "前后配准记录 ID",
        }
        widths = {"ship_id": 90, "collection_time": 140, "completed_at": 140, "rmse_cm": 85, "rim_z_rms_cm": 95, "roi_size": 120, "record_id": 280}
        self.tree = ttk.Treeview(tw, columns=cols, show="headings", selectmode="browse", height=9)
        for c in cols:
            self.tree.heading(c, text=heads[c])
            self.tree.column(c, width=widths[c], anchor="w")
        sb = ttk.Scrollbar(tw, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        opt = ttk.LabelFrame(self, text="补洞与体积参数（选中前后配准记录自动填入 ROI）", padding=6)
        opt.pack(fill="x", pady=(8, 6))
        r1 = ttk.Frame(opt)
        r1.pack(fill="x", pady=(0, 4))
        ttk.Label(r1, text="栅格步长(m)：").pack(side="left")
        ttk.Combobox(r1, textvariable=self.grid_res_var, values=["0.05", "0.10", "0.15"], width=6, state="readonly").pack(side="left", padx=(2, 14))
        ttk.Label(r1, text="空仓补洞：").pack(side="left")
        ttk.Combobox(r1, textvariable=self.before_fill_var, values=["auto", "linear_tin"], width=12, state="readonly").pack(side="left", padx=(2, 14))
        ttk.Label(r1, text="装沙水洞补洞：").pack(side="left")
        ttk.Combobox(r1, textvariable=self.after_fill_var, values=["harmonic", "water_clamped", "linear_tin"], width=14, state="readonly").pack(side="left")

        r2 = ttk.Frame(opt)
        r2.pack(fill="x")
        ttk.Label(r2, text="公共货舱 ROI (m)： X_min").pack(side="left")
        ttk.Entry(r2, textvariable=self.xmin_var, width=8).pack(side="left", padx=3)
        ttk.Label(r2, text="X_max").pack(side="left")
        ttk.Entry(r2, textvariable=self.xmax_var, width=8).pack(side="left", padx=3)
        ttk.Label(r2, text="Y_min").pack(side="left", padx=(10, 0))
        ttk.Entry(r2, textvariable=self.ymin_var, width=8).pack(side="left", padx=3)
        ttk.Label(r2, text="Y_max").pack(side="left")
        ttk.Entry(r2, textvariable=self.ymax_var, width=8).pack(side="left", padx=3)

        act = ttk.Frame(self)
        act.pack(fill="x", pady=(2, 6))
        self.open_btn = ttk.Button(act, text="打开体积报告目录", command=lambda: self.last_task_dir and open_in_explorer(self.last_task_dir), state="disabled")
        self.open_btn.pack(side="left")
        self.calc_btn = ttk.Button(act, text="开始计算体积", command=self._start)
        self.calc_btn.pack(side="right", ipadx=16, ipady=4)

        lw = ttk.Frame(self)
        lw.pack(fill="both", expand=True)
        self.log_text = tk.Text(lw, height=11, wrap="none", font=("Consolas", 9))
        lsb = ttk.Scrollbar(lw, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=lsb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        lsb.pack(side="right", fill="y")
        self.logger = TextLog(self.log_text)

    def refresh(self, keep_filter: bool = False) -> None:
        self.store.load()
        self.store.reconcile_missing_outputs()
        ships = self.store.ship_ids("before_after")
        self.ship_cb["values"] = ["全部船号"] + ships
        if not keep_filter or self.filter_ship_var.get() not in (["全部船号"] + ships):
            self.filter_ship_var.set("全部船号")

        flt = self.filter_ship_var.get()
        for it in self.tree.get_children():
            self.tree.delete(it)
        self.records_by_iid.clear()

        recs = sorted(self.store.successful("before_after"), key=lambda r: r.get("completed_at", ""), reverse=True)
        if flt != "全部船号":
            recs = [r for r in recs if str(r.get("ship_id", "")) == flt]

        for i, rec in enumerate(recs):
            iid = f"ba_{i}"
            self.records_by_iid[iid] = rec
            self.tree.insert("", "end", iid=iid, values=(
                rec.get("ship_id", ""),
                rec.get("collection_time", ""),
                rec.get("completed_at", ""),
                f"{rec.get('rmse_cm', 0):.2f} cm",
                f"{rec.get('rim_z_rms_cm', 0):.2f} cm",
                f"{rec.get('roi_length_m', 0):.1f}m × {rec.get('roi_width_m', 0):.1f}m",
                rec.get("record_id", ""),
            ))

    def _on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        roi = self.records_by_iid[sel[0]].get("roi_bounds") or {}
        if roi:
            self.xmin_var.set(f"{roi.get('x_min', 0):.2f}")
            self.xmax_var.set(f"{roi.get('x_max', 0):.2f}")
            self.ymin_var.set(f"{roi.get('y_min', 0):.2f}")
            self.ymax_var.set(f"{roi.get('y_max', 0):.2f}")

    def _start(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showwarning("未选择记录", "请先选择一条已完成的前后配准记录。", parent=self)
            return
        ba_rec = self.records_by_iid[sel[0]]
        try:
            grid_res = float(self.grid_res_var.get())
            roi_override = {
                "x_min": float(self.xmin_var.get()),
                "x_max": float(self.xmax_var.get()),
                "y_min": float(self.ymin_var.get()),
                "y_max": float(self.ymax_var.get()),
            }
        except ValueError:
            messagebox.showwarning("参数错误", "请检查 ROI 边界数值格式。", parent=self)
            return

        self.calc_btn.configure(state="disabled")
        self.logger.write(f"\n>>> 启动体积计算：船号={ba_rec.get('ship_id')} | 前后配准={ba_rec.get('record_id')}\n")

        def worker() -> None:
            try:
                res = run_volume_from_before_after_task(
                    store=self.store,
                    ba_record=ba_rec,
                    grid_res=grid_res,
                    before_fill_mode=self.before_fill_var.get(),
                    after_fill_mode=self.after_fill_var.get(),
                    roi_override=roi_override,
                    log=self.logger.write,
                )
                self.after(0, lambda: self._finished(res, None))
            except Exception as exc:
                self.after(0, lambda: self._finished(None, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _finished(self, rec: dict[str, Any] | None, err: Exception | None) -> None:
        self.calc_btn.configure(state="normal")
        if err is not None:
            self.logger.write(f"\n[失败] {type(err).__name__}: {err}\n")
            messagebox.showerror("体积计算失败", str(err), parent=self)
            return
        assert rec is not None
        self.last_task_dir = Path(str(rec["task_directory"]))
        self.open_btn.configure(state="normal")
        self.logger.write(f"\n[成功] 最终沙方量：{rec['volume_m3']:.2f} m³ | 报告：{rec['report_png']}\n")
        warns = list((rec.get("report") or {}).get("warnings") or [])
        msg = (
            f"船号：{rec['ship_id']}\n"
            f"最终砂石方量：{rec['volume_m3']:.2f} m³\n"
            f"平均沙厚：{rec.get('mean_thickness_m', 0):.2f} m（最深 {rec.get('max_thickness_m', 0):.2f} m）\n"
            f"实测覆盖率：空仓 {rec.get('before_observed_pct', 0):.1f}% / 装沙 {rec.get('after_observed_pct', 0):.1f}%\n"
            f"补洞模型敏感度：±{rec.get('fill_spread_pm_m3', 0):.2f} m³\n"
            f"走道高程锁平误差带：±{rec.get('rim_z_uncertainty_m3', 0):.1f} m³\n"
            f"诊断报告图：{rec.get('report_png', '')}"
        )
        if warns:
            warn_txt = "\n".join(f"• {w}" for w in warns)
            messagebox.showwarning("体积计算完成（⚠️ 存在质量告警）", f"{msg}\n\n⚠️ 质量告警：\n{warn_txt}", parent=self)
        else:
            messagebox.showinfo("体积计算完成", msg, parent=self)
        self.on_done()


class MainApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("运沙船激光雷达全自动配准与体积测量系统 v3.6")
        self.root.geometry("1120x810")
        self.root.minsize(980, 690)
        self.store = RecordStore()
        self.status_var = tk.StringVar()
        self._build()
        self.refresh_all()

    def _build(self) -> None:
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self.tab_before = RegistrationTab(self.nb, self.store, "before", self.refresh_all)
        self.tab_after = RegistrationTab(self.nb, self.store, "after", self.refresh_all)
        self.tab_ba = BeforeAfterTab(self.nb, self.store, self.refresh_all)
        self.tab_vol = VolumeTab(self.nb, self.store, self.refresh_all)

        self.nb.add(self.tab_before, text="  1  装沙前配准（空仓）  ")
        self.nb.add(self.tab_after, text="  2  装沙后配准  ")
        self.nb.add(self.tab_ba, text="  3  前后配准（空仓↔装沙）  ")
        self.nb.add(self.tab_vol, text="  4  计算体积（补洞+方量）  ")
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        foot = ttk.Frame(self.root, padding=(12, 4, 12, 8))
        foot.pack(fill="x")
        ttk.Label(foot, textvariable=self.status_var, foreground="#333").pack(side="left")
        ttk.Button(foot, text="打开记录与日志目录", command=lambda: open_in_explorer(RECORDS_ROOT)).pack(side="right")

    def _on_tab_changed(self, _event=None) -> None:
        idx = self.nb.index(self.nb.select())
        if idx == 2:
            self.tab_ba.refresh(keep_filter=True)
        elif idx == 3:
            self.tab_vol.refresh(keep_filter=True)

    def refresh_all(self) -> None:
        self.store.load()
        self.store.reconcile_missing_outputs()
        self.tab_ba.refresh(keep_filter=True)
        self.tab_vol.refresh(keep_filter=True)
        nb = len(self.store.successful("before"))
        na = len(self.store.successful("after"))
        nba = len(self.store.successful("before_after"))
        nv = len(self.store.successful("volume"))
        self.status_var.set(
            f"记录统计：装沙前 {nb} 条 ｜ 装沙后 {na} 条 ｜ 前后配准 {nba} 条 ｜ 体积计算 {nv} 条   （索引：{REGISTRY_PATH}）"
        )

    def run(self) -> None:
        self.root.mainloop()


def launch() -> None:
    MainApp().run()


if __name__ == "__main__":
    launch()
