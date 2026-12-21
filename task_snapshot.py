"""Immutable, aligned RGB-D task snapshots for the V2 perception pipeline.

创建并校验不可变的 RGB-D 任务快照。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from background_model import BackgroundModel, file_sha256, require_observation_pose


ROOT = Path(__file__).resolve().parent
TASK_DIR = ROOT / "tasks"


def save_task_snapshot(*, color_bgr: np.ndarray, depth_raw: np.ndarray,
                       color_frame: dict, depth_frame: dict,
                       pose_before: dict, pose_after: dict,
                       camera_serial: str, intrinsics: dict, depth_scale: float,
                       camera_settings: dict, settings: dict, background_path: Path,
                       handeye_path: Path, algorithm_mode: str, recognition_mode: str,
                       output_dir: Path = TASK_DIR, grasp_mode: str = "Vertical") -> Path:
    if algorithm_mode not in ("Baseline", "Fusion") or recognition_mode not in ("Single", "All"):
        raise ValueError("算法模式或识别模式无效")
    if grasp_mode not in ("Vertical", "SixDof"):
        raise ValueError("抓取姿态模式无效")
    if color_bgr.ndim != 3 or color_bgr.shape[2] != 3 or depth_raw.shape != color_bgr.shape[:2]:
        raise ValueError("RGB 与深度图尺寸不一致")
    if color_bgr.dtype != np.uint8 or depth_raw.dtype != np.uint16:
        raise ValueError("RGB 必须为 uint8，深度原始帧必须为 uint16")
    if color_frame["timestamp_domain"] != depth_frame["timestamp_domain"]:
        raise ValueError("RGB 与深度帧的时间戳域不同")
    skew = abs(float(color_frame["timestamp_ms"]) - float(depth_frame["timestamp_ms"]))
    if skew > settings["max_rgb_depth_skew_ms"]:
        raise ValueError(f"RGB/Depth 帧时间差过大: {skew:.2f} ms")
    require_observation_pose(pose_after, pose_before, settings["pose_tolerance"])
    model = BackgroundModel.load(background_path)
    reasons = model.check_context(pose_before, camera_serial, intrinsics, depth_scale,
                                  model.metadata.get("handeye_sha256", "legacy-unused"),
                                  settings, camera_settings)
    if reasons:
        raise ValueError("背景上下文不匹配: " + "；".join(reasons))
    task_id = uuid4().hex
    snapshot_id = uuid4().hex
    target = output_dir / task_id
    target.mkdir(parents=True, exist_ok=False)
    encoded, png = cv2.imencode(".png", color_bgr)
    if not encoded:
        raise RuntimeError("RGB 图像编码失败")
    color_path = target / "rgb.png"
    depth_path = target / "depth.npz"
    color_path.write_bytes(png.tobytes())
    np.savez_compressed(depth_path, depth_raw=depth_raw)
    metadata = {
        "schema_version": 1,
        "task_id": task_id,
        "snapshot_id": snapshot_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "snapshot_ready",
        "algorithm_mode": algorithm_mode,
        "recognition_mode": recognition_mode,
        "grasp_mode": grasp_mode,
        "background_version": model.metadata["version_id"],
        "background_data_sha256": model.metadata["data_sha256"],
        "handeye_sha256": model.metadata["handeye_sha256"],
        "camera_serial": camera_serial,
        "camera_intrinsics": intrinsics,
        "camera_settings": camera_settings,
        "depth_scale_m_per_unit": float(depth_scale),
        "shape": list(depth_raw.shape),
        "color_frame": color_frame,
        "depth_frame": depth_frame,
        "frame_skew_ms": skew,
        "observation_pose_before": pose_before,
        "observation_pose_after": pose_after,
        "rgb_sha256": file_sha256(color_path),
        "depth_sha256": file_sha256(depth_path),
    }
    meta_path = target / "task.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def load_task_snapshot(meta_path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    color_path = meta_path.parent / "rgb.png"
    depth_path = meta_path.parent / "depth.npz"
    if file_sha256(color_path) != metadata["rgb_sha256"] or file_sha256(depth_path) != metadata["depth_sha256"]:
        raise ValueError("任务快照文件校验失败")
    color = cv2.imdecode(np.frombuffer(color_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    with np.load(depth_path, allow_pickle=False) as archive:
        depth = archive["depth_raw"]
    if color is None or color.shape[:2] != depth.shape:
        raise ValueError("任务快照内容损坏")
    return metadata, color, depth
