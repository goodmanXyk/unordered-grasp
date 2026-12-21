"""Versioned empty-table depth model. No robot motion or SAM inference occurs here.

校验深度帧并与空桌面模型比较。
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np


POSE_KEYS = ("x", "y", "z", "rx", "ry", "rz")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pose_delta(actual: dict, expected: dict) -> tuple[float, float]:
    xyz = np.array([float(actual[k]) - float(expected[k]) for k in POSE_KEYS[:3]])
    rotation = np.array(
        [math.atan2(math.sin(float(actual[k]) - float(expected[k])),
                    math.cos(float(actual[k]) - float(expected[k]))) for k in POSE_KEYS[3:]]
    )
    return float(np.linalg.norm(xyz)), float(np.linalg.norm(rotation))


def require_observation_pose(actual: dict, expected: dict, limits: dict) -> None:
    translation, rotation = pose_delta(actual, expected)
    if translation > limits["translation_m"] or rotation > limits["rotation_rad"]:
        raise ValueError(
            f"观察位不匹配: 平移 {translation:.4f} m, 旋转 {rotation:.4f} rad; "
            f"上限 {limits['translation_m']} m / {limits['rotation_rad']} rad"
        )


def roi_mask(shape: tuple[int, int], roi: dict) -> np.ndarray:
    height, width = shape
    top, bottom = int(height * roi["top"]), int(height * roi["bottom"])
    left, right = int(width * roi["left"]), int(width * roi["right"])
    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError("工作区 ROI 无效")
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def camera_points(depth_m: np.ndarray, intrinsics: dict) -> np.ndarray:
    height, width = depth_m.shape
    yy, xx = np.indices((height, width))
    z = depth_m
    return np.stack(((xx - intrinsics["ppx"]) * z / intrinsics["fx"],
                     (yy - intrinsics["ppy"]) * z / intrinsics["fy"], z), axis=-1)


def fit_plane(depth_m: np.ndarray, valid: np.ndarray, intrinsics: dict) -> tuple[np.ndarray, float]:
    points = camera_points(depth_m, intrinsics)[valid].astype(np.float64)
    if len(points) < 100:
        raise ValueError("有效桌面点不足 100 个")
    # Sample across the work area so large frames do not dominate memory or fitting time.
    points = points[::max(1, len(points) // 30000)]
    for _ in range(3):
        center = np.median(points, axis=0)
        _, _, vh = np.linalg.svd(points - center, full_matrices=False)
        normal = vh[-1]
        residual = np.abs((points - center) @ normal)
        threshold = max(0.003, 3 * 1.4826 * np.median(np.abs(residual - np.median(residual))))
        inliers = residual <= threshold
        if inliers.sum() < 100:
            raise ValueError("桌面平面拟合失败")
        points = points[inliers]
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    # Camera +Z points away from the lens. This orientation makes above-table height positive.
    if normal[2] > 0:
        normal = -normal
    plane = np.r_[normal, -normal @ center]
    rms = float(np.sqrt(np.mean((points @ normal + plane[3]) ** 2)))
    return plane, rms


@dataclass
class BackgroundModel:
    depth_m: np.ndarray
    valid: np.ndarray
    plane: np.ndarray
    metadata: dict

    @classmethod
    def build(cls, depth_frames: np.ndarray, depth_scale: float, intrinsics: dict,
              pose: dict, camera_serial: str, handeye_sha256: str, settings: dict,
              camera_settings: dict | None = None) -> "BackgroundModel":
        frames = np.asarray(depth_frames)
        if frames.ndim != 3 or frames.shape[0] < settings["min_frames"]:
            raise ValueError("空桌面帧数不足或尺寸不一致")
        if not np.issubdtype(frames.dtype, np.integer) or depth_scale <= 0:
            raise ValueError("深度帧必须为整数原始值，且深度比例必须为正")
        if intrinsics["fx"] <= 0 or intrinsics["fy"] <= 0:
            raise ValueError("相机内参无效")
        require_observation_pose(pose, settings["observation_pose"], settings["pose_tolerance"])
        region = roi_mask(frames.shape[1:], settings["roi"])
        depths = frames.astype(np.float32) * depth_scale
        good = (frames > 0) & (depths >= settings["depth_range_m"][0]) & (depths <= settings["depth_range_m"][1])
        valid = (good.mean(axis=0) >= settings["min_pixel_observations"]) & region
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            depth_m = np.nanmedian(np.where(good, depths, np.nan), axis=0).astype(np.float32)
            noise_m = np.nanmedian(np.abs(np.where(good, depths, np.nan) - depth_m), axis=0)
        depth_m[~valid] = 0
        coverage = float(valid.sum() / region.sum())
        noise = float(np.nanmedian(noise_m[valid])) if valid.any() else float("inf")
        if coverage < settings["min_coverage"]:
            raise ValueError(f"桌面深度覆盖率不足: {coverage:.3f}")
        plane, plane_rms = fit_plane(depth_m, valid, intrinsics)
        all_points = camera_points(depth_m, intrinsics)[valid]
        nonplanar = float(np.mean(np.abs(all_points @ plane[:3] + plane[3]) > settings["nonplanar_distance_m"]))
        if plane_rms > settings["max_plane_rms_m"] or noise > settings["max_temporal_noise_m"]:
            raise ValueError(f"桌面不稳定: 平面 RMS={plane_rms:.4f}m, 时间噪声={noise:.4f}m")
        if nonplanar > settings["max_nonplanar_fraction"]:
            raise ValueError(f"桌面疑似未清空或不平整: 非平面像素占比 {nonplanar:.3f}")
        metadata = {
            "schema_version": 1,
            "version_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "pending_review",
            "frame_count": int(frames.shape[0]),
            "shape": list(frames.shape[1:]),
            "depth_scale_m_per_unit": float(depth_scale),
            "camera_serial": camera_serial,
            "camera_intrinsics": intrinsics,
            "camera_settings": camera_settings or {},
            "observation_pose": {key: float(pose[key]) for key in POSE_KEYS},
            "handeye_sha256": handeye_sha256,
            "roi": settings["roi"],
            "coverage": coverage,
            "plane_rms_m": plane_rms,
            "temporal_noise_m": noise,
            "nonplanar_fraction": nonplanar,
            "plane_camera_abcd": plane.tolist(),
            "limits": {key: settings[key] for key in ("min_coverage", "max_plane_rms_m", "max_temporal_noise_m", "max_nonplanar_fraction", "nonplanar_distance_m")},
        }
        return cls(depth_m, valid, plane, metadata)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stem = self.metadata["version_id"]
        data_path = directory / f"{stem}.npz"
        meta_path = directory / f"{stem}.json"
        if data_path.exists() or meta_path.exists():
            raise FileExistsError(stem)
        np.savez_compressed(data_path, depth_m=self.depth_m, valid=self.valid, plane=self.plane)
        self.metadata["data_sha256"] = file_sha256(data_path)
        meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, meta_path: Path) -> "BackgroundModel":
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        data_path = meta_path.with_suffix(".npz")
        if file_sha256(data_path) != metadata["data_sha256"]:
            raise ValueError("背景深度文件校验失败")
        with np.load(data_path, allow_pickle=False) as archive:
            return cls(archive["depth_m"], archive["valid"], archive["plane"], metadata)

    def check_context(self, pose: dict, camera_serial: str, intrinsics: dict,
                      depth_scale: float, handeye_sha256: str, settings: dict,
                      camera_settings: dict | None = None) -> list[str]:
        reasons = []
        if self.metadata["status"] != "valid":
            reasons.append("背景版本尚未批准或已失效")
        if camera_serial != self.metadata["camera_serial"]:
            reasons.append("相机序列号变化")
        # The empty-table depth model is in camera coordinates. Robot grasp
        # reconstruction reads T_cam_to_tool from detect.py and checks its
        # source hash separately; the legacy JSON hash is audit data only.
        if settings["roi"] != self.metadata["roi"]:
            reasons.append("工作区 ROI 变化")
        if camera_settings is not None:
            # White balance changes RGB color only; the background stores depth.
            # 白平衡只改变 RGB 色调，作为审计字段记录，不令原深度背景失效。
            def depth_relevant_settings(value):
                return {name: {key: item for key, item in options.items()
                               if name != "color" or key not in
                               ("auto_white_balance", "white_balance_value")}
                        for name, options in value.items()}
            if depth_relevant_settings(camera_settings) != depth_relevant_settings(self.metadata["camera_settings"]):
                reasons.append("相机曝光或增益设置变化")
        if not math.isclose(depth_scale, self.metadata["depth_scale_m_per_unit"], rel_tol=1e-5):
            reasons.append("深度比例变化")
        if set(intrinsics) != set(self.metadata["camera_intrinsics"]) or any(
            not math.isclose(float(intrinsics[k]), float(self.metadata["camera_intrinsics"][k]), abs_tol=0.01)
            for k in intrinsics
        ):
            reasons.append("相机内参或对齐设置变化")
        if self.depth_m.shape != tuple(self.metadata["shape"]):
            reasons.append("背景图像尺寸损坏")
        try:
            require_observation_pose(pose, self.metadata["observation_pose"], settings["pose_tolerance"])
        except ValueError as exc:
            reasons.append(str(exc))
        return reasons

    def foreground(self, current_raw: np.ndarray, depth_scale: float, intrinsics: dict,
                   min_height_m: float) -> tuple[np.ndarray, np.ndarray]:
        if current_raw.shape != self.depth_m.shape:
            raise ValueError("当前深度尺寸与背景不一致")
        current_m = current_raw.astype(np.float32) * depth_scale
        valid = self.valid & (current_raw > 0)
        points = camera_points(current_m, intrinsics)
        height_m = np.einsum("hwc,c->hw", points, self.plane[:3]) + self.plane[3]
        foreground = valid & (height_m >= min_height_m) & (current_m < self.depth_m)
        return foreground, height_m
