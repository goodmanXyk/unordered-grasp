"""Check an approved empty-table model against fresh aligned RGB-D frames.

用新采集帧复核已批准的空桌面模型。
"""

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyrealsense2 as rs

from background_capture import MODEL_DIR, ROOT, read_robot_pose
from background_model import BackgroundModel, require_observation_pose, roi_mask
from camera_settings import apply_camera_settings, build_stream_config


def verify(version_id: str, samples: int) -> dict:
    settings = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
    model = BackgroundModel.load(MODEL_DIR / f"{version_id}.json")
    robot_ip = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["robot"]["ip"]
    pose_before = read_robot_pose(robot_ip)
    camera = settings["camera"]
    pipeline = rs.pipeline()
    stream_config = build_stream_config(camera)
    profile = pipeline.start(stream_config)
    try:
        device = profile.get_device()
        sensor_settings = apply_camera_settings(device, camera)
        for _ in range(30):
            pipeline.wait_for_frames(timeout_ms=5000)
        align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = {key: float(getattr(intr, key)) for key in ("fx", "fy", "ppx", "ppy")}
        depth_scale = device.first_depth_sensor().get_depth_scale()
        context_reasons = model.check_context(pose_before, device.get_info(rs.camera_info.serial_number),
                                              intrinsics, depth_scale, model.metadata.get("handeye_sha256", "legacy-unused"),
                                              settings, sensor_settings)
        foreground_fractions = []
        valid_fractions = []
        depth_delta_p95_m = []
        region = roi_mask(model.depth_m.shape, settings["roi"])
        for _ in range(samples):
            aligned = align.process(pipeline.wait_for_frames(timeout_ms=5000))
            depth = aligned.get_depth_frame()
            color = aligned.get_color_frame()
            if not depth or not color:
                raise RuntimeError("新采集帧缺少对齐的彩色或深度数据")
            raw = np.asanyarray(depth.get_data()).copy()
            foreground, _ = model.foreground(raw, depth_scale, intrinsics,
                                             settings["min_foreground_height_m"])
            common = model.valid & (raw > 0)
            foreground_fractions.append(float(foreground.sum() / region.sum()))
            valid_fractions.append(float(common.sum() / region.sum()))
            depth_delta_p95_m.append(float(np.percentile(
                np.abs(raw[common].astype(np.float32) * depth_scale - model.depth_m[common]), 95
            )) if common.any() else float("inf"))
    finally:
        pipeline.stop()
    pose_after = read_robot_pose(robot_ip)
    require_observation_pose(pose_after, pose_before, settings["pose_tolerance"])
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "background_version": version_id,
        "samples": samples,
        "context_reasons": context_reasons,
        "current_valid_coverage_median": statistics.median(valid_fractions),
        "false_foreground_fraction_max": max(foreground_fractions),
        "depth_delta_p95_median_m": statistics.median(depth_delta_p95_m),
        "pose_before": pose_before,
        "pose_after": pose_after,
        "criteria": {"min_valid_coverage": settings["min_coverage"],
                     "max_false_foreground_fraction": 0.005,
                     "max_depth_delta_p95_m": settings["nonplanar_distance_m"]},
    }
    report["passed"] = (not context_reasons
                        and report["current_valid_coverage_median"] >= report["criteria"]["min_valid_coverage"]
                        and report["false_foreground_fraction_max"] <= report["criteria"]["max_false_foreground_fraction"]
                        and report["depth_delta_p95_median_m"] <= report["criteria"]["max_depth_delta_p95_m"])
    return report


def main():
    parser = argparse.ArgumentParser(description="用新帧复核已批准空桌面模型")
    parser.add_argument("version_id")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples 必须大于 0")
    report = verify(args.version_id, args.samples)
    path = MODEL_DIR / f"{args.version_id}.verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
