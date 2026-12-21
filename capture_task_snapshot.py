"""Capture one V2 task snapshot from one aligned RealSense frameset; no motion/inference.

保存同步的 RGB-D 任务快照。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyrealsense2 as rs

from background_capture import HANDEYE, MODEL_DIR, ROOT, read_robot_pose
from task_snapshot import save_task_snapshot
from camera_settings import apply_camera_settings, build_stream_config


def capture(background_version: str, algorithm_mode: str, recognition_mode: str) -> Path:
    settings = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
    camera = settings["camera"]
    robot_ip = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["robot"]["ip"]
    pipeline = rs.pipeline()
    stream_config = build_stream_config(camera)
    profile = pipeline.start(stream_config)
    try:
        device = profile.get_device()
        camera_settings = apply_camera_settings(device, camera)
        for _ in range(30):
            pipeline.wait_for_frames(timeout_ms=5000)
        pose_before = read_robot_pose(robot_ip)
        aligned = rs.align(rs.stream.color).process(pipeline.wait_for_frames(timeout_ms=5000))
        color_frame, depth_frame = aligned.get_color_frame(), aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("RGB/Depth 对齐帧缺失")
        color_bgr = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()
        frame_meta = lambda frame: {"frame_number": int(frame.get_frame_number()),
                                    "timestamp_ms": float(frame.get_timestamp()),
                                    "timestamp_domain": str(frame.get_frame_timestamp_domain())}
        color_meta, depth_meta = frame_meta(color_frame), frame_meta(depth_frame)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = {key: float(getattr(intr, key)) for key in ("fx", "fy", "ppx", "ppy")}
        depth_scale = device.first_depth_sensor().get_depth_scale()
        camera_serial = device.get_info(rs.camera_info.serial_number)
        pose_after = read_robot_pose(robot_ip)
    finally:
        pipeline.stop()
    return save_task_snapshot(
        color_bgr=color_bgr, depth_raw=depth_raw, color_frame=color_meta, depth_frame=depth_meta,
        pose_before=pose_before, pose_after=pose_after, camera_serial=camera_serial,
        intrinsics=intrinsics, depth_scale=depth_scale, camera_settings=camera_settings,
        settings=settings, background_path=MODEL_DIR / f"{background_version}.json",
        handeye_path=HANDEYE, algorithm_mode=algorithm_mode, recognition_mode=recognition_mode)


def main():
    parser = argparse.ArgumentParser(description="创建一个冻结的 RGB-D 任务快照；不触发抓取")
    parser.add_argument("--background-version", required=True)
    parser.add_argument("--algorithm", choices=("Baseline", "Fusion"), default="Fusion")
    parser.add_argument("--recognition", choices=("Single", "All"), default="All")
    args = parser.parse_args()
    print(capture(args.background_version, args.algorithm, args.recognition))


if __name__ == "__main__":
    main()
