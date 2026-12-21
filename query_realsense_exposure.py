"""Read D435 color/depth exposure after stream warm-up; never changes camera options.

查询 RealSense 曝光选项与当前数值。
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import pyrealsense2 as rs


ROOT = Path(__file__).resolve().parent


def read_option(sensor, option):
    return float(sensor.get_option(option)) if sensor.supports(option) else None


def read_metadata(frame):
    key = rs.frame_metadata_value.actual_exposure
    return float(frame.get_frame_metadata(key)) if frame.supports_frame_metadata(key) else None


def summarize(sensor, values):
    exposure_option = read_option(sensor, rs.option.exposure)
    option_range = sensor.get_option_range(rs.option.exposure) if exposure_option is not None else None
    return {
        "sensor_name": sensor.get_info(rs.camera_info.name),
        "auto_exposure_enabled": read_option(sensor, rs.option.enable_auto_exposure),
        "exposure_option_value": exposure_option,
        "exposure_option_range": None if option_range is None else {
            "min": float(option_range.min),
            "max": float(option_range.max),
            "step": float(option_range.step),
            "default": float(option_range.default),
        },
        "actual_exposure_metadata_median": statistics.median(values) if values else None,
        "actual_exposure_metadata_min": min(values) if values else None,
        "actual_exposure_metadata_max": max(values) if values else None,
        "metadata_sample_count": len(values),
    }


def query(serial_number: str, width: int, height: int, fps: int, warmup_frames: int,
          sample_frames: int) -> dict:
    pipeline = rs.pipeline()
    config = rs.config()
    if serial_number:
        config.enable_device(serial_number)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    try:
        device = profile.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        color_sensor = device.first_color_sensor()
        depth_sensor = device.first_depth_sensor()
        for _ in range(warmup_frames):
            pipeline.wait_for_frames(timeout_ms=5000)
        color_values, depth_values = [], []
        for _ in range(sample_frames):
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                raise RuntimeError("彩色或深度帧缺失")
            color_exposure, depth_exposure = read_metadata(color_frame), read_metadata(depth_frame)
            if color_exposure is not None:
                color_values.append(color_exposure)
            if depth_exposure is not None:
                depth_values.append(depth_exposure)
        return {
            "queried_at_utc": datetime.now(timezone.utc).isoformat(),
            "camera_serial": serial,
            "stream": {"width": width, "height": height, "fps": fps},
            "warmup_frames": warmup_frames,
            "sample_frames": sample_frames,
            "color": summarize(color_sensor, color_values),
            "depth": summarize(depth_sensor, depth_values),
            "note": "曝光数值为 RealSense SDK 原始选项值/帧元数据值；本脚本不改动相机设置。",
        }
    finally:
        pipeline.stop()


def main():
    parser = argparse.ArgumentParser(description="查询 RealSense D435 彩色与深度曝光")
    parser.add_argument("--config", type=Path, default=ROOT / "background_config.json")
    parser.add_argument("--warmup-frames", type=int, default=90)
    parser.add_argument("--sample-frames", type=int, default=30)
    parser.add_argument("--output", type=Path, help="可选：保存 JSON 查询报告")
    args = parser.parse_args()
    if args.warmup_frames < 0 or args.sample_frames < 1:
        parser.error("采样帧数无效")
    settings = json.loads(args.config.read_text(encoding="utf-8"))["camera"]
    result = query(settings["serial_number"], settings["width"], settings["height"],
                   settings["fps"], args.warmup_frames, args.sample_frames)
    content = json.dumps(result, ensure_ascii=False, indent=2)
    print(content)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
