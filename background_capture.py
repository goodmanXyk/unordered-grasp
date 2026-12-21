"""Capture and approve an empty-table model without moving the robot.

采集和管理空桌面背景模型。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from background_model import BackgroundModel, file_sha256, require_observation_pose
from camera_settings import apply_camera_settings, build_stream_config


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "background_models"
CONFIG = ROOT / "background_config.json"
HANDEYE = ROOT / "handeye_result.json"


def read_robot_pose(robot_ip: str) -> dict:
    import lebai_sdk

    lebai_sdk.init()
    robot = lebai_sdk.connect(robot_ip, False)
    try:
        pose = robot.get_kin_data().get("actual_tcp_pose")
        if not isinstance(pose, dict) or any(key not in pose for key in ("x", "y", "z", "rx", "ry", "rz")):
            raise RuntimeError("无法读取机械臂当前 TCP 位姿")
        return pose
    finally:
        # This tool never starts the robot system or issues a movement command.
        del robot


def capture(settings: dict, robot_ip: str) -> Path:
    import pyrealsense2 as rs

    pose_before = read_robot_pose(robot_ip)
    require_observation_pose(pose_before, settings["observation_pose"], settings["pose_tolerance"])
    camera = settings["camera"]
    if camera["color_exposure_value"] is None or camera["depth_exposure_value"] is None:
        raise ValueError("先在 background_config.json 填入现场确认的彩色与深度曝光选项值")
    pipeline = rs.pipeline()
    profile = pipeline.start(build_stream_config(camera))
    try:
        align = rs.align(rs.stream.color)
        device = profile.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        depth_sensor = device.first_depth_sensor()
        camera_settings = apply_camera_settings(device, camera)
        depth_scale = depth_sensor.get_depth_scale()
        # Let camera exposure and depth settle before the measured sequence.
        for _ in range(30):
            pipeline.wait_for_frames(timeout_ms=5000)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = {key: float(getattr(intr, key)) for key in ("fx", "fy", "ppx", "ppy")}
        frames = []
        preview = None
        for _ in range(settings["min_frames"]):
            aligned = align.process(pipeline.wait_for_frames(timeout_ms=5000))
            depth = aligned.get_depth_frame()
            color = aligned.get_color_frame()
            if not depth or not color:
                raise RuntimeError("RGB/Depth 对齐帧缺失，采集已取消")
            frames.append(np.asanyarray(depth.get_data()).copy())
            preview = np.asanyarray(color.get_data()).copy()
    finally:
        pipeline.stop()
    pose_after = read_robot_pose(robot_ip)
    require_observation_pose(pose_after, pose_before, settings["pose_tolerance"])
    model = BackgroundModel.build(np.stack(frames), depth_scale, intrinsics, pose_before,
                                  serial, "unused-detect.py:T_cam_to_tool", settings, camera_settings)
    meta_path = model.save(MODEL_DIR)
    import cv2

    preview_path = meta_path.with_suffix(".png")
    encoded, png = cv2.imencode(".png", preview)
    if not encoded:
        raise RuntimeError("RGB 预览图保存失败")
    preview_path.write_bytes(png.tobytes())
    model.metadata["preview_sha256"] = file_sha256(preview_path)
    meta_path.write_text(json.dumps(model.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description="V2.0 空桌面背景模型：仅采集，不移动机械臂")
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("capture", help="采集 30 帧并生成待复核版本")
    take.add_argument("--confirm-empty", action="store_true", help="人工确认桌面已清空且工具未遮挡")
    commands.add_parser("list", help="列出历史版本")
    approve = commands.add_parser("approve", help="人工复核后批准指定版本")
    approve.add_argument("version_id")
    approve.add_argument("--confirm-reviewed", action="store_true", help="确认已检查空桌面预览和质量指标")
    invalidate = commands.add_parser("invalidate", help="环境改变时令指定版本失效")
    invalidate.add_argument("version_id")
    invalidate.add_argument("--reason", required=True)
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.command == "capture":
        if not args.confirm_empty:
            parser.error("采集前必须指定 --confirm-empty")
        robot_ip = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["robot"]["ip"]
        print(capture(settings, robot_ip))
        return 0
    if args.command == "list":
        for path in sorted(MODEL_DIR.glob("*.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            if "version_id" not in meta:
                continue
            print(meta["version_id"], meta["status"], meta["created_at_utc"],
                  f"coverage={meta['coverage']:.3f}", f"plane_rms={meta['plane_rms_m']:.4f}m")
        return 0
    meta_path = MODEL_DIR / f"{args.version_id}.json"
    model = BackgroundModel.load(meta_path)
    if args.command == "approve":
        if not args.confirm_reviewed:
            parser.error("批准前必须指定 --confirm-reviewed")
        if model.metadata["status"] != "pending_review":
            raise ValueError("只能批准待复核版本")
        preview_path = meta_path.with_suffix(".png")
        if file_sha256(preview_path) != model.metadata["preview_sha256"]:
            raise ValueError("RGB 预览图校验失败")
        model.metadata["status"] = "valid"
    else:
        model.metadata["status"] = "invalid"
        model.metadata["invalid_reason"] = args.reason
    meta_path.write_text(json.dumps(model.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta_path, model.metadata["status"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"背景模型操作失败: {exc}", file=sys.stderr)
        sys.exit(1)
