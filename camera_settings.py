"""按序列号固定演示用 RealSense 相机 / Pin the demo RealSense by serial number.

现场电脑同时接入两台 D435（`254522074535`、`254522074364`）。直接
`rs.pipeline().start()` 会打开先枚举到的那台，视觉结果就和手眼标定、背景
模型记录的相机对不上。`detect.py` 统一从这里取按序列号固定的 `rs.config`。

Two D435 units are attached to the demo host. Opening the first enumerated
device silently may return the wrong camera, so every stream is pinned to the
serial recorded in `config.json` (`camera.serial_number`).
"""

import json
from pathlib import Path

import pyrealsense2 as rs

# Original hand-eye / demo camera of the exhibition site.  It is used only when
# config.json leaves camera.serial_number empty, never as a silent fallback when
# the requested device is missing.
DEFAULT_CAMERA_SERIAL = "254522074364"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

# detect.py hard-codes this RGB-D profile across the vision code (ROI pixels,
# snapshot size), so the stream shape stays here instead of config.json.
STREAM_WIDTH = 640
STREAM_HEIGHT = 480
STREAM_FPS = 30


def load_camera_serial(config_path=CONFIG_PATH) -> str:
    """Read `camera.serial_number`, falling back to the exhibition camera."""
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"读取相机配置失败，改用默认序列号 {DEFAULT_CAMERA_SERIAL}: {exc}")
        config = {}
    serial = str((config.get("camera") or {}).get("serial_number") or "").strip()
    return serial or DEFAULT_CAMERA_SERIAL


def available_camera_serials() -> list:
    """List serial numbers of the RealSense devices that are actually attached."""
    serials = []
    for device in rs.context().query_devices():
        try:
            serials.append(str(device.get_info(rs.camera_info.serial_number)))
        except Exception:  # a booting device may not expose its serial yet
            continue
    return serials


def select_camera_serial(serial_number: str = "") -> str:
    """Return the pinned serial and fail loudly instead of picking another camera."""
    requested = str(serial_number or "").strip() or load_camera_serial()
    serials = available_camera_serials()
    if requested not in serials:
        raise RuntimeError(
            f"找不到序列号为 {requested} 的相机，当前可用序列号：{serials or '无'}"
        )
    if len(serials) > 1:
        print(f"检测到 {len(serials)} 台相机 {serials}，按序列号 {requested} 启动")
    return requested


def build_stream_config(serial_number: str = "") -> rs.config:
    """Pin the configured device and request the aligned BGR8 + Z16 stream."""
    config = rs.config()
    config.enable_device(select_camera_serial(serial_number))
    config.enable_stream(
        rs.stream.color, STREAM_WIDTH, STREAM_HEIGHT, rs.format.bgr8, STREAM_FPS
    )
    config.enable_stream(
        rs.stream.depth, STREAM_WIDTH, STREAM_HEIGHT, rs.format.z16, STREAM_FPS
    )
    return config


def verify_opened_serial(profile, expected_serial: str = "") -> str:
    """Confirm the started pipeline really belongs to the requested device."""
    device = profile.get_device()
    actual = str(device.get_info(rs.camera_info.serial_number))
    expected = str(expected_serial or "").strip() or load_camera_serial()
    if actual != expected:
        raise RuntimeError(f"打开的相机序列号 {actual} 与配置 {expected} 不一致")
    return actual
