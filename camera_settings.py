"""Apply shared fixed RealSense settings and record the actual option values.

服务、快照和背景采集共用固定曝光与白平衡，记录相机实际返回值。
"""

import math

import pyrealsense2 as rs


def select_camera_serial(serial_number: str) -> str:
    """Resolve the RealSense serial before a pipeline is opened.

    指定序列号优先；未指定时仅允许接入一台相机，避免多机时选错设备。
    """
    devices = list(rs.context().query_devices())
    available = [device.get_info(rs.camera_info.serial_number) for device in devices]
    if serial_number:
        if serial_number not in available:
            raise RuntimeError(f"找不到序列号为 {serial_number} 的相机，"
                               f"可用序列号：{available or '无'}")
        return serial_number
    if len(available) == 1:
        return available[0]
    raise RuntimeError(f"检测到 {len(available)} 台相机，需在 background_config.json 指定 "
                       f"camera.serial_number；可用序列号：{available or '无'}")


def build_stream_config(camera: dict) -> rs.config:
    """Pin the configured serial and build the aligned RGB-D stream profile.

    按序列号固定相机，并配置彩色/深度流；服务、快照与背景采集共用。
    """
    serial = select_camera_serial(str(camera.get("serial_number", "")).strip())
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, int(camera["width"]), int(camera["height"]),
                         rs.format.bgr8, int(camera["fps"]))
    config.enable_stream(rs.stream.depth, int(camera["width"]), int(camera["height"]),
                         rs.format.z16, int(camera["fps"]))
    return config


def apply_camera_settings(device, camera: dict) -> dict:
    """Set fixed exposure and color temperature after starting the pipeline.

    相机启动后设置固定曝光，并关闭自动白平衡、设置固定色温。
    """
    color = device.first_color_sensor()
    settings = {}
    for name, sensor in (("color", color), ("depth", device.first_depth_sensor())):
        if not all(sensor.supports(option) for option in
                   (rs.option.enable_auto_exposure, rs.option.exposure)):
            raise RuntimeError(f"{name} 传感器不支持固定曝光")
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.exposure, float(camera[f"{name}_exposure_value"]))
        settings[name] = {"auto_exposure": float(sensor.get_option(rs.option.enable_auto_exposure)),
                          "exposure_value": float(sensor.get_option(rs.option.exposure))}
    temperature = float(camera.get("color_white_balance_value", 4000))
    if not all(color.supports(option) for option in
               (rs.option.enable_auto_white_balance, rs.option.white_balance)):
        raise RuntimeError("彩色传感器不支持固定白平衡")
    limits = color.get_option_range(rs.option.white_balance)
    if not math.isfinite(temperature) or not limits.min <= temperature <= limits.max:
        raise ValueError(f"白平衡色温必须在 {limits.min:g}–{limits.max:g} K 范围内")
    color.set_option(rs.option.enable_auto_white_balance, 0)
    color.set_option(rs.option.white_balance, temperature)
    settings["color"].update(
        auto_white_balance=float(color.get_option(rs.option.enable_auto_white_balance)),
        white_balance_value=float(color.get_option(rs.option.white_balance)))
    return settings
