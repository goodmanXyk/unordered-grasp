"""Collect hand-eye calibration samples with the robot.

使用机械臂采集手眼标定样本。
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

if not hasattr(cv2, "aruco"):
    raise SystemExit("当前 OpenCV 没有 ArUco 模块，请安装：pip install opencv-contrib-python")

try:
    import pyrealsense2 as rs
except ImportError as exc:
    raise SystemExit("缺少 pyrealsense2，请先安装：pip install pyrealsense2") from exc

try:
    import lebai_sdk
except ImportError as exc:
    raise SystemExit("缺少 lebai_sdk，请按乐白 SDK 指南安装 Python SDK") from exc


ROOT = Path(__file__).resolve().parent


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def make_dictionary(name):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"OpenCV 不支持 ArUco 字典：{name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_detector(dictionary):
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    return None


def detect_marker(color_image, dictionary, marker_id, marker_size, camera_matrix, dist_coeffs):
    detector = make_detector(dictionary)
    if detector is not None:
        corners, ids, _ = detector.detectMarkers(color_image)
    else:
        parameters = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(
            color_image, dictionary, parameters=parameters
        )

    if ids is None:
        return None

    ids = ids.reshape(-1)
    matches = np.where(ids == marker_id)[0]
    if len(matches) == 0:
        return None

    index = int(matches[0])
    image_points = corners[index].reshape(4, 2).astype(np.float32)
    half = marker_size / 2.0
    object_points = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )

    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        return None

    rotation, _ = cv2.Rodrigues(rvec)
    return {
        "marker_id": marker_id,
        "rvec": rvec.reshape(3).astype(float).tolist(),
        "tvec_m": tvec.reshape(3).astype(float).tolist(),
        "rotation_target_to_camera": rotation.astype(float).tolist(),
        "corners_px": image_points.astype(float).tolist(),
    }


def get_camera(serial_number, width, height, fps):
    context = rs.context()
    devices = list(context.query_devices())
    if not devices:
        raise RuntimeError("没有检测到 RealSense 相机")

    selected = None
    if serial_number:
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == serial_number:
                selected = device
                break
        if selected is None:
            available = [
                device.get_info(rs.camera_info.serial_number) for device in devices
            ]
            raise RuntimeError(
                f"找不到序列号为 {serial_number} 的相机，可用序列号：{available}"
            )
    elif len(devices) == 1:
        selected = devices[0]
    else:
        print("检测到多台 RealSense，相机序列号如下：")
        for index, device in enumerate(devices):
            serial = device.get_info(rs.camera_info.serial_number)
            name = device.get_info(rs.camera_info.name)
            print(f"  [{index}] {name} / {serial}")
        choice = int(input("请输入本次使用的相机编号："))
        selected = devices[choice]

    serial = selected.get_info(rs.camera_info.serial_number)
    pipeline = rs.pipeline()
    camera_config = rs.config()
    camera_config.enable_device(serial)
    camera_config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(camera_config)

    for _ in range(20):
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if color_frame:
            break

    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color_profile.get_intrinsics()
    camera_matrix = np.array(
        [[intrinsics.fx, 0.0, intrinsics.ppx],
         [0.0, intrinsics.fy, intrinsics.ppy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float64)
    return pipeline, camera_matrix, dist_coeffs, serial


def read_color_frame(pipeline):
    for _ in range(10):
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if color_frame:
            return np.asanyarray(color_frame.get_data())
    return None


def pose_to_matrix(pose):
    """乐白位姿：x/y/z + rx/ry/rz，按 ZYX 欧拉角转换为 base_T_tcp。"""
    rx = float(pose["rx"])
    ry = float(pose["ry"])
    rz = float(pose["rz"])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rotation = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = [float(pose["x"]), float(pose["y"]), float(pose["z"])]
    return transform


def matrix_to_json(transform):
    return np.asarray(transform, dtype=float).round(10).tolist()


def actual_tcp_pose(robot):
    data = robot.get_kin_data()
    pose = data.get("actual_tcp_pose")
    if not isinstance(pose, dict):
        raise RuntimeError(f"没有读取到 actual_tcp_pose，返回数据为：{data}")
    keys = ("x", "y", "z", "rx", "ry", "rz")
    missing = [key for key in keys if key not in pose]
    if missing:
        raise RuntimeError(f"actual_tcp_pose 缺少字段：{missing}，实际数据：{pose}")
    return {key: float(pose[key]) for key in keys}


def wait_for_marker(pipeline, dictionary, aruco_config, camera_matrix, dist_coeffs):
    deadline = time.time() + float(aruco_config["detect_timeout_s"])
    while time.time() < deadline:
        image = read_color_frame(pipeline)
        if image is None:
            continue
        result = detect_marker(
            image,
            dictionary,
            int(aruco_config["marker_id"]),
            float(aruco_config["marker_size_m"]),
            camera_matrix,
            dist_coeffs,
        )
        if result is not None:
            return image, result
    return None, None


def collect_samples(config):
    robot_config = config["robot"]
    camera_config = config["camera"]
    aruco_config = config["aruco"]
    sampling = config["sampling"]

    if not robot_config.get("ip"):
        raise ValueError("请在 config.json 的 robot.ip 中填写机械臂 IP")

    print(f"连接机械臂：{robot_config['ip']}")
    lebai_sdk.init()
    robot = lebai_sdk.connect(robot_config["ip"], bool(robot_config.get("simu", False)))
    if not robot.is_connected():
        raise RuntimeError("机械臂连接失败")

    if robot_config.get("velocity_factor") is not None:
        robot.set_velocity_factor(int(robot_config["velocity_factor"]))

    pipeline, camera_matrix, dist_coeffs, serial = get_camera(
        camera_config.get("serial_number", ""),
        int(camera_config["width"]),
        int(camera_config["height"]),
        int(camera_config["fps"]),
    )
    dictionary = make_dictionary(aruco_config["dictionary"])
    poses = sampling["poses"]
    if len(poses) < 10:
        raise ValueError("手眼标定至少准备 10 个采样点，建议 15～20 个")

    pose_keys = ("x", "y", "z", "rx", "ry", "rz")
    for index, pose in enumerate(poses, start=1):
        missing = [key for key in pose_keys if key not in pose]
        if missing:
            raise ValueError(f"第 {index} 个标定位姿缺少字段：{missing}")

    try:
        print("请确认：标定板已固定、TCP 已启用、工作区无人，所有绝对位姿均已确认安全。")
        input("确认后按 Enter 开始：")
        initial_actual_pose = actual_tcp_pose(robot)
        print(f"运行前实际 TCP 位姿：{initial_actual_pose}")
        print(f"使用相机：{serial}")

        samples = []
        for index, configured_pose in enumerate(poses, start=1):
            target_pose = {key: float(configured_pose[key]) for key in pose_keys}
            print(f"\n[{index}/{len(poses)}] 移动到绝对位姿：{target_pose}")
            motion_id = robot.movej(
                target_pose,
                float(robot_config["acceleration"]),
                float(robot_config["velocity"]),
                0,
                float(robot_config["blend_radius"]),
            )
            robot.wait_move(motion_id)
            time.sleep(float(sampling["settle_s"]))

            robot_pose = actual_tcp_pose(robot)
            image, marker = wait_for_marker(
                pipeline, dictionary, aruco_config, camera_matrix, dist_coeffs
            )
            if marker is None:
                raise RuntimeError(
                    f"第 {index} 个点在 {aruco_config['detect_timeout_s']} 秒内未识别到 ArUco，"
                    "程序已停止，不会继续移动到下一个点。请检查视野、光照、标记板固定状态后重新运行。"
                )

            sample = {
                "index": index,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "target_pose": target_pose,
                "actual_tcp_pose": robot_pose,
                "base_T_tcp": matrix_to_json(pose_to_matrix(robot_pose)),
                "target_T_camera": marker,
            }
            samples.append(sample)

            if sampling.get("save_images", True):
                image_dir = ROOT / sampling.get("image_dir", "calibration_images")
                image_dir.mkdir(parents=True, exist_ok=True)
                image_path = image_dir / f"sample_{index:02d}.png"
                cv2.imwrite(str(image_path), image)
                sample["image"] = str(image_path.relative_to(ROOT))

            print(f"已记录：TCP={robot_pose}")
            print(f"已记录：ArUco tvec(m)={marker['tvec_m']}")

        output_path = ROOT / sampling["samples_file"]
        save_json(
            output_path,
            {
                "robot_ip": robot_config["ip"],
                "camera_serial": serial,
                "aruco": aruco_config,
                "camera_intrinsics": camera_matrix.tolist(),
                "camera_distortion": dist_coeffs.tolist(),
                "initial_actual_pose": initial_actual_pose,
                "samples": samples,
            },
        )
        print(f"\n采样数据已保存：{output_path}")

        if len(samples) < int(sampling["min_samples"]):
            raise RuntimeError(
                f"有效采样只有 {len(samples)} 组，少于要求的 {sampling['min_samples']} 组，请重新采样"
            )
        return samples, camera_matrix, dist_coeffs
    finally:
        pipeline.stop()


def run_handeye(samples):
    rotations_gripper_to_base = []
    translations_gripper_to_base = []
    rotations_target_to_camera = []
    translations_target_to_camera = []

    for sample in samples:
        base_tcp = np.array(sample["base_T_tcp"], dtype=np.float64)
        target_camera = np.array(
            sample["target_T_camera"]["rotation_target_to_camera"], dtype=np.float64
        )
        target_translation = np.array(
            sample["target_T_camera"]["tvec_m"], dtype=np.float64
        )
        rotations_gripper_to_base.append(base_tcp[:3, :3])
        translations_gripper_to_base.append(base_tcp[:3, 3])
        rotations_target_to_camera.append(target_camera)
        translations_target_to_camera.append(target_translation)

    rotation_camera_to_gripper, translation_camera_to_gripper = cv2.calibrateHandEye(
        rotations_gripper_to_base,
        translations_gripper_to_base,
        rotations_target_to_camera,
        translations_target_to_camera,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_camera_to_gripper
    transform[:3, 3] = np.asarray(translation_camera_to_gripper).reshape(3)
    return transform


def main():
    parser = argparse.ArgumentParser(description="乐白机械臂 + RealSense D435 ArUco 手眼标定")
    parser.add_argument("--config", default="config.json", help="配置文件路径")
    parser.add_argument("--collect-only", action="store_true", help="只采集，不计算手眼矩阵")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_json(config_path)

    samples, _, _ = collect_samples(config)
    if args.collect_only:
        return

    transform = run_handeye(samples)
    result_path = ROOT / config["sampling"]["handeye_file"]
    save_json(
        result_path,
        {
            "robot_ip": config["robot"]["ip"],
            "camera_to_tcp": matrix_to_json(transform),
            "translation_m": transform[:3, 3].round(10).tolist(),
            "rotation": transform[:3, :3].round(10).tolist(),
            "sample_count": len(samples),
            "note": "camera_to_tcp 表示相机坐标系中的点转换到 TCP 坐标系",
        },
    )
    print(f"\n手眼标定完成，结果已保存：{result_path}")
    print("camera_to_tcp =")
    print(np.array2string(transform, precision=8, suppress_small=True))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户中断，机械臂请通过急停或控制台确认安全状态。")
    except Exception as exc:
        print(f"\n程序失败：{exc}")
        raise
