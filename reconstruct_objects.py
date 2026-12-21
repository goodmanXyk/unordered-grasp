"""Offline 3D reconstruction from a frozen RGB-D task; never controls the robot.

在相机与机器人坐标系中重建融合物体。
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np

from background_model import BackgroundModel, file_sha256
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent


def pose_to_matrix(pose: dict) -> np.ndarray:
    """Lebai TCP pose in metres/radians, using the ZYX convention in calibrate.py."""
    rx, ry, rz = (float(pose[key]) for key in ("rx", "ry", "rz"))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    result = np.eye(4)
    result[:3, :3] = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
    result[:3, 3] = [float(pose[key]) for key in ("x", "y", "z")]
    return result


def validate_transform(transform: np.ndarray) -> None:
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("手眼变换尺寸或数值无效")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("手眼变换齐次行无效")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3):
        raise ValueError("手眼变换旋转矩阵无效")


def load_detect_transform(detect_path: Path) -> tuple[np.ndarray, str]:
    """Read T_cam_to_tool as a literal from detect.py without importing its server/model."""
    source = detect_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(detect_path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "T_cam_to_tool"
                   for target in node.targets):
            continue
        value = node.value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "array":
            value = value.args[0]
        matrix = np.asarray(ast.literal_eval(value), dtype=np.float64)
        validate_transform(matrix)
        return matrix, file_sha256(detect_path)
    raise ValueError("detect.py 中未找到字面量 T_cam_to_tool 矩阵")


def mask_points(depth_raw: np.ndarray, mask: np.ndarray, intrinsics: dict,
                depth_scale: float, base_T_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mask.shape != depth_raw.shape or depth_scale <= 0:
        raise ValueError("掩码与深度尺寸或比例无效")
    ys, xs = np.where(mask.astype(bool) & (depth_raw > 0))
    z = depth_raw[ys, xs].astype(np.float64) * depth_scale
    good = np.isfinite(z) & (z > 0)
    xs, ys, z = xs[good], ys[good], z[good]
    camera = np.column_stack(((xs - intrinsics["ppx"]) * z / intrinsics["fx"],
                              (ys - intrinsics["ppy"]) * z / intrinsics["fy"], z))
    base = camera @ base_T_camera[:3, :3].T + base_T_camera[:3, 3]
    return camera, base


def describe(points: np.ndarray, plane_base: np.ndarray) -> dict:
    if len(points) < 30:
        raise ValueError("实例有效三维点不足 30 个")
    center = np.median(points, axis=0)
    planar = points[:, :2] - center[:2]
    covariance = planar.T @ planar / len(points)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, -1]
    if major[0] < 0:
        major *= -1
    signed = points @ plane_base[:3] + plane_base[3]
    return {
        "point_count": int(len(points)),
        "median_base_xyz_m": center.tolist(),
        "aabb_min_base_xyz_m": points.min(axis=0).tolist(),
        "aabb_max_base_xyz_m": points.max(axis=0).tolist(),
        "visible_surface_extent_base_xyz_m": np.ptp(points, axis=0).tolist(),
        "planar_pca_major_base_xy": major.tolist(),
        "planar_pca_eigenvalues_m2": eigenvalues.tolist(),
        "planar_major_yaw_rad": float(math.atan2(major[1], major[0])),
        "planar_axis_ratio": float(math.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-12))),
        "yaw_interpretation": "仅描述可见表面投影；近方形目标主轴方向可能不稳定",
        "table_distance_median_m": float(np.median(np.abs(signed))),
        "table_distance_p05_p95_m": np.percentile(np.abs(signed), [5, 95]).tolist(),
        "geometry_scope": "仅可见表面；遮挡的侧面、底面和真实外形未重建",
    }


def reconstruct(task_path: Path, detect_path: Path = ROOT / "detect.py") -> Path:
    task, _, depth = load_task_snapshot(task_path)
    fusion_dir = task_path.parent / "analysis" / "fusion"
    fusion = json.loads((fusion_dir / "instances.json").read_text(encoding="utf-8"))
    for key in ("task_id", "snapshot_id", "rgb_sha256", "depth_sha256", "background_version"):
        if fusion[key] != task[key]:
            raise ValueError(f"融合结果与任务快照不一致：{key}")
    tool_T_camera, detect_sha256 = load_detect_transform(detect_path)
    base_T_camera = pose_to_matrix(task["observation_pose_before"]) @ tool_T_camera
    validate_transform(base_T_camera)
    background = BackgroundModel.load(ROOT / "background_models" / f"{task['background_version']}.json")
    if background.metadata["data_sha256"] != task["background_data_sha256"]:
        raise ValueError("背景模型与任务快照不一致")
    plane_camera = np.asarray(background.plane, dtype=np.float64)
    plane_base = np.r_[base_T_camera[:3, :3] @ plane_camera[:3],
                       plane_camera[3] - (base_T_camera[:3, :3] @ plane_camera[:3]) @ base_T_camera[:3, 3]]
    plane_base /= np.linalg.norm(plane_base[:3])
    records, clouds = [], {}
    with np.load(fusion_dir / "instance_masks.npz", allow_pickle=False) as masks, \
            np.load(fusion_dir / "grasp_support_masks.npz", allow_pickle=False) as supports:
        for instance in fusion["instances"]:
            if instance["status"] != "PASS":
                continue
            identity = instance["instance_id"]
            object_mask = masks[identity].astype(bool)
            surface_mask = (supports[identity].astype(bool)
                            if instance.get("local_depth_corroborated") else object_mask)
            camera, base = mask_points(depth, surface_mask, task["camera_intrinsics"],
                                       task["depth_scale_m_per_unit"], base_T_camera)
            tcp = camera @ tool_T_camera[:3, :3].T + tool_T_camera[:3, 3]
            if len(base) / max(1, int(surface_mask.sum())) < 0.8:
                raise ValueError(f"{identity} 有效深度不足")
            record = {"instance_id": identity, "source_status": "PASS",
                      "object_mask_area_px": int(object_mask.sum()),
                      "depth_supported_surface_area_px": int(surface_mask.sum()),
                      **describe(base, plane_base)}
            record["median_tcp_xyz_m"] = np.median(tcp, axis=0).tolist()
            records.append(record)
            clouds[f"{identity}_camera_xyz_m"] = camera.astype(np.float32)
            clouds[f"{identity}_tcp_xyz_m"] = tcp.astype(np.float32)
            clouds[f"{identity}_base_xyz_m"] = base.astype(np.float32)
    output = task_path.parent / "analysis" / "reconstruction"
    output.mkdir(exist_ok=True)
    cloud_path = output / "pointclouds.npz"
    np.savez_compressed(cloud_path, **clouds)
    summary = {
        "schema_version": 1, "task_id": task["task_id"], "snapshot_id": task["snapshot_id"],
        "rgb_sha256": task["rgb_sha256"], "depth_sha256": task["depth_sha256"],
        "snapshot_handeye_sha256_unused": task["handeye_sha256"],
        "transform_source": "detect.py:T_cam_to_tool (literal AST read; source file not imported)",
        "detect_py_sha256": detect_sha256,
        "background_version": task["background_version"],
        "fusion_instances_sha256": file_sha256(fusion_dir / "instances.json"),
        "fusion_masks_sha256": file_sha256(fusion_dir / "instance_masks.npz"),
        "grasp_support_masks_sha256": file_sha256(fusion_dir / "grasp_support_masks.npz"),
        "pointclouds_sha256": file_sha256(cloud_path),
        "transform_convention": "base_T_camera = base_T_tool (ZYX Euler) @ tool_T_camera; tool origin is user-confirmed two-finger clamping center",
        "tool_T_camera": tool_T_camera.tolist(), "base_T_camera": base_T_camera.tolist(),
        "table_plane_base_abcd": plane_base.tolist(),
        "status_scope": "离线可见表面重建；未完成夹爪碰撞、机器人逆解或路径检查，不允许执行",
        "objects": records,
    }
    (output / "objects.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线重建已放行实例的三维可见表面")
    parser.add_argument("task_json", type=Path)
    args = parser.parse_args()
    print(reconstruct(args.task_json))
