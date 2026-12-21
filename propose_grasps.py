"""Generate offline grasp poses with the exact detect.py / Run.py conventions.

评分抓取候选并生成接近路线。
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from background_model import file_sha256
from grasp_point import estimate_grasp_point
from gripper_collision import evaluate_posture
from posture_candidates import pca_postures
from reconstruct_objects import load_detect_transform, mask_points, pose_to_matrix
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent
MIN_TCP_TABLE_CLEARANCE_M = 0.006
TABLE_CLEARANCE_PLANNING_MARGIN_M = 0.001
GRASP_LOWERING_BELOW_MIDPOINT_M = 0.015


def literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{path.name} 中找不到字面量 {name}")


def source_pointcloud_center(depth: np.ndarray, mask: np.ndarray, intr: dict,
                             depth_scale: float, tool_T_camera: np.ndarray) -> tuple[np.ndarray, int]:
    """Replicate detect.py's depth filtering, 8cm crop, DBSCAN and mean center."""
    ys, xs = np.where(mask.astype(bool))
    z = depth[ys, xs].astype(np.float64) * depth_scale
    valid = (z > 0) & (z < 1.2)
    xs, ys, z = xs[valid], ys[valid], z[valid]
    points = np.column_stack(((xs - intr["ppx"]) * z / intr["fx"],
                              (ys - intr["ppy"]) * z / intr["fy"], z))
    if len(points) < 100:
        raise ValueError("detect.py 点云流程要求掩码至少有 100 个有效深度点")
    points = points[points[:, 2] < points[:, 2].min() + 0.08]
    if len(points) < 30:
        raise ValueError("detect.py 的 8 cm 深度裁剪后不足 30 点")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    labels = np.asarray(cloud.cluster_dbscan(eps=0.025, min_points=30, print_progress=False))
    if labels.max() >= 0:
        counts = np.bincount(labels[labels >= 0])
        points = points[labels == int(np.argmax(counts))]
    if len(points) < 30:
        raise ValueError("detect.py DBSCAN 主簇不足 30 点")
    camera_center = points.mean(axis=0)
    tool_center = tool_T_camera[:3, :3] @ camera_center + tool_T_camera[:3, 3]
    return tool_center, len(points)


def source_grasp_angle(mask: np.ndarray) -> float:
    """Replicate detect.py's longest convex-hull edge angle normalization."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("掩码没有轮廓")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 4:
        raise ValueError("掩码轮廓不足以计算抓取角度")
    hull = cv2.convexHull(contour.reshape(-1, 1, 2)).reshape(-1, 2)
    points = hull if len(hull) >= 4 else contour
    edges = []
    for first, second in zip(points, np.roll(points, -1, axis=0)):
        dx, dy = (second - first).tolist()
        edges.append((math.hypot(dx, dy), dx, dy))
    _, dx, dy = max(edges, key=lambda row: row[0])
    if dx < 0:
        dx, dy = -dx, -dy
    angle = -(math.atan2(dy, dx) + math.pi / 2)
    while angle > math.pi / 2:
        angle -= math.pi
    while angle < -math.pi / 2:
        angle += math.pi
    return float(angle)


def run_pose_sequence(tool_xyz: np.ndarray, theta: float, photo: dict) -> dict:
    """Build approach and grasp poses around an already depth-centered TCP point."""
    grasp = dict(photo)
    grasp["x"] = float(photo["x"] - tool_xyz[0])
    grasp["y"] = float(photo["y"] + tool_xyz[1])
    grasp["z"] = float(photo["z"] - tool_xyz[2])
    grasp["rz"] = float(photo["rz"] + theta)
    approach = dict(grasp)
    approach["z"] += 0.10
    descend = dict(grasp)
    return {
        "grasp_pose": grasp, "approach_pose": approach, "descend_pose": descend,
        "run_z_offset_m": 0.0,
    }


def center_depth_between_surface_and_table(surface_camera_xyz: np.ndarray, pixel_uv: list[int],
                                           intrinsics: dict, base_T_camera: np.ndarray,
                                           table_plane_base: np.ndarray,
                                           min_table_clearance_m: float = MIN_TCP_TABLE_CLEARANCE_M,
                                           lowering_below_midpoint_m: float = GRASP_LOWERING_BELOW_MIDPOINT_M
                                           ) -> tuple[np.ndarray, dict]:
    """Center the grasp depth, then lower along the table normal.

    用同一相机射线取物体表面与桌面的中点，再沿桌面法向下移约 15 mm；
    薄物体自动减少下移量或适当抬高，并为坐标换算保留 1 mm 净空余量。
    """
    surface_camera_xyz = np.asarray(surface_camera_xyz, dtype=np.float64).reshape(3)
    base_T_camera = np.asarray(base_T_camera, dtype=np.float64).reshape(4, 4)
    plane = np.asarray(table_plane_base, dtype=np.float64).reshape(4)
    normal_norm = float(np.linalg.norm(plane[:3]))
    if not np.isfinite(normal_norm) or normal_norm < 1e-9:
        raise ValueError("桌面平面法向量无效")
    plane = plane / normal_norm
    if not np.isfinite(lowering_below_midpoint_m) or lowering_below_midpoint_m < 0:
        raise ValueError("抓取中心下移量必须是非负有限值")
    x, y = (int(pixel_uv[0]), int(pixel_uv[1]))
    ray_camera = np.array([(x - intrinsics["ppx"]) / intrinsics["fx"],
                           (y - intrinsics["ppy"]) / intrinsics["fy"], 1.0], dtype=np.float64)
    ray_base = base_T_camera[:3, :3] @ ray_camera
    ray_plane_rate = float(plane[:3] @ ray_base)
    if not np.isfinite(ray_plane_rate) or ray_plane_rate >= -1e-6:
        raise ValueError("相机射线未朝向桌面，无法计算物体中心深度")
    camera_origin_base = base_T_camera[:3, 3]
    table_depth_m = -float(plane[:3] @ camera_origin_base + plane[3]) / ray_plane_rate
    surface_depth_m = float(surface_camera_xyz[2])
    object_depth_height_m = table_depth_m - surface_depth_m
    if (not np.isfinite(table_depth_m) or not np.isfinite(object_depth_height_m)
            or table_depth_m <= 0 or object_depth_height_m <= 0):
        raise ValueError("物体表面与桌面深度关系无效，无法计算中心抓取深度")

    midpoint_depth_m = surface_depth_m + object_depth_height_m * 0.5
    surface_base = base_T_camera[:3, :3] @ surface_camera_xyz + camera_origin_base
    surface_clearance_m = float(plane[:3] @ surface_base + plane[3])
    midpoint_camera_xyz = ray_camera * midpoint_depth_m
    midpoint_base = base_T_camera[:3, :3] @ midpoint_camera_xyz + camera_origin_base
    midpoint_clearance_m = float(plane[:3] @ midpoint_base + plane[3])
    planned_floor_m = min_table_clearance_m + TABLE_CLEARANCE_PLANNING_MARGIN_M
    # Adapt the target rather than planning exactly at the execution limit.
    # 自适应调整目标高度，避免坐标换算后刚好跌破执行门槛；仍进入表面至少 2.5 mm。
    desired_clearance_m = midpoint_clearance_m - lowering_below_midpoint_m
    inserted_ceiling_m = surface_clearance_m - 0.0025
    planned_clearance_m = min(max(desired_clearance_m, planned_floor_m), inserted_ceiling_m)
    signed_lowering_m = midpoint_clearance_m - planned_clearance_m
    applied_lowering_m = max(0.0, signed_lowering_m)
    clearance_clamped = abs(signed_lowering_m - lowering_below_midpoint_m) > 1e-9
    target_base = midpoint_base - plane[:3] * signed_lowering_m
    target_camera_xyz = base_T_camera[:3, :3].T @ (target_base - camera_origin_base)
    target_depth_m = float(target_camera_xyz[2])
    target_clearance_m = float(plane[:3] @ target_base + plane[3])
    evidence = {
        "method": "same_ray_midpoint_then_lower_along_table_normal",
        "surface_depth_m": surface_depth_m,
        "table_depth_m": table_depth_m,
        "object_depth_height_m": object_depth_height_m,
        "midpoint_depth_m": midpoint_depth_m,
        "target_grasp_depth_m": target_depth_m,
        "requested_lowering_below_midpoint_m": float(lowering_below_midpoint_m),
        "applied_lowering_below_midpoint_m": applied_lowering_m,
        "upward_adjustment_above_midpoint_m": max(0.0, -signed_lowering_m),
        "planning_clearance_floor_m": planned_floor_m,
        "surface_clearance_above_table_m": surface_clearance_m,
        "midpoint_clearance_above_table_m": midpoint_clearance_m,
        "target_clearance_above_table_m": target_clearance_m,
        "minimum_table_clearance_m": min_table_clearance_m,
        "clearance_clamped": clearance_clamped,
        "target_camera_xyz_m": target_camera_xyz.tolist(),
        "surface_camera_xyz_m": surface_camera_xyz.tolist(),
    }
    return target_camera_xyz, evidence


def propose(task_path: Path, objects_path: Path) -> Path:
    task, _, depth = load_task_snapshot(task_path)
    reconstruction = json.loads(objects_path.read_text(encoding="utf-8"))
    fusion_dir = task_path.parent / "analysis" / "fusion"
    fusion = json.loads((fusion_dir / "instances.json").read_text(encoding="utf-8"))
    for key in ("task_id", "snapshot_id", "rgb_sha256", "depth_sha256"):
        if task[key] != reconstruction[key] or fusion[key] != reconstruction[key]:
            raise ValueError(f"候选输入不属于同一冻结任务：{key}")
    tool_T_camera, detect_hash = load_detect_transform(ROOT / "detect.py")
    photo = literal_assignment(ROOT / "Run.py", "PHOTO_POS")
    if detect_hash != reconstruction["detect_py_sha256"]:
        raise ValueError("detect.py 自候选三维重建后已变化，请先重建点云")
    run_hash = file_sha256(ROOT / "Run.py")
    base_T_tool = pose_to_matrix(photo)
    settings = task["camera_intrinsics"]
    masks_path = fusion_dir / "instance_masks.npz"
    support_path = fusion_dir / "grasp_support_masks.npz"
    candidates = []
    with np.load(masks_path, allow_pickle=False) as masks, np.load(support_path, allow_pickle=False) as supports:
        base_T_camera = np.asarray(reconstruction["base_T_camera"], dtype=np.float64)
        point_sets = {}
        for instance in fusion["instances"]:
            if instance["status"] == "PASS":
                identity = instance["instance_id"]
                support = supports[identity].astype(bool) if instance.get("local_depth_corroborated") else masks[identity].astype(bool)
                _, point_sets[identity] = mask_points(
                    depth, support, settings, task["depth_scale_m_per_unit"], base_T_camera)
        for instance in fusion["instances"]:
            if instance["status"] != "PASS":
                continue
            identity = instance["instance_id"]
            mask = masks[identity].astype(bool)
            point_mask = supports[identity].astype(bool) if instance.get("local_depth_corroborated") else mask
            if np.any(point_mask & ~mask):
                raise ValueError(f"{identity} 抓取深度区域超出实例掩码")
            # A raised patch shared with another instance may belong to the
            # upper object. Do not move the lower object's anchor into it.
            # 与另一实例重叠的高处区域可能是上层物体，不用于移动当前抓取点。
            other_masks = np.zeros(mask.shape, dtype=bool)
            for other_id in masks.files:
                if other_id != identity:
                    other_masks |= masks[other_id].astype(bool)
            table_plane = np.asarray(reconstruction["table_plane_base_abcd"], dtype=np.float64)
            surface_tool_xyz, point_evidence = estimate_grasp_point(
                depth, mask, point_mask, settings, task["depth_scale_m_per_unit"],
                tool_T_camera, base_T_camera, table_plane, other_masks,
                prefer_supported_anchor=instance.get("shifted_grasp_patch", False))
            point_count = point_evidence["support_points"]
            theta = source_grasp_angle(mask)
            surface_camera_xyz = np.asarray(point_evidence["camera_xyz_m"], dtype=np.float64)
            center_camera_xyz, depth_centering = center_depth_between_surface_and_table(
                surface_camera_xyz, point_evidence["pixel_uv"], settings,
                base_T_camera, table_plane)
            point_evidence["depth_centering"] = depth_centering
            tool_xyz = tool_T_camera[:3, :3] @ center_camera_xyz + tool_T_camera[:3, 3]
            sequence = run_pose_sequence(tool_xyz, theta, photo)
            sequence["run_z_offset_m"] = 0.0
            sequence["nominal_run_z_offset_m"] = 0.0
            def plane_clearance(pose: dict) -> float:
                xyz = np.asarray([pose["x"], pose["y"], pose["z"]])
                return float(table_plane[:3] @ xyz + table_plane[3])
            sequence["grasp_tcp_height_above_table_m"] = plane_clearance(sequence["grasp_pose"])
            nominal_clearance = plane_clearance(sequence["descend_pose"])
            sequence["nominal_descend_clearance_m"] = nominal_clearance
            sequence["descend_tcp_height_above_table_m"] = plane_clearance(sequence["descend_pose"])
            sequence["minimum_descend_clearance_m"] = MIN_TCP_TABLE_CLEARANCE_M
            sequence["descend_depth_strategy"] = depth_centering["method"]
            sequence["object_depth_height_m"] = depth_centering["object_depth_height_m"]
            sequence["target_grasp_depth_m"] = depth_centering["target_grasp_depth_m"]
            sequence["depth_center_lowering_m"] = depth_centering["applied_lowering_below_midpoint_m"]
            sequence["table_depth_m"] = depth_centering["table_depth_m"]
            sequence["depth_center_clearance_clamped"] = depth_centering["clearance_clamped"]
            local_height = (instance.get("local_depth") or {}).get("relative_height_p75_m")
            sequence["surface_insertion_margin_m"] = (local_height - sequence["descend_tcp_height_above_table_m"]
                                                       if local_height is not None else None)
            sequence["descend_clearance_ok"] = (
                sequence["descend_tcp_height_above_table_m"] >= 0.006 - 1e-6
                and (not instance.get("local_depth_corroborated")
                     or sequence["surface_insertion_margin_m"] >= 0.0025))
            # Verify Run.py's XYZ signs are the same as the configured tool-frame transform.
            base_from_run = np.array([sequence["grasp_pose"][k] for k in ("x", "y", "z")])
            base_from_transform = base_T_tool[:3, :3] @ tool_xyz + base_T_tool[:3, 3]
            consistency_error = float(np.linalg.norm(base_from_run - base_from_transform))
            if consistency_error > 0.005:
                raise ValueError("Run.py 符号映射与 PHOTO_POS 完整旋转的偏差超过 5 mm")
            other_points = [points for other_id, points in point_sets.items() if other_id != identity]
            # Vertical mode never evaluates tilted postures; skip their geometry
            # generation so the 6DoF-only data cannot slow the common route.
            # 垂直模式不评估倾斜姿态，跳过其几何生成以缩短常用路径。
            postures = (pca_postures(
                sequence, point_sets[identity], table_plane[:3],
                np.concatenate(other_points) if other_points else None)
                if task.get("grasp_mode", "Vertical") == "SixDof" else [])
            scene_others = np.concatenate(other_points) if other_points else np.empty((0, 3))
            vertical_collision = evaluate_posture(
                sequence, point_sets[identity], scene_others, table_plane)
            for posture in postures:
                evidence = evaluate_posture(posture, point_sets[identity], scene_others, table_plane)
                posture['collision_evidence'] = evidence
                posture['reason'] = ('CAD 近似包络点云检查通过，待 IK 与整条路径检查' if evidence['status'] == 'CLEAR'
                                     else 'CAD 近似包络与点云或桌面相交')
                # Geometry score is a ranking cue, not a learned GraspNet score.
                posture['grasp_quality_score'] = float(
                    posture['geometry_score'] *
                    min(1.0, max(0.0, evidence['min_table_clearance_m']) / 0.010) /
                    (1.0 + evidence['max_target_voxels'] + evidence['max_other_voxels']))
            candidates.append({
                "instance_id": identity,
                "source_status": "PASS",
                "source_point_count": point_count,
                "grasp_point_evidence": point_evidence,
                "grasp_depth_source": "local_raised_surface" if instance.get("local_depth_corroborated") else "full_instance_mask",
                "tool_xyz_m": tool_xyz.tolist(),
                "surface_tool_xyz_m": surface_tool_xyz.tolist(),
                "theta_rad": theta,
                "pose_sequence": sequence,
                "vertical_collision_evidence": vertical_collision,
                "tilted_postures": postures,
                "z_offset_source": "adaptive midpoint lowering up to 15 mm, with 1 mm planning clearance margin",
                "run_vs_full_euler_transform_delta_m": consistency_error,
                "status": "OFFLINE_SOURCE_COMPATIBLE",
                "execution_allowed": False,
                "scope": "垂直姿态保留 Run.py 位姿公式；PCA 同点候选已做 CAD 近似包络点云检查，尚未通过 IK 与实际运动验证。",
            })
    output = task_path.parent / "analysis" / "reconstruction" / "grasp_hypotheses.json"
    output.write_text(json.dumps({
        "schema_version": 3,
        "task_id": task["task_id"], "snapshot_id": task["snapshot_id"],
        "rgb_sha256": task["rgb_sha256"], "depth_sha256": task["depth_sha256"],
        "detect_py_sha256": detect_hash, "run_py_sha256": run_hash,
        "planner_py_sha256": file_sha256(ROOT / "propose_grasps.py"),
        "grasp_point_py_sha256": file_sha256(ROOT / "grasp_point.py"),
        "posture_candidates_py_sha256": file_sha256(ROOT / "posture_candidates.py"),
        "gripper_collision_py_sha256": file_sha256(ROOT / "gripper_collision.py"),
        "fusion_sha256": file_sha256(fusion_dir / "instances.json"),
        "masks_sha256": file_sha256(masks_path),
        "support_masks_sha256": file_sha256(support_path),
        "method": "规则表面取 SAM3 掩码中心；明显起伏表面取连续高处区域；表面与桌面深度中点再沿桌面法向下移；局部点云 PCA 姿态",
        "depth_centering": "adaptive midpoint lowering up to 15 mm, with 1 mm planning clearance margin",
        "run_constants": {"PHOTO_POS": photo, "MIN_TCP_TABLE_CLEARANCE_M": MIN_TCP_TABLE_CLEARANCE_M,
                          "TABLE_CLEARANCE_PLANNING_MARGIN_M": TABLE_CLEARANCE_PLANNING_MARGIN_M,
                          "GRASP_LOWERING_BELOW_MIDPOINT_M": GRASP_LOWERING_BELOW_MIDPOINT_M},
        "status_scope": "离线生成候选并做 CAD 近似包络点云检查；未执行 IK 或机器人运动",
        "candidates": candidates,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按原 Run.py 公式生成多个离线抓取姿态")
    parser.add_argument("task_json", type=Path)
    parser.add_argument("objects_json", type=Path)
    args = parser.parse_args()
    print(propose(args.task_json, args.objects_json))
