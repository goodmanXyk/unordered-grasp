"""Point-cloud PCA grasp orientations around an already chosen TCP grasp point.

These are geometric planning hypotheses, not collision-checked robot motions.

从点云 PCA 推导抓取姿态。
"""

import math

import numpy as np

from reconstruct_objects import pose_to_matrix


def rotation_to_euler_zyx(rotation):
    ry = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(math.cos(ry)) < 1e-7:
        rx = 0.0
        rz = math.atan2(float(-rotation[0, 1]), float(rotation[1, 1]))
    else:
        rx = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        rz = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return rx, ry, rz


def pca_postures(vertical_sequence, object_points_base, table_normal_base,
                 other_points_base=None, neighborhood_radii_m=(0.012, 0.020, 0.030),
                 approach_distance_m=0.10, min_points=80):
    """Fit local surface planes at several spatial scales; derive orientations from PCA.

    Radii select support neighborhoods, never tool angles. Every candidate retains
    the original grasp and descend TCP positions. Neighbor distance is only a
    coarse ranking cue and does not certify gripper-envelope clearance.
    """
    points = np.asarray(object_points_base, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    others = (np.empty((0, 3)) if other_points_base is None else
              np.asarray(other_points_base, dtype=np.float64).reshape(-1, 3))
    others = others[np.isfinite(others).all(axis=1)]
    table = np.asarray(table_normal_base, dtype=np.float64).reshape(3)
    if not np.isfinite(table).all() or np.linalg.norm(table) < 1e-9:
        raise ValueError("Invalid table normal")
    table /= np.linalg.norm(table)
    grasp = vertical_sequence["grasp_pose"]
    descend = vertical_sequence["descend_pose"]
    anchor = np.array([grasp[k] for k in ("x", "y", "z")], dtype=float)
    base_rotation = pose_to_matrix(descend)[:3, :3]
    base_x = base_rotation[:, 0]
    options = []
    for radius in neighborhood_radii_m:
        # The grasp anchor can sit slightly below the observed surface. Select
        # its XY neighborhood in the table plane, not a 3-D ball around TCP.
        delta = points - anchor
        planar = delta - np.outer(delta @ table, table)
        local = points[np.linalg.norm(planar, axis=1) <= radius]
        if len(local) < min_points:
            continue
        center = np.median(local, axis=0)
        residual = local - center
        # Suppress a few depth outliers before the covariance fit.
        distance = np.linalg.norm(residual, axis=1)
        cutoff = np.quantile(distance, 0.90)
        fit = local[distance <= cutoff]
        if len(fit) < min_points:
            continue
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(fit, rowvar=False))
        eigenvalues = np.maximum(eigenvalues, 0.0)
        if eigenvalues[1] < 1e-8 or eigenvalues[2] < 1e-8:
            continue
        normal = eigenvectors[:, 0]
        if normal @ table < 0:
            normal = -normal
        # A near-vertical side wall is not a supported top-down contact.
        alignment = float(normal @ table)
        if alignment < 0.35:
            continue
        rms = float(np.sqrt(eigenvalues[0]))
        anisotropy = float(eigenvalues[2] / eigenvalues[1])
        for tangent_index in (2, 1):
            tangent = eigenvectors[:, tangent_index]
            tangent -= normal * float(tangent @ normal)
            tangent /= np.linalg.norm(tangent)
            if tangent @ base_x < 0:
                tangent = -tangent
            tool_z = -normal
            tool_y = np.cross(tool_z, tangent)
            tool_y /= np.linalg.norm(tool_y)
            tool_x = np.cross(tool_y, tool_z)
            rotation = np.column_stack((tool_x, tool_y, tool_z))
            rotation_delta = float(math.degrees(math.acos(np.clip(
                (np.trace(base_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0))))
            rx, ry, rz = rotation_to_euler_zyx(rotation)
            orientation = {"rx": rx, "ry": ry, "rz": rz}
            proposed_grasp = {**grasp, **orientation}
            proposed_descend = {**descend, **orientation}
            approach = {**proposed_descend}
            for i, key in enumerate(("x", "y", "z")):
                approach[key] = float(descend[key] + approach_distance_m * normal[i])
            # Distance from neighboring object points to the approach line.
            min_neighbor_distance = None
            if len(others):
                line_delta = others - np.array([descend[k] for k in ("x", "y", "z")])
                projection = np.clip(line_delta @ normal, 0.0, approach_distance_m)
                distance_to_line = np.linalg.norm(line_delta - np.outer(projection, normal), axis=1)
                min_neighbor_distance = float(distance_to_line.min())
            tilt = float(math.degrees(math.acos(np.clip(alignment, -1, 1))))
            # Reward coherent planes and spatial separation; IK is applied later.
            neighbor_factor = (1.0 if min_neighbor_distance is None else
                               min(1.0, min_neighbor_distance / 0.035))
            orientation_factor = 1.0 / (1.0 + (rotation_delta / 30.0) ** 2)
            score = float((1.0 / (1.0 + 1000.0 * rms)) * alignment *
                          neighbor_factor * orientation_factor)
            options.append({
                "posture_id": f"pca_r{round(radius * 1000):02d}_t{tangent_index}",
                "source": "local_pointcloud_pca",
                "neighborhood_radius_m": float(radius),
                "support_points": int(len(fit)),
                "surface_normal_base": normal.tolist(),
                "tangent_base": tool_x.tolist(),
                "normal_tilt_degrees": tilt,
                "orientation_delta_degrees": rotation_delta,
                "plane_rms_m": rms,
                "eigenvalues_m2": eigenvalues.tolist(),
                "tangent_anisotropy": anisotropy,
                "neighbor_approach_line_clearance_m": min_neighbor_distance,
                "geometry_score": score,
                "grasp_pose": proposed_grasp,
                "descend_pose": proposed_descend,
                "approach_pose": approach,
                "grasp_point_base_xyz_m": anchor.tolist(),
                "status": "PLANNING_ONLY", "execution_allowed": False,
                "reason": "PCA 局部平面候选；尚未验证夹爪包络、连续路径和邻物碰撞",
            })
    options.sort(key=lambda row: row["geometry_score"], reverse=True)
    return options
