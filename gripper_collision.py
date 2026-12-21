"""CAD-derived, point-cloud gripper occupancy checks for PCA candidates.

The LMG-90 STEP assembly is in millimetres. Its fingers open along CAD X;
the configured TCP is assumed at the midpoint of the two tips at CAD
Z=-124.74 mm. The tool frame keeps X/Y and reverses CAD Z, so negative
tool Z points back toward the gripper body. These dimensions must be checked
against the physical TCP before using the result as a motion safety claim.

使用简化夹爪包络检查候选姿态碰撞。
"""

from __future__ import annotations

import numpy as np

from reconstruct_objects import pose_to_matrix


# Bounds measured from 机器人手爪LMG-90.stp. Boxes are conservative unions of
# solids at the open width (approximately 92 mm between the inner fingers).
CAD_SHA256 = 'c09c151d96bdddd4187e9510e5b69e47a20ebe5ace728e92c1ff05e5c1e4ff9a'
FINGER_BOXES_M = (
    (-0.0525, -0.0460, -0.0085, 0.0085, -0.0411, 0.001),
    (0.0460, 0.0525, -0.0085, 0.0085, -0.0411, 0.001),
    (-0.0762, -0.0450, -0.0136, 0.0136, -0.0890, -0.0400),
    (0.0450, 0.0762, -0.0136, 0.0136, -0.0890, -0.0400),
    (-0.0410, 0.0410, -0.0360, 0.0360, -0.1740, -0.0500),
)
VOXEL_M = 0.004
PADDING_M = 0.002


def voxelize(points: np.ndarray, voxel_m: float = VOXEL_M) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return points
    cells = np.floor(points / voxel_m).astype(np.int64)
    _, keep = np.unique(cells, axis=0, return_index=True)
    return points[keep]


def occupied_points(points: np.ndarray, pose: dict, boxes=FINGER_BOXES_M,
                    padding_m: float = PADDING_M) -> int:
    """Count scene voxels inside the open gripper's solid swept volume."""
    if not len(points):
        return 0
    transform = pose_to_matrix(pose)
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    occupied = np.zeros(len(local), dtype=bool)
    for xmin, xmax, ymin, ymax, zmin, zmax in boxes:
        occupied |= ((local[:, 0] >= xmin - padding_m) &
                     (local[:, 0] <= xmax + padding_m) &
                     (local[:, 1] >= ymin - padding_m) &
                     (local[:, 1] <= ymax + padding_m) &
                     (local[:, 2] >= zmin - padding_m) &
                     (local[:, 2] <= zmax + padding_m))
    return int(occupied.sum())


def evaluate_posture(posture: dict, target_points: np.ndarray,
                     other_points: np.ndarray, table_plane: np.ndarray) -> dict:
    """Sample the approach and descent with the gripper open.

    Target points in the jaw opening are expected; only points in the solid
    boxes count. Other objects and target points are reported separately.
    """
    target = voxelize(target_points)
    others = voxelize(other_points)
    approach, descend = posture['approach_pose'], posture['descend_pose']
    plane = np.asarray(table_plane, dtype=np.float64).reshape(4)
    if not np.isfinite(plane).all() or np.linalg.norm(plane[:3]) < 0.9:
        raise ValueError('Invalid table plane for gripper collision check')
    max_target = max_other = 0
    min_table_clearance = float('inf')
    for fraction in np.linspace(0.0, 1.0, 6):
        pose = {key: float(approach[key] + fraction * (descend[key] - approach[key]))
                for key in ('x', 'y', 'z', 'rx', 'ry', 'rz')}
        max_target = max(max_target, occupied_points(target, pose))
        max_other = max(max_other, occupied_points(others, pose))
        transform = pose_to_matrix(pose)
        for xmin, xmax, ymin, ymax, zmin, zmax in FINGER_BOXES_M:
            corners = np.array([[x, y, z] for x in (xmin, xmax)
                                for y in (ymin, ymax) for z in (zmin, zmax)])
            world = corners @ transform[:3, :3].T + transform[:3, 3]
            min_table_clearance = min(min_table_clearance,
                                      float(np.min(world @ plane[:3] + plane[3])))
    # A single voxel may be a depth speckle. Multiple occupied voxels at any
    # sampled pose indicate that this open-gripper hypothesis needs review.
    clear = max_target <= 2 and max_other <= 2 and min_table_clearance >= 0.002
    return {'status': 'CLEAR' if clear else 'COLLISION',
            'max_target_voxels': max_target, 'max_other_voxels': max_other,
            'min_table_clearance_m': min_table_clearance,
            'voxel_m': VOXEL_M, 'samples': 6,
            'envelope_source': 'LMG-90 STEP open-width conservative boxes',
            'cad_sha256': CAD_SHA256}
