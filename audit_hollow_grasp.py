"""Offline evidence for a possible outer-edge pinch of a hollow object.

This is a diagnostic only: it never changes Fusion PASS status or controls a robot.

离线检查空心物体的夹持证据，不触发运动。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from background_model import BackgroundModel
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent


def opposite_rim_evidence(mask: np.ndarray, foreground: np.ndarray,
                          height_m: np.ndarray, depth_raw: np.ndarray,
                          intrinsics: dict, depth_scale: float) -> dict:
    """Measure opposing raised rim bands along axes through the outer contour."""
    binary = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        raise ValueError('实例没有可测量的轮廓')
    outer_id = max((i for i, row in enumerate(hierarchy[0]) if row[3] < 0),
                   key=lambda i: cv2.contourArea(contours[i]))
    holes = [i for i, row in enumerate(hierarchy[0]) if row[3] == outer_id]
    if not holes:
        raise ValueError('实例掩码没有封闭孔洞')
    hole_id = max(holes, key=lambda i: cv2.contourArea(contours[i]))
    hole_area = float(cv2.contourArea(contours[hole_id]))
    outer_area = float(cv2.contourArea(contours[outer_id]))
    if outer_area <= 0 or hole_area / outer_area < 0.04:
        raise ValueError('孔洞面积不足以判定为空心目标')
    moments = cv2.moments(contours[outer_id])
    center = np.array([moments['m10'] / moments['m00'],
                       moments['m01'] / moments['m00']], dtype=float)
    yy, xx = np.where(mask & foreground & (depth_raw > 0))
    if len(xx) < 50:
        raise ValueError('外圈抬高且深度有效的点不足')
    points = np.column_stack((xx, yy)).astype(float)
    relative = points - center
    trial = []
    for angle_deg in range(0, 180, 5):
        theta = np.deg2rad(angle_deg)
        axis = np.array([np.cos(theta), np.sin(theta)])
        sideways = np.array([-axis[1], axis[0]])
        along = relative @ axis
        across = relative @ sideways
        stripe = np.abs(across) <= 4
        minus = np.where(stripe & (along < -5))[0]
        plus = np.where(stripe & (along > 5))[0]
        if len(minus) < 12 or len(plus) < 12:
            continue
        minus_outer = float(np.percentile(along[minus], 10))
        plus_outer = float(np.percentile(along[plus], 90))
        near_outer_minus = minus[np.abs(along[minus] - minus_outer) <= 4]
        near_outer_plus = plus[np.abs(along[plus] - plus_outer) <= 4]
        if len(near_outer_minus) < 5 or len(near_outer_plus) < 5:
            continue
        scores = []
        for indices in (near_outer_minus, near_outer_plus):
            scores.append(float(np.median(height_m[yy[indices], xx[indices]])))
        width_px = plus_outer - minus_outer
        depth_m = float(np.median(depth_raw[yy[np.r_[near_outer_minus, near_outer_plus]],
                                           xx[np.r_[near_outer_minus, near_outer_plus]]]) * depth_scale)
        width_m = width_px * depth_m / ((intrinsics['fx'] + intrinsics['fy']) / 2)
        trial.append({'angle_image_deg': angle_deg, 'outer_width_px': round(width_px, 1),
                      'outer_width_m': round(width_m, 4),
                      'opposing_rim_height_m': [round(v, 4) for v in scores],
                      'support_pixels': [len(near_outer_minus), len(near_outer_plus)],
                      'axis_xy': axis.tolist()})
    if not trial:
        raise ValueError('没有找到双侧深度支撑的夹持轴')
    best = max(trial, key=lambda row: (min(row['opposing_rim_height_m']),
                                       min(row['support_pixels']), -row['outer_width_m']))
    return {
        'outer_center_px': center.tolist(),
        'outer_contour_area_px': round(outer_area, 1),
        'hole_contour_area_px': round(hole_area, 1),
        'hole_to_outer_area_fraction': round(hole_area / outer_area, 3),
        'best_opposing_rim_axis': best,
        'axes_checked': len(trial),
        'status': 'REVIEW_ONLY',
        'reason': '仅证明外圈两侧存在抬高深度点；未验证指尖接触、进给高度、连续路径或实抓。',
        'execution_allowed': False,
    }


def audit(task_path: Path, instance_id: str) -> Path:
    task, _, depth = load_task_snapshot(task_path)
    fusion_dir = task_path.parent / 'analysis' / 'fusion'
    fusion = json.loads((fusion_dir / 'instances.json').read_text(encoding='utf-8'))
    instance = next((item for item in fusion['instances'] if item['instance_id'] == instance_id), None)
    if instance is None or instance['status'] != 'REVIEW':
        raise ValueError('只评估 Fusion REVIEW 实例')
    background = BackgroundModel.load(ROOT / 'background_models' / f"{task['background_version']}.json")
    foreground, height_m = background.foreground(
        depth, task['depth_scale_m_per_unit'], task['camera_intrinsics'], 0.015)
    with np.load(fusion_dir / 'instance_masks.npz', allow_pickle=False) as masks:
        result = opposite_rim_evidence(masks[instance_id].astype(bool), foreground,
                                       height_m, depth, task['camera_intrinsics'],
                                       task['depth_scale_m_per_unit'])
    result.update(task_id=task['task_id'], instance_id=instance_id,
                  rgb_sha256=task['rgb_sha256'], depth_sha256=task['depth_sha256'])
    output = task_path.parent / 'analysis' / 'reconstruction' / f'hollow_grasp_audit_{instance_id}.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='只读空心物体对向外圈夹持证据检查')
    parser.add_argument('task_json', type=Path)
    parser.add_argument('instance_id')
    args = parser.parse_args()
    print(audit(args.task_json, args.instance_id))
