"""Retry Fusion planning with a lower depth threshold on the same frame.

在同一冻结帧上重试浅物体几何判定。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from analyze_task import geometry_candidates, overlay_masks, write_png
from background_model import BackgroundModel
from fuse_candidates import fuse
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent
GEOMETRY_FILES = ('geometry.json', 'geometry_masks.npz', 'geometry_overlay.png',
                  'candidate_comparison.json', 'sam3_matched_overlay.png', 'comparison.png')
FUSION_FILES = ('instances.json', 'instance_masks.npz', 'grasp_support_masks.npz', 'sam_audit.json',
                'fusion_overlay.png', 'fusion_pass_overlay.png')


def retry_for_missing_pass(task_path: Path, settings: dict) -> tuple[Path, bool]:
    """Use fallback only if it adds PASS objects and preserves strict PASS IDs."""
    analysis = task_path.parent / 'analysis'
    fusion_dir = analysis / 'fusion'
    strict = json.loads((fusion_dir / 'instances.json').read_text(encoding='utf-8'))
    strict_ids = {item['selected_sam_id'] for item in strict['instances']
                  if item['status'] == 'PASS'}
    lower = float(settings['fallback_min_foreground_height_m'])
    if not 0 < lower < float(settings['min_foreground_height_m']):
        raise ValueError('回退前景阈值必须小于严格阈值且大于零')
    backup = analysis / 'strict_gate'
    backup.mkdir(exist_ok=False)
    for filename in GEOMETRY_FILES:
        shutil.copy2(analysis / filename, backup / filename)
    for filename in FUSION_FILES:
        shutil.copy2(fusion_dir / filename, backup / filename)
    applied = False
    try:
        task, color, depth = load_task_snapshot(task_path)
        model = BackgroundModel.load(ROOT / 'background_models' / f"{task['background_version']}.json")
        fallback_settings = {**settings, 'min_foreground_height_m': lower}
        components, masks, geometry = geometry_candidates(task, depth, model, fallback_settings)
        (analysis / 'geometry.json').write_text(json.dumps(geometry, ensure_ascii=False, indent=2), encoding='utf-8')
        np.savez_compressed(analysis / 'geometry_masks.npz', **{
            item['candidate_id']: mask.astype(np.uint8) for item, mask in zip(components, masks)})
        geometry_image = overlay_masks(
            color, masks, [item['candidate_id'] for item in components],
            [item['status'] for item in components])
        write_png(analysis / 'geometry_overlay.png', geometry_image)
        sam = json.loads((analysis / 'sam3.json').read_text(encoding='utf-8'))
        with np.load(analysis / 'sam3_masks.npz', allow_pickle=False) as archive:
            sam_masks = [archive[item['sam_id']].astype(bool) for item in sam['detections']]
        fuse(task_path, fallback_settings)
        revised = json.loads((fusion_dir / 'instances.json').read_text(encoding='utf-8'))
        fallback_ids = {item['selected_sam_id'] for item in revised['instances']
                        if item['status'] == 'PASS'}
        applied = strict_ids < fallback_ids
        gate_record = {
            'task_id': task['task_id'],
            'strict_threshold_m': settings['min_foreground_height_m'],
            'fallback_threshold_m': lower,
            'strict_pass_count': strict['counts'].get('PASS', 0),
            'fallback_pass_count': revised['counts'].get('PASS', 0),
            'strict_pass_sam_ids': sorted(strict_ids),
            'fallback_pass_sam_ids': sorted(fallback_ids),
            'selected': 'fallback' if applied else 'strict',
            'note': '同一 RGB-D 帧和 SAM3 掩码；仅重算几何与融合，未放宽其他门控。',
        }
        (analysis / 'gate_selection.json').write_text(
            json.dumps(gate_record, ensure_ascii=False, indent=2), encoding='utf-8')
        if applied:
            # The simple IoU-only visual comparator can miss shallow objects
            # accepted by Fusion's stronger geometry-coverage association.
            matched_instances = [item for item in revised['instances']
                                 if item.get('geometry_id') and item.get('selected_sam_id')]
            visual_matches = [{
                'instance_id': item['instance_id'], 'geometry_id': item['geometry_id'],
                'sam_id': item['selected_sam_id'], 'status': item['status'],
            } for item in matched_instances]
            (analysis / 'candidate_comparison.json').write_text(json.dumps({
                'task_id': task['task_id'], 'rgb_sha256': task['rgb_sha256'],
                'note': '同帧回退后的 Fusion 关联可视化；抓取许可请看 fusion/instances.json。',
                'raw_sam_detection_count': len(sam['detections']),
                'visual_matches': visual_matches,
            }, ensure_ascii=False, indent=2), encoding='utf-8')
            selected_ids = {item['sam_id'] for item in visual_matches}
            selected_masks = [mask for item, mask in zip(sam['detections'], sam_masks)
                              if item['sam_id'] in selected_ids]
            selected_labels = [item['sam_id'] for item in sam['detections']
                               if item['sam_id'] in selected_ids]
            matched = overlay_masks(color, selected_masks, selected_labels)
            write_png(analysis / 'sam3_matched_overlay.png', matched)
            panels = []
            for title, panel in (('RGB SNAPSHOT', color), ('RGB-D GEOMETRY', geometry_image),
                                 ('SAM3 MATCHED', matched)):
                if panel is None:
                    raise RuntimeError(f'回退结果可视化数据为空: {title}')
                image = panel.copy()
                cv2.rectangle(image, (0, 0), (image.shape[1], 32), (20, 20, 20), -1)
                cv2.putText(image, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)
                panels.append(image)
            write_png(analysis / 'comparison.png', np.concatenate(panels, axis=1))
    finally:
        if not applied:
            for filename in GEOMETRY_FILES:
                shutil.copy2(backup / filename, analysis / filename)
            for filename in FUSION_FILES:
                shutil.copy2(backup / filename, fusion_dir / filename)
    return fusion_dir, applied
