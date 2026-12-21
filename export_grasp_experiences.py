"""Export verified daily grasps for offline quality-model training.

Completed robot motions are not positive labels by themselves. Operator
feedback is preferred; an empty-gripper reading contributes a weak negative.

导出已标注的抓取尝试供离线训练。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grasp_feedback import read_feedback


ROOT = Path(__file__).resolve().parent


def collect(root: Path) -> list[dict]:
    examples = []
    for task_dir in sorted((root / 'tasks').glob('*')):
        if not task_dir.is_dir():
            continue
        hypotheses_path = task_dir / 'analysis' / 'reconstruction' / 'grasp_hypotheses.json'
        if not hypotheses_path.is_file():
            continue
        hypotheses = json.loads(hypotheses_path.read_text(encoding='utf-8'))
        candidates = {row['instance_id']: row for row in hypotheses['candidates']}
        for result_path in sorted((task_dir / 'execution').glob('fusion_cycle_*.json')):
            result = json.loads(result_path.read_text(encoding='utf-8'))
            instance_id = result['instance_id']
            candidate = candidates.get(instance_id)
            if candidate is None:
                continue
            feedback = read_feedback(root, task_dir.name, instance_id)
            if feedback and feedback['label'] in ('SUCCESS', 'FAILURE'):
                label = int(feedback['label'] == 'SUCCESS')
                source = 'operator'
            elif result.get('training_label') == 'EMPTY_GRIPPER':
                label, source = 0, 'empty_gripper_weak'
            else:
                continue
            posture_id = result.get('posture_id')
            posture = next((row for row in candidate.get('tilted_postures', [])
                            if row['posture_id'] == posture_id), None)
            evidence = (posture or {}).get('collision_evidence') or candidate.get('vertical_collision_evidence', {})
            examples.append({
                'task_id': task_dir.name, 'instance_id': instance_id,
                'label': label, 'label_source': source,
                'requested_mode': result.get('grasp_mode'),
                'executed_route_kind': result.get('executed_route_kind', result.get('grasp_mode')),
                'posture_id': posture_id,
                'grasp_quality_score': (posture or {}).get('grasp_quality_score'),
                'plane_rms_m': (posture or {}).get('plane_rms_m'),
                'support_points': (posture or {}).get('support_points'),
                'tilt_degrees': (posture or {}).get('normal_tilt_degrees', 0.0),
                'min_table_clearance_m': evidence.get('min_table_clearance_m'),
                'max_target_voxels': evidence.get('max_target_voxels'),
                'max_other_voxels': evidence.get('max_other_voxels'),
                'depth_support_points': candidate.get('grasp_point_evidence', {}).get('support_points'),
                'outcome_metadata': {'close_amplitude': result.get('close_amplitude'),
                                     'execution_outcome': result.get('outcome')},
                'rgb_path': str(task_dir / 'rgb.png'),
                'depth_path': str(task_dir / 'depth.npz'),
                'mask_path': str(task_dir / 'analysis' / 'fusion' / 'instance_masks.npz'),
            })
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description='导出已标注的抓取经验，不训练或控制机器人')
    parser.add_argument('--output', type=Path, default=ROOT / 'grasp_experiences.jsonl')
    args = parser.parse_args()
    examples = collect(ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples),
                           encoding='utf-8')
    print(f'导出 {len(examples)} 条有标签样本: {args.output}')


if __name__ == '__main__':
    main()
