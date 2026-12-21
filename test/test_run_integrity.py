"""Regression checks for run integrity.

针对 run integrity 的回归检查。
"""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import Run
from background_model import file_sha256


class CandidateIntegrityTests(unittest.TestCase):
    def test_rejects_changed_fusion_mask_or_instance_before_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task_id = 'a' * 32
            task_dir = root / 'tasks' / task_id
            fusion_dir = task_dir / 'analysis' / 'fusion'
            reconstruction = task_dir / 'analysis' / 'reconstruction'
            fusion_dir.mkdir(parents=True)
            reconstruction.mkdir()
            (root / 'detect.py').write_text('matrix source', encoding='utf-8')
            (root / 'Run.py').write_text('route source', encoding='utf-8')
            (root / 'propose_grasps.py').write_text('planner source', encoding='utf-8')
            (root / 'grasp_point.py').write_text('grasp point source', encoding='utf-8')
            (root / 'posture_candidates.py').write_text('posture source', encoding='utf-8')
            (root / 'gripper_collision.py').write_text('collision source', encoding='utf-8')
            mask_path = fusion_dir / 'instance_masks.npz'
            mask_path.write_bytes(b'original masks')
            support_path = fusion_dir / 'grasp_support_masks.npz'
            support_path.write_bytes(b'original support')
            task = {
                'task_id': task_id, 'algorithm_mode': 'Fusion', 'recognition_mode': 'Single',
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'background_version': 'background', 'background_data_sha256': 'background-sha',
                'snapshot_id': 'snapshot', 'rgb_sha256': 'rgb-sha', 'depth_sha256': 'depth-sha',
            }
            fusion_path = fusion_dir / 'instances.json'
            fusion = {key: task[key] for key in ('task_id', 'snapshot_id', 'rgb_sha256', 'depth_sha256')}
            fusion['instances'] = [{'instance_id': 'I1', 'status': 'PASS'}]
            fusion_path.write_text(json.dumps(fusion), encoding='utf-8')
            candidate_path = reconstruction / 'grasp_hypotheses.json'
            candidates = {
                'task_id': task_id, 'snapshot_id': 'snapshot',
                'rgb_sha256': 'rgb-sha', 'depth_sha256': 'depth-sha',
                'detect_py_sha256': file_sha256(root / 'detect.py'),
                'run_py_sha256': file_sha256(root / 'Run.py'),
                'planner_py_sha256': file_sha256(root / 'propose_grasps.py'),
                'grasp_point_py_sha256': file_sha256(root / 'grasp_point.py'),
                'posture_candidates_py_sha256': file_sha256(root / 'posture_candidates.py'),
                'gripper_collision_py_sha256': file_sha256(root / 'gripper_collision.py'),
                'fusion_sha256': file_sha256(fusion_path),
                'masks_sha256': file_sha256(mask_path),
                'support_masks_sha256': file_sha256(support_path),
                'candidates': [{'instance_id': 'I1', 'pose_sequence': {
                    'descend_clearance_ok': True,
                    'descend_tcp_height_above_table_m': 0.01,
                    'minimum_descend_clearance_m': 0.006,
                    'surface_insertion_margin_m': 0.004},
                    'tilted_postures': [{'posture_id': 'pca1', 'plane_rms_m': 0.001,
                                         'support_points': 120,
                                         'collision_evidence': {'status': 'CLEAR'},
                                         'grasp_quality_score': 0.7}]}],
            }
            candidate_path.write_text(json.dumps(candidates), encoding='utf-8')
            reach = {'task_id': task_id, 'candidate_file_sha256': file_sha256(candidate_path),
                     'configured_tcp': {'x': 0},
                     'candidates': [{'instance_id': 'I1',
                                     'sequence_status': 'ALL_WAYPOINTS_IK_SOLVED',
                                     'tilted_postures': [{'posture_id': 'pca1',
                                                         'sequence_status': 'ALL_WAYPOINTS_IK_SOLVED'}]}]}
            (reconstruction / 'reachability.json').write_text(json.dumps(reach), encoding='utf-8')
            background = SimpleNamespace(metadata={'status': 'valid', 'data_sha256': 'background-sha'})
            with patch.object(Run, 'ROOT', root), \
                 patch.object(Run, 'load_task_snapshot', return_value=(task, None, None)), \
                 patch.object(Run.BackgroundModel, 'load', return_value=background):
                Run.load_candidate(task_id, 'I1', 'Single')
                task['grasp_mode'] = 'SixDof'
                _, selected = Run.load_candidate(task_id, 'I1', 'Single')
                self.assertEqual(selected['selected_posture']['posture_id'], 'pca1')
                task['grasp_mode'] = 'Vertical'
                mask_path.write_bytes(b'changed masks')
                with self.assertRaisesRegex(ValueError, '融合掩码已变化'):
                    Run.load_candidate(task_id, 'I1', 'Single')
                mask_path.write_bytes(b'original masks')
                support_path.write_bytes(b'changed support')
                with self.assertRaisesRegex(ValueError, '抓取深度支撑区域已变化'):
                    Run.load_candidate(task_id, 'I1', 'Single')
                support_path.write_bytes(b'original support')
                fusion['instances'][0]['status'] = 'REVIEW'
                fusion_path.write_text(json.dumps(fusion), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '融合实例已变化'):
                    Run.load_candidate(task_id, 'I1', 'Single')


if __name__ == '__main__':
    unittest.main()
