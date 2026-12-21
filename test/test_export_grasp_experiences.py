"""Regression checks for export grasp experiences.

针对 export grasp experiences 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path

from export_grasp_experiences import collect
from grasp_feedback import save_feedback


class ExportTests(unittest.TestCase):
    def test_only_verified_successes_and_known_misses_are_exported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / 'tasks' / ('a' * 32)
            reconstruction = task / 'analysis' / 'reconstruction'
            execution = task / 'execution'
            reconstruction.mkdir(parents=True)
            execution.mkdir()
            (reconstruction / 'grasp_hypotheses.json').write_text(json.dumps({
                'candidates': [{'instance_id': identity, 'tilted_postures': [],
                                'grasp_point_evidence': {'support_points': 100}}
                               for identity in ('I1', 'I2', 'I3')]}), encoding='utf-8')
            for identity, label in (('I1', 'UNVERIFIED_COMPLETION'),
                                    ('I2', 'UNVERIFIED_COMPLETION'),
                                    ('I3', 'EMPTY_GRIPPER')):
                (execution / f'fusion_cycle_{identity}.json').write_text(json.dumps({
                    'instance_id': identity, 'outcome': 'COMPLETED',
                    'training_label': label}), encoding='utf-8')
            save_feedback(root, task.name, 'I2', 'SUCCESS')
            rows = collect(root)
            self.assertEqual([(row['instance_id'], row['label'], row['label_source'])
                              for row in rows],
                             [('I2', 1, 'operator'), ('I3', 0, 'empty_gripper_weak')])
            self.assertNotIn('close_amplitude', rows[0])


if __name__ == '__main__':
    unittest.main()
