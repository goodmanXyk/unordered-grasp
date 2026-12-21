"""Regression checks for grasp feedback.

针对 grasp feedback 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path

from grasp_feedback import read_feedback, save_feedback


class FeedbackTests(unittest.TestCase):
    def test_operator_label_requires_execution_and_stays_separate(self):
        task_id = 'a' * 32
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            execution = root / 'tasks' / task_id / 'execution'
            execution.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                save_feedback(root, task_id, 'I1', 'SUCCESS')
            source = execution / 'fusion_cycle_I1.json'
            source.write_text('{"outcome":"COMPLETED"}', encoding='utf-8')
            result = save_feedback(root, task_id, 'I1', 'FAILURE')
            self.assertEqual(result['label_source'], 'operator')
            self.assertEqual(read_feedback(root, task_id, 'I1')['label'], 'FAILURE')
            self.assertEqual(json.loads(source.read_text(encoding='utf-8'))['outcome'], 'COMPLETED')
            with self.assertRaises(ValueError):
                save_feedback(root, '../', 'I1', 'SUCCESS')


if __name__ == '__main__':
    unittest.main()
