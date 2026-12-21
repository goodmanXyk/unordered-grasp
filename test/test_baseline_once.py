"""Regression checks for baseline once.

针对 baseline once 的回归检查。
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import baseline_once


class BaselineOnceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.v1 = self.root / 'v1'
        self.v1.mkdir()
        (self.v1 / 'detect.py').write_text('# fake baseline service\n', encoding='utf-8')
        (self.v1 / 'Run.py').write_text(
            "from pathlib import Path\n"
            "is_connected = True\n"
            "def execute_grasp():\n"
            "    p = Path('grasp_count.txt')\n"
            "    p.write_text(str(int(p.read_text()) + 1 if p.exists() else 1))\n"
            "    return True\n"
            "def disconnect_robot():\n"
            "    Path('disconnected.txt').write_text('yes')\n",
            encoding='utf-8',
        )

    def call_main(self, *args):
        original_cwd = Path.cwd()
        original_path = sys.path[:]
        try:
            with patch.object(sys, 'argv', ['baseline_once.py', '--v1-root', str(self.v1), *args]), \
                 patch.object(baseline_once, 'ROOT', self.root):
                baseline_once.main()
        finally:
            os.chdir(original_cwd)
            sys.path[:] = original_path

    def test_dry_run_does_not_import_v1(self):
        with patch.object(baseline_once, 'port_open', side_effect=AssertionError('no socket needed')):
            self.call_main()
        self.assertFalse((self.v1 / 'grasp_count.txt').exists())
        self.assertFalse((self.root / 'baseline_runs').exists())

    def test_one_cycle_and_cleanup(self):
        with patch.object(baseline_once, 'port_open', side_effect=[False, True]):
            self.call_main('--execute')
        self.assertEqual((self.v1 / 'grasp_count.txt').read_text(), '1')
        self.assertEqual((self.v1 / 'disconnected.txt').read_text(), 'yes')
        records = list((self.root / 'baseline_runs').glob('*.json'))
        self.assertEqual(len(records), 1)
        record = json.loads(records[0].read_text(encoding='utf-8'))
        self.assertEqual(record['outcome'], 'SOFTWARE_COMPLETED')
        self.assertEqual(record['visual_confirmation'], 'PENDING')

    def test_refuses_while_fusion_port_is_open(self):
        with patch.object(baseline_once, 'port_open', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Fusion 1234'):
                self.call_main('--execute')
        self.assertFalse((self.v1 / 'grasp_count.txt').exists())


if __name__ == '__main__':
    unittest.main()
