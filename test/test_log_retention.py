"""Regression checks for log retention.

针对 log retention 的回归检查。
"""

import os
import tempfile
import unittest
from pathlib import Path

from log_retention import prune_logs


class LogRetentionTests(unittest.TestCase):
    def test_only_old_direct_child_files_are_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'logs'
            root.mkdir()
            old = root / 'old.log'
            recent = root / 'recent.log'
            nested = root / 'nested'
            nested.mkdir()
            nested_file = nested / 'old.log'
            for path in (old, recent, nested_file):
                path.write_text('log', encoding='utf-8')
            now = 1_800_000_000.0
            os.utime(old, (now - 8 * 86400, now - 8 * 86400))
            os.utime(recent, (now - 2 * 86400, now - 2 * 86400))
            os.utime(nested_file, (now - 8 * 86400, now - 8 * 86400))

            removed, errors = prune_logs(root, now=now, retention_days=7)

            self.assertEqual(removed, ['old.log'])
            self.assertEqual(errors, [])
            self.assertFalse(old.exists())
            self.assertTrue(recent.exists())
            self.assertTrue(nested_file.exists())


if __name__ == '__main__':
    unittest.main()
