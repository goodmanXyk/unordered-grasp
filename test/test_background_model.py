"""Regression checks for background model.

针对 background model 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from background_model import BackgroundModel


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
INTR = {"fx": 120.0, "fy": 120.0, "ppx": 80.0, "ppy": 60.0}


class BackgroundModelTests(unittest.TestCase):
    def frames(self):
        return np.full((30, 120, 160), 1000, dtype=np.uint16)

    def build(self, frames):
        return BackgroundModel.build(frames, 0.001, INTR, SETTINGS["observation_pose"],
                                     "camera-1", "calibration-hash", SETTINGS)

    def test_empty_table_and_foreground(self):
        model = self.build(self.frames())
        self.assertEqual(model.metadata["status"], "pending_review")
        current = self.frames()[0]
        # RGB-only shadow leaves depth unchanged.
        foreground, _ = model.foreground(current, 0.001, INTR, 0.015)
        self.assertFalse(foreground.any())
        current[35:50, 40:60] = 950
        foreground, _ = model.foreground(current, 0.001, INTR, 0.015)
        self.assertEqual(int(foreground.sum()), 300)
        with tempfile.TemporaryDirectory() as temp:
            path = model.save(Path(temp))
            loaded = BackgroundModel.load(path)
            loaded.metadata["status"] = "valid"
            self.assertEqual(loaded.check_context(SETTINGS["observation_pose"], "camera-1",
                                                   INTR, 0.001, "calibration-hash", SETTINGS), [])
            self.assertIn("相机序列号变化", loaded.check_context(SETTINGS["observation_pose"],
                                                         "other", INTR, 0.001, "calibration-hash", SETTINGS))

    def test_table_with_object_is_rejected(self):
        frames = self.frames()
        frames[:, 30:65, 30:70] = 900
        with self.assertRaisesRegex(ValueError, "未清空"):
            self.build(frames)

    def test_wrong_observation_pose_is_rejected(self):
        pose = dict(SETTINGS["observation_pose"], x=0.2)
        with self.assertRaisesRegex(ValueError, "观察位不匹配"):
            BackgroundModel.build(self.frames(), 0.001, INTR, pose,
                                  "camera-1", "calibration-hash", SETTINGS)


if __name__ == "__main__":
    unittest.main()
