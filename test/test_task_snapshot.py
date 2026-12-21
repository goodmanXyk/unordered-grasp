"""Regression checks for task snapshot.

针对 task snapshot 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from background_model import BackgroundModel, file_sha256
from task_snapshot import load_task_snapshot, save_task_snapshot


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
INTR = {"fx": 120.0, "fy": 120.0, "ppx": 80.0, "ppy": 60.0}
CAMERA_SETTINGS = {"color": {"exposure_value": 156.0, "auto_exposure": 0.0},
                   "depth": {"exposure_value": 8500.0, "auto_exposure": 0.0}}


class TaskSnapshotTests(unittest.TestCase):
    def test_same_frameset_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            handeye = temp / "handeye.json"
            handeye.write_text("{}", encoding="utf-8")
            frames = np.full((30, 120, 160), 1000, dtype=np.uint16)
            model = BackgroundModel.build(frames, 0.001, INTR, SETTINGS["observation_pose"],
                                          "camera-1", file_sha256(handeye), SETTINGS, CAMERA_SETTINGS)
            model_path = model.save(temp)
            metadata = json.loads(model_path.read_text(encoding="utf-8"))
            metadata["status"] = "valid"
            model_path.write_text(json.dumps(metadata), encoding="utf-8")
            args = dict(
                color_bgr=np.zeros((120, 160, 3), dtype=np.uint8), depth_raw=frames[0],
                color_frame={"frame_number": 101, "timestamp_ms": 1000.0, "timestamp_domain": "hardware_clock"},
                depth_frame={"frame_number": 101, "timestamp_ms": 1001.0, "timestamp_domain": "hardware_clock"},
                pose_before=SETTINGS["observation_pose"], pose_after=SETTINGS["observation_pose"],
                camera_serial="camera-1", intrinsics=INTR, depth_scale=0.001,
                camera_settings=CAMERA_SETTINGS, settings=SETTINGS, background_path=model_path,
                handeye_path=handeye, algorithm_mode="Fusion", recognition_mode="All", output_dir=temp / "tasks")
            task_path = save_task_snapshot(**args)
            task, color, depth = load_task_snapshot(task_path)
            self.assertEqual(task["background_version"], model.metadata["version_id"])
            self.assertEqual(task["frame_skew_ms"], 1.0)
            np.testing.assert_array_equal(color, args["color_bgr"])
            np.testing.assert_array_equal(depth, args["depth_raw"])
            handeye.unlink()
            # Fusion geometry uses detect.py's matrix, so an obsolete JSON
            # file must not prevent a new same-frame snapshot.
            save_task_snapshot(**args)
            args["depth_frame"] = dict(args["depth_frame"], timestamp_ms=1040.0)
            with self.assertRaisesRegex(ValueError, "时间差过大"):
                save_task_snapshot(**args)
            args["depth_frame"] = dict(args["depth_frame"], timestamp_ms=1001.0)
            args["camera_serial"] = "another-camera"
            with self.assertRaisesRegex(ValueError, "相机序列号变化"):
                save_task_snapshot(**args)


if __name__ == "__main__":
    unittest.main()
