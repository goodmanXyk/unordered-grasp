"""Verify that vertical-only planning skips tilted-posture IK calls.

验证垂直抓取规划跳过 6DoF 倾斜姿态逆解。
"""

import json
import tempfile
import unittest
from pathlib import Path

from background_model import file_sha256
from check_reachability import check

ROOT = Path(__file__).resolve().parents[1]
POSE = {"x": 0.2, "y": -0.3, "z": 0.2, "rx": -3.14, "ry": 0.0, "rz": -3.14}


class FakeRobot:
    def __init__(self):
        self.calls = 0
        self.moves = []

    def is_connected(self):
        return True

    def get_robot_state(self):
        return "IDLE"

    def get_kin_data(self):
        return {"actual_joint_pose": [0.0] * 6, "actual_tcp_pose": dict(POSE)}

    def get_tcp(self):
        return [0, 0, 0.21, 0, 0, 0.7854]

    def kinematics_inverse(self, pose, refer):
        self.calls += 1
        return [0.0] * 6

    def measure_manipulation(self, joints):
        return 0.5

    def movel(self, *args, **kwargs):
        self.moves.append(args)


class ReachabilityModeTests(unittest.TestCase):
    def candidate(self):
        posture = {"posture_id": "pca1", "source": "pca", "normal_tilt_degrees": 20.0,
                   "geometry_score": 0.5, "approach_pose": dict(POSE),
                   "descend_pose": dict(POSE)}
        return {
            "detect_py_sha256": file_sha256(ROOT / "detect.py"),
            "run_py_sha256": file_sha256(ROOT / "Run.py"),
            "task_id": "task",
            "candidates": [{
                "instance_id": "I1",
                "pose_sequence": {"approach_pose": dict(POSE), "descend_pose": dict(POSE)},
                "tilted_postures": [posture],
            }],
        }

    def run_check(self, include_tilted):
        with tempfile.TemporaryDirectory() as folder:
            candidate_path = Path(folder) / "candidates.json"
            candidate_path.write_text(json.dumps(self.candidate()), encoding="utf-8")
            output_path = Path(folder) / "reachability.json"
            robot = FakeRobot()
            check(candidate_path, output_path, robot=robot, include_tilted=include_tilted)
            result = json.loads(output_path.read_text(encoding="utf-8"))
        return result, robot

    def test_vertical_route_skips_tilted_posture_ik(self):
        result, robot = self.run_check(include_tilted=False)
        self.assertEqual(robot.calls, 2)
        self.assertEqual(robot.moves, [])
        self.assertEqual(result["candidates"][0]["tilted_postures"], [])
        self.assertEqual(result["candidates"][0]["sequence_status"], "ALL_WAYPOINTS_IK_SOLVED")

    def test_sixdof_route_checks_tilted_posture_ik(self):
        result, robot = self.run_check(include_tilted=True)
        self.assertEqual(robot.calls, 4)
        self.assertEqual(len(result["candidates"][0]["tilted_postures"]), 1)


if __name__ == "__main__":
    unittest.main()
