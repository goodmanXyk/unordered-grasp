"""Regression checks for register gripper envelope.

针对 register gripper envelope 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path

from register_gripper_envelope import register


class RegistrationTests(unittest.TestCase):
    def test_symmetric_liners_produce_conservative_axial_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit = root / "audit.json"
            audit.write_text(json.dumps({
                "source_sha256": "step-hash",
                "assembly_bbox_xyz_minmax_mm": [-76, -35, -125, 76, 35, 49],
                "solid_bbox_xyz_minmax_mm": [
                    [-46.5, -6.5, -124, -45.1, 6.5, -84],
                    [45.1, -6.5, -124, 46.5, 6.5, -84],
                    [-20, -20, -50, 20, 20, 49],
                ],
            }), encoding="utf-8")
            output = root / "registration.json"
            register(audit, output)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["cad_inner_liner_gap_this_pose_mm"], 90.2)
            self.assertEqual(result["conservative_static_envelope_about_tcp"]["axial_minmax_mm"],
                             [-153, 21])
            self.assertFalse(result["execution_allowed"])


if __name__ == "__main__":
    unittest.main()
