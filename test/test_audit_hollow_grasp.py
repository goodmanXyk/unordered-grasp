"""Regression checks for audit hollow grasp.

针对 audit hollow grasp 的回归检查。
"""

import unittest

import cv2
import numpy as np

from audit_hollow_grasp import opposite_rim_evidence


class HollowGraspEvidenceTests(unittest.TestCase):
    def test_reports_opposing_raised_rim_without_execution_permission(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 30, 1, -1)
        cv2.circle(mask, (50, 50), 12, 0, -1)
        foreground = mask.astype(bool)
        height = np.where(foreground, 0.02, 0.0)
        depth = np.where(foreground, 600, 0).astype(np.uint16)
        result = opposite_rim_evidence(foreground, foreground, height, depth,
                                       {'fx': 600.0, 'fy': 600.0}, 0.001)
        self.assertFalse(result['execution_allowed'])
        self.assertEqual(result['status'], 'REVIEW_ONLY')
        self.assertGreater(result['hole_to_outer_area_fraction'], 0.1)
        self.assertGreater(result['best_opposing_rim_axis']['outer_width_m'], 0.05)

    def test_rejects_solid_object_and_single_sided_depth(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 30, 1, -1)
        height = np.full((100, 100), 0.02)
        depth = np.full((100, 100), 600, dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, '孔洞'):
            opposite_rim_evidence(mask.astype(bool), mask.astype(bool), height,
                                  depth, {'fx': 600.0, 'fy': 600.0}, 0.001)
        cv2.circle(mask, (50, 50), 12, 0, -1)
        x = np.indices(mask.shape)[1]
        y = np.indices(mask.shape)[0]
        foreground = mask.astype(bool) & (x < 34) & (np.abs(y - 50) < 7)
        with self.assertRaisesRegex(ValueError, '不足|双侧'):
            opposite_rim_evidence(mask.astype(bool), foreground, height,
                                  depth, {'fx': 600.0, 'fy': 600.0}, 0.001)


if __name__ == '__main__':
    unittest.main()
