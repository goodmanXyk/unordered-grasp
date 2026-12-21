"""Regression checks for grasp point and postures.

针对 grasp point and postures 的回归检查。
"""

import unittest

import numpy as np

from grasp_point import estimate_grasp_point
from posture_candidates import pca_postures
from propose_grasps import center_depth_between_surface_and_table, run_pose_sequence


class GraspPointAndPostureTests(unittest.TestCase):
    def test_shallow_target_reserves_clearance_without_exiting_surface(self):
        transform, plane = self.table_frame()
        intr = {'fx': 500, 'fy': 500, 'ppx': 50, 'ppy': 50}
        for surface_depth, expected in ((0.9866, 0.007), (0.90, 0.035), (0.995, 0.0025)):
            with self.subTest(surface_depth=surface_depth):
                _, evidence = center_depth_between_surface_and_table(
                    np.array([0, 0, surface_depth]), [50, 50], intr, transform, plane)
                self.assertAlmostEqual(evidence['target_clearance_above_table_m'], expected)
                self.assertGreaterEqual(evidence['surface_clearance_above_table_m'] - expected, 0.0025 - 1e-9)
        # A 5 mm object remains below the execution limit; it is never lifted
        # out of the object to manufacture a nominally executable point.
        # 5 mm 薄物体不会通过抬到物体外来伪造可抓高度。

    def test_confirmed_offcenter_surface_patch_defines_measured_anchor(self):
        depth = np.full((100, 100), 1000, np.uint16)
        mask = np.zeros((100, 100), bool)
        mask[20:80, 20:80] = True
        support = np.zeros_like(mask)
        support[30:48, 60:78] = True
        depth[support] = 970
        _, evidence = estimate_grasp_point(depth, mask, support,
            {'fx': 500, 'fy': 500, 'ppx': 50, 'ppy': 50}, 0.001, np.eye(4),
            prefer_supported_anchor=True)
        x, y = evidence['pixel_uv']
        self.assertTrue(support[y, x])
        self.assertEqual(evidence['anchor_source'], 'coherent_valid_surface_patch')
        self.assertAlmostEqual(evidence['depth_m'], 0.970)

    @staticmethod
    def table_frame():
        """Synthetic overhead camera: shorter depth means higher table clearance.

        合成俯视相机：较小的深度读数对应桌面上方较高表面。
        """
        base_T_camera = np.diag([1.0, -1.0, -1.0, 1.0])
        base_T_camera[2, 3] = 1.5
        return base_T_camera, np.array([0.0, 0.0, 1.0, -0.5])

    @staticmethod
    def estimate_surface(depth, mask, other_masks=None):
        base_T_camera, table = GraspPointAndPostureTests.table_frame()
        return estimate_grasp_point(
            depth, mask, mask, {'fx': 500, 'fy': 500, 'ppx': 50, 'ppy': 50},
            0.001, np.eye(4), base_T_camera, table, other_masks)

    def test_reflective_center_uses_valid_surface_median_without_moving_xy_anchor(self):
        depth = np.full((100, 100), 1000, dtype=np.uint16)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[20:80, 40:60] = True
        support = mask.copy()
        support[43:57] = False
        depth[support] = 990
        depth[50, 50] = 0
        tool, evidence = estimate_grasp_point(
            depth, mask, support, {'fx': 100, 'fy': 100, 'ppx': 50, 'ppy': 50},
            0.001, np.eye(4))
        self.assertEqual(evidence['pixel_uv'], [50, 50])
        self.assertAlmostEqual(evidence['depth_m'], 0.990)
        self.assertIsNone(evidence['center_depth_m'])
        np.testing.assert_allclose(tool, [0, 0, 0.990])

    def test_flat_and_tilted_regular_surfaces_keep_center_anchor(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        flat = np.full(mask.shape, 1000, dtype=np.uint16)
        flat[mask] = 970
        _, flat_evidence = self.estimate_surface(flat, mask)
        self.assertEqual(flat_evidence['pixel_uv'], [50, 50])
        self.assertEqual(flat_evidence['anchor_source'], 'complete_rgb_instance_center')
        tilted = flat.copy()
        yy, xx = np.indices(mask.shape)
        tilted[mask] = (970 - 0.4 * (xx[mask] - 50)).astype(np.uint16)
        _, tilted_evidence = self.estimate_surface(tilted, mask)
        self.assertEqual(tilted_evidence['pixel_uv'], [50, 50])
        self.assertEqual(tilted_evidence['anchor_source'], 'complete_rgb_instance_center')

    def test_smooth_cylinder_keeps_center_anchor(self):
        yy, xx = np.indices((100, 100))
        mask = (xx - 50) ** 2 + (yy - 50) ** 2 <= 30 ** 2
        depth = np.full(mask.shape, 1000, dtype=np.uint16)
        depth[mask] = (970 + 12 * ((xx[mask] - 50) / 30) ** 2).astype(np.uint16)
        _, evidence = self.estimate_surface(depth, mask)
        self.assertEqual(evidence['pixel_uv'], [50, 50])
        self.assertEqual(evidence['anchor_source'], 'complete_rgb_instance_center')

    def test_coherent_high_patch_moves_anchor_and_uses_its_depth(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:55] = True
        mask[29:46, 55:76] = True
        depth = np.full(mask.shape, 1000, dtype=np.uint16)
        depth[mask] = 970
        depth[29:46, 59:76] = 950
        tool, evidence = self.estimate_surface(depth, mask)
        x, y = evidence['pixel_uv']
        self.assertTrue(59 <= x < 76 and 29 <= y < 46)
        self.assertEqual(evidence['anchor_source'], 'coherent_high_surface_patch')
        self.assertAlmostEqual(evidence['depth_m'], 0.950)
        self.assertAlmostEqual(tool[2], 0.950)

    def test_isolated_high_depth_noise_does_not_move_anchor(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        depth = np.full(mask.shape, 1000, dtype=np.uint16)
        depth[mask] = 970
        depth[30:33, 65:68] = 910
        _, evidence = self.estimate_surface(depth, mask)
        self.assertEqual(evidence['pixel_uv'], [50, 50])
        self.assertEqual(evidence['anchor_source'], 'complete_rgb_instance_center')

    def test_high_patch_shared_with_another_instance_does_not_move_anchor(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:55] = True
        mask[29:46, 55:76] = True
        depth = np.full(mask.shape, 1000, dtype=np.uint16)
        depth[mask] = 970
        depth[29:46, 59:76] = 950
        upper_object = np.zeros_like(mask)
        upper_object[29:46, 59:76] = True
        _, evidence = self.estimate_surface(depth, mask, upper_object)
        self.assertEqual(evidence['pixel_uv'], evidence['center_pixel_uv'])
        self.assertEqual(evidence['anchor_source'], 'complete_rgb_instance_center')

    def test_pca_postures_follow_surface_and_share_grasp_point(self):
        photo = {'x': 0.12, 'y': -0.32, 'z': 0.508,
                 'rx': -3.14, 'ry': 0.0, 'rz': -3.14}
        vertical = run_pose_sequence(np.array([0.02, -0.03, 0.48]), 0.3, photo)
        anchor = vertical['grasp_pose']
        x, y = np.meshgrid(np.linspace(-0.025, 0.025, 31), np.linspace(-0.025, 0.025, 31))
        points = np.column_stack((anchor['x'] + x.ravel(), anchor['y'] + y.ravel(),
                                  anchor['z'] + 0.025 + 0.35 * x.ravel()))
        postures = pca_postures(vertical, points, [0, 0, 1])
        self.assertGreater(len(postures), 0)
        expected = np.array([-0.35, 0, 1.0]); expected /= np.linalg.norm(expected)
        for posture in postures:
            for key in ('x', 'y', 'z'):
                self.assertAlmostEqual(posture['grasp_pose'][key], vertical['grasp_pose'][key])
                self.assertAlmostEqual(posture['descend_pose'][key], vertical['descend_pose'][key])
            self.assertFalse(posture['execution_allowed'])
            self.assertNotEqual(posture['approach_pose']['x'], vertical['approach_pose']['x'])
            np.testing.assert_allclose(posture['surface_normal_base'], expected, atol=1e-6)
            self.assertAlmostEqual(posture['normal_tilt_degrees'], 19.29, places=1)
        self.assertEqual(pca_postures(vertical, points[:20], [0, 0, 1]), [])


if __name__ == '__main__':
    unittest.main()
