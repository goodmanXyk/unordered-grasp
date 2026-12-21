"""Regression checks for reconstruct objects.

针对 reconstruct objects 的回归检查。
"""

import unittest

import numpy as np

from reconstruct_objects import mask_points, pose_to_matrix, validate_transform


class ReconstructionTests(unittest.TestCase):
    def test_camera_to_base_chain_and_depth_scale(self):
        depth = np.zeros((3, 3), dtype=np.uint16)
        depth[1, 2] = 1000
        mask = depth > 0
        base_T_tcp = pose_to_matrix({"x": 0.1, "y": 0.2, "z": 0.3,
                                     "rx": 0, "ry": 0, "rz": np.pi / 2})
        tcp_T_camera = np.eye(4)
        tcp_T_camera[:3, 3] = [0.01, 0, -0.4]
        camera, base = mask_points(depth, mask, {"fx": 1, "fy": 1, "ppx": 1, "ppy": 1},
                                   0.001, base_T_tcp @ tcp_T_camera)
        np.testing.assert_allclose(camera[0], [1, 0, 1])
        np.testing.assert_allclose(base[0], [0.1, 1.21, 0.9], atol=1e-9)

    def test_invalid_transform_is_rejected(self):
        matrix = np.eye(4)
        matrix[0, 0] = 2
        with self.assertRaises(ValueError):
            validate_transform(matrix)


if __name__ == "__main__":
    unittest.main()
