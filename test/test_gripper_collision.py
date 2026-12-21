"""Regression checks for gripper collision.

针对 gripper collision 的回归检查。
"""

import unittest

import numpy as np

from gripper_collision import evaluate_posture


class GripperCollisionTests(unittest.TestCase):
    def test_open_finger_occupancy_uses_orientation_not_tcp_radius(self):
        pose = {'x': 0.0, 'y': 0.0, 'z': 0.2,
                'rx': 0.0, 'ry': 0.0, 'rz': 0.0}
        posture = {'approach_pose': pose, 'descend_pose': pose}
        target = np.array([[0.0, 0.0, 0.2]])
        plane = np.array([0.0, 0.0, 1.0, 0.0])
        # Center opening is free, even though it is only 10 mm from the TCP.
        clear = evaluate_posture(posture, target, np.array([[0.01, 0.0, 0.2]]), plane)
        self.assertEqual(clear['status'], 'CLEAR')
        finger = np.array([[0.049, y, 0.19] for y in (-0.006, 0.0, 0.006)])
        collided = evaluate_posture(posture, target, finger, plane)
        self.assertEqual(collided['status'], 'COLLISION')
        self.assertGreater(collided['max_other_voxels'], 2)

    def test_finger_below_table_is_rejected(self):
        pose = {'x': 0.0, 'y': 0.0, 'z': 0.001,
                'rx': 0.0, 'ry': 0.0, 'rz': 0.0}
        posture = {'approach_pose': pose, 'descend_pose': pose}
        result = evaluate_posture(posture, np.empty((0, 3)), np.empty((0, 3)),
                                  np.array([0.0, 0.0, 1.0, 0.0]))
        self.assertEqual(result['status'], 'COLLISION')


if __name__ == '__main__':
    unittest.main()
