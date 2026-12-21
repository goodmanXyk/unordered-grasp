"""Regression checks for grasp order.

针对 grasp order 的回归检查。
"""

import unittest

import numpy as np

from grasp_order import order_grasps


class GraspOrderTests(unittest.TestCase):
    def setUp(self):
        lower = np.zeros((120, 120), bool)
        lower[20:90, 25:90] = True
        lower[30:70, 40:75] = False  # upper object hides a substantial region
        upper = np.zeros_like(lower)
        upper[30:70, 40:75] = True
        self.masks = {'I1': lower, 'I4': upper}

    def test_occluding_object_precedes_lower_even_with_bad_depth(self):
        items = [{'instance_id': 'I1', 'can_execute': True, 'reasons': []},
                 {'instance_id': 'I4', 'can_execute': True, 'reasons': []}]
        ordered = order_grasps(items, self.masks, {'I1': 0.04, 'I4': 0.01})
        self.assertEqual([item['instance_id'] for item in ordered], ['I4', 'I1'])
        self.assertEqual(ordered[1]['occluded_by'], ['I4'])

    def test_unpickable_upper_blocks_lower_in_same_frame(self):
        items = [{'instance_id': 'I1', 'can_execute': True, 'reasons': []},
                 {'instance_id': 'I4', 'can_execute': False, 'reasons': []}]
        ordered = order_grasps(items, self.masks, {'I1': 0.04, 'I4': 0.01})
        lower = next(item for item in ordered if item['instance_id'] == 'I1')
        self.assertFalse(lower['can_execute'])
        self.assertIn('I4', lower['reasons'][0])


if __name__ == '__main__':
    unittest.main()
