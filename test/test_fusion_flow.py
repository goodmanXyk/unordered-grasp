"""Regression checks for fusion flow.

针对 fusion flow 的回归检查。
"""

import unittest

from fusion_flow import MissedGraspError, run_cycles


class FlowTests(unittest.TestCase):
    def test_single_one_cycle_stops_without_second_snapshot(self):
        plans, picks = [], []
        def plan(mode):
            plans.append(mode)
            return {'task_id': 'one-frame', 'items': [{'instance_id': 'I1', 'can_execute': True}]}
        run_cycles('Single', plan, lambda *args: picks.append(args),
                   lambda: False, lambda message: None, max_cycles=1)
        self.assertEqual(plans, ['Single'])
        self.assertEqual(picks, [('one-frame', 'I1', 'Single')])

    def test_all_uses_one_snapshot_for_every_candidate(self):
        plans = []
        picks = []

        def plan(mode):
            plans.append(mode)
            return {'task_id': 'same-frame', 'items': [
                {'instance_id': 'I1', 'can_execute': True},
                {'instance_id': 'I2', 'can_execute': False},
                {'instance_id': 'I3', 'can_execute': True}]}

        count = run_cycles('All', plan, lambda *args: picks.append(args),
                           lambda: False, lambda message: None)
        self.assertEqual(plans, ['All'])
        self.assertEqual(picks, [('same-frame', 'I1', 'All'),
                                 ('same-frame', 'I3', 'All')])
        self.assertEqual(count, 2)

    def test_all_rephotographs_lower_object_after_upper_is_removed(self):
        plans, picks = [], []

        def plan(mode):
            index = len(plans)
            plans.append(mode)
            if index == 0:
                return {'task_id': 'stacked', 'items': [
                    {'instance_id': 'upper', 'can_execute': True, 'occluded_by': []},
                    {'instance_id': 'lower', 'can_execute': True, 'occluded_by': ['upper']}]}
            return {'task_id': 'after-upper', 'items': [
                {'instance_id': 'lower', 'can_execute': True, 'occluded_by': []}]}

        count = run_cycles('All', plan, lambda *args: picks.append(args),
                           lambda: False, lambda message: None)
        self.assertEqual(plans, ['All', 'All'])
        self.assertEqual(picks, [('stacked', 'upper', 'All'),
                                 ('after-upper', 'lower', 'All')])
        self.assertEqual(count, 2)

    def test_single_replans_after_each_pick(self):
        plans = []
        picks = []

        def plan(mode):
            index = len(plans)
            plans.append(mode)
            return {'task_id': f'frame-{index}', 'items': [
                {'instance_id': 'I1', 'can_execute': index < 2},
                {'instance_id': 'I2', 'can_execute': index < 2}]}

        count = run_cycles('Single', plan, lambda *args: picks.append(args),
                           lambda: False, lambda message: None)
        self.assertEqual(plans, ['Single'] * 3)
        self.assertEqual(picks, [('frame-0', 'I1', 'Single'),
                                 ('frame-1', 'I1', 'Single')])
        self.assertEqual(count, 2)

    def test_all_replans_only_after_missed_grasp(self):
        plans, picks, messages = [], [], []

        def plan(mode):
            index = len(plans)
            plans.append(mode)
            return {'task_id': f'frame-{index}', 'items': [
                {'instance_id': identity, 'can_execute': True}
                for identity in (('I1', 'I2') if index == 0 else ('I3',))]}

        def pick(*args):
            picks.append(args)
            if args == ('frame-0', 'I2', 'All'):
                raise MissedGraspError('empty gripper')

        count = run_cycles('All', plan, pick, lambda: False, messages.append)
        self.assertEqual(plans, ['All', 'All'])
        self.assertEqual(picks, [('frame-0', 'I1', 'All'), ('frame-0', 'I2', 'All'),
                                 ('frame-1', 'I3', 'All')])
        self.assertEqual(count, 2)
        self.assertIn('重新识别', messages[0])

    def test_repeated_misses_stop_after_bound(self):
        plans = []

        def plan(mode):
            plans.append(mode)
            return {'task_id': f'frame-{len(plans)}', 'items':
                    [{'instance_id': 'I1', 'can_execute': True}]}

        def miss(*args):
            raise MissedGraspError('empty gripper')

        with self.assertRaisesRegex(RuntimeError, '累计 3 次漏抓'):
            run_cycles('All', plan, miss, lambda: False, lambda message: None)
        self.assertEqual(len(plans), 3)


if __name__ == '__main__':
    unittest.main()
