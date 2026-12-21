"""Regression checks for run route.

针对 run route 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Run
from fusion_flow import MissedGraspError


class FakeRobot:
    def __init__(self):
        self.pose = dict(Run.PHOTO_POS)
        self.commands = []
        self.claw = {'amplitude': 20}

    def get_robot_state(self):
        return 'IDLE'

    def get_kin_data(self):
        return {'actual_tcp_pose': self.pose, 'actual_joint_pose': [0.0] * 6}

    def get_tcp(self):
        return {'x': 0}

    def kinematics_inverse(self, pose, reference):
        return [0.0] * 6

    def movel(self, pose, *args):
        self.pose = dict(pose)
        self.commands.append(('move', dict(pose)))
        return len(self.commands)

    def wait_move(self, motion_id):
        pass

    def set_claw(self, force, amplitude):
        self.claw = {'amplitude': 20 if amplitude == 0 else amplitude}
        self.commands.append(('claw', amplitude))

    def get_claw(self):
        return self.claw


class RouteTests(unittest.TestCase):
    def test_sixdof_selector_rejects_rough_or_colliding_postures(self):
        def posture(identity, score, rms, collision):
            return {'posture_id': identity, 'grasp_quality_score': score, 'plane_rms_m': rms,
                    'support_points': 120, 'collision_evidence': {'status': collision}}
        candidate = {'tilted_postures': [posture('rough', 0.9, 0.007, 'CLEAR'),
                                         posture('blocked', 0.8, 0.001, 'COLLISION'),
                                         posture('valid', 0.5, 0.003, 'CLEAR')]}
        ik = {'tilted_postures': [{'posture_id': key, 'sequence_status': 'ALL_WAYPOINTS_IK_SOLVED'}
                                  for key in ('rough', 'blocked', 'valid')]}
        self.assertEqual(Run.select_sixdof_posture(candidate, ik)['posture_id'], 'valid')

    def test_sixdof_uses_selected_pca_route(self):
        approach = dict(Run.PHOTO_POS, x=0.24, y=-0.25, z=0.25, ry=0.2)
        descend = dict(approach, z=0.15)
        task = {'observation_pose_after': dict(Run.PHOTO_POS), 'grasp_mode': 'SixDof'}
        candidate = {'selected_posture': {'posture_id': 'pca1',
                                          'approach_pose': approach, 'descend_pose': descend},
                     'selected_route_kind': 'PCA',
                     'ik_configured_tcp': {'x': 0}}
        robot = FakeRobot()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'tasks/task').mkdir(parents=True)
            with patch.object(Run, 'ROOT', Path(folder)), \
                 patch.object(Run, 'load_candidate', return_value=(task, candidate)), \
                 patch.object(Run.time, 'sleep'):
                Run.execute_cycle(robot, 'task', 'I1', 'Single')
            record = json.loads((Path(folder) / 'tasks/task/execution/fusion_cycle_I1.json').read_text(encoding='utf-8'))
        self.assertEqual(record['posture_id'], 'pca1')
        self.assertEqual([pose for command, pose in robot.commands if command == 'move'],
                         [approach, descend, Run.PHOTO_POS, Run.PUT_POS, Run.PHOTO_POS])
        move_steps = [step for step in record['steps'] if 'speed' in step]
        self.assertEqual([(step['acceleration'], step['speed']) for step in move_steps],
                         [(Run.SIXDOF_APPROACH_ACC, Run.SIXDOF_APPROACH_SPEED),
                          (Run.SIXDOF_DESCEND_ACC, Run.SIXDOF_DESCEND_SPEED),
                          (Run.SIXDOF_RETREAT_ACC, Run.SIXDOF_RETREAT_SPEED),
                          (Run.acc_speed, Run.v_speed),
                          (Run.acc_speed, Run.v_speed)])
        self.assertEqual(record['outcome'], 'COMPLETED')

    def test_sixdof_falls_back_to_vertical_when_pca_is_blocked(self):
        approach = dict(Run.PHOTO_POS, x=0.24, y=-0.25, z=0.25)
        descend = dict(approach, z=0.15)
        sequence = {'approach_pose': approach, 'descend_pose': descend,
                    'descend_clearance_ok': True}
        candidate = {'pose_sequence': sequence,
                     'vertical_collision_evidence': {'status': 'CLEAR'},
                     'tilted_postures': [{'posture_id': 'pca1', 'plane_rms_m': 0.001,
                                         'support_points': 120, 'grasp_quality_score': 0.8,
                                         'collision_evidence': {'status': 'COLLISION'}}]}
        ik = {'sequence_status': 'ALL_WAYPOINTS_IK_SOLVED',
              'tilted_postures': [{'posture_id': 'pca1',
                                   'sequence_status': 'ALL_WAYPOINTS_IK_SOLVED'}]}
        kind, selected = Run.select_sixdof_route(candidate, ik)
        self.assertEqual(kind, 'VERTICAL_FALLBACK')
        self.assertIs(selected, sequence)
        task = {'observation_pose_after': dict(Run.PHOTO_POS), 'grasp_mode': 'SixDof'}
        candidate.update(selected_posture=selected, selected_route_kind=kind,
                         ik_configured_tcp={'x': 0})
        robot = FakeRobot()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'tasks/task').mkdir(parents=True)
            with patch.object(Run, 'ROOT', Path(folder)), \
                 patch.object(Run, 'load_candidate', return_value=(task, candidate)), \
                 patch.object(Run.time, 'sleep'):
                Run.execute_cycle(robot, 'task', 'I1', 'Single')
            record = json.loads((Path(folder) / 'tasks/task/execution/fusion_cycle_I1.json').read_text(encoding='utf-8'))
        self.assertEqual(record['executed_route_kind'], 'VERTICAL_FALLBACK')
        self.assertEqual([step['speed'] for step in record['steps'] if 'speed' in step],
                         [Run.v_speed] * 5)

    def test_direct_pick_route_and_session_remains_open(self):
        approach = dict(Run.PHOTO_POS, x=0.24, y=-0.25, z=0.25)
        descend = dict(approach, z=0.15)
        task = {'observation_pose_after': dict(Run.PHOTO_POS)}
        candidate = {'pose_sequence': {'approach_pose': approach, 'descend_pose': descend}}
        robot = FakeRobot()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'tasks/task').mkdir(parents=True)
            with patch.object(Run, 'ROOT', Path(folder)), \
                 patch.object(Run, 'load_candidate', return_value=(task, candidate)), \
                 patch.object(Run.time, 'sleep'):
                Run.execute_cycle(robot, 'task', 'I1', 'All')
            record = json.loads((Path(folder) / 'tasks/task/execution/fusion_cycle_I1.json').read_text(encoding='utf-8'))
        self.assertEqual([pose for command, pose in robot.commands if command == 'move'],
                         [approach, descend, Run.PHOTO_POS, Run.PUT_POS, Run.PHOTO_POS])
        self.assertEqual(record['outcome'], 'COMPLETED')
        self.assertEqual(robot.get_robot_state(), 'IDLE')

    def test_empty_gripper_records_miss_after_returning_to_photo(self):
        approach = dict(Run.PHOTO_POS, x=0.24, y=-0.25, z=0.25)
        descend = dict(approach, z=0.15)
        task = {'observation_pose_after': dict(Run.PHOTO_POS)}
        candidate = {'pose_sequence': {'approach_pose': approach, 'descend_pose': descend}}
        robot = FakeRobot()
        def empty_close(force, amplitude):
            robot.claw = {'amplitude': 0 if amplitude == 0 else amplitude}
            robot.commands.append(('claw', amplitude))
        robot.set_claw = empty_close
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'tasks/task').mkdir(parents=True)
            with patch.object(Run, 'ROOT', Path(folder)), \
                 patch.object(Run, 'load_candidate', return_value=(task, candidate)), \
                 patch.object(Run.time, 'sleep'):
                with self.assertRaises(MissedGraspError):
                    Run.execute_cycle(robot, 'task', 'I1', 'All')
            record = json.loads((Path(folder) / 'tasks/task/execution/fusion_cycle_I1.json').read_text(encoding='utf-8'))
        self.assertEqual(record['outcome'], 'MISSED')
        self.assertEqual(robot.pose, Run.PHOTO_POS)
        self.assertEqual(robot.claw['amplitude'], 100)
        self.assertEqual(record['steps'][-1]['step'], 'open_after_miss')
        self.assertEqual(robot.commands[-2], ('move', Run.PHOTO_POS))
        self.assertEqual(robot.commands[-1], ('claw', 100))
        self.assertNotIn(Run.PUT_POS, [pose for command, pose in robot.commands if command == 'move'])

    def test_failed_open_after_miss_stops_automatic_retry(self):
        approach = dict(Run.PHOTO_POS, x=0.24, y=-0.25, z=0.25)
        descend = dict(approach, z=0.15)
        task = {'observation_pose_after': dict(Run.PHOTO_POS)}
        candidate = {'pose_sequence': {'approach_pose': approach, 'descend_pose': descend}}
        robot = FakeRobot()
        def jammed_claw(force, amplitude):
            robot.claw = {'amplitude': 0}
            robot.commands.append(('claw', amplitude))
        robot.set_claw = jammed_claw
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'tasks/task').mkdir(parents=True)
            with patch.object(Run, 'ROOT', Path(folder)), \
                 patch.object(Run, 'load_candidate', return_value=(task, candidate)), \
                 patch.object(Run.time, 'sleep'):
                with self.assertRaisesRegex(RuntimeError, '夹爪未张开'):
                    Run.execute_cycle(robot, 'task', 'I1', 'Single')
            record = json.loads((Path(folder) / 'tasks/task/execution/fusion_cycle_I1.json').read_text(encoding='utf-8'))
        self.assertEqual(record['outcome'], 'ABORTED')
        self.assertEqual(robot.pose, Run.PHOTO_POS)
        self.assertEqual(robot.commands[-2], ('move', Run.PHOTO_POS))
        self.assertEqual(robot.commands[-1], ('claw', 100))


if __name__ == '__main__':
    unittest.main()
