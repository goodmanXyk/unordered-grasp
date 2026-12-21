"""Regression checks for robot recovery.

针对 robot recovery 的回归检查。
"""

import unittest

from Run import PHOTO_POS
from robot_recovery import RECOVERY_SPEED, initialize_robot, verify_ready


class FakeRobot:
    def __init__(self, state='IDLE', pose=None, amplitude=99, reason='NONE',
                 hardware_estop_pressed=False):
        self.state = state
        self.pose = dict(pose or PHOTO_POS)
        self.amplitude = amplitude
        self.reason = reason
        self.hardware_estop_pressed = hardware_estop_pressed
        self.start_attempts = 0
        self.started = 0
        self.moves = []
        self.claw_commands = []

    def get_robot_state(self):
        return self.state

    def get_estop_reason(self):
        return self.reason

    def get_kin_data(self):
        return {'actual_tcp_pose': self.pose, 'actual_joint_pose': [0.0] * 6}

    def get_claw(self):
        return {'amplitude': self.amplitude}

    def start_sys(self):
        self.start_attempts += 1
        if self.hardware_estop_pressed:
            raise RuntimeError('1011: Please release the hardware emergency stop switch')
        if self.state == 'IDLE' and self.reason == 'NONE':
            return
        self.started += 1
        self.state = 'IDLE'
        self.reason = 'NONE'

    def kinematics_inverse(self, pose, joints):
        return [0.0] * 6

    def movel(self, pose, acceleration, speed, move_t, move_r):
        self.moves.append((pose, acceleration, speed))
        self.pose = dict(pose)
        return len(self.moves)

    def wait_move(self, move_id):
        pass

    def set_claw(self, force, amplitude):
        self.claw_commands.append((force, amplitude))
        self.amplitude = amplitude


class RecoveryTests(unittest.TestCase):
    def test_ready_probe_reads_state_without_commands(self):
        # The 5 s watchdog must not re-run start_sys/claw commands when ready.
        # 就绪巡检只读状态，不重复上电或夹爪指令。
        robot = FakeRobot()
        self.assertTrue(verify_ready(robot)['ready'])
        self.assertEqual(robot.start_attempts, 0)
        self.assertEqual(robot.moves, [])
        self.assertEqual(robot.claw_commands, [])
        moved = FakeRobot(pose=dict(PHOTO_POS, x=PHOTO_POS['x'] + 0.02))
        self.assertFalse(verify_ready(moved)['ready'])
        self.assertFalse(verify_ready(FakeRobot(state='STOP'))['ready'])

    def test_idle_at_photo_is_verified_without_movement(self):
        robot = FakeRobot()
        result = initialize_robot(robot)
        self.assertEqual(result['phase'], 'ready')
        self.assertEqual(robot.start_attempts, 1)
        self.assertEqual(robot.started, 0)
        self.assertEqual(robot.moves, [])
        self.assertTrue(result['after']['at_photo_pose'])

    def test_stopped_near_photo_starts_and_returns_slowly(self):
        pose = dict(PHOTO_POS, x=PHOTO_POS['x'] + 0.01)
        robot = FakeRobot(state='STOP', pose=pose, amplitude=95)
        result = initialize_robot(robot)
        self.assertEqual(result['phase'], 'ready')
        self.assertEqual(robot.started, 1)
        self.assertEqual(robot.moves[0][2], RECOVERY_SPEED)
        self.assertEqual(robot.claw_commands, [])

    def test_open_idle_robot_outside_photo_pose_returns_through_recovery_waypoints(self):
        # Reproduce the measured 2026-10-26 startup position.
        # 复现现场拍照位附近但超过旧 20 mm 门槛的启动位姿。
        pose = dict(PHOTO_POS, x=0.09296, y=-0.34153, z=0.51257,
                    rx=3.11564, ry=0.00412, rz=-3.08864)
        robot = FakeRobot(state='IDLE', pose=pose, amplitude=99)
        result = initialize_robot(robot)
        self.assertEqual(result['phase'], 'ready')
        self.assertGreater(len(robot.moves), 1)
        self.assertEqual(robot.moves[-1][0], PHOTO_POS)
        self.assertTrue(result['after']['at_photo_pose'])

    def test_low_pose_recovers_and_pressed_hardware_estop_waits(self):
        low_pose = dict(PHOTO_POS, z=PHOTO_POS['z'] - 0.03)
        low = FakeRobot(state='IDLE', pose=low_pose)
        low_result = initialize_robot(low)
        self.assertEqual(low_result['phase'], 'ready')
        self.assertEqual(low.moves[0][0]['z'], PHOTO_POS['z'])
        self.assertEqual(low.moves[-1][0], PHOTO_POS)
        estop = FakeRobot(state='ESTOP', reason='HARD_ESTOP', hardware_estop_pressed=True)
        self.assertEqual(initialize_robot(estop)['phase'], 'blocked')
        self.assertEqual(estop.start_attempts, 1)
        self.assertEqual(estop.started, 0)

    def test_mid_grasp_returns_to_photo_and_preserves_closed_claw(self):
        far = FakeRobot(state='ESTOP', pose=dict(PHOTO_POS, x=PHOTO_POS['x'] + 0.10),
                        amplitude=19, reason='HARD_ESTOP')
        result = initialize_robot(far)
        self.assertEqual(result['phase'], 'ready')
        self.assertIn('回到拍照位', result['message'])
        self.assertEqual(far.started, 1)
        self.assertEqual(far.moves[-1][0], PHOTO_POS)
        self.assertEqual(far.claw_commands, [])
        closed = FakeRobot(state='STOP', amplitude=19)
        self.assertEqual(initialize_robot(closed)['phase'], 'ready')
        self.assertEqual(closed.started, 1)
        self.assertEqual(closed.claw_commands, [])

    def test_extended_high_pose_uses_checked_combined_route(self):
        # The reported extended pose cannot lift in place, but can retract
        # while rotating. Every fallback sample must pass before the move.
        # 复现高位伸展时无法原地抬升；备用路线必须全部通过逆解后才运动。
        class ExtendedRobot(FakeRobot):
            def kinematics_inverse(self, pose, joints):
                if self.moves:
                    raise AssertionError('运动前未完成完整路径检查')
                if pose['y'] < -0.80 and pose['z'] > 0.5:
                    raise TypeError('KdlErr(kinematics_inverse, -1)')
                return [0.0] * 6

        robot = ExtendedRobot(pose=dict(PHOTO_POS, y=-0.862, z=0.4975, rx=-2.073))
        result = initialize_robot(robot)
        self.assertEqual(result['phase'], 'ready')
        self.assertEqual(result['return_route'], 'combined_high_return')
        self.assertEqual(len(result['return_route_failures']), 1)
        self.assertIn('采样点逆解失败', result['return_route_failures'][0]['error'])
        self.assertEqual(len(robot.moves), 1)
        self.assertEqual(robot.moves[0][0], PHOTO_POS)

    def test_all_ik_failures_block_without_motion(self):
        class NoInverseRobot(FakeRobot):
            def kinematics_inverse(self, pose, joints):
                raise TypeError('KdlErr(kinematics_inverse, -1)')

        robot = NoInverseRobot(pose=dict(PHOTO_POS, y=-0.86, z=0.50))
        result = initialize_robot(robot)
        self.assertEqual(result['phase'], 'blocked')
        self.assertIn('路线均不可达', result['message'])
        self.assertIn('combined_high_return', result['message'])
        self.assertEqual(robot.moves, [])

        low = NoInverseRobot(pose=dict(PHOTO_POS, z=0.10))
        low_result = initialize_robot(low)
        self.assertEqual(low_result['phase'], 'blocked')
        self.assertNotIn('combined_high_return', low_result['message'])
        self.assertEqual(low.moves, [])


if __name__ == '__main__':
    unittest.main()
