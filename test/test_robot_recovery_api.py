"""Exercise recovery requests without loading SAM or connecting to hardware.

验证网页恢复入口的互斥、状态反馈和异常释放，不加载模型或连接机械臂。
"""

import ast
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask, jsonify


class RecoveryApiTests(unittest.TestCase):
    def setUp(self):
        # Compile the actual route/worker definitions with isolated dependencies.
        # 使用真实路由与工作线程函数，依赖注入避免 detect.py 导入时创建硬件资源。
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'detect.py').read_text(encoding='utf-8-sig'))
        names = {'recover_robot', 'manual_robot_recovery', 'perform_robot_recovery',
                 'refresh_robot_recovery'}
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                                      and n.name in names], type_ignores=[])
        self.workers = []
        workers = self.workers

        class PendingThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                workers.append(self.target)

        self.namespace = {
            'app': Flask(__name__), 'jsonify': jsonify,
            'threading': SimpleNamespace(Thread=PendingThread),
            'time': time,
            'robot_init_lock': threading.Lock(), 'execution_lock': threading.Lock(),
            'planning_lock': threading.Lock(),
            'robot_recovery_state': {'phase': 'blocked', 'message': 'IK failed'},
            'latest_plan': {'task_id': 'stale'},
            'get_robot_session': lambda: object(), 'report': lambda message: None,
        }
        exec(compile(definitions, 'detect.py', 'exec'), self.namespace)
        self.client = self.namespace['app'].test_client()

    def test_accepted_request_reserves_lock_and_confirms_actual_result(self):
        response = self.client.post('/api/robot/recover')
        self.assertEqual(response.status_code, 202)
        self.assertTrue(self.namespace['robot_init_lock'].locked())
        self.assertIsNone(self.namespace['latest_plan'])
        self.assertEqual(self.namespace['robot_recovery_state']['phase'], 'initializing')
        self.assertEqual(self.client.post('/api/robot/recover').status_code, 409)
        with patch('robot_recovery.initialize_robot', return_value={
                'phase': 'ready', 'message': '已到拍照位', 'after': {'at_photo_pose': True}}) as run:
            self.namespace['refresh_robot_recovery']()
            run.assert_not_called()
            self.workers.pop()()
            run.assert_called_once()
        self.assertFalse(self.namespace['robot_init_lock'].locked())
        self.assertTrue(self.namespace['robot_recovery_state']['after']['at_photo_pose'])

    def test_ready_watchdog_reuses_ready_state_without_full_recovery(self):
        # A ready arm is probed read-only; only a state change triggers recovery.
        # 已就绪时只做只读巡检，状态变化才重新执行完整恢复。
        self.namespace['robot_recovery_state'] = {'phase': 'ready', 'message': '就绪'}
        with patch('robot_recovery.verify_ready', return_value={'ready': True}) as probe, \
                patch('robot_recovery.initialize_robot') as recovery:
            result = self.namespace['refresh_robot_recovery']()
            probe.assert_called_once()
            recovery.assert_not_called()
        self.assertEqual(result['phase'], 'ready')
        self.assertFalse(self.namespace['robot_init_lock'].locked())

    def test_changed_pose_runs_full_recovery(self):
        # A failed probe must fall back to the complete guarded recovery.
        # 巡检发现状态或位姿变化时，必须回到完整受控恢复流程。
        self.namespace['robot_recovery_state'] = {'phase': 'ready', 'message': '就绪'}
        with patch('robot_recovery.verify_ready', return_value={'ready': False}), \
                patch('robot_recovery.initialize_robot',
                      return_value={'phase': 'ready', 'message': '已恢复'}) as recovery:
            result = self.namespace['refresh_robot_recovery']()
            recovery.assert_called_once()
        self.assertEqual(result['phase'], 'ready')
        self.assertFalse(self.namespace['robot_init_lock'].locked())

    def test_grasp_and_planning_reject_recovery_without_clearing_plan(self):
        for name in ('execution_lock', 'planning_lock'):
            with self.subTest(lock=name):
                lock = self.namespace[name]
                lock.acquire()
                try:
                    self.assertEqual(self.client.post('/api/robot/recover').status_code, 409)
                    self.assertFalse(self.namespace['robot_init_lock'].locked())
                    self.assertEqual(self.namespace['latest_plan'], {'task_id': 'stale'})
                    self.assertEqual(self.workers, [])
                finally:
                    lock.release()

    def test_robot_and_thread_failures_are_reported_and_release_lock(self):
        self.client.post('/api/robot/recover')
        with patch('robot_recovery.initialize_robot', side_effect=RuntimeError('offline')):
            self.workers.pop()()
        self.assertEqual(self.namespace['robot_recovery_state']['phase'], 'blocked')
        self.assertIn('offline', self.namespace['robot_recovery_state']['message'])
        self.assertFalse(self.namespace['robot_init_lock'].locked())
        with patch.object(self.namespace['threading'], 'Thread', side_effect=RuntimeError('thread error')):
            self.assertEqual(self.client.post('/api/robot/recover').status_code, 500)
        self.assertFalse(self.namespace['robot_init_lock'].locked())


if __name__ == '__main__':
    unittest.main()
