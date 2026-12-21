"""Execute Fusion candidates using the current field motion parameters.

执行已验证的融合抓取与放置路线。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import lebai_sdk

from background_model import file_sha256
from background_model import BackgroundModel
from task_snapshot import load_task_snapshot
from fusion_flow import MissedGraspError

ROOT = Path(__file__).resolve().parent
POSE_KEYS = ('x', 'y', 'z', 'rx', 'ry', 'rz')
ROBOT_IP = json.loads((Path(__file__).resolve().parent / 'config.json').read_text(
    encoding='utf-8'))['robot']['ip']
acc_speed = 8
v_speed = 1.0
move_t = 0
move_r = 0
PHOTO_POS = {"x": 0.121, "y": -0.320, "z": 0.508, "rx": -3.14, "ry": 0.0, "rz": -3.14}
PUT_POS = {"x": 0.680, "y": -0.130, "z": 0.169, "rx": -3.14, "ry": 0.0, "rz": -3.14}
# PCA residual is only a rough quality floor. Collision is evaluated against
# CAD-derived open-gripper boxes at sampled approach poses in the planner.
SIXDOF_MAX_PLANE_RMS_M = 0.005
SIXDOF_MIN_SUPPORT_POINTS = 80
SIXDOF_APPROACH_ACC = 2.5
SIXDOF_APPROACH_SPEED = 0.5
SIXDOF_DESCEND_ACC = 1.2
SIXDOF_DESCEND_SPEED = 0.12
SIXDOF_RETREAT_ACC = 2.5
SIXDOF_RETREAT_SPEED = 0.5


def select_sixdof_posture(candidate: dict, ik: dict) -> dict | None:
    """Select the best frame-matched PCA posture with solved waypoint IK."""
    solved = {row['posture_id'] for row in ik.get('tilted_postures', [])
              if row.get('sequence_status') == 'ALL_WAYPOINTS_IK_SOLVED'}
    options = []
    for posture in candidate.get('tilted_postures', []):
        if (posture['posture_id'] in solved and
                posture.get('plane_rms_m', math.inf) <= SIXDOF_MAX_PLANE_RMS_M and
                posture.get('support_points', 0) >= SIXDOF_MIN_SUPPORT_POINTS and
                posture.get('collision_evidence', {}).get('status') == 'CLEAR'):
            options.append(posture)
    return max(options, key=lambda row: row['grasp_quality_score']) if options else None


def select_sixdof_route(candidate: dict, ik: dict) -> tuple[str | None, dict | None]:
    """Prefer a feasible PCA pose, then use the independently checked vertical route."""
    selected = select_sixdof_posture(candidate, ik)
    if selected is not None:
        return 'PCA', selected
    if (ik.get('sequence_status') == 'ALL_WAYPOINTS_IK_SOLVED' and
            candidate['pose_sequence'].get('descend_clearance_ok') and
            candidate.get('vertical_collision_evidence', {}).get('status') == 'CLEAR'):
        return 'VERTICAL_FALLBACK', candidate['pose_sequence']
    return None, None


def near_pose(actual: dict, expected: dict, translation=0.005, rotation=0.03) -> bool:
    if max(abs(float(actual[k]) - float(expected[k])) for k in ('x', 'y', 'z')) > translation:
        return False
    return all(abs((float(actual[k]) - float(expected[k]) + math.pi) % (2 * math.pi) - math.pi) <= rotation
               for k in ('rx', 'ry', 'rz'))


def current_pose(robot) -> dict:
    pose = robot.get_kin_data()['actual_tcp_pose']
    return {key: float(pose[key]) for key in POSE_KEYS}


def require_idle_at(robot, pose: dict) -> None:
    state = robot.get_robot_state()
    actual = current_pose(robot)
    if state != 'IDLE' or not near_pose(actual, pose):
        raise RuntimeError(f'机器人不在要求的静止位姿: state={state}, actual={actual}, target={pose}')


def start_and_confirm(robot, timeout_s: float = 20.0) -> None:
    """Start the arm and wait until the SDK confirms an enabled idle state.

    调用 start_sys 上电使能，并轮询状态直至确认进入 IDLE。
    """
    robot.start_sys()
    deadline = time.monotonic() + timeout_s
    transient_states = {'BOOTING', 'STARTING', 'ROBOT_ON', 'ROBOT_OFF'}
    while True:
        state = str(robot.get_robot_state())
        reason = str(robot.get_estop_reason())
        if state == 'IDLE' and reason == 'NONE':
            return
        if state not in transient_states:
            raise RuntimeError(f'start_sys 后状态为 {state}，急停原因为 {reason}')
        if time.monotonic() >= deadline:
            raise TimeoutError(f'等待上电使能超时：状态 {state}，急停原因为 {reason}')
        time.sleep(0.25)


def ensure_photo_pose(robot) -> None:
    """Correct only a small residual photo-pose error before taking a snapshot."""
    state = robot.get_robot_state()
    actual = current_pose(robot)
    if state != 'IDLE':
        raise RuntimeError(f'机械臂未静止，无法拍照: state={state}')
    if near_pose(actual, PHOTO_POS):
        return
    if not near_pose(actual, PHOTO_POS, translation=0.02, rotation=0.07):
        raise RuntimeError('机械臂距离拍照位超过 20 mm 或 0.07 rad，请先按现场流程归位')
    move(robot, PHOTO_POS, 'correct_photo_pose', {'steps': []})
    require_idle_at(robot, PHOTO_POS)


def load_candidate(task_id: str, instance_id: str, recognition: str,
                   allow_aged_snapshot: bool = False) -> tuple[dict, dict]:
    task_path = ROOT / 'tasks' / task_id / 'task.json'
    task, _, _ = load_task_snapshot(task_path)
    if task['algorithm_mode'] != 'Fusion' or task['recognition_mode'] != recognition:
        raise ValueError('任务模式不匹配')
    grasp_mode = task.get('grasp_mode', 'Vertical')
    if grasp_mode not in ('Vertical', 'SixDof'):
        raise ValueError('未知抓取姿态模式')
    age = datetime.now(timezone.utc) - datetime.fromisoformat(task['created_at_utc'])
    if age.total_seconds() > 300 and not allow_aged_snapshot:
        raise ValueError('任务快照超过 5 分钟，请重新拍照分析')
    background = BackgroundModel.load(ROOT / 'background_models' / f"{task['background_version']}.json")
    if background.metadata['status'] != 'valid' or background.metadata['data_sha256'] != task['background_data_sha256']:
        raise ValueError('任务绑定的空桌面模型已失效')
    reconstruction = task_path.parent / 'analysis' / 'reconstruction'
    candidate_path = reconstruction / 'grasp_hypotheses.json'
    reach_path = reconstruction / 'reachability.json'
    fusion_path = task_path.parent / 'analysis' / 'fusion' / 'instances.json'
    candidates = json.loads(candidate_path.read_text(encoding='utf-8'))
    reach = json.loads(reach_path.read_text(encoding='utf-8'))
    fusion = json.loads(fusion_path.read_text(encoding='utf-8'))
    if any(source['task_id'] != task_id for source in (task, candidates, reach, fusion)):
        raise ValueError('融合、抓取或 IK 结果的 Task ID 不一致')
    if candidates['detect_py_sha256'] != file_sha256(ROOT / 'detect.py'):
        raise ValueError('detect.py 已变化，请重新分析')
    if candidates['run_py_sha256'] != file_sha256(ROOT / 'Run.py'):
        raise ValueError('Run.py 已变化，请重新分析')
    if (candidates.get('planner_py_sha256') != file_sha256(ROOT / 'propose_grasps.py') or
            candidates.get('grasp_point_py_sha256') != file_sha256(ROOT / 'grasp_point.py') or
            candidates.get('posture_candidates_py_sha256') != file_sha256(ROOT / 'posture_candidates.py') or
            candidates.get('gripper_collision_py_sha256') != file_sha256(ROOT / 'gripper_collision.py')):
        raise ValueError('抓取点规划代码已变化，请重新分析')
    if candidates['fusion_sha256'] != file_sha256(fusion_path):
        raise ValueError('融合实例已变化，请重新分析')
    masks_path = task_path.parent / 'analysis' / 'fusion' / 'instance_masks.npz'
    if candidates['masks_sha256'] != file_sha256(masks_path):
        raise ValueError('融合掩码已变化，请重新分析')
    support_path = task_path.parent / 'analysis' / 'fusion' / 'grasp_support_masks.npz'
    if candidates.get('support_masks_sha256') != file_sha256(support_path):
        raise ValueError('抓取深度支撑区域已变化，请重新分析')
    for key in ('snapshot_id', 'rgb_sha256', 'depth_sha256'):
        if candidates[key] != task[key] or fusion[key] != task[key]:
            raise ValueError(f'融合或抓取候选的冻结快照不一致：{key}')
    if reach['candidate_file_sha256'] != file_sha256(candidate_path):
        raise ValueError('IK 与候选姿态不匹配')
    instance = next((row for row in fusion['instances'] if row['instance_id'] == instance_id), None)
    candidate = next((row for row in candidates['candidates'] if row['instance_id'] == instance_id), None)
    ik = next((row for row in reach['candidates'] if row['instance_id'] == instance_id), None)
    if instance is None or instance['status'] != 'PASS' or candidate is None or ik is None:
        raise ValueError('选中实例不是可规划的 Fusion PASS 候选')
    if grasp_mode == 'Vertical' and ik['sequence_status'] != 'ALL_WAYPOINTS_IK_SOLVED':
        raise ValueError('候选的抓取路点未全部通过 IK')
    if not candidate['pose_sequence'].get('descend_clearance_ok'):
        raise ValueError('下降 TCP 距桌面净空不足 6 mm，浅物体需现场验证抓取高度')
    if grasp_mode == 'SixDof':
        route_kind, selected = select_sixdof_route(candidate, ik)
        if selected is None:
            raise ValueError('PCA 和垂直回退均未通过碰撞、净空与 IK 检查')
        sequence = candidate['pose_sequence']
        if (sequence['descend_tcp_height_above_table_m'] < sequence['minimum_descend_clearance_m'] - 1e-6 or
                sequence.get('surface_insertion_margin_m') is None or
                sequence['surface_insertion_margin_m'] <= 0):
            raise ValueError('PCA 下降位桌面净空或表面插入余量不足')
        candidate['selected_posture'] = selected
        candidate['selected_route_kind'] = route_kind
        candidate['ik_configured_tcp'] = reach['configured_tcp']
    return task, candidate


def move(robot, pose: dict, name: str, record: dict,
         acceleration: float = acc_speed, speed: float = v_speed) -> None:
    move_id = robot.movel(pose, acceleration, speed, move_t, move_r)
    robot.wait_move(move_id)
    deadline = time.monotonic() + 2.0
    while True:
        state = robot.get_robot_state()
        actual = current_pose(robot)
        if state == 'IDLE' and near_pose(actual, pose):
            break
        if time.monotonic() >= deadline or state not in ('IDLE', 'MOVING'):
            break
        time.sleep(0.1)
    record['steps'].append({'step': name, 'motion_id': move_id, 'target': pose,
                            'acceleration': acceleration, 'speed': speed,
                            'actual': actual, 'robot_state': state})
    print(f'{name}: {state}, TCP={actual}', flush=True)
    if state != 'IDLE' or not near_pose(actual, pose):
        raise RuntimeError(f'{name} 未到位；停止当前周期')


def claw(robot, force: int, amplitude: int, name: str, record: dict) -> dict:
    robot.set_claw(force, amplitude)
    time.sleep(0.5)
    state = robot.get_claw()
    record['steps'].append({'step': name, 'command': {'force': force, 'amplitude': amplitude},
                            'claw_state': state})
    print(f'{name}: {state}', flush=True)
    return state


def preflight_route(robot, sequence: dict) -> list[dict]:
    route = [sequence['approach_pose'], sequence['descend_pose'],
             PHOTO_POS, PUT_POS, PHOTO_POS]
    kin = robot.get_kin_data()
    refer = [float(value) for value in kin['actual_joint_pose']]
    previous = {key: float(kin['actual_tcp_pose'][key]) for key in POSE_KEYS}
    results = []
    for index, pose in enumerate(route):
        distance = math.dist([previous[key] for key in ('x', 'y', 'z')],
                             [pose[key] for key in ('x', 'y', 'z')])
        turns = {key: (pose[key] - previous[key] + math.pi) % (2 * math.pi) - math.pi
                 for key in ('rx', 'ry', 'rz')}
        samples = max(1, math.ceil(distance / 0.025),
                      math.ceil(max(abs(value) for value in turns.values()) / 0.1))
        for step in range(1, samples + 1):
            fraction = step / samples
            waypoint = {key: previous[key] + (pose[key] - previous[key]) * fraction
                        for key in ('x', 'y', 'z')}
            waypoint.update({key: previous[key] + turns[key] * fraction for key in turns})
            joints = [float(value) for value in robot.kinematics_inverse(waypoint, refer)]
            if len(joints) != 6 or not all(math.isfinite(value) for value in joints):
                raise RuntimeError(f'抓放路径第 {index + 1} 段 {step}/{samples} 的 IK 无效')
            refer = joints
        results.append({'segment': index + 1, 'target': pose, 'samples': samples,
                        'end_joint_pose_rad': refer})
        previous = pose
    return results


def execute_cycle(robot, task_id: str, instance_id: str, recognition: str,
                  allow_aged_snapshot: bool = False) -> None:
    task, candidate = load_candidate(task_id, instance_id, recognition, allow_aged_snapshot)
    require_idle_at(robot, PHOTO_POS)
    require_idle_at(robot, task['observation_pose_after'])
    requested_sixdof = task.get('grasp_mode', 'Vertical') == 'SixDof'
    route_kind = candidate['selected_route_kind'] if requested_sixdof else 'VERTICAL'
    sixdof_motion = route_kind == 'PCA'
    selected = candidate['selected_posture'] if requested_sixdof else None
    sequence = ({'approach_pose': selected['approach_pose'], 'descend_pose': selected['descend_pose']}
                if requested_sixdof else candidate['pose_sequence'])
    if requested_sixdof and robot.get_tcp() != candidate['ik_configured_tcp']:
        raise RuntimeError('机器人 TCP 与规划时的 IK 配置不一致')
    record = {'task_id': task_id, 'instance_id': instance_id, 'recognition': recognition,
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'motion_parameters': {'acc_speed': acc_speed, 'v_speed': v_speed,
                                    'move_t': move_t, 'move_r': move_r,
                                    'sixdof_approach': [SIXDOF_APPROACH_ACC, SIXDOF_APPROACH_SPEED],
                                    'sixdof_descend': [SIXDOF_DESCEND_ACC, SIXDOF_DESCEND_SPEED],
                                    'sixdof_retreat': [SIXDOF_RETREAT_ACC, SIXDOF_RETREAT_SPEED]},
              'grasp_mode': task.get('grasp_mode', 'Vertical'),
              'executed_route_kind': route_kind,
              'posture_id': selected['posture_id'] if route_kind == 'PCA' else None,
              'route': sequence,
              'steps': [], 'outcome': 'RUNNING', 'training_label': 'UNVERIFIED'}
    result_path = ROOT / 'tasks' / task_id / 'execution' / f'fusion_cycle_{instance_id}.json'
    result_path.parent.mkdir(exist_ok=True)
    if result_path.exists():
        raise FileExistsError(f'此任务实例已有执行记录: {result_path}')
    try:
        record['full_route_ik'] = preflight_route(robot, sequence)
        claw(robot, 10, 100, 'open_before', record)
        move(robot, sequence['approach_pose'], 'approach_pose', record,
             SIXDOF_APPROACH_ACC if sixdof_motion else acc_speed,
             SIXDOF_APPROACH_SPEED if sixdof_motion else v_speed)
        claw(robot, 25, 100, 'open_at_approach', record)
        move(robot, sequence['descend_pose'], 'descend_pose', record,
             SIXDOF_DESCEND_ACC if sixdof_motion else acc_speed,
             SIXDOF_DESCEND_SPEED if sixdof_motion else v_speed)
        closed = claw(robot, 10, 0, 'close', record)
        record['close_amplitude'] = float(closed.get('amplitude', 0))
        move(robot, PHOTO_POS, 'photo_after_grasp', record,
             SIXDOF_RETREAT_ACC if sixdof_motion else acc_speed,
             SIXDOF_RETREAT_SPEED if sixdof_motion else v_speed)
        if float(closed.get('amplitude', 0)) <= 0 or float(robot.get_claw().get('amplitude', 0)) <= 0:
            opened = claw(robot, 10, 100, 'open_after_miss', record)
            for _ in range(20):
                if float(opened.get('amplitude', 0)) >= 90:
                    break
                time.sleep(0.2)
                opened = robot.get_claw()
            record['steps'][-1]['claw_state'] = opened
            if float(opened.get('amplitude', 0)) < 90:
                raise RuntimeError('漏抓后夹爪未张开，停止自动重试')
            raise MissedGraspError('夹爪完全闭合，本次未确认夹住物体')
        move(robot, PUT_POS, 'put_pose', record)
        claw(robot, 30, 100, 'release', record)
        move(robot, PHOTO_POS, 'photo_after_put', record)
        record['outcome'] = 'COMPLETED'
        record['training_label'] = 'UNVERIFIED_COMPLETION'
    except MissedGraspError as exc:
        record['outcome'] = 'MISSED'
        record['training_label'] = 'EMPTY_GRIPPER'
        record['error'] = f'{type(exc).__name__}: {exc}'
        raise
    except Exception as exc:
        record['outcome'] = 'ABORTED'
        record['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        record['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'执行记录: {result_path}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Fusion Single / All 抓放执行')
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--recognition', choices=('Single', 'All'), required=True)
    parser.add_argument('--instance-id', required=True)
    args = parser.parse_args()
    lebai_sdk.init()
    robot = lebai_sdk.connect(ROBOT_IP, False)
    if not robot.is_connected():
        raise ConnectionError(f'机械臂连接失败: {ROBOT_IP}')
    # Start and verify before reading TCP/pose.
    # 先上电使能并确认状态，再读取 TCP/位姿。
    start_and_confirm(robot)
    require_idle_at(robot, PHOTO_POS)
    execute_cycle(robot, args.task_id, args.instance_id, args.recognition)


if __name__ == '__main__':
    main()
