"""Guarded robot initialization after service start or emergency-stop release.

服务启动或硬件急停释放后，安全上电并初始化机械臂。
"""

from __future__ import annotations

import math

from Run import (PHOTO_POS, current_pose, move, near_pose, require_idle_at,
                 start_and_confirm)


# Report whether the current TCP is inside the former near-photo diagnostic corridor.
# 记录 TCP 是否位于拍照位附近，供状态诊断使用。
RECOVERY_NEAR_TRANSLATION_M = 0.05
RECOVERY_NEAR_VERTICAL_M = 0.02
RECOVERY_NEAR_ROTATION_RAD = 0.07


# Recovery moves stay deliberately slow, but faster than the first field value.
# 回位动作仍保持低速，但比最初现场值略快。
RECOVERY_ACCELERATION = 0.5
RECOVERY_SPEED = 0.1


def inspect_robot(robot) -> dict:
    state = str(robot.get_robot_state())
    reason = str(robot.get_estop_reason())
    pose = current_pose(robot)
    claw_amplitude = None
    claw_error = None
    try:
        claw = robot.get_claw()
        if isinstance(claw, dict) and claw.get("amplitude") is not None:
            claw_amplitude = float(claw["amplitude"])
    except Exception as exc:
        claw_error = f"{type(exc).__name__}: {exc}"
    errors_m = {key: float(pose[key] - PHOTO_POS[key]) for key in ("x", "y", "z")}
    high_photo_corridor = (near_pose(pose, PHOTO_POS,
                                    RECOVERY_NEAR_TRANSLATION_M,
                                    RECOVERY_NEAR_ROTATION_RAD)
                           and abs(errors_m["z"]) <= RECOVERY_NEAR_VERTICAL_M)
    return {"state": state, "estop_reason": reason, "tcp_pose": pose,
            "claw_amplitude": claw_amplitude, "claw_error": claw_error,
            "at_photo_pose": near_pose(pose, PHOTO_POS),
            "near_photo_pose": high_photo_corridor,
            "photo_translation_error_m": errors_m}


def verify_ready(robot) -> dict:
    """Read state and TCP only; never powers on, commands the claw or moves.

    后台巡检用：已就绪时只读检查，避免每 5 秒重复 start_sys 和夹爪指令。
    """
    state = str(robot.get_robot_state())
    reason = str(robot.get_estop_reason())
    if state != "IDLE" or reason != "NONE":
        return {"ready": False, "state": state, "estop_reason": reason}
    pose = current_pose(robot)
    return {"ready": near_pose(pose, PHOTO_POS), "state": state,
            "estop_reason": reason, "tcp_pose": pose}


def recovery_waypoints(actual_pose: dict) -> list[dict]:
    """Lift vertically, align above the photo pose, then return and descend.

    急停恢复先沿基座 Z 轴抬到拍照高度，再高位对齐并回拍照点。
    """
    safe_z = max(float(actual_pose["z"]), float(PHOTO_POS["z"]))
    lift = dict(actual_pose, z=safe_z)
    align = dict(lift, rx=PHOTO_POS["rx"], ry=PHOTO_POS["ry"], rz=PHOTO_POS["rz"])
    traverse = dict(PHOTO_POS, z=safe_z)
    return [lift, align, traverse, dict(PHOTO_POS)]


def check_photo_return_ik(robot, actual_pose: dict, waypoints: list[dict]) -> int:
    """Check each recovery segment before commanding any motion.

    沿抬升、姿态对齐和高位回程的各段路径采样逆解，不驱动机械臂。
    """
    kin = robot.get_kin_data()
    reference = [float(value) for value in kin["actual_joint_pose"]]
    previous = dict(actual_pose)
    total_samples = 0
    for segment, target in enumerate(waypoints, start=1):
        distance = math.dist([previous[key] for key in ("x", "y", "z")],
                             [target[key] for key in ("x", "y", "z")])
        turns = {key: (target[key] - previous[key] + math.pi) % (2 * math.pi) - math.pi
                 for key in ("rx", "ry", "rz")}
        samples = max(1, math.ceil(distance / 0.015),
                      math.ceil(max(abs(value) for value in turns.values()) / 0.05))
        if near_pose(previous, target, translation=0.002, rotation=0.01):
            previous = target
            continue
        for step in range(1, samples + 1):
            fraction = step / samples
            waypoint = {key: previous[key] + fraction * (target[key] - previous[key])
                        for key in ("x", "y", "z")}
            waypoint.update({key: previous[key] + fraction * turns[key] for key in turns})
            try:
                reference = [float(value) for value in robot.kinematics_inverse(waypoint, reference)]
                if len(reference) != 6 or not all(math.isfinite(value) for value in reference):
                    raise ValueError("关节逆解不是 6 个有限数值")
            except Exception as exc:
                raise RuntimeError(
                    f"回拍照位第 {segment} 段、第 {step}/{samples} 个采样点逆解失败：{exc}") from exc
        total_samples += samples
        previous = target
    return total_samples


def plan_photo_return(robot, actual_pose: dict) -> tuple[list[dict], dict]:
    """Try the lift route, then a combined return from near photo height.

    优先抬升回程；已在拍照高度附近时，若伸展姿态无法原地抬升或旋转，
    尝试同时收回与调整姿态。每条路线均先完整检查 IK，再允许执行。
    """
    routes = [("lift_align_return", recovery_waypoints(actual_pose))]
    if float(actual_pose["z"]) >= float(PHOTO_POS["z"]) - RECOVERY_NEAR_VERTICAL_M:
        routes.append(("combined_high_return", [dict(PHOTO_POS)]))
    failures = []
    for name, waypoints in routes:
        try:
            samples = check_photo_return_ik(robot, actual_pose, waypoints)
            return waypoints, {"return_route": name, "return_ik_samples": samples,
                               "return_route_failures": failures}
        except Exception as exc:
            failures.append({"route": name, "error": str(exc)})
    raise RuntimeError("回拍照位路线均不可达：" + "；".join(
        f"{item['route']}：{item['error']}" for item in failures))


def initialize_robot(robot) -> dict:
    """Power and enable first, then inspect claw and pose before any motion.

    After the arm is enabled, automatically return from its current pose to
    PHOTO_POS. Recovery preserves the current gripper state so an object held
    during an interrupted grasp is not deliberately released.

    上电使能后自动回拍照位；先垂直抬升，再在高位回程，保留急停前夹爪状态。
    """
    state = str(robot.get_robot_state())
    reason = str(robot.get_estop_reason())
    before = {"state": state, "estop_reason": reason}
    status = {"phase": "blocked", "message": "", "before": before}
    if state in ("MOVING", "PAUSED", "TEACHING", "BOOTING", "STARTING", "STOPPING"):
        status["message"] = f"机器人状态 {state}；等待静止，暂不恢复"
        return status
    if state not in ("IDLE", "STOP", "ESTOP", "ROBOT_ON", "ROBOT_OFF"):
        status["message"] = f"机器人状态 {state} 不允许自动初始化"
        return status

    start_succeeded = False
    try:
        # Match v1's startup behavior: always issue start_sys for a stable,
        # startable state. The SDK treats IDLE as an already-started no-op.
        # Do this before get_kin_data()/get_claw(), which can fail before the
        # robot and gripper are initialized after an emergency stop.
        # 对齐 v1 的初始化：静止可启动状态下始终调用 start_sys；IDLE 时 SDK 会无操作返回。
        # 必须先启动再读 TCP/夹爪，避免急停后 ClawUninit 阻断上电。
        start_and_confirm(robot)
        start_succeeded = True

        # Read the current pose and claw only after startup, then return from
        # the interruption point instead of blocking outside the photo area.
        # 启动后再读位姿和夹爪；不因急停发生在抓取低位而停在原地。
        after_start = inspect_robot(robot)
        status["after_start"] = after_start
        if not after_start["at_photo_pose"]:
            waypoints, route_evidence = plan_photo_return(robot, after_start["tcp_pose"])
            status.update(route_evidence)
            record = {"steps": []}
            previous = after_start["tcp_pose"]
            for index, target in enumerate(waypoints, start=1):
                if not near_pose(previous, target, translation=0.002, rotation=0.01):
                    move(robot, target, f"recovery_waypoint_{index}", record,
                         acceleration=RECOVERY_ACCELERATION, speed=RECOVERY_SPEED)
                previous = target
        require_idle_at(robot, PHOTO_POS)
        claw_may_hold_object = (after_start["claw_amplitude"] is not None
                                and after_start["claw_amplitude"] < 90)
        interrupted = (state in ("STOP", "ESTOP", "ROBOT_OFF", "ROBOT_ON")
                       or reason != "NONE" or not after_start["at_photo_pose"]
                       or claw_may_hold_object)
        if (not interrupted and after_start["claw_amplitude"] is not None
                and after_start["claw_amplitude"] < 98):
            robot.set_claw(10, 99)
        after = inspect_robot(robot)
        if (after["state"] != "IDLE" or after["estop_reason"] != "NONE"
                or not after["at_photo_pose"]):
            raise RuntimeError(f"初始化后状态未确认：{after}")
        if (not interrupted and after["claw_amplitude"] is not None
                and after["claw_amplitude"] < 90):
            raise RuntimeError(f"初始化后夹爪未确认张开：{after['claw_amplitude']:.0f}")
        if interrupted:
            message = "机械臂已恢复并回到拍照位；已保留回位前夹爪状态"
        elif after["claw_amplitude"] is None:
            message = "机械臂已回到拍照位，但夹爪状态暂不可读"
        else:
            message = "机械臂已启动，夹爪张开并到达拍照位"
        return {"phase": "ready", "message": message,
                "before": before, "after": after,
                "return_ik_samples": status.get("return_ik_samples", 0),
                "return_route": status.get("return_route", "already_at_photo"),
                "return_route_failures": status.get("return_route_failures", [])}
    except Exception as exc:
        if not start_succeeded and (reason == "HARD_ESTOP" or "1011" in str(exc)):
            status["message"] = ("上电使能未完成：控制器仍检测到硬件急停，或拒绝了启动；"
                                 f"请释放急停按钮后等待自动重试。{type(exc).__name__}: {exc}")
        elif not start_succeeded:
            status["message"] = (f"start_sys 上电使能未确认（启动前状态 {state}，原因 {reason}）："
                                 f"{type(exc).__name__}: {exc}")
        else:
            status["message"] = f"初始化未完成：{type(exc).__name__}: {exc}"
        return status
