"""Read-only Lebai IK checks for offline grasp candidates. Never issues motion commands.

检查候选抓取路线的机械臂逆解。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import lebai_sdk

from background_model import file_sha256


ROOT = Path(__file__).resolve().parent
POSE_KEYS = ("x", "y", "z", "rx", "ry", "rz")
SEQUENCE_KEYS = ("approach_pose", "descend_pose")


def clean_joint_pose(value) -> list[float]:
    joints = [float(item) for item in value]
    if len(joints) != 6:
        raise ValueError(f"逆解返回关节数不是 6：{len(joints)}")
    return joints


def check(candidate_path: Path, output_path: Path, robot=None,
          include_tilted: bool = True) -> Path:
    """Solve read-only IK; skip 6DoF postures for the vertical route.

    只读逆解；垂直抓取不需要倾斜姿态时可跳过，避免多余 SDK 往返。
    """
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidates["detect_py_sha256"] != file_sha256(ROOT / "detect.py"):
        raise ValueError("候选姿态与当前 detect.py 不一致")
    if candidates["run_py_sha256"] != file_sha256(ROOT / "Run.py"):
        raise ValueError("候选姿态与当前 Run.py 不一致")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    robot_ip = config["robot"]["ip"]

    # connect() establishes an SDK session. This script deliberately calls only
    # state/TCP reads and kinematics methods; it never calls start_sys or motion.
    if robot is None:
        lebai_sdk.init()
        robot = lebai_sdk.connect(robot_ip, False)
    if not robot.is_connected():
        raise ConnectionError(f"无法连接机械臂 {robot_ip}")
    robot_state = robot.get_robot_state()
    kin_data = robot.get_kin_data()
    if not isinstance(kin_data, dict):
        raise TypeError("get_kin_data 未返回字典")
    current_joints = clean_joint_pose(kin_data["actual_joint_pose"])
    current_tcp = kin_data.get("actual_tcp_pose")
    configured_tcp = robot.get_tcp()

    def solve_sequence(sequence):
        reference = current_joints.copy()
        pose_results = []
        for pose_name in SEQUENCE_KEYS:
            pose = sequence[pose_name]
            cartesian = {key: float(pose[key]) for key in POSE_KEYS}
            result = {"pose_name": pose_name, "cartesian_pose": cartesian}
            try:
                joints = clean_joint_pose(robot.kinematics_inverse(cartesian, reference))
                result["ik_status"] = "SOLVED"
                result["joint_pose_rad"] = joints
                try:
                    result["manipulability"] = float(robot.measure_manipulation(joints))
                except Exception as error:
                    result["manipulability_error"] = str(error)
                reference = joints
            except Exception as error:
                result["ik_status"] = "FAILED"
                result["error"] = str(error)
            pose_results.append(result)
        return pose_results

    output_candidates = []
    for candidate in candidates["candidates"]:
        pose_results = solve_sequence(candidate["pose_sequence"])
        solved = all(item["ik_status"] == "SOLVED" for item in pose_results)
        tilted_results = []
        if include_tilted:
            for posture in candidate.get("tilted_postures", []):
                results = solve_sequence(posture)
                tilted_results.append({
                    "posture_id": posture["posture_id"],
                    "source": posture["source"],
                    "normal_tilt_degrees": posture["normal_tilt_degrees"],
                    "geometry_score": posture["geometry_score"],
                    "sequence_status": ("ALL_WAYPOINTS_IK_SOLVED" if all(
                        item["ik_status"] == "SOLVED" for item in results) else "IK_FAILED"),
                    "execution_allowed": False,
                    "poses": results,
                })
        tilted_results.sort(key=lambda row: (
            row["sequence_status"] == "ALL_WAYPOINTS_IK_SOLVED", row["geometry_score"]), reverse=True)
        output_candidates.append({
            "instance_id": candidate["instance_id"],
            "sequence_status": "ALL_WAYPOINTS_IK_SOLVED" if solved else "IK_FAILED",
            "execution_allowed": False,
            "poses": pose_results,
            "tilted_postures": tilted_results,
        })

    result = {
        "schema_version": 1,
        "task_id": candidates["task_id"],
        "candidate_file_sha256": file_sha256(candidate_path),
        "robot_ip": robot_ip,
        "query_time_utc": datetime.now(timezone.utc).isoformat(),
        "robot_state_read_only": robot_state,
        "current_joint_pose_rad": current_joints,
        "current_tcp_pose": current_tcp,
        "configured_tcp": configured_tcp,
        "ik_reference": "每个候选从本次读取的当前关节角开始；同一候选各路点沿用前一路点逆解作为 refer",
        "method_scope": "Lebai kinematics_inverse + measure_manipulation; no start_sys, movel, movej, claw command, or trajectory execution",
        "candidates": output_candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读检查候选抓取路点的逆解与可操作度")
    parser.add_argument("candidate_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    print(check(args.candidate_json, args.output_json))
