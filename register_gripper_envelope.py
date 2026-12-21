"""Conservative partial CAD/TCP registration; never produces an executable pose.

配准由 CAD 提取的 LMG-90 夹爪包络。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from background_model import file_sha256


def inner_tip_pair(solids: list[list[float]]) -> tuple[list[float], list[float]]:
    """Find the symmetric, narrow inner finger liners in this LMG-90 STEP."""
    liners = [box for box in solids if box[2] < -120 and box[5] > -85
              and 0.5 < box[3] - box[0] < 3
              and 35 < box[5] - box[2] < 50
              and 10 < box[4] - box[1] < 16]
    left = [box for box in liners if box[3] < 0]
    right = [box for box in liners if box[0] > 0]
    if len(left) != 1 or len(right) != 1:
        raise ValueError("无法唯一识别两侧内指面")
    return left[0], right[0]


def register(audit_path: Path, output_path: Path) -> Path:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    left, right = inner_tip_pair(audit["solid_bbox_xyz_minmax_mm"])
    assembly = audit["assembly_bbox_xyz_minmax_mm"]
    gap = right[0] - left[3]
    contact_z = [max(left[2], right[2]), min(left[5], right[5])]
    if gap <= 0 or contact_z[0] >= contact_z[1]:
        raise ValueError("接触带几何无效")
    radial_max = math.hypot(max(abs(assembly[0]), abs(assembly[3])),
                            max(abs(assembly[1]), abs(assembly[4])))
    # Approximate the user's clamping-center TCP as the midpoint of the
    # symmetric inner-liner contact band. CAD -Z points toward finger tips.
    contact_center_z = sum(contact_z) / 2
    axial = [contact_center_z - assembly[5], contact_center_z - assembly[2]]
    result = {
        "schema_version": 1,
        "cad_audit_sha256": file_sha256(audit_path),
        "cad_source_sha256": audit["source_sha256"],
        "tcp_origin_definition": "操作者确认：两指夹持中心",
        "cad_inner_liner_gap_this_pose_mm": gap,
        "cad_inner_liner_contact_z_band_mm": contact_z,
        "cad_contact_center_estimate_xyz_mm": [0.0, 0.0, contact_center_z],
        "cad_contact_band_half_length_mm": (contact_z[1] - contact_z[0]) / 2,
        "axis_assumption": "以两侧内指面的轴向中点近似夹持中心 TCP；CAD -Z 指向指尖。绕此轴的方向尚未配准。",
        "conservative_static_envelope_about_tcp": {
            "radial_max_mm": radial_max,
            "axial_minmax_mm": axial,
            "meaning": "将静态 STEP 按夹持中心近似配准后的包围圆柱；不含相机、支架或全行程扫掠。",
        },
        "registration_status": "PARTIAL_CONSERVATIVE_ONLY",
        "execution_allowed": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从静态 STEP 推导相对夹持中心的保守包络")
    parser.add_argument("audit_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    print(register(args.audit_json, args.output_json))
