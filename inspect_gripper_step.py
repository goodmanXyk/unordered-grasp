"""Read-only STEP audit of the supplied LMG-90 assembly; no robot connection.

离线检查 LMG-90 STEP 模型尺寸。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from background_model import file_sha256


def bounds(shape) -> list[float]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    return [float(value) for value in box.Get()]


def inspect(step_path: Path, output_path: Path) -> Path:
    reader = STEPControl_Reader()
    if "RetDone" not in str(reader.ReadFile(str(step_path))):
        raise ValueError("STEP 文件读取失败")
    if reader.TransferRoots() < 1:
        raise ValueError("STEP 文件没有可传输的实体")
    shape = reader.OneShape()
    assembly_bounds = bounds(shape)
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(bounds(explorer.Current()))
        explorer.Next()
    if not solids:
        raise ValueError("STEP 文件没有封闭实体")
    audit = {
        "schema_version": 1,
        "source_path": str(step_path.resolve()),
        "source_sha256": file_sha256(step_path),
        "unit": "mm (STEP SI_UNIT(.MILLI.,.METRE.))",
        "assembly_bbox_xyz_minmax_mm": assembly_bounds,
        "assembly_extent_xyz_mm": [assembly_bounds[i + 3] - assembly_bounds[i] for i in range(3)],
        "solid_count": len(solids),
        "solid_bbox_xyz_minmax_mm": solids,
        "pose_scope": "单一静态装配位形；未定义可动夹指的行程和关节运动",
        "registration_scope": "CAD 坐标系尚未配准机器人 TCP；不能用于现场碰撞放行",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="读取 LMG-90 STEP 的尺寸和实体包络")
    parser.add_argument("step", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(inspect(args.step, args.output))
