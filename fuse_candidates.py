"""Deduplicate same-snapshot RGB-D and SAM3 candidates, then gate perception quality.

PASS means eligible for 3-D planning only. No motion or grasp command is issued here.

融合 SAM3 掩码与深度证据，形成物体实例。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from analyze_task import write_png
from background_model import BackgroundModel, roi_mask
from local_depth import local_depth_evidence, mask_center_occupancy, supported_grasp_patch
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent
COLORS = {"PASS": (40, 205, 45), "REVIEW": (0, 170, 255), "REJECT": (40, 40, 220)}
GENERIC_SAM_PROMPTS = frozenset({"object", "objects", "fruit", "fruit in a basket",
                                "objects in a basket", "objects on the green table",
                                "objects on the green background"})


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def rgb_edge_map(color_bgr: np.ndarray) -> np.ndarray:
    """Color edge evidence for choosing among SAM3 masks of one object."""
    lab = cv2.GaussianBlur(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    magnitude_sq = np.zeros(color_bgr.shape[:2], dtype=np.float32)
    for channel in cv2.split(lab):
        dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
        magnitude_sq += dx * dx + dy * dy
    return np.sqrt(magnitude_sq)


def boundary_strength(mask: np.ndarray, edges: np.ndarray) -> float:
    binary = mask.astype(np.uint8)
    boundary = binary - cv2.erode(binary, np.ones((3, 3), dtype=np.uint8))
    return float(np.median(edges[boundary > 0])) if boundary.any() else 0.0


def rgb_local_contrast(mask: np.ndarray, lab_image: np.ndarray) -> float:
    """Median Lab distance from a mask to the surrounding table ring."""
    binary = mask.astype(np.uint8)
    outside = cv2.dilate(binary, np.ones((31, 31), dtype=np.uint8)).astype(bool)
    outside &= ~cv2.dilate(binary, np.ones((5, 5), dtype=np.uint8)).astype(bool)
    if not mask.any() or outside.sum() < 20:
        return 0.0
    return float(np.linalg.norm(np.median(lab_image[mask], axis=0)
                                - np.median(lab_image[outside], axis=0)))


def object_component(mask: np.ndarray, geometry_mask: np.ndarray) -> np.ndarray:
    """Drop detached SAM fragments, keeping the connected region on the depth object."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask
    identity = max(range(1, count), key=lambda index: int(np.logical_and(labels == index, geometry_mask).sum()))
    return labels == identity


def center_support_fraction(mask: np.ndarray, foreground: np.ndarray, radius: int = 3) -> float:
    """Check that the mask's central grasp anchor is on a raised surface."""
    ys, xs = np.where(mask)
    if not len(xs):
        return 0.0
    x, y = int(round(float(xs.mean()))), int(round(float(ys.mean())))
    y0, y1 = max(0, y - radius), min(mask.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(mask.shape[1], x + radius + 1)
    return float(np.logical_and(mask[y0:y1, x0:x1], foreground[y0:y1, x0:x1]).mean())


def attached_shadow_like(mask: np.ndarray, local_surface: np.ndarray,
                         foreground: np.ndarray, instances: list[dict],
                         instance_masks: dict[str, np.ndarray]) -> bool:
    """Flag a table-level SAM region whose few raised pixels leak from a neighbor.

    A shallow standalone object can still pass on strong local depth support. This
    check only applies when an already confirmed object borders the weak region.
    """
    area = int(mask.sum())
    if area == 0 or local_surface.sum() / area >= 0.30 or (mask & foreground).sum() / area >= 0.10:
        return False
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for item in instances:
        if item["status"] != "PASS":
            continue
        neighbor = instance_masks[item["instance_id"]].astype(np.uint8)
        near_neighbor = cv2.dilate(neighbor, kernel).astype(bool) & mask
        if near_neighbor.sum() / area >= 0.05:
            return True
    return False


def split_geometry_on_distinct_sam(components: list[dict], geometry_masks: dict[str, np.ndarray],
                                   detections: list[dict], sam_masks: dict[str, np.ndarray],
                                   foreground: np.ndarray, height_m: np.ndarray,
                                   settings: dict | None = None
                                   ) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Split a depth blob into distinct SAM-supported instances.

    几何连通区域只提供搜索范围；多个具有深度支撑的 SAM 掩码可分别形成实例。
    """
    settings = settings or {}
    min_area = int(settings.get("fusion_multi_split_min_area_px", 500))
    min_score = float(settings.get("fusion_multi_split_min_sam_score", 0.35))
    min_support = float(settings.get("fusion_multi_split_min_height_support_fraction", 0.45))
    duplicate_iou = float(settings.get("fusion_multi_split_duplicate_iou", 0.55))
    containment_iou = float(settings.get("fusion_multi_split_containment_iou", 0.40))
    aggregate_child_coverage = float(settings.get("fusion_multi_split_aggregate_child_coverage", 0.65))
    aggregate_min_children = int(settings.get("fusion_multi_split_aggregate_min_children", 2))
    result = []
    masks = dict(geometry_masks)
    for component in components:
        identity = component["candidate_id"]
        geometry = masks[identity]
        total = int(geometry.sum())
        if component["status"] != "CANDIDATE" or total < 1200:
            result.append(component)
            continue
        choices = []
        for detection in detections:
            source = str(detection.get("source", ""))
            prompt = source.partition(":")[2].strip().lower() if source.startswith("text:") else ""
            # A whole-region box often returns the basket as one mask; text masks are
            # kept for unordered scenes, with generic prompts ranked below class prompts.
            if source.startswith("positive_box"):
                continue
            if float(detection.get("score", 0.0)) < min_score:
                continue
            sam = sam_masks[detection["sam_id"]]
            part = sam & geometry
            area = int(part.sum())
            if area < min_area:
                continue
            support = float(np.logical_and(part, foreground).sum() / area)
            if support < min_support:
                continue
            choices.append({"detection": detection, "mask": part, "area": area,
                            "support": support,
                            "generic_prompt": prompt in GENERIC_SAM_PROMPTS,
                            "quality": float(detection.get("score", 0.0))
                            * (0.75 + 0.25 * support)
                            * (0.60 if prompt in GENERIC_SAM_PROMPTS else 1.0)})
        if len(choices) < 2:
            result.append(component)
            continue

        # Prefer the strongest mask when text prompts return the same object more than once.
        deduplicated = []
        for candidate in sorted(choices, key=lambda item: (item["quality"], item["area"]), reverse=True):
            duplicate = False
            for existing in deduplicated:
                intersection = int(np.logical_and(candidate["mask"], existing["mask"]).sum())
                union = candidate["area"] + existing["area"] - intersection
                smaller = min(candidate["area"], existing["area"])
                larger = max(candidate["area"], existing["area"])
                iou = intersection / union if union else 0.0
                containment = intersection / smaller if smaller else 0.0
                similar_extent = intersection / larger if larger else 0.0
                if iou >= duplicate_iou or (containment >= 0.85 and similar_extent >= containment_iou):
                    duplicate = True
                    break
            if not duplicate:
                deduplicated.append(candidate)

        # Remove a broad mask when it mostly contains several smaller, distinct instances.
        instance_masks = []
        for candidate in deduplicated:
            children = 0
            for other in deduplicated:
                if other is candidate or other["area"] >= candidate["area"] * 0.75:
                    continue
                covered = int(np.logical_and(candidate["mask"], other["mask"]).sum()) / max(1, other["area"])
                if covered >= aggregate_child_coverage:
                    children += 1
            generic_parent = candidate["generic_prompt"] and children >= 1
            if not generic_parent and children < aggregate_min_children:
                instance_masks.append(candidate)

        # Assign every overlapping pixel to one instance, using the best supported mask first.
        assigned = np.zeros(geometry.shape, dtype=bool)
        partitions = []
        for candidate in sorted(instance_masks,
                                 key=lambda item: (item["quality"], item["area"]), reverse=True):
            part = candidate["mask"] & ~assigned
            area = int(part.sum())
            if area < min_area:
                continue
            support = float(np.logical_and(part, foreground).sum() / area)
            if support < min_support:
                continue
            partitions.append((candidate["detection"], part, support))
            assigned |= part

        if len(partitions) < 2:
            result.append(component)
            continue
        for index, (detection, part, support) in enumerate(partitions, 1):
            ys, xs = np.where(part)
            values = height_m[part]
            split_id = f"{identity}.{index}"
            result.append({**component, "candidate_id": split_id,
                           "geometry_ids": [identity], "split_parent": identity,
                           "split_sam_id": detection["sam_id"],
                           "split_mask_support_fraction": round(support, 3),
                           "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                           "area_px": int(part.sum()), "height_median_m": float(np.median(values)),
                           "height_p95_m": float(np.percentile(values, 95)),
                           "source": "SAM3-guided multi-instance split of one RGB-D component"})
            masks[split_id] = part
    return result, masks


def merge_close_geometry_fragments(components: list[dict], geometry_masks: dict[str, np.ndarray],
                                   detections: list[dict], sam_masks: dict[str, np.ndarray],
                                   lab_image: np.ndarray, roi: np.ndarray,
                                   foreground: np.ndarray, height_m: np.ndarray,
                                   settings: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Join two nearby depth fragments only when one strong SAM mask supports both."""
    active = {item["candidate_id"]: dict(item) for item in components}
    masks = dict(geometry_masks)
    radius = settings["fusion_fragment_max_gap_px"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        if detection["score"] < settings["fusion_fragment_min_sam_score"]:
            continue
        sam_mask = sam_masks[detection["sam_id"]] & roi
        sam_area = int(sam_mask.sum())
        if (sam_area == 0 or rgb_local_contrast(sam_mask, lab_image)
                < settings["fusion_visual_review_min_rgb_contrast"]):
            continue
        if np.logical_and(sam_mask, foreground).sum() / sam_area < settings["fusion_min_height_support_fraction"]:
            continue
        matches = [item for item in active.values()
                   if item["area_px"] >= settings["geometry_min_area_px"]
                   and np.logical_and(sam_mask, masks[item["candidate_id"]]).sum() / item["area_px"]
                   >= settings["fusion_fragment_min_coverage"]]
        if len(matches) != 2:
            continue
        first, second = matches
        first_mask, second_mask = masks[first["candidate_id"]], masks[second["candidate_id"]]
        if not np.logical_and(cv2.dilate(first_mask.astype(np.uint8), kernel), second_mask).any():
            continue
        union = np.logical_or(first_mask, second_mask)
        ys, xs = np.where(union)
        width, height = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        long_side, short_side = max(width, height), min(width, height)
        if (long_side < settings["fusion_fragment_min_length_px"]
                or long_side / max(1, short_side) < settings["fusion_fragment_min_aspect_ratio"]
                or sam_area / int(union.sum()) > settings["fusion_max_sam_geometry_area_ratio"]):
            continue
        color_first = np.median(lab_image[first_mask], axis=0)
        color_second = np.median(lab_image[second_mask], axis=0)
        if np.linalg.norm(color_first - color_second) > settings["fusion_fragment_max_lab_distance"]:
            continue
        source_ids = sorted(first.get("geometry_ids", [first["candidate_id"]])
                            + second.get("geometry_ids", [second["candidate_id"]]))
        merged_id = "+".join(source_ids)
        merged_height = height_m[union]
        merged = {"candidate_id": merged_id,
                  "geometry_ids": source_ids,
                  "status": ("CANDIDATE" if int(union.sum()) >= settings["geometry_min_area_px"]
                             and float(np.median(merged_height)) >= settings["geometry_min_median_height_m"]
                             else "REVIEW"),
                  "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                  "area_px": int(union.sum()),
                  "height_median_m": float(np.median(merged_height)),
                  "height_p95_m": float(np.percentile(merged_height, 95)),
                  "source": "RGB-D fragments joined by one SAM3 mask"}
        del active[first["candidate_id"]]
        del active[second["candidate_id"]]
        active[merged_id] = merged
        masks[merged_id] = union
    return list(active.values()), masks


def fuse(task_path: Path, settings: dict) -> Path:
    task, color_bgr, depth_raw = load_task_snapshot(task_path)
    if task["algorithm_mode"] != "Fusion":
        raise ValueError("只有 Fusion 任务可使用跨源融合")
    analysis = task_path.parent / "analysis"
    geometry = json.loads((analysis / "geometry.json").read_text(encoding="utf-8"))
    sam3 = json.loads((analysis / "sam3.json").read_text(encoding="utf-8"))
    for source in (geometry, sam3):
        if source["task_id"] != task["task_id"] or source["rgb_sha256"] != task["rgb_sha256"]:
            raise ValueError("候选结果与冻结的 RGB 快照不一致")
    if geometry["depth_sha256"] != task["depth_sha256"]:
        raise ValueError("几何候选与冻结的深度快照不一致")
    background = BackgroundModel.load(ROOT / "background_models" / f"{task['background_version']}.json")
    if background.metadata["status"] != "valid" or background.metadata["data_sha256"] != task["background_data_sha256"]:
        raise ValueError("背景版本失效或内容变化")
    foreground, height_m = background.foreground(depth_raw, task["depth_scale_m_per_unit"],
                                                 task["camera_intrinsics"], settings["min_foreground_height_m"])
    roi = roi_mask(depth_raw.shape, settings["roi"])
    edges = rgb_edge_map(color_bgr)
    lab_image = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    with np.load(analysis / "geometry_masks.npz", allow_pickle=False) as archive:
        geometry_masks = {item["candidate_id"]: archive[item["candidate_id"]].astype(bool)
                          for item in geometry["components"]}
    with np.load(analysis / "sam3_masks.npz", allow_pickle=False) as archive:
        sam_masks = {item["sam_id"]: archive[item["sam_id"]].astype(bool)
                     for item in sam3["detections"]}
    geometry["components"], geometry_masks = merge_close_geometry_fragments(
        geometry["components"], geometry_masks, sam3["detections"], sam_masks,
        lab_image, roi, foreground, height_m, settings)
    geometry["components"], geometry_masks = split_geometry_on_distinct_sam(
        geometry["components"], geometry_masks, sam3["detections"], sam_masks,
        foreground, height_m, settings)
    split_parents = {item["split_parent"] for item in geometry["components"]
                     if item.get("split_parent")}
    split_children = {parent: [item for item in geometry["components"]
                               if item.get("split_parent") == parent]
                     for parent in split_parents}
    raw_audit = []
    local_evidence = {}
    local_support = {}
    confident_sam_union = np.zeros(depth_raw.shape, dtype=bool)
    for item in sam3["detections"]:
        if item["score"] >= 0.5:
            confident_sam_union |= sam_masks[item["sam_id"]]
    for item in sam3["detections"]:
        identity = item["sam_id"]
        local_evidence[identity], local_support[identity] = local_depth_evidence(
            sam_masks[identity], depth_raw, task["depth_scale_m_per_unit"], background,
            roi, confident_sam_union & ~sam_masks[identity])
    grouped: dict[str, list[tuple[dict, dict]]] = {item["candidate_id"]: []
                                                  for item in geometry["components"]}
    sam_only = []
    for item in sam3["detections"]:
        mask = sam_masks[item["sam_id"]]
        area = max(1, int(mask.sum()))
        roi_fraction = float(np.logical_and(mask, roi).sum() / area)
        depth_valid_fraction = float(np.logical_and(mask, depth_raw > 0).sum() / area)
        height_support_fraction = float(np.logical_and(mask, foreground).sum() / area)
        overlaps = sorted(((candidate["candidate_id"], mask_iou(mask, geometry_masks[candidate["candidate_id"]]))
                           for candidate in geometry["components"]), key=lambda pair: pair[1], reverse=True)
        best_id, best_iou = overlaps[0] if overlaps else (None, 0.0)
        geometry_area = max(1, int(geometry_masks[best_id].sum())) if best_id else 1
        intersection = int(np.logical_and(mask, geometry_masks[best_id]).sum()) if best_id else 0
        geometry_coverage = intersection / geometry_area
        area_ratio = area / geometry_area
        edge_strength = boundary_strength(mask, edges)
        rgb_contrast = rgb_local_contrast(mask & roi, lab_image)
        foreground_pixels = int(np.logical_and(mask, foreground).sum())
        record = {"sam_id": item["sam_id"], "source": item["source"], "score": item["score"],
                  "local_depth": local_evidence[item["sam_id"]],
                  "roi_fraction": round(roi_fraction, 3),
                  "depth_valid_fraction": round(depth_valid_fraction, 3),
                  "height_support_fraction": round(height_support_fraction, 3),
                  "best_geometry_id": best_id, "best_iou": round(best_iou, 3),
                  "geometry_coverage": round(geometry_coverage, 3),
                  "sam_geometry_area_ratio": round(area_ratio, 3),
                  "boundary_strength": round(edge_strength, 1),
                  "rgb_local_contrast": round(rgb_contrast, 1),
                  "foreground_pixels": foreground_pixels}
        best_geometry = next((candidate for candidate in geometry["components"]
                              if candidate["candidate_id"] == best_id), None)
        shallow_visual_match = (best_geometry is not None
                                and best_geometry["area_px"] >= settings["fusion_shallow_min_geometry_area_px"]
                                and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"]
                                and height_support_fraction >= settings["fusion_min_height_support_fraction"]
                                and item["score"] >= settings["fusion_shallow_min_sam_score"])
        local_geometry_match = (best_geometry is not None
                                and geometry_coverage >= settings["fusion_min_geometry_coverage"]
                                and area_ratio <= settings["fusion_complete_mask_max_area_ratio"]
                                and item["score"] >= settings["fusion_visual_review_min_sam_score"]
                                and item["score"] >= 0.6
                                and depth_valid_fraction >= settings["fusion_min_depth_valid_fraction"]
                                and local_evidence[item["sam_id"]] is not None
                                and local_evidence[item["sam_id"]]["support_pixels"] >= 100
                                and local_evidence[item["sam_id"]]["support_fraction"] >= 0.15
                                and local_evidence[item["sam_id"]]["relative_height_median_m"] >= 0.006
                                and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"])
        other_geometry_overlap = max(
            (float(np.logical_and(mask, geometry_masks[other["candidate_id"]]).sum()
                   / max(1, int(geometry_masks[other["candidate_id"]].sum())))
             for other in geometry["components"] if other["candidate_id"] != best_id),
            default=0.0)
        local = local_evidence[item["sam_id"]]
        # Strong RGB boundaries can enclose a much larger object than its
        # visible depth patch. Keep that contour if a coherent patch exists.
        # 完整轮廓可能远大于可测的深度块；强 RGB 边界加连续深度块可共同确认实例。
        coherent_patch_pixels = (int(supported_grasp_patch(mask & roi, local_support[item["sam_id"]]).sum())
                                 if local is not None and item["score"] >= settings["fusion_complete_mask_min_sam_score"]
                                 else 0)
        record["coherent_depth_patch_pixels"] = coherent_patch_pixels
        complete_object_mask = bool(
            best_geometry is not None
            and item["score"] >= settings["fusion_complete_mask_min_sam_score"]
            and roi_fraction >= settings["fusion_min_roi_fraction"]
            and depth_valid_fraction >= settings["fusion_min_depth_valid_fraction"]
            and geometry_coverage >= settings["fusion_complete_mask_min_geometry_coverage"]
            and settings["fusion_complete_mask_min_area_ratio"] <= area_ratio
            and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"]
            and edge_strength >= settings["fusion_complete_mask_min_edge_strength"]
            and foreground_pixels >= settings["fusion_visual_review_min_foreground_pixels"]
            and local is not None
            and local["support_pixels"] >= 100
            and (local["support_fraction"] >= settings["fusion_complete_mask_min_support_fraction"]
                 or coherent_patch_pixels >= 100)
            and local["relative_height_median_m"] >= 0.006
            and other_geometry_overlap <= settings["fusion_max_second_object_overlap_fraction"])
        record["complete_object_mask"] = complete_object_mask
        covered_candidate = (best_geometry is not None
                             and (best_geometry["status"] == "CANDIDATE" or shallow_visual_match
                                  or local_geometry_match)
                             and geometry_coverage >= settings["fusion_min_geometry_coverage"]
                             and (area_ratio <= settings["fusion_max_sam_geometry_area_ratio"]
                                  or local_geometry_match)
                             and (item["score"] >= 0.6 or shallow_visual_match))
        source_parent = item["source"].partition("positive_box:")[2]
        covered_split_children = 0
        broad_container_mask = False
        for parent, children in split_children.items():
            covered = sum(
                int(np.logical_and(mask, geometry_masks[child["candidate_id"]]).sum())
                / max(1, int(geometry_masks[child["candidate_id"]].sum()))
                >= settings.get("fusion_multi_split_parent_child_coverage", 0.45)
                for child in children)
            if covered >= settings.get("fusion_multi_split_aggregate_min_children", 2):
                covered_split_children = covered
            prompt = item["source"].partition(":")[2].strip().lower() if item["source"].startswith("text:") else ""
            box = item.get("bbox_xyxy")
            parent_mask = geometry_masks.get(parent)
            if prompt in GENERIC_SAM_PROMPTS and box and parent_mask is not None:
                x1, y1, x2, y2 = map(float, box[:4])
                child_centers_in_box = sum(
                    x1 <= (child["bbox_xyxy"][0] + child["bbox_xyxy"][2]) / 2 < x2
                    and y1 <= (child["bbox_xyxy"][1] + child["bbox_xyxy"][3]) / 2 < y2
                    for child in children)
                parent_area = max(1, int(parent_mask.sum()))
                parent_overlap = int(np.logical_and(mask, parent_mask).sum()) / parent_area
                broad_container_mask = (child_centers_in_box >= 3
                                        and area / parent_area >= 0.12
                                        and parent_overlap >= 0.10)
            if covered_split_children or broad_container_mask:
                break
        if source_parent in split_parents or covered_split_children or broad_container_mask:
            record.update(disposition="DUPLICATE",
                          reason="SAM3 掩码对应整篮或覆盖多个已拆分实例，作为集合区域记录")
        elif roi_fraction < settings["fusion_min_roi_fraction"]:
            record.update(disposition="REJECT", reason="工作区外或包含夹爪")
        elif best_iou >= settings["fusion_min_match_iou"] or covered_candidate or complete_object_mask:
            record.update(disposition="ASSOCIATED", reason="同一几何候选的 SAM3 结果")
            grouped[best_id].append((item, record))
        elif (height_support_fraction >= settings["fusion_min_sam_only_height_support_fraction"]
              or (item["score"] >= settings["fusion_sam_only_min_score"]
                  and area >= settings["fusion_sam_only_min_area_px"])
              or (item["score"] >= settings["fusion_visual_review_min_sam_score"]
                  and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"]
                  and foreground_pixels >= settings["fusion_visual_review_min_foreground_pixels"]
                  and height_support_fraction >= settings["fusion_visual_review_min_height_support_fraction"]
                  and depth_valid_fraction >= settings["fusion_min_depth_valid_fraction"])
              or (item["score"] >= settings["fusion_visual_review_min_sam_score"]
                  and area >= settings["fusion_sam_only_min_area_px"]
                  and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"]
                  and depth_valid_fraction >= settings["fusion_min_depth_valid_fraction"])
              or (local_evidence[item["sam_id"]] is not None
                  and local_evidence[item["sam_id"]]["support_pixels"] >= 100
                  and item["score"] >= settings["fusion_visual_review_min_sam_score"])):
            reason = ("SAM3 候选有高度证据但没有可靠几何关联"
                      if height_support_fraction >= settings["fusion_min_sam_only_height_support_fraction"]
                      else "SAM3 已分割，但桌面上方几何或抓取点证据不足")
            record.update(disposition="REVIEW", reason=reason)
            sam_only.append(item)
        else:
            record.update(disposition="REJECT", reason="缺少桌面上方几何证据")
        raw_audit.append(record)

    instances = []
    instance_masks = {}
    grasp_support_masks = {}
    selected_sam_ids = set()
    for candidate in geometry["components"]:
        geometry_id = candidate["candidate_id"]
        geometry_mask = geometry_masks[geometry_id]
        associated = grouped[geometry_id]
        for item, audit in associated:
            ratio = audit["sam_geometry_area_ratio"]
            size_fit = min(ratio, 1 / ratio) if ratio > 0 else 0.0
            audit["selection_score"] = round(
                item["score"] * (audit["best_iou"] + 0.2)
                * math.sqrt(max(0.0, audit["height_support_fraction"]))
                * math.sqrt(size_fit)
                * min(250.0, audit["boundary_strength"]) ** 1.5, 3)
        clean_associated = [pair for pair in associated
                            if all(np.logical_and(sam_masks[pair[0]["sam_id"]], geometry_masks[other["candidate_id"]]).sum()
                                   / max(1, geometry_masks[other["candidate_id"]].sum()) <=
                                   settings["fusion_max_second_object_overlap_fraction"]
                                   for other in geometry["components"] if other["candidate_id"] != geometry_id
                                   and other["status"] == "CANDIDATE")]
        selected = max(clean_associated or associated, key=lambda pair: (
            pair[1].get("complete_object_mask", False), pair[1]["selection_score"]))[0] if associated else None
        selected_id = selected["sam_id"] if selected else None
        if selected_id:
            selected_sam_ids.add(selected_id)
            raw_selected_mask = sam_masks[selected_id] & roi
            instance_mask = object_component(sam_masks[selected_id] & roi, geometry_mask)
        else:
            raw_selected_mask = geometry_mask
            instance_mask = geometry_mask
        area = max(1, int(instance_mask.sum()))
        depth_valid = float(np.logical_and(instance_mask, depth_raw > 0).sum() / area)
        height_support = float(np.logical_and(instance_mask, foreground).sum() / area)
        rgb_contrast = rgb_local_contrast(instance_mask, lab_image)
        central_support = center_support_fraction(instance_mask, foreground)
        other_overlaps = [float(np.logical_and(instance_mask, geometry_masks[other["candidate_id"]]).sum()
                                / max(1, int(geometry_masks[other["candidate_id"]].sum())))
                          for other in geometry["components"] if other["candidate_id"] != geometry_id
                          and other["status"] == "CANDIDATE"]
        second_object_overlap = max(other_overlaps, default=0.0)
        raw_second_overlap = max(
            (float(np.logical_and(raw_selected_mask, geometry_masks[other["candidate_id"]]).sum()
                   / max(1, int(geometry_masks[other["candidate_id"]].sum())))
             for other in geometry["components"] if other["candidate_id"] != geometry_id
             and other["status"] == "CANDIDATE"), default=0.0)
        reasons = []
        selected_audit = next((audit for item, audit in associated
                               if item["sam_id"] == selected_id), None)
        local = local_evidence[selected_id] if selected_id else None
        local_surface = local_support[selected_id] & instance_mask if selected_id else np.zeros(instance_mask.shape, bool)
        center_on_surface = center_support_fraction(instance_mask, local_surface) >= 0.5
        shifted_patch = (supported_grasp_patch(instance_mask, local_surface)
                         if selected_id and not center_on_surface and mask_center_occupancy(instance_mask) >= 0.8
                         else np.zeros(instance_mask.shape, bool))
        # Strong local RGB-D support can accept a mask with depth holes elsewhere.
        # 局部 RGB-D 支持充分时，允许物体掩码其他区域存在无效深度点。
        local_ok = bool(local and selected["score"] >= 0.5
                        and local["support_pixels"] >= 100
                        and (local["support_fraction"] >= settings["fusion_min_height_support_fraction"]
                             or bool(selected_audit and selected_audit.get("complete_object_mask")))
                        and local["relative_height_median_m"] >= 0.006
                        and (center_on_surface or shifted_patch.sum() >= 100)
                        and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"])
        shallow_corroborated = (selected is not None
                                and candidate["area_px"] >= settings["fusion_shallow_min_geometry_area_px"]
                                and candidate["height_p95_m"] >= (settings["min_foreground_height_m"]
                                                                   + settings["fusion_shallow_min_height_margin_m"])
                                and selected["score"] >= settings["fusion_shallow_min_sam_score"]
                                and selected_audit["geometry_coverage"] >= settings["fusion_min_geometry_coverage"]
                                and depth_valid >= settings["fusion_min_depth_valid_fraction"]
                                and height_support >= settings["fusion_min_height_support_fraction"]
                                and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"])
        if candidate["status"] != "CANDIDATE" and not (shallow_corroborated or local_ok):
            reasons.append("几何面积或高度处于待复核范围")
        if not selected:
            reasons.append("缺少关联的 SAM3 实例")
        if depth_valid < settings["fusion_min_depth_valid_fraction"] and not local_ok:
            reasons.append("实例掩码有效深度不足")
        if height_support < settings["fusion_min_height_support_fraction"] and not local_ok:
            reasons.append("掩码中的桌面上方点不足")
        if (candidate["height_median_m"] < settings["fusion_shallow_height_m"]
                and rgb_contrast < settings["fusion_min_rgb_contrast_for_shallow"]):
            reasons.append("浅层深度凸起缺少独立物体的 RGB 对比，疑似桌面噪声")
        if selected and central_support < settings["fusion_min_center_support_fraction"] and not local_ok:
            reasons.append("掩码中心缺少桌面上方点，空心或偏心物体需另选抓取点")
        if max(second_object_overlap, raw_second_overlap) > settings["fusion_max_second_object_overlap_fraction"]:
            reasons.append("掩码跨入另一几何实例")
        instance_id = f"I{len(instances) + 1}"
        mask_x, mask_y, mask_width, mask_height = cv2.boundingRect(instance_mask.astype(np.uint8))
        record = {
            "instance_id": instance_id,
            "status": "REVIEW" if reasons else "PASS",
            "geometry_id": geometry_id,
            "geometry_ids": candidate.get("geometry_ids", [geometry_id]),
            "split_parent": candidate.get("split_parent"),
            "selected_sam_id": selected_id,
            "mask_selection_score": next((audit["selection_score"] for item, audit in associated
                                          if item["sam_id"] == selected_id), None),
            "sam_sources": sorted({item["source"] for item, _ in associated}),
            "all_sam_ids": [item["sam_id"] for item, _ in associated],
            "bbox_xyxy": [mask_x, mask_y, mask_x + mask_width, mask_y + mask_height],
            "geometry_bbox_xyxy": candidate["bbox_xyxy"],
            "geometry_area_px": candidate["area_px"],
            "geometry_height_median_m": candidate["height_median_m"],
            "selected_mask_area_px": int(instance_mask.sum()),
            "depth_valid_fraction": round(depth_valid, 3),
            "height_support_fraction": round(height_support, 3),
            "rgb_local_contrast": round(rgb_contrast, 1),
            "center_support_fraction": round(central_support, 3),
            "shallow_geometry_corroborated": shallow_corroborated,
            "local_depth": local,
            "local_depth_corroborated": local_ok,
            "shifted_grasp_patch": bool(shifted_patch.sum() >= 100 and local_ok),
            "show_on_default_overlay": bool(selected_id and rgb_contrast >= settings["fusion_visual_review_min_rgb_contrast"]),
            "second_object_overlap_fraction": round(second_object_overlap, 3),
            "raw_second_object_overlap_fraction": round(raw_second_overlap, 3),
            "reasons": reasons,
        }
        instances.append(record)
        instance_masks[instance_id] = instance_mask
        grasp_support_masks[instance_id] = local_surface if local_ok else instance_mask
    sam_only_groups: list[list[dict]] = []
    for item in sorted(sam_only, key=lambda candidate: candidate["score"], reverse=True):
        mask = sam_masks[item["sam_id"]] & roi
        duplicate = None
        for existing_id, existing_mask in instance_masks.items():
            existing_area = max(1, int(existing_mask.sum()))
            coverage = int(np.logical_and(mask, existing_mask).sum()) / existing_area
            if coverage >= 0.60:
                duplicate = (existing_id, coverage)
                break
        if duplicate is not None:
            audit = next((row for row in raw_audit if row["sam_id"] == item["sam_id"]), None)
            if audit is not None:
                audit.update(disposition="DUPLICATE",
                             reason=(f"SAM3 掩码覆盖已关联实例 {duplicate[0]} 的 "
                                     f"{duplicate[1]:.0%}，不重复建立抓取候选"))
            continue
        matching_group = next((group for group in sam_only_groups
                               if mask_iou(sam_masks[item["sam_id"]],
                                           sam_masks[group[0]["sam_id"]]) >= 0.5), None)
        if matching_group is None:
            sam_only_groups.append([item])
        else:
            matching_group.append(item)
    for group in sam_only_groups:
        item = group[0]
        mask = sam_masks[item["sam_id"]] & roi
        contrast = rgb_local_contrast(mask, lab_image)
        visible_review = contrast >= settings["fusion_visual_review_min_rgb_contrast"]
        audit_reason = next((entry["reason"] for entry in raw_audit
                             if entry["sam_id"] == item["sam_id"]),
                            "SAM3 已分割，但抓取证据不足")
        instance_id = f"I{len(instances) + 1}"
        local = local_evidence[item["sam_id"]]
        local_surface = local_support[item["sam_id"]]
        center_on_surface = center_support_fraction(mask, local_surface) >= 0.5
        shifted_patch = (supported_grasp_patch(mask, local_surface)
                         if not center_on_surface and mask_center_occupancy(mask) >= 0.8
                         else np.zeros(mask.shape, bool))
        depth_valid = float(np.logical_and(mask, depth_raw > 0).sum() / max(1, mask.sum()))
        local_ok = bool(local and item["score"] >= 0.5
                        and local["support_pixels"] >= 100
                        and local["support_fraction"] >= 0.15
                        and local["relative_height_median_m"] >= 0.006
                        and (center_on_surface or shifted_patch.sum() >= 100)
                        and contrast >= settings["fusion_visual_review_min_rgb_contrast"]
                        and depth_valid >= settings["fusion_min_depth_valid_fraction"])
        shadow_like = attached_shadow_like(mask, local_surface, foreground,
                                           instances, instance_masks)
        if shadow_like:
            local_ok = False
            audit_reason = "贴邻已确认物体的桌面阴影：主体高度与桌面一致，局部深度支持不足"
        instances.append({"instance_id": instance_id, "status": "PASS" if local_ok else "REVIEW", "geometry_id": None,
                          "selected_sam_id": item["sam_id"],
                          "local_depth": local, "local_depth_corroborated": local_ok,
                          "shifted_grasp_patch": bool(shifted_patch.sum() >= 100 and local_ok),
                          "rgb_local_contrast": round(contrast, 1),
                          "attached_shadow_like": shadow_like,
                          "show_on_default_overlay": visible_review and not shadow_like,
                          "sam_sources": sorted({entry["source"] for entry in group}),
                          "all_sam_ids": [entry["sam_id"] for entry in group],
                          "selected_mask_area_px": int(mask.sum()),
                          "reasons": [] if local_ok else [audit_reason]})
        instance_masks[instance_id] = mask
        grasp_support_masks[instance_id] = local_surface if local_ok else mask
    for record in raw_audit:
        if record["disposition"] == "ASSOCIATED":
            is_selected = record["sam_id"] in selected_sam_ids
            record["disposition"] = "SELECTED" if is_selected else "DUPLICATE"
            if is_selected and record.get("complete_object_mask"):
                record["reason"] = "高置信度完整 RGB 掩码；抓取锚点由有效深度支撑区域确定"
    summary = {
        "task_id": task["task_id"], "snapshot_id": task["snapshot_id"],
        "rgb_sha256": task["rgb_sha256"], "depth_sha256": task["depth_sha256"],
        "background_version": task["background_version"],
        "status_scope": "PASS 仅表示可进入三维规划；尚未做夹爪碰撞、机器人可达或执行许可检查。",
        "counts": dict(Counter(item["status"] for item in instances)),
        "sam_disposition_counts": dict(Counter(item["disposition"] for item in raw_audit)),
        "geometry_fragment_groups": [item["geometry_ids"] for item in geometry["components"]
                                     if len(item.get("geometry_ids", [])) > 1],
        "geometry_split_groups": {parent: [item["candidate_id"] for item in children]
                                  for parent, children in split_children.items()},
        "thresholds": {key: settings[key] for key in (
            "fusion_min_match_iou", "fusion_min_roi_fraction", "fusion_min_depth_valid_fraction",
            "fusion_multi_split_min_area_px", "fusion_multi_split_min_sam_score",
            "fusion_multi_split_min_height_support_fraction", "fusion_multi_split_duplicate_iou",
            "fusion_multi_split_containment_iou", "fusion_multi_split_aggregate_child_coverage",
            "fusion_multi_split_aggregate_min_children", "fusion_multi_split_parent_child_coverage",
            "fusion_min_height_support_fraction", "fusion_shallow_height_m",
            "fusion_min_rgb_contrast_for_shallow", "fusion_visual_review_min_rgb_contrast",
            "fusion_visual_review_min_foreground_pixels",
            "fusion_visual_review_min_height_support_fraction",
            "fusion_visual_review_min_sam_score", "fusion_min_geometry_coverage",
            "fusion_shallow_min_geometry_area_px", "fusion_shallow_min_sam_score",
            "fusion_shallow_min_height_margin_m", "fusion_min_center_support_fraction",
            "fusion_fragment_max_gap_px", "fusion_fragment_min_sam_score",
            "fusion_fragment_min_coverage", "fusion_fragment_min_length_px",
            "fusion_fragment_min_aspect_ratio", "fusion_fragment_max_lab_distance",
            "fusion_max_sam_geometry_area_ratio", "fusion_min_sam_only_height_support_fraction",
            "fusion_complete_mask_min_sam_score", "fusion_complete_mask_min_geometry_coverage",
            "fusion_complete_mask_min_area_ratio", "fusion_complete_mask_max_area_ratio",
            "fusion_complete_mask_min_support_fraction", "fusion_complete_mask_min_edge_strength",
            "fusion_sam_only_min_score", "fusion_sam_only_min_area_px",
            "fusion_max_second_object_overlap_fraction")},
        "instances": instances,
    }
    output = analysis / "fusion"
    output.mkdir(exist_ok=True)
    (output / "instances.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "sam_audit.json").write_text(json.dumps(raw_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(output / "instance_masks.npz",
                        **{key: mask.astype(np.uint8) for key, mask in instance_masks.items()})
    np.savez_compressed(output / "grasp_support_masks.npz",
                        **{key: mask.astype(np.uint8) for key, mask in grasp_support_masks.items()})
    for filename, visible in (("fusion_overlay.png", instances),
                              ("fusion_pass_overlay.png", [item for item in instances
                                                            if item["status"] == "PASS"
                                                            or item.get("show_on_default_overlay")])):
        image = color_bgr.copy()
        for item in visible:
            mask = instance_masks[item["instance_id"]].astype(np.uint8)
            color = COLORS[item["status"]]
            area = mask.astype(bool)
            image[area] = (0.55 * image[area] + 0.45 * np.array(color)).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color, 2)
            ys, xs = np.where(area)
            if len(xs):
                cv2.putText(image, f"{item['instance_id']} {item['status']}",
                            (int(xs.min()), max(18, int(ys.min()) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        write_png(output / filename, image)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="同帧跨源去重与感知质量门控；不下发抓取")
    parser.add_argument("task_json", type=Path)
    args = parser.parse_args()
    settings = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
    print(fuse(args.task_json, settings))


if __name__ == "__main__":
    main()
