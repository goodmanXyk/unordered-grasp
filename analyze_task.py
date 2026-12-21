"""Compare RGB-D geometry and SAM3 on the same immutable V2 task snapshot.

对冻结的同帧 RGB-D 图像运行 SAM3 并记录候选。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from background_model import BackgroundModel
from task_snapshot import load_task_snapshot


ROOT = Path(__file__).resolve().parent
DEFAULT_SAM3_PROMPTS = ["black rectangular eraser", "white rectangular object", "object",
                        "objects on the green table", "objects on the green background"]
DEFAULT_DENSE_SCENE_PROMPTS = ["objects in a basket"]
PALETTE = [(45, 210, 255), (80, 220, 80), (255, 180, 50), (210, 80, 235), (100, 120, 255)]


def write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path.name}")
    path.write_bytes(encoded.tobytes())


def read_png(path: Path) -> np.ndarray:
    """Read an image from a Unicode Windows path through encoded bytes."""
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"图像解码失败: {path.name}")
    return image


def overlay_masks(image: np.ndarray, masks: list[np.ndarray], labels: list[str],
                  statuses: list[str] | None = None) -> np.ndarray:
    overlay = image.copy()
    for index, (mask, label) in enumerate(zip(masks, labels)):
        color = (0, 150, 255) if statuses and statuses[index] == "REVIEW" else PALETTE[index % len(PALETTE)]
        area = mask.astype(bool)
        overlay[area] = (0.55 * overlay[area] + 0.45 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        ys, xs = np.where(area)
        if len(xs):
            cv2.putText(overlay, label, (int(xs.min()), max(18, int(ys.min()) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return overlay


def geometry_candidates(metadata: dict, depth_raw: np.ndarray, background: BackgroundModel,
                        settings: dict) -> tuple[list[dict], list[np.ndarray], dict]:
    foreground, height_m = background.foreground(depth_raw, metadata["depth_scale_m_per_unit"],
                                                 metadata["camera_intrinsics"],
                                                 settings["min_foreground_height_m"])
    cleaned = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    components = []
    masks = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])
        if area < settings["geometry_review_area_px"]:
            continue
        mask = labels == component_id
        median_height = float(np.median(height_m[mask]))
        status = ("CANDIDATE" if area >= settings["geometry_min_area_px"]
                  and median_height >= settings["geometry_min_median_height_m"] else "REVIEW")
        components.append({
            "candidate_id": f"G{len(components) + 1}",
            "status": status,
            "bbox_xyxy": [x, y, x + width, y + height],
            "area_px": area,
            "height_median_m": median_height,
            "height_p95_m": float(np.percentile(height_m[mask], 95)),
            "valid_depth_fraction_bbox": float(np.mean(depth_raw[y:y + height, x:x + width] > 0)),
            "source": "RGB-D table geometry",
        })
        masks.append(mask)
    summary = {
        "task_id": metadata["task_id"],
        "snapshot_id": metadata["snapshot_id"],
        "rgb_sha256": metadata["rgb_sha256"],
        "depth_sha256": metadata["depth_sha256"],
        "background_version": metadata["background_version"],
        "raw_foreground_pixels": int(foreground.sum()),
        "cleaned_foreground_pixels": int(cleaned.sum()),
        "candidate_count": sum(c["status"] == "CANDIDATE" for c in components),
        "review_count": sum(c["status"] == "REVIEW" for c in components),
        "components": components,
    }
    return components, masks, summary


def select_sam3_prompts(base_prompts: list[str], components: list[dict], image_shape: tuple[int, int],
                        settings: dict) -> tuple[list[str], dict]:
    """Add a broad basket prompt only for a large connected RGB-D region.

    仅当一个几何连通区占据显著工作区时追加篮中物体提示词。
    """
    height, width = image_shape
    roi = settings["roi"]
    roi_area = max(1.0, width * (roi["right"] - roi["left"])
                   * height * (roi["bottom"] - roi["top"]))
    largest_fraction = max((float(item.get("area_px", 0)) / roi_area for item in components),
                           default=0.0)
    threshold = float(settings.get("sam3_dense_component_prompt_min_roi_fraction", 0.10))
    conditional_prompts = settings.get("sam3_dense_component_prompts", DEFAULT_DENSE_SCENE_PROMPTS)
    triggered = largest_fraction >= threshold
    prompts = list(dict.fromkeys(base_prompts))
    added = []
    if triggered:
        for prompt in conditional_prompts:
            if prompt not in prompts:
                prompts.append(prompt)
                added.append(prompt)
    return prompts, {
        "dense_scene_triggered": triggered,
        "largest_geometry_component_roi_fraction": round(largest_fraction, 4),
        "threshold_roi_fraction": threshold,
        "added_prompts": added,
    }


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _mask_max_iou(geometry_mask: np.ndarray, masks: list[np.ndarray]) -> float:
    """Best IoU between one geometry component and any single SAM mask.

    只有单张文本掩码与几何区高度重合时才跳过 box prompt，避免把聚合掩码当成已分割。
    """
    if geometry_mask is None or not geometry_mask.any() or not masks:
        return 0.0
    best = 0.0
    for mask in masks:
        intersection = int(np.logical_and(geometry_mask, mask).sum())
        union = int(np.logical_or(geometry_mask, mask).sum())
        if union:
            best = max(best, intersection / union)
    return float(best)


def select_box_prompts(geometry: list[dict], geometry_masks: list[np.ndarray] | None,
                       text_masks: list[np.ndarray],
                       review_box_min_area_px: int = 300,
                       review_box_min_height_m: float = 0.013,
                       skip_covered_min_iou: float = 0.8,
                       max_box_prompts: int = 16) -> tuple[list[tuple[int, dict]], dict]:
    """Choose geometry box prompts, skipping regions a single text mask already covers.

    单张文本掩码已与几何区高度重合时不再单独跑 box prompt；按候选优先和大区域优先限制数量。
    """
    eligible = []
    for index, candidate in enumerate(geometry):
        promptable_review = (
            candidate["status"] == "REVIEW"
            and int(candidate.get("area_px", 0)) >= review_box_min_area_px
            and float(candidate.get("height_median_m", 0.0)) >= review_box_min_height_m)
        if candidate["status"] == "CANDIDATE" or promptable_review:
            eligible.append((index, candidate))
    selected = []
    skipped_covered = 0
    for index, candidate in eligible:
        geometry_mask = (geometry_masks[index]
                         if geometry_masks is not None and index < len(geometry_masks) else None)
        if _mask_max_iou(geometry_mask, text_masks) >= skip_covered_min_iou:
            skipped_covered += 1
            continue
        selected.append((index, candidate))
    # Bound the worst case while preferring true candidates and larger regions.
    selected.sort(key=lambda item: (
        item[1]["status"] == "CANDIDATE",
        float(item[1].get("area_px", 0)),
        float(item[1].get("height_median_m", 0.0))), reverse=True)
    skipped_by_cap = max(0, len(selected) - max(1, int(max_box_prompts)))
    selected = selected[:max(1, int(max_box_prompts))]
    return selected, {
        "box_prompt_eligible_count": len(eligible),
        "box_prompt_skipped_covered": skipped_covered,
        "box_prompt_skipped_by_cap": skipped_by_cap,
        "box_prompt_count": len(selected),
    }


def sam3_candidates(color_bgr: np.ndarray, prompts: list[str], geometry: list[dict],
                    confidence: float = 0.3, processor=None,
                    review_box_min_area_px: int = 300,
                    review_box_min_height_m: float = 0.013,
                    geometry_masks: list[np.ndarray] | None = None,
                    skip_covered_min_iou: float = 0.8,
                    max_box_prompts: int = 16,
                    timings: dict | None = None) -> tuple[list[dict], list[np.ndarray]]:
    import time

    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 推理需要可用 CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if processor is None:
        model = build_sam3_image_model(checkpoint_path=str(ROOT / "sam3.pt"), load_from_HF=False)
        processor = Sam3Processor(model, confidence_threshold=confidence)
    image = Image.fromarray(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB))
    height, width = color_bgr.shape[:2]
    found = []
    masks = []
    timings = timings if timings is not None else {}

    def collect(state: dict, source: str) -> None:
        for index, mask_tensor in enumerate(state.get("masks", [])):
            mask = np.squeeze(_to_numpy(mask_tensor))
            if mask.shape != (height, width):
                mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
            mask = mask > 0.5
            if not mask.any():
                continue
            box = _to_numpy(state["boxes"][index]).reshape(-1).tolist()
            score = float(_to_numpy(state["scores"][index]))
            found.append({"sam_id": f"S{len(found) + 1}", "source": source,
                          "score": score, "area_px": int(mask.sum()),
                          "bbox_xyxy": [round(float(value), 1) for value in box[:4]]})
            masks.append(mask)

    with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
        image_started = time.perf_counter()
        state = processor.set_image(image)
        torch.cuda.synchronize()
        timings["image_ms"] = round((time.perf_counter() - image_started) * 1000, 1)

        text_started = time.perf_counter()
        text_mask_start = len(masks)
        for prompt in prompts:
            state = processor.set_text_prompt(state=state, prompt=prompt)
            collect(state, f"text:{prompt}")
            processor.reset_all_prompts(state)
        text_masks = masks[text_mask_start:]
        torch.cuda.synchronize()
        timings["text_ms"] = round((time.perf_counter() - text_started) * 1000, 1)
        timings["text_prompt_count"] = len(prompts)
        timings["text_detection_count"] = len(text_masks)

        selected_boxes, box_stats = select_box_prompts(
            geometry, geometry_masks, text_masks,
            review_box_min_area_px=review_box_min_area_px,
            review_box_min_height_m=review_box_min_height_m,
            skip_covered_min_iou=skip_covered_min_iou,
            max_box_prompts=max_box_prompts)
        timings.update(box_stats)

        box_started = time.perf_counter()
        for index, candidate in selected_boxes:
            x1, y1, x2, y2 = candidate["bbox_xyxy"]
            pad = 5
            x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(width, x2 + pad), min(height, y2 + pad)
            box = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                   (x2 - x1) / width, (y2 - y1) / height]
            state = processor.add_geometric_prompt(box=box, label=True, state=state)
            source = ("positive_box_review" if candidate["status"] == "REVIEW"
                      else "positive_box")
            collect(state, f"{source}:{candidate['candidate_id']}")
            processor.reset_all_prompts(state)
        torch.cuda.synchronize()
        timings["box_ms"] = round((time.perf_counter() - box_started) * 1000, 1)
    return found, masks


def compare_candidates(geometry: list[dict], geometry_masks: list[np.ndarray],
                       sam: list[dict], sam_masks: list[np.ndarray],
                       min_iou: float = 0.45) -> list[dict]:
    matches = []
    used_sam = set()
    for component, geometry_mask in zip(geometry, geometry_masks):
        if component["status"] != "CANDIDATE":
            continue
        choices = []
        for item, sam_mask in zip(sam, sam_masks):
            intersection = int(np.logical_and(geometry_mask, sam_mask).sum())
            union = int(np.logical_or(geometry_mask, sam_mask).sum())
            iou = intersection / union if union else 0.0
            if iou >= min_iou and item["sam_id"] not in used_sam:
                choices.append((iou * item["score"], iou, item))
        if not choices:
            matches.append({"geometry_id": component["candidate_id"], "sam_id": None,
                            "status": "REVIEW", "reason": "没有足够重叠的 SAM3 掩码"})
            continue
        _, iou, selected = max(choices, key=lambda entry: entry[0])
        used_sam.add(selected["sam_id"])
        matches.append({"geometry_id": component["candidate_id"], "sam_id": selected["sam_id"],
                        "status": "VISUAL_MATCH", "mask_iou": round(iou, 3),
                        "sam_score": selected["score"], "sam_source": selected["source"]})
    return matches


def analyze(task_path: Path, prompts: list[str], with_sam: bool, processor=None) -> Path:
    metadata, color_bgr, depth_raw = load_task_snapshot(task_path)
    settings = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
    background = BackgroundModel.load(ROOT / "background_models" / f"{metadata['background_version']}.json")
    if background.metadata["status"] != "valid" or background.metadata["data_sha256"] != metadata["background_data_sha256"]:
        raise ValueError("快照绑定的背景版本已失效或内容变化")
    components, geometry_masks, geometry = geometry_candidates(metadata, depth_raw, background, settings)
    output = task_path.parent / "analysis"
    output.mkdir(exist_ok=True)
    (output / "geometry.json").write_text(json.dumps(geometry, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(output / "geometry_masks.npz", **{
        component["candidate_id"]: mask.astype(np.uint8)
        for component, mask in zip(components, geometry_masks)})
    geometry_image = overlay_masks(color_bgr, geometry_masks,
                                   [c["candidate_id"] for c in components],
                                   [c["status"] for c in components])
    write_png(output / "geometry_overlay.png", geometry_image)
    if with_sam:
        prompts_used, prompt_strategy = select_sam3_prompts(
            prompts, components, color_bgr.shape[:2], settings)
        sam_timings = {}
        sam, sam_masks = sam3_candidates(
            color_bgr, prompts_used, components, processor=processor,
            review_box_min_area_px=int(settings["geometry_min_area_px"]),
            review_box_min_height_m=float(settings["fallback_min_foreground_height_m"]),
            geometry_masks=geometry_masks,
            skip_covered_min_iou=float(settings.get("sam3_box_prompt_min_text_iou", 0.8)),
            max_box_prompts=int(settings.get("sam3_box_prompt_max", 16)),
            timings=sam_timings)
        sam_summary = {"task_id": metadata["task_id"], "snapshot_id": metadata["snapshot_id"],
                       "rgb_sha256": metadata["rgb_sha256"], "prompts": prompts_used,
                       "prompt_strategy": prompt_strategy,
                       "timings_ms": sam_timings,
                       "raw_detection_count": len(sam), "detections": sam,
                       "note": "默认使用固定通用提示词；只有大几何连通区才追加篮中物体提示词；单张文本掩码与几何区高度重合时不再单独跑 box prompt。原始 SAM3 结果可能重复，本阶段不进行实例融合或抓取门控。"}
        (output / "sam3.json").write_text(json.dumps(sam_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(output / "sam3_masks.npz", **{
            item["sam_id"]: mask.astype(np.uint8) for item, mask in zip(sam, sam_masks)})
        sam_image = overlay_masks(color_bgr, sam_masks, [item["sam_id"] for item in sam])
        write_png(output / "sam3_overlay.png", sam_image)
        matches = compare_candidates(components, geometry_masks, sam, sam_masks)
        (output / "candidate_comparison.json").write_text(json.dumps({
            "task_id": metadata["task_id"], "rgb_sha256": metadata["rgb_sha256"],
            "note": "仅用于同帧可视化对照，不是融合实例、质量门控或可抓判定。",
            "raw_sam_detection_count": len(sam), "visual_matches": matches,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        selected_ids = {item["sam_id"] for item in matches if item["sam_id"]}
        selected_masks = [mask for item, mask in zip(sam, sam_masks) if item["sam_id"] in selected_ids]
        selected_labels = [item["sam_id"] for item in sam if item["sam_id"] in selected_ids]
        selected_image = overlay_masks(color_bgr, selected_masks, selected_labels)
        write_png(output / "sam3_matched_overlay.png", selected_image)
        panels = []
        for title, panel in (("RGB SNAPSHOT", color_bgr), ("RGB-D GEOMETRY", geometry_image),
                             ("SAM3 MATCHED", selected_image)):
            image = panel.copy()
            cv2.rectangle(image, (0, 0), (image.shape[1], 32), (20, 20, 20), -1)
            cv2.putText(image, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            panels.append(image)
        write_png(output / "comparison.png", np.concatenate(panels, axis=1))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="同一任务快照的 RGB-D 与 SAM3 候选对照")
    parser.add_argument("task_json", type=Path)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    prompts = args.prompt or DEFAULT_SAM3_PROMPTS
    print(analyze(args.task_json, prompts, not args.geometry_only))


if __name__ == "__main__":
    main()
