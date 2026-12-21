"""Regression checks for analyze task.

针对 analyze task 的回归检查。
"""

import json
import unittest
from pathlib import Path

import numpy as np

from analyze_task import _mask_max_iou, compare_candidates, geometry_candidates, select_box_prompts
from background_model import BackgroundModel


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "background_config.json").read_text(encoding="utf-8"))
INTR = {"fx": 120.0, "fy": 120.0, "ppx": 80.0, "ppy": 60.0}


class CandidateTests(unittest.TestCase):
    def test_geometry_and_sam_comparison_keep_review_separate(self):
        background = BackgroundModel.build(
            np.full((30, 120, 160), 1000, dtype=np.uint16), 0.001, INTR,
            SETTINGS["observation_pose"], "camera", "handeye", SETTINGS)
        depth = np.full((120, 160), 1000, dtype=np.uint16)
        depth[20:45, 30:55] = 950
        depth[45:70, 90:115] = 950
        depth[12:24, 130:142] = 982
        metadata = {"task_id": "task", "snapshot_id": "snapshot", "rgb_sha256": "rgb",
                    "depth_sha256": "depth", "background_version": "version",
                    "depth_scale_m_per_unit": 0.001, "camera_intrinsics": INTR}
        geometry, masks, summary = geometry_candidates(metadata, depth, background, SETTINGS)
        self.assertEqual(summary["candidate_count"], 2)
        self.assertEqual(summary["review_count"], 1)
        candidates = [(item, mask) for item, mask in zip(geometry, masks) if item["status"] == "CANDIDATE"]
        sam = [{"sam_id": "S1", "score": 0.9, "source": "text:cube"},
               {"sam_id": "S2", "score": 0.8, "source": "text:cube"}]
        sam_masks = [mask.copy() for _, mask in candidates]
        matches = compare_candidates(geometry, masks, sam, sam_masks)
        self.assertEqual({item["sam_id"] for item in matches}, {"S1", "S2"})
        self.assertTrue(all(item["status"] == "VISUAL_MATCH" for item in matches))


def component(name, status, area, height):
    return {
        "candidate_id": name,
        "status": status,
        "area_px": area,
        "height_median_m": height,
        "bbox_xyxy": [0, 0, 10, 10],
    }


class BoxPromptSelectionTests(unittest.TestCase):
    def test_text_covered_component_is_skipped(self):
        shape = (20, 20)
        covered = np.zeros(shape, bool)
        covered[2:8, 2:8] = True
        uncovered = np.zeros(shape, bool)
        uncovered[12:18, 12:18] = True

        geometry = [component("G1", "CANDIDATE", 1000, 0.02),
                    component("G2", "CANDIDATE", 1000, 0.02)]
        masks = [covered, uncovered]
        selected, stats = select_box_prompts(
            geometry, masks, [covered.copy()], skip_covered_min_iou=0.8)
        self.assertEqual([item[1]["candidate_id"] for item in selected], ["G2"])
        self.assertEqual(stats["box_prompt_eligible_count"], 2)
        self.assertEqual(stats["box_prompt_skipped_covered"], 1)
        self.assertEqual(stats["box_prompt_count"], 1)

    def test_candidate_beats_larger_review_when_capped(self):
        geometry = [component("G1", "REVIEW", 5000, 0.02),
                    component("G2", "CANDIDATE", 400, 0.02),
                    component("G3", "REVIEW", 100, 0.001)]
        selected, stats = select_box_prompts(
            geometry, None, [], max_box_prompts=1)
        self.assertEqual([item[1]["candidate_id"] for item in selected], ["G2"])
        self.assertEqual(stats["box_prompt_eligible_count"], 2)
        self.assertEqual(stats["box_prompt_skipped_by_cap"], 1)

    def test_max_iou_requires_single_mask_and_handles_empty(self):
        shape = (10, 10)
        geometry_mask = np.zeros(shape, bool)
        geometry_mask[0:5, :] = True
        left = np.zeros(shape, bool)
        left[0:5, 0:5] = True
        right = np.zeros(shape, bool)
        right[0:5, 5:10] = True
        self.assertAlmostEqual(_mask_max_iou(geometry_mask, [left]), 0.5)
        self.assertAlmostEqual(_mask_max_iou(geometry_mask, [geometry_mask.copy()]), 1.0)
        self.assertEqual(_mask_max_iou(None, [left]), 0.0)
        self.assertEqual(_mask_max_iou(geometry_mask, []), 0.0)


if __name__ == "__main__":
    unittest.main()
