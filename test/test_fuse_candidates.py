"""Regression checks for fuse candidates.

针对 fuse candidates 的回归检查。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2

import fuse_candidates
from analyze_task import geometry_candidates
from background_model import BackgroundModel, file_sha256
from task_snapshot import save_task_snapshot
from local_depth import local_depth_evidence
from local_depth import mask_center_occupancy, supported_grasp_patch


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "background_config.json").read_text(encoding="utf-8"))
INTR = {"fx": 120.0, "fy": 120.0, "ppx": 80.0, "ppy": 60.0}
CAMERA = {"color": {"exposure_value": 156.0, "auto_exposure": 0.0},
          "depth": {"exposure_value": 8500.0, "auto_exposure": 0.0}}


class FuseTests(unittest.TestCase):
    def test_full_rgb_object_with_small_coherent_depth_patch_beats_box_fragment(self):
        # A 3600 px object has only a 320 px measured raised patch. Select the
        # complete mask, but keep grasp depth inside the coherent patch.
        # 3600 像素物体仅有 320 像素抬高点：保留完整轮廓，深度支持仍限于可靠块。
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            background = BackgroundModel.build(
                np.full((30, 120, 160), 1000, np.uint16), 0.001, INTR,
                CONFIG['observation_pose'], 'camera', 'unused', CONFIG, CAMERA)
            path = background.save(root / 'background_models')
            background.metadata['status'] = 'valid'
            path.write_text(json.dumps(background.metadata), encoding='utf-8')
            full = np.zeros((120, 160), bool)
            full[20:80, 30:90] = True
            fragment = np.zeros_like(full)
            fragment[40:56, 68:88] = True
            depth = np.full(full.shape, 1000, np.uint16)
            depth[fragment] = 950
            color = np.zeros((*full.shape, 3), np.uint8)
            color[full] = [0, 220, 255]
            frame = {'timestamp_ms': 1000.0, 'timestamp_domain': 'hardware_clock'}
            task_path = save_task_snapshot(
                color_bgr=color, depth_raw=depth, color_frame=frame, depth_frame=frame,
                pose_before=CONFIG['observation_pose'], pose_after=CONFIG['observation_pose'],
                camera_serial='camera', intrinsics=INTR, depth_scale=0.001, camera_settings=CAMERA,
                settings=CONFIG, background_path=path, handeye_path=root / 'unused',
                algorithm_mode='Fusion', recognition_mode='All', output_dir=root / 'tasks')
            task = json.loads(task_path.read_text(encoding='utf-8'))
            analysis = task_path.parent / 'analysis'
            analysis.mkdir()
            components, masks, geometry = geometry_candidates(task, depth, background, CONFIG)
            (analysis / 'geometry.json').write_text(json.dumps(geometry), encoding='utf-8')
            np.savez_compressed(analysis / 'geometry_masks.npz', **{
                c['candidate_id']: m.astype(np.uint8) for c, m in zip(components, masks)})
            (analysis / 'sam3.json').write_text(json.dumps({
                'task_id': task['task_id'], 'rgb_sha256': task['rgb_sha256'], 'detections': [
                    {'sam_id': 'S1', 'source': 'text:object', 'score': 0.95},
                    {'sam_id': 'S2', 'source': 'positive_box:G1', 'score': 0.90}]}), encoding='utf-8')
            np.savez_compressed(analysis / 'sam3_masks.npz', S1=full, S2=fragment)
            with patch.object(fuse_candidates, 'ROOT', root):
                result_path = fuse_candidates.fuse(task_path, CONFIG)
            result = json.loads((result_path / 'instances.json').read_text(encoding='utf-8'))
            item = result['instances'][0]
            self.assertEqual(item['status'], 'PASS')
            self.assertEqual(item['selected_sam_id'], 'S1')
            self.assertEqual(item['selected_mask_area_px'], 3600)
            self.assertTrue(item['shifted_grasp_patch'])
            with np.load(result_path / 'grasp_support_masks.npz') as supports:
                self.assertFalse(np.any(supports['I1'].astype(bool) & ~fragment))
            # RGB shadow without a raised depth region must still not pass.
            # 同一 RGB 外观若无任何抬高深度块，仍不得作为可抓物体放行。
            np.savez_compressed(task_path.parent / 'depth.npz', depth_raw=np.full(full.shape, 1000, np.uint16))
            task['depth_sha256'] = file_sha256(task_path.parent / 'depth.npz')
            task_path.write_text(json.dumps(task), encoding='utf-8')
            geometry.update(depth_sha256=task['depth_sha256'], components=[])
            (analysis / 'geometry.json').write_text(json.dumps(geometry), encoding='utf-8')
            np.savez_compressed(analysis / 'geometry_masks.npz')
            with patch.object(fuse_candidates, 'ROOT', root):
                result_path = fuse_candidates.fuse(task_path, CONFIG)
            result = json.loads((result_path / 'instances.json').read_text(encoding='utf-8'))
            self.assertEqual(result['counts'].get('PASS', 0), 0)

    def test_touching_depth_region_splits_on_two_independent_sam_masks(self):
        shape = (100, 140)
        geometry = np.zeros(shape, dtype=bool)
        geometry[30:70, 20:120] = True
        left = np.zeros(shape, dtype=bool)
        right = np.zeros(shape, dtype=bool)
        left[30:70, 20:70] = True
        right[30:70, 70:120] = True
        detections = [{"sam_id": "S1", "score": 0.7}, {"sam_id": "S2", "score": 0.8}]
        component = {"candidate_id": "G1", "status": "CANDIDATE", "area_px": int(geometry.sum())}
        split, masks = fuse_candidates.split_geometry_on_distinct_sam(
            [component], {"G1": geometry}, detections, {"S1": left, "S2": right},
            geometry, np.where(geometry, 0.03, 0).astype(np.float32))
        self.assertEqual([item["candidate_id"] for item in split], ["G1.1", "G1.2"])
        self.assertFalse(np.logical_and(masks["G1.1"], masks["G1.2"]).any())
        self.assertEqual(int((masks["G1.1"] | masks["G1.2"]).sum()), int(geometry.sum()))
        unsplit, _ = fuse_candidates.split_geometry_on_distinct_sam(
            [component], {"G1": geometry}, detections, {"S1": left, "S2": left},
            geometry, np.where(geometry, 0.03, 0).astype(np.float32))
        self.assertEqual(len(unsplit), 1)

    def test_neighbor_shadow_is_reviewed_without_blocking_shallow_object(self):
        shape = (100, 120)
        neighbor = np.zeros(shape, dtype=bool)
        neighbor[20:50, 55:85] = True
        candidate = np.zeros(shape, dtype=bool)
        candidate[30:70, 25:55] = True
        weak_support = np.zeros(shape, dtype=bool)
        weak_support[35:50, 47:55] = True
        strong_support = candidate.copy()
        foreground = np.zeros(shape, dtype=bool)
        instances = [{"instance_id": "I1", "status": "PASS"}]
        masks = {"I1": neighbor}
        self.assertTrue(fuse_candidates.attached_shadow_like(
            candidate, weak_support, foreground, instances, masks))
        self.assertFalse(fuse_candidates.attached_shadow_like(
            candidate, strong_support, foreground, instances, masks))
        self.assertFalse(fuse_candidates.attached_shadow_like(
            candidate, weak_support, foreground, [], {}))

    def test_reflective_solid_uses_supported_patch_but_hollow_center_stays_empty(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[15:85, 40:65] = True
        support = mask.copy()
        support[40:55] = False
        self.assertEqual(mask_center_occupancy(mask), 1.0)
        patch = supported_grasp_patch(mask, support)
        self.assertGreaterEqual(int(patch.sum()), 100)
        self.assertFalse(np.logical_and(patch, ~support).any())
        hollow = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(hollow, (50, 50), 23, 1, -1)
        cv2.circle(hollow, (50, 50), 10, 0, -1)
        self.assertEqual(mask_center_occupancy(hollow.astype(bool)), 0.0)

    def test_local_depth_accepts_shallow_surface_but_rejects_flat_noise(self):
        from types import SimpleNamespace
        shape = (100, 120)
        mask = np.zeros(shape, dtype=bool)
        mask[30:60, 40:80] = True
        roi = np.ones(shape, dtype=bool)
        background = SimpleNamespace(depth_m=np.ones(shape, dtype=np.float32),
                                     valid=np.ones(shape, dtype=bool))
        depth = np.full(shape, 1000, dtype=np.uint16)
        depth[mask] = 991
        evidence, support = local_depth_evidence(mask, depth, 0.001, background, roi)
        self.assertGreater(evidence['support_pixels'], 100)
        self.assertGreater(evidence['relative_height_median_m'], 0.006)
        self.assertTrue(support[45, 60])
        flat, flat_support = local_depth_evidence(mask, np.full(shape, 1000, dtype=np.uint16),
                                                  0.001, background, roi)
        self.assertEqual(flat['support_pixels'], 0)
        self.assertFalse(flat_support.any())

    def test_same_color_nearby_depth_fragments_join_but_distant_ones_do_not(self):
        shape = (130, 100)
        first = np.zeros(shape, dtype=bool)
        second = np.zeros(shape, dtype=bool)
        first[15:50, 35:48] = True
        second[54:90, 35:48] = True
        sam = np.zeros(shape, dtype=bool)
        sam[14:91, 33:50] = True
        lab = np.full((*shape, 3), (90, 125, 125), dtype=np.float32)
        lab[first | second] = (180, 125, 125)
        foreground = first | second
        height = np.where(foreground, 0.0175, 0).astype(np.float32)
        components = [{"candidate_id": name, "status": "REVIEW", "area_px": int(mask.sum()),
                       "height_median_m": 0.0175, "height_p95_m": 0.0175}
                      for name, mask in (("G1", first), ("G2", second))]
        masks = {"G1": first, "G2": second}
        detections = [{"sam_id": "S1", "score": 0.8}]

        merged, _ = fuse_candidates.merge_close_geometry_fragments(
            components, masks, detections, {"S1": sam}, lab,
            np.ones(shape, dtype=bool), foreground, height, CONFIG)
        self.assertEqual(merged[0]["geometry_ids"], ["G1", "G2"])

        distant = np.zeros(shape, dtype=bool)
        distant[75:110, 35:48] = True
        components[1]["area_px"] = int(distant.sum())
        far_sam = np.zeros(shape, dtype=bool)
        far_sam[14:111, 33:50] = True
        far_lab = lab.copy()
        far_lab[distant] = (180, 125, 125)
        separate, _ = fuse_candidates.merge_close_geometry_fragments(
            components, {"G1": first, "G2": distant}, detections,
            {"S1": far_sam}, far_lab, np.ones(shape, dtype=bool),
            first | distant, np.where(first | distant, 0.0175, 0), CONFIG)
        self.assertEqual(len(separate), 2)

    def test_hollow_mask_cannot_use_its_empty_center_as_grasp_anchor(self):
        ring = np.zeros((80, 80), dtype=np.uint8)
        cv2.circle(ring, (40, 40), 18, 1, -1)
        cv2.circle(ring, (40, 40), 8, 0, -1)
        self.assertEqual(fuse_candidates.center_support_fraction(ring.astype(bool), ring.astype(bool)), 0)

        solid = np.zeros((80, 80), dtype=bool)
        solid[20:60, 30:50] = True
        self.assertEqual(fuse_candidates.center_support_fraction(solid, solid), 1)

    def test_duplicate_and_outside_roi_do_not_become_pass_instances(self):
        with tempfile.TemporaryDirectory() as temp_name:
            root = Path(temp_name)
            handeye = root / "handeye.json"
            handeye.write_text("{}", encoding="utf-8")
            background = BackgroundModel.build(
                np.full((30, 120, 160), 1000, dtype=np.uint16), 0.001, INTR,
                CONFIG["observation_pose"], "camera", file_sha256(handeye), CONFIG, CAMERA)
            background_path = background.save(root / "background_models")
            background.metadata["status"] = "valid"
            background_path.write_text(json.dumps(background.metadata), encoding="utf-8")
            depth = np.full((120, 160), 1000, dtype=np.uint16)
            depth[20:45, 30:55] = 950
            depth[45:70, 90:115] = 950
            depth[70:82, 130:142] = 982
            color = np.zeros((120, 160, 3), dtype=np.uint8)
            frame = {"frame_number": 1, "timestamp_ms": 1000.0, "timestamp_domain": "hardware_clock"}
            task_path = save_task_snapshot(
                color_bgr=color, depth_raw=depth, color_frame=frame, depth_frame=frame,
                pose_before=CONFIG["observation_pose"], pose_after=CONFIG["observation_pose"],
                camera_serial="camera", intrinsics=INTR, depth_scale=0.001,
                camera_settings=CAMERA, settings=CONFIG, background_path=background_path,
                handeye_path=handeye, algorithm_mode="Fusion", recognition_mode="All",
                output_dir=root / "tasks")
            task = json.loads(task_path.read_text(encoding="utf-8"))
            analysis = task_path.parent / "analysis"
            analysis.mkdir()
            components, masks, geometry = geometry_candidates(task, depth, background, CONFIG)
            (analysis / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
            np.savez_compressed(analysis / "geometry_masks.npz", **{
                component["candidate_id"]: mask.astype(np.uint8)
                for component, mask in zip(components, masks)})
            candidate_masks = [mask for component, mask in zip(components, masks)
                               if component["status"] == "CANDIDATE"]
            gripper = np.zeros(depth.shape, dtype=bool)
            gripper[100:110, 30:55] = True
            table = np.zeros(depth.shape, dtype=bool)
            table[15:35, 65:85] = True
            sam_masks = [candidate_masks[0], candidate_masks[0], candidate_masks[1], gripper, table]
            detections = [{"sam_id": f"S{i + 1}", "source": "text:block", "score": score}
                          for i, score in enumerate((0.9, 0.7, 0.9, 0.8, 0.8))]
            (analysis / "sam3.json").write_text(json.dumps({
                "task_id": task["task_id"], "rgb_sha256": task["rgb_sha256"],
                "detections": detections}), encoding="utf-8")
            np.savez_compressed(analysis / "sam3_masks.npz", **{
                item["sam_id"]: mask.astype(np.uint8)
                for item, mask in zip(detections, sam_masks)})
            with patch.object(fuse_candidates, "ROOT", root):
                result_path = fuse_candidates.fuse(task_path, CONFIG)
            result = json.loads((result_path / "instances.json").read_text(encoding="utf-8"))
            audit = json.loads((result_path / "sam_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(result["counts"], {"PASS": 2, "REVIEW": 2})
            self.assertEqual([entry["disposition"] for entry in audit],
                             ["SELECTED", "DUPLICATE", "SELECTED", "REJECT", "REVIEW"])
            merged = np.logical_or(candidate_masks[0], candidate_masks[1])
            (analysis / "sam3.json").write_text(json.dumps({
                "task_id": task["task_id"], "rgb_sha256": task["rgb_sha256"],
                "detections": [{"sam_id": "S1", "source": "text:block", "score": 0.95}]}),
                encoding="utf-8")
            np.savez_compressed(analysis / "sam3_masks.npz", S1=merged.astype(np.uint8))
            with patch.object(fuse_candidates, "ROOT", root):
                result_path = fuse_candidates.fuse(task_path, CONFIG)
            result = json.loads((result_path / "instances.json").read_text(encoding="utf-8"))
            self.assertEqual(result["counts"].get("PASS", 0), 0)
            self.assertTrue(any("掩码跨入另一几何实例" in item["reasons"]
                                for item in result["instances"]))


if __name__ == "__main__":
    unittest.main()
