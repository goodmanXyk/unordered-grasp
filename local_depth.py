"""Depth evidence inside a SAM mask relative to the nearby empty table.

计算 SAM 掩码内相对周围桌面的局部高度。
"""

import cv2
import numpy as np


def local_depth_evidence(mask, depth_raw, depth_scale, background, roi, other_objects=None):
    mask = mask.astype(bool) & roi
    valid = background.valid & (depth_raw > 0) & roi
    delta = background.depth_m - depth_raw.astype(np.float32) * depth_scale
    binary = mask.astype(np.uint8)
    outer = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(bool)
    inner = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    ring = outer & ~inner & valid
    if other_objects is not None:
        ring &= ~other_objects
    if ring.sum() < 80 or (mask & valid).sum() < 80:
        return None, np.zeros(mask.shape, dtype=bool)
    ring_values = delta[ring]
    baseline = float(np.median(ring_values))
    noise = float(1.4826 * np.median(np.abs(ring_values - baseline)))
    threshold = baseline + max(0.0035, 3 * noise)
    raised = mask & valid & (delta >= threshold)
    # Isolated depth speckles do not define an object surface.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raised.astype(np.uint8), 8)
    support = np.zeros(mask.shape, dtype=bool)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 25:
            support |= labels == index
    values = delta[support] - baseline
    evidence = {
        "ring_samples": int(ring.sum()), "ring_delta_m": baseline,
        "ring_noise_m": noise, "relative_threshold_m": threshold - baseline,
        "support_pixels": int(support.sum()),
        "support_fraction": float(support.sum() / max(1, mask.sum())),
        "relative_height_median_m": float(np.median(values)) if len(values) else 0.0,
        "relative_height_p75_m": float(np.percentile(values, 75)) if len(values) else 0.0,
    }
    return evidence, support


def mask_center_occupancy(mask, radius=3):
    """A hole in the RGB instance must not be treated as a reflective depth gap."""
    ys, xs = np.where(mask)
    if not len(xs):
        return 0.0
    x, y = int(round(float(xs.mean()))), int(round(float(ys.mean())))
    return float(mask[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1].mean())


def supported_grasp_patch(mask, support, minimum_pixels=100):
    """Choose an interior depth patch when a solid RGB mask has a reflective gap."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), 8)
    eligible = [index for index in range(1, count)
                if stats[index, cv2.CC_STAT_AREA] >= minimum_pixels]
    if not eligible:
        return np.zeros(mask.shape, dtype=bool)
    component = labels == max(eligible, key=lambda index: stats[index, cv2.CC_STAT_AREA])
    distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.mean(np.where(mask), axis=1)
    yy, xx = np.indices(mask.shape)
    score = distance - 0.03 * np.hypot(xx - cx, yy - cy)
    score[~component] = -np.inf
    ay, ax = np.unravel_index(np.argmax(score), mask.shape)
    patch = component & ((xx - ax) ** 2 + (yy - ay) ** 2 <= 12 ** 2)
    return patch if patch.sum() >= minimum_pixels else np.zeros(mask.shape, dtype=bool)
