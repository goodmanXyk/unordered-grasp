"""Order visible objects by occlusion first, then measured height above table.

根据深度与遮挡关系确定抓取顺序。
"""

from __future__ import annotations

import cv2
import numpy as np


def _hull_gap(mask: np.ndarray) -> np.ndarray:
    binary = mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask, dtype=bool)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, [hull], -1, 1, -1)
    return (filled > 0) & (binary == 0)


def order_grasps(items: list[dict], masks: dict[str, np.ndarray],
                 height_by_id: dict[str, float], min_overlap_px=80,
                 min_upper_fraction=0.12) -> list[dict]:
    """Topologically sort occlusion dependencies and attach the evidence.

    B covering a substantial missing region in A's convex silhouette implies
    B should be removed before A. A strong directional asymmetry is required;
    depth/height alone is unreliable on black or reflective surfaces. Height
    above the fitted table only breaks ties between unconnected objects.
    """
    by_id = {item['instance_id']: dict(item) for item in items}
    gaps = {identity: _hull_gap(mask) for identity, mask in masks.items()}
    ids = list(by_id)
    predecessors = {identity: set() for identity in ids}
    evidence = {identity: [] for identity in ids}
    for position, lower in enumerate(ids):
        if lower not in gaps:
            continue
        for upper in ids[position + 1:]:
            if upper not in gaps:
                continue
            a = int(np.count_nonzero(gaps[lower] & masks[upper]))
            b = int(np.count_nonzero(gaps[upper] & masks[lower]))
            upper_area = int(np.count_nonzero(masks[upper]))
            lower_area = int(np.count_nonzero(masks[lower]))
            if a >= min_overlap_px and a / max(upper_area, 1) >= min_upper_fraction and a >= 1.8 * max(b, 1):
                predecessors[lower].add(upper)
                evidence[lower].append({'upper_id': upper, 'hull_overlap_px': a,
                                        'upper_mask_fraction': round(a / upper_area, 3)})
            elif b >= min_overlap_px and b / max(lower_area, 1) >= min_upper_fraction and b >= 1.8 * max(a, 1):
                predecessors[upper].add(lower)
                evidence[upper].append({'upper_id': lower, 'hull_overlap_px': b,
                                        'upper_mask_fraction': round(b / lower_area, 3)})
    # Any unpickable upper instance makes the lower one unsafe in this frame.
    for identity in ids:
        row = by_id[identity]
        row['occluded_by'] = sorted(predecessors[identity])
        row['occlusion_evidence'] = evidence[identity]
        unpickable = [upper for upper in predecessors[identity]
                      if not by_id[upper].get('can_execute', False)]
        if unpickable and row.get('can_execute', False):
            row['can_execute'] = False
            row.setdefault('reasons', []).append(
                '上层物体尚不可抓取：' + ', '.join(sorted(unpickable)))
        row['surface_height_m'] = height_by_id.get(identity)
    remaining = set(ids)
    ordered = []
    while remaining:
        ready = [identity for identity in remaining if not (predecessors[identity] & remaining)]
        if not ready:  # Contradictory silhouettes: do not invent a safe order.
            for identity in remaining:
                by_id[identity]['can_execute'] = False
                by_id[identity].setdefault('reasons', []).append('遮挡顺序不确定，需重新识别')
            ready = list(remaining)
        chosen = max(ready, key=lambda identity: (
            bool(by_id[identity].get('can_execute')),
            height_by_id.get(identity, float('-inf')),
            -ids.index(identity)))
        ordered.append(by_id[chosen])
        remaining.remove(chosen)
    for rank, item in enumerate(ordered, 1):
        item['pick_rank'] = rank
    return ordered
