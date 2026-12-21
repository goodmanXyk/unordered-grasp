"""One grasp point shared by vertical and tilted posture candidates.

在物体掩码内选择有深度支持的抓取点。
"""

import cv2
import numpy as np

MIN_HIGH_ADVANTAGE_M = 0.008
MIN_NONPLANAR_TOP_RMS_M = 0.0065
MIN_HIGH_PATCH_PIXELS = 80


def image_anchor(mask):
    """Use the RGB instance center, or a nearby interior pixel for a concave mask."""
    mask = mask.astype(bool)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("实例掩码为空")
    cx, cy = float(xs.mean()), float(ys.mean())
    x, y = int(round(cx)), int(round(cy))
    if mask[y, x]:
        return x, y
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    yy, xx = np.indices(mask.shape)
    score = distance - 0.03 * np.hypot(xx - cx, yy - cy)
    score[~mask] = -np.inf
    y, x = np.unravel_index(np.argmax(score), mask.shape)
    return int(x), int(y)


def raised_surface_anchor(depth_m, instance_mask, valid, intrinsics, base_T_camera,
                          table_plane_base, center_xy, other_masks=None):
    """Use a coherent raised patch only when the visible surface is not planar.

    仅在连续高处区域明显高于中心、且整体表面并非平面时移动抓取锚点。
    A single closest depth pixel is never a grasp candidate.
    """
    ys, xs = np.where(valid)
    if len(xs) < 100:
        return None, None, {"reason": "insufficient_surface_points"}
    z = depth_m[ys, xs]
    camera = np.column_stack(((xs - intrinsics["ppx"]) * z / intrinsics["fx"],
                              (ys - intrinsics["ppy"]) * z / intrinsics["fy"], z))
    base = camera @ base_T_camera[:3, :3].T + base_T_camera[:3, 3]
    height = base @ table_plane_base[:3] + table_plane_base[3]
    center_x, center_y = center_xy
    planar_distance = np.hypot((xs - center_x) * z / intrinsics["fx"],
                               (ys - center_y) * z / intrinsics["fy"])
    center_values = height[planar_distance <= 0.012]
    if len(center_values) < 50:
        center_values = height[planar_distance <= 0.020]
    center_height = float(np.median(center_values)) if len(center_values) >= 50 else float(np.median(height))
    # A tilted box top still fits a plane; its visible side walls should not
    # make the whole object appear irregular. Fit the higher 60% separately.
    # 倾斜规则物体的顶面仍近似平面；先排除侧壁再判断是否有明显高处。
    centered = base - np.median(base, axis=0)
    distances = np.linalg.norm(centered, axis=1)
    fit = centered[distances <= np.percentile(distances, 90)]
    plane_rms = float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov(fit, rowvar=False))[0])))
    top = base[height >= np.percentile(height, 40)]
    top_plane_rms = float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov(top, rowvar=False))[0])))
    high_level = float(np.percentile(height, 97))
    contours, _ = cv2.findContours(instance_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    rectangle = cv2.minAreaRect(largest_contour)
    width, length = rectangle[1]
    rectangle_fill = float(cv2.contourArea(largest_contour) / max(1.0, width * length))
    evidence = {"center_height_m": center_height, "high_height_p97_m": high_level,
                "surface_plane_rms_m": plane_rms, "top_surface_plane_rms_m": top_plane_rms,
                "mask_rectangle_fill": rectangle_fill}
    if (high_level - center_height < MIN_HIGH_ADVANTAGE_M or
            plane_rms < 0.004 or
            (rectangle_fill >= 0.76 and top_plane_rms < MIN_NONPLANAR_TOP_RMS_M)):
        evidence["reason"] = "center_near_high_surface_or_planar"
        return None, None, evidence
    high_mask = np.zeros(valid.shape, dtype=np.uint8)
    high_mask[ys[height >= high_level - 0.003], xs[height >= high_level - 0.003]] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(high_mask, 8)
    components = []
    height_map = np.full(valid.shape, np.nan, dtype=np.float64)
    height_map[ys, xs] = height
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < MIN_HIGH_PATCH_PIXELS:
            continue
        component = labels == index
        if other_masks is not None:
            overlap = float(np.logical_and(component, other_masks).sum() / area)
            if overlap > 0.20:
                continue
        median_height = float(np.median(height_map[component]))
        if median_height - center_height >= MIN_HIGH_ADVANTAGE_M:
            components.append((median_height, area, component))
    if not components:
        evidence["reason"] = "no_coherent_high_patch"
        return None, None, evidence
    patch_height, patch_area, patch = max(components, key=lambda row: (row[0], row[1]))
    distance = cv2.distanceTransform(patch.astype(np.uint8), cv2.DIST_L2, 5)
    yy, xx = np.indices(valid.shape)
    score = distance - 0.02 * np.hypot(xx - center_x, yy - center_y)
    score[~patch] = -np.inf
    anchor_y, anchor_x = np.unravel_index(np.argmax(score), valid.shape)
    evidence.update({"reason": "coherent_high_patch", "high_patch_pixels": patch_area,
                     "high_patch_median_height_m": patch_height})
    return (int(anchor_x), int(anchor_y)), patch, evidence


def estimate_grasp_point(depth_raw, instance_mask, support_mask, intrinsics,
                         depth_scale, tool_T_camera, base_T_camera=None,
                         table_plane_base=None, other_masks=None, prefer_supported_anchor=False):
    """Choose a center or coherent high patch; infer Z from valid surface points.

    规则表面用中心；明显起伏的表面用连续高处区域。两者的 Z 都用稳健中位数。
    """
    if depth_raw.shape != instance_mask.shape or depth_raw.shape != support_mask.shape:
        raise ValueError("抓取点掩码与深度尺寸不一致")
    if np.any(support_mask & ~instance_mask):
        raise ValueError("深度支撑区域超出实例掩码")
    if other_masks is not None and other_masks.shape != instance_mask.shape:
        raise ValueError("邻物掩码与实例掩码尺寸不一致")
    support_mask = support_mask.astype(bool)
    # The complete RGB mask defines the default XY; a coherent raised surface
    # may move it. A missing reflective center depth never moves XY by itself.
    # 完整 RGB 掩码定义默认 XY；只有可靠高处区域才允许移点。
    center_xy = image_anchor(instance_mask)
    x, y = center_xy
    support_depth_m = depth_raw.astype(np.float64) * depth_scale
    valid = (support_mask & np.isfinite(support_depth_m)
             & (support_depth_m > 0) & (support_depth_m < 1.2))
    selection = {"reason": "table_frame_unavailable"}
    selected_support = valid
    anchor_source = "complete_rgb_instance_center"
    if base_T_camera is not None and table_plane_base is not None:
        high_anchor, high_patch, selection = raised_surface_anchor(
            support_depth_m, instance_mask, valid, intrinsics,
            np.asarray(base_T_camera, dtype=np.float64),
            np.asarray(table_plane_base, dtype=np.float64), center_xy, other_masks)
        if high_anchor is not None:
            x, y = high_anchor
            selected_support = high_patch
            anchor_source = "coherent_high_surface_patch"
    if prefer_supported_anchor and anchor_source == "complete_rgb_instance_center":
        # Fusion has confirmed that the center lacks support but an interior
        # connected depth patch exists. Anchor in that patch before estimating Z.
        # 融合已确认中心缺少深度、内部有连续支撑块，先将抓取点移入可靠块再估算 Z。
        from local_depth import supported_grasp_patch
        patch = supported_grasp_patch(instance_mask, valid)
        if patch.sum() >= 100:
            distance = cv2.distanceTransform(patch.astype(np.uint8), cv2.DIST_L2, 5)
            y, x = map(int, np.unravel_index(np.argmax(distance), patch.shape))
            selected_support = patch
            anchor_source = "coherent_valid_surface_patch"
    yy, xx = np.indices(depth_raw.shape)
    dx_m = (xx - x) * support_depth_m / float(intrinsics["fx"])
    dy_m = (yy - y) * support_depth_m / float(intrinsics["fy"])
    distance_m = np.hypot(dx_m, dy_m)
    local_radius_m = None
    local_support = None
    minimum_points = MIN_HIGH_PATCH_PIXELS if anchor_source == "coherent_high_surface_patch" else 100
    for radius_m in (0.012, 0.020, 0.030):
        local = selected_support & (distance_m <= radius_m)
        if int(local.sum()) >= minimum_points:
            local_radius_m, local_support = radius_m, local
            break
    if local_support is None:
        local_support = selected_support
    depths = support_depth_m[local_support]
    if len(depths) < minimum_points:
        raise ValueError(f"可靠表面深度点不足 {minimum_points} 个")
    low, high = np.percentile(depths, [10, 90])
    trimmed = depths[(depths >= low) & (depths <= high)]
    z = float(np.median(trimmed))
    camera_xyz = np.array([(x - intrinsics["ppx"]) * z / intrinsics["fx"],
                           (y - intrinsics["ppy"]) * z / intrinsics["fy"], z])
    tool_xyz = tool_T_camera[:3, :3] @ camera_xyz + tool_T_camera[:3, 3]
    center_depth = float(depth_raw[center_xy[1], center_xy[0]]) * depth_scale
    anchor_depth = float(depth_raw[y, x]) * depth_scale
    return tool_xyz, {
        "pixel_uv": [x, y], "camera_xyz_m": camera_xyz.tolist(),
        "depth_m": z, "center_depth_m": center_depth if center_depth > 0 else None,
        "anchor_depth_m": anchor_depth if anchor_depth > 0 else None,
        "depth_source": "trimmed_median_of_valid_surface",
        "anchor_source": anchor_source, "center_pixel_uv": list(center_xy),
        "surface_selection": selection,
        "depth_neighborhood_radius_m": local_radius_m,
        "support_points": int(len(depths)), "trimmed_points": int(len(trimmed)),
        "all_depth_support_points": int(valid.sum()),
        "depth_p10_p90_m": [float(low), float(high)],
        "depth_mad_m": float(np.median(np.abs(depths - z))),
    }
