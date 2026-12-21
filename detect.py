"""Serve the Fusion workflow, camera stream and operator interface.

提供融合流程、相机画面与操作界面。
"""

import os
import cv2
import math
import sys
import time
import threading
import webbrowser
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import open3d as o3d
import pyrealsense2 as rs
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from Log.logger import get_logger
from log_retention import cleanup_forever
from flask import Flask, Response, jsonify, render_template, request, send_file
from background_capture import HANDEYE, MODEL_DIR, read_robot_pose
from camera_settings import apply_camera_settings, build_stream_config
from task_snapshot import save_task_snapshot
from analyze_task import DEFAULT_SAM3_PROMPTS, analyze, read_png
from fuse_candidates import fuse
from geometry_fallback import retry_for_missing_pass
from reconstruct_objects import reconstruct
from propose_grasps import propose
from check_reachability import check as check_reachability
from grasp_order import order_grasps

# 日志
logger = get_logger(__name__)

# ── SAM3 推荐开启 TF32 ──
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# Load SAM3 after the startup robot check, so model loading does not delay
# the guarded return to the photo position.
# 先检查机械臂并回拍照位，再加载较慢的 SAM3 模型。
model = None
processor = None

app = Flask(__name__)

# ========== 全局变量 ==========
processed_frame = None
current_mask = None
latest_color_frame = None
latest_depth_frame = None
intr = None
depth_scale = None
frame_lock = threading.Lock()
planning_lock = threading.Lock()
latest_frame_bundle = None
camera_context = None
latest_plan = None
ROOT = Path(__file__).resolve().parent
FUSION_SETTINGS = json.loads((ROOT / 'background_config.json').read_text(encoding='utf-8'))
FUSION_PROMPTS = DEFAULT_SAM3_PROMPTS

# ========== SAM3 显存管理（仅清缓存，不重置模型） ==========
SAM_CALL_COUNTER = 0
SAM_MAX_CALLS = 100
SAM_MODEL_LOCK = threading.Lock()

def check_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        return allocated, cached
    return 0, 0

def clear_sam_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        allocated, cached = check_gpu_memory()
        print(f"✅ 清理缓存后显存: 已分配 {allocated:.2f}GB, 已缓存 {cached:.2f}GB")
        return True
    return False

# ========== Fusion 任务与持久机械臂连接 ==========
execution_lock = threading.Lock()
execution_stop = threading.Event()
execution_state = {'phase': 'idle', 'mode': None, 'completed': 0, 'error': None}
output_lock = threading.Lock()
recent_run_output = []
robot_session = None
robot_connect_lock = threading.Lock()
robot_init_lock = threading.Lock()
robot_recovery_state = {'phase': 'checking', 'message': '正在检查机械臂启动状态'}
camera_stop_event = threading.Event()
camera_ready_event = threading.Event()
camera_last_error = None


def report(message):
    logger.info(message)
    with output_lock:
        recent_run_output.append(message)
        del recent_run_output[:-30]


def load_sam_model():
    """Load and warm SAM3 once after the guarded robot initialization.

    机械臂启动检查完成后加载与预热 SAM3。
    """
    global model, processor
    if model is not None:
        return
    print("[SAM3] 正在加载模型...", flush=True)
    loaded = build_sam3_image_model(checkpoint_path=r"sam3.pt", load_from_HF=False)
    prepared = Sam3Processor(loaded, confidence_threshold=0.3)
    model, processor = loaded, prepared
    print("[SAM3] 模型加载完成", flush=True)
    print("[SAM3] 预热中...", flush=True)
    try:
        image = Image.open(ROOT / "test_image/test_multi_object.jpg")
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            inference_state = processor.set_image(image)
            inference_state = processor.set_text_prompt(state=inference_state, prompt="object")
            # Warm the geometric encoder / decoder path used by box prompts too.
            # 同时预热 box prompt 用到的几何编码分支，缩短重启后的首次规划。
            processor.add_geometric_prompt(
                box=[0.5, 0.5, 0.25, 0.25], label=True, state=inference_state)
            processor.reset_all_prompts(inference_state)
        print("[SAM3] 预热完成", flush=True)
    except Exception as exc:
        print(f"[SAM3] 预热失败: {exc}", flush=True)


def get_robot_session():
    global robot_session
    import lebai_sdk
    from Run import ROBOT_IP
    with robot_connect_lock:
        if robot_session is None or not robot_session.is_connected():
            lebai_sdk.init()
            robot_session = lebai_sdk.connect(ROBOT_IP, False)
            if not robot_session.is_connected():
                robot_session = None
                raise ConnectionError(f'机械臂连接失败: {ROBOT_IP}')
        return robot_session


def perform_robot_recovery():
    """Publish recovery results; caller must hold robot_init_lock.

    自动启动和网页按钮共用恢复流程；调用方必须持有初始化锁。
    """
    global robot_recovery_state
    from robot_recovery import initialize_robot
    started = time.monotonic()
    try:
        new_state = initialize_robot(get_robot_session())
    except Exception as exc:
        new_state = {'phase': 'blocked',
                     'message': f'机械臂连接或状态读取失败：{type(exc).__name__}: {exc}'}
    new_state = dict(new_state)
    new_state['duration_s'] = round(time.monotonic() - started, 2)
    changed = (new_state.get('phase'), new_state.get('message')) != (
        robot_recovery_state.get('phase'), robot_recovery_state.get('message'))
    robot_recovery_state = new_state
    if changed:
        message = f"机械臂初始化：{new_state['message']}（{new_state['duration_s']:.1f}s）"
        report(message)
        print(message, flush=True)
    return new_state


def refresh_robot_recovery(force=False):
    """Verify readiness cheaply, or run full recovery only when needed.

    已就绪时只读检查状态与拍照位，避免每 5 秒重复 start_sys；状态变化时才恢复。
    自动检查与抓取、手动恢复互斥。
    """
    global robot_recovery_state
    if execution_lock.locked() or not robot_init_lock.acquire(blocking=False):
        return robot_recovery_state
    try:
        if execution_lock.locked():
            return robot_recovery_state
        if not force and robot_recovery_state.get('phase') == 'ready':
            from robot_recovery import verify_ready
            try:
                if verify_ready(get_robot_session())['ready']:
                    return robot_recovery_state
            except Exception:
                pass
            robot_recovery_state = {'phase': 'initializing',
                                    'message': '检测到机械臂状态变化，正在重新初始化'}
        return perform_robot_recovery()
    finally:
        robot_init_lock.release()


def manual_robot_recovery():
    """Finish the manual request and release its reserved lock.

    后台执行网页恢复请求，并在异常时释放初始化锁。
    """
    try:
        perform_robot_recovery()
    finally:
        robot_init_lock.release()


def robot_recovery_loop():
    while True:
        refresh_robot_recovery()
        time.sleep(5)


def run_fusion(mode, run_id, requested_at_utc, one_cycle=False, grasp_mode='Vertical'):
    from Run import execute_cycle
    from fusion_flow import run_cycles
    from robot_recovery import initialize_robot
    run_record = {'run_id': run_id, 'mode': mode, 'grasp_mode': grasp_mode,
                  'one_cycle': one_cycle,
                  'requested_at_utc': requested_at_utc,
                  'plans': [], 'grasp_attempts': [], 'outcome': 'RUNNING'}
    try:
        robot = get_robot_session()
        startup = initialize_robot(robot)
        if startup['phase'] != 'ready':
            raise RuntimeError(startup['message'])
        def plan_once(recognition):
            execution_state['phase'] = 'analyzing'
            started = datetime.now(timezone.utc).isoformat()
            try:
                plan = build_fusion_plan(recognition, grasp_mode)
            except Exception as exc:
                run_record['plans'].append({'started_at_utc': started,
                                            'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                                            'error': f'{type(exc).__name__}: {exc}'})
                raise
            run_record['plans'].append({'task_id': plan['task_id'],
                                        'started_at_utc': started,
                                        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                                        'eligible_instance_ids': [item['instance_id'] for item in plan['items']
                                                                  if item['can_execute']]})
            return plan

        def grasp_one(task_id, instance_id, recognition):
            execution_state['phase'] = 'grasping'
            report(f'{recognition} 抓取 {task_id}/{instance_id}')
            attempt = {'task_id': task_id, 'instance_id': instance_id,
                       'started_at_utc': datetime.now(timezone.utc).isoformat()}
            try:
                execute_cycle(robot, task_id, instance_id, recognition,
                              allow_aged_snapshot=(recognition == 'All'))
                attempt['outcome'] = 'COMPLETED'
            except Exception as exc:
                attempt.update(outcome='FAILED', error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                attempt['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
                run_record['grasp_attempts'].append(attempt)
            execution_state['completed'] += 1

        run_cycles(mode, plan_once, grasp_one, execution_stop.is_set, report,
                   max_cycles=1 if one_cycle else 20)
        execution_state['phase'] = 'stopped' if execution_stop.is_set() else 'completed'
        run_record['outcome'] = execution_state['phase'].upper()
    except Exception as exc:
        execution_state['phase'] = 'error'
        execution_state['error'] = f'{type(exc).__name__}: {exc}'
        run_record.update(outcome='ERROR', error=execution_state['error'])
        logger.exception('Fusion 执行中止')
        report('执行中止：' + execution_state['error'])
    finally:
        run_record['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        run_record['completed_grasps'] = execution_state['completed']
        try:
            records_dir = ROOT / 'fusion_runs'
            records_dir.mkdir(exist_ok=True)
            (records_dir / f'{run_id}.json').write_text(
                json.dumps(run_record, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            logger.exception('Fusion 运行记录保存失败')
        # 保留 SDK 连接和控制器启动状态，下一次任务直接复用。
        execution_lock.release()

# ========== ROI 配置 ==========
ROI_ENABLED = True
ROI_TOP = 0.05
ROI_BOTTOM = 0.75
ROI_LEFT = 0.0
ROI_RIGHT = 1.0

def get_roi_bounds(img_height, img_width):
    y1 = int(img_height * ROI_TOP)
    y2 = int(img_height * ROI_BOTTOM)
    x1 = int(img_width * ROI_LEFT)
    x2 = int(img_width * ROI_RIGHT)
    return y1, y2, x1, x2

def apply_roi(img):
    if not ROI_ENABLED:
        return img, 0, img.shape[0], 0, img.shape[1]
    y1, y2, x1, x2 = get_roi_bounds(img.shape[0], img.shape[1])
    return img[y1:y2, x1:x2], y1, y2, x1, x2

def restore_mask_roi(mask, img_height, img_width):
    if not ROI_ENABLED:
        return mask
    full_mask = np.zeros((img_height, img_width), dtype=mask.dtype)
    y1, y2, x1, x2 = get_roi_bounds(img_height, img_width)
    full_mask[y1:y2, x1:x2] = mask
    return full_mask

# ========== Realsense 相机 ==========
pipeline = rs.pipeline()

T_cam_to_tool = np.array([
    [1, 0, 0, -0.045],
    [0, 1, 0, -0.058],
    [0, 0, 1, -0.176],
    [0, 0, 0, 1]
])

# ========== 点云处理（优化版） ==========
def get_mask_pointcloud_center_and_normal_optimized(depth, mask, intr, depth_scale):
    h, w = depth.shape
    ys, xs = np.where(mask > 0)
    if len(ys) < 100:
        return None, None, None, None
    z_vals = depth[ys, xs] * depth_scale
    valid = (z_vals > 0) & (z_vals < 1.2)
    if np.sum(valid) < 100:
        return None, None, None, None
    xs = xs[valid]
    ys = ys[valid]
    z_vals = z_vals[valid]
    x_vals = (xs - intr.ppx) * z_vals / intr.fx
    y_vals = (ys - intr.ppy) * z_vals / intr.fy
    pts = np.column_stack((x_vals, y_vals, z_vals))
    if len(pts) < 100:
        return None, None, None, None
    z_min = np.min(pts[:, 2])
    pts = pts[pts[:, 2] < z_min + 0.08]
    if len(pts) < 30:
        return None, None, None, None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    labels = np.array(pcd.cluster_dbscan(eps=0.025, min_points=30))
    if labels.max() < 0:
        obj_pts = pts
    else:
        label_counts = np.bincount(labels[labels >= 0])
        if len(label_counts) == 0:
            obj_pts = pts
        else:
            largest_label = np.argmax(label_counts)
            obj_pts = pts[labels == largest_label]
    if len(obj_pts) < 30:
        obj_pts = pts
    center = obj_pts.mean(axis=0)
    pcd_obj = o3d.geometry.PointCloud()
    pcd_obj.points = o3d.utility.Vector3dVector(obj_pts)
    pcd_obj.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))
    normals = np.asarray(pcd_obj.normals)
    normal = normals.mean(axis=0)
    normal = normal / (np.linalg.norm(normal) + 1e-6)
    u = int(center[0] * intr.fx / center[2] + intr.ppx)
    v = int(center[1] * intr.fy / center[2] + intr.ppy)
    u = max(0, min(w - 1, u))
    v = max(0, min(h - 1, v))
    return center, normal, (u, v), obj_pts

# ========== SAM3 推理 ==========
SAM3_PROMPTS = DEFAULT_SAM3_PROMPTS

@app.route('/sam')
def sam():
    return jsonify({'error': 'Fusion 模式请使用 /api/plan'}), 410
    global current_mask, processed_frame, SAM_CALL_COUNTER, model, processor
    with SAM_MODEL_LOCK:
        SAM_CALL_COUNTER += 1
        if SAM_CALL_COUNTER >= SAM_MAX_CALLS:
            clear_sam_cache()
            SAM_CALL_COUNTER = 0
    try:
        with frame_lock:
            if latest_color_frame is None:
                return jsonify({"error": "相机未就绪"}), 500
            img = latest_color_frame.copy()
        orig_h, orig_w = img.shape[:2]
        if ROI_ENABLED:
            img_roi, roi_y1, roi_y2, roi_x1, roi_x2 = apply_roi(img)
        else:
            img_roi = img
            roi_y1, roi_y2, roi_x1, roi_x2 = 0, orig_h, 0, orig_w
        t0 = time.time()
        rgb_roi = cv2.cvtColor(img_roi, cv2.COLOR_BGR2RGB)
        pil_roi = Image.fromarray(rgb_roi)

        # ========== 关键：使用官方推荐的 bfloat16 autocast 包裹 SAM3 推理 ==========
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                inference_state = processor.set_image(pil_roi)
                all_masks, all_boxes, all_scores, all_prompts = [], [], [], []
                for prompt in SAM3_PROMPTS:
                    state = processor.set_text_prompt(state=inference_state, prompt=prompt)
                    masks = state.get("masks", [])
                    boxes = state.get("boxes", [])
                    scores = state.get("scores", [])
                    for j in range(len(masks)):
                        all_masks.append(masks[j])
                        all_boxes.append(boxes[j] if j < len(boxes) else None)
                        all_scores.append(scores[j] if j < len(scores) else 0.0)
                        all_prompts.append(prompt)
                    processor.reset_all_prompts(inference_state)
                del inference_state

        print(f"[SAM3] 推理耗时: {(time.time()-t0)*1000:.0f}ms, 共 {len(all_masks)} 个候选")
        best_mask, best_box, best_conf = None, None, 0.0
        if len(all_masks) > 0:
            scored = []
            for idx, m in enumerate(all_masks):
                if isinstance(m, torch.Tensor):
                    m = m.cpu().numpy()
                m = np.squeeze(m)
                if m.ndim > 2:
                    m = m[0]
                roi_h, roi_w = img_roi.shape[:2]
                if m.shape[:2] != (roi_h, roi_w):
                    m = cv2.resize(m.astype(np.float32), (roi_w, roi_h))
                mask_2d = (m > 0.5).astype(np.uint8)
                conf = all_scores[idx]
                area = np.sum(mask_2d)
                scored.append((-conf, -area, idx))
            scored.sort()
            best_idx = scored[0][2]
            best_mask = (np.squeeze(all_masks[best_idx].cpu().numpy() if isinstance(all_masks[best_idx], torch.Tensor) else all_masks[best_idx]) > 0.5).astype(np.uint8)
            if best_mask.ndim > 2:
                best_mask = best_mask[0]
            roi_h, roi_w = img_roi.shape[:2]
            if best_mask.shape[:2] != (roi_h, roi_w):
                best_mask = cv2.resize(best_mask.astype(np.float32), (roi_w, roi_h)).astype(np.uint8)
            best_conf = all_scores[best_idx]
            best_prompt = all_prompts[best_idx]
            b = all_boxes[best_idx]
            if b is not None:
                if isinstance(b, torch.Tensor):
                    b = b.cpu().numpy()
                b = np.squeeze(b).flatten()
                if len(b) >= 4:
                    best_box = b[:4].astype(float).copy()
            print(f"[SAM3] 最优: prompt='{best_prompt}', conf={best_conf:.2f}")
        del all_masks, all_boxes, all_scores, all_prompts, pil_roi, rgb_roi, img_roi
        if best_mask is not None:
            best_mask = restore_mask_roi(best_mask, orig_h, orig_w)
            if best_box is not None:
                best_box[0] += roi_x1
                best_box[1] += roi_y1
                best_box[2] += roi_x1
                best_box[3] += roi_y1
        with frame_lock:
            current_mask = best_mask
            vis = img.copy()
            if ROI_ENABLED:
                cv2.rectangle(vis, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 0), 2)
                cv2.putText(vis, "ROI", (roi_x1+5, roi_y1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            if best_mask is not None:
                alpha = 0.5
                green = np.array([0, 255, 0], dtype=np.uint8)
                mask_bool = best_mask.astype(bool)
                vis[mask_bool] = (vis[mask_bool] * (1 - alpha) + green * alpha).astype(np.uint8)
                if best_box is not None:
                    x1, y1, x2, y2 = best_box.astype(int)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(vis, f"{best_conf:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            processed_frame = vis
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"status": "sam_done", "mask_found": best_mask is not None})
    except Exception as e:
        print(f"SAM推理异常: {e}")
        import traceback; traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500

# ========== 角度计算 ==========
ANGLE_HISTORY_LEN = 10
angle_history = []

def get_grasp_angle_from_mask(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    contour_points = largest_contour.reshape(-1, 2)
    if len(contour_points) < 4:
        return None
    hull = cv2.convexHull(contour_points, returnPoints=True)
    hull_points = hull.reshape(-1, 2)
    if len(hull_points) < 4:
        hull_points = contour_points
    edges = []
    n = len(hull_points)
    for i in range(n):
        p1 = hull_points[i]
        p2 = hull_points[(i+1)%n]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = (dx**2 + dy**2)**0.5
        edges.append((length, dx, dy, p1, p2))
    max_edge = max(edges, key=lambda x: x[0])
    _, dx, dy, _, _ = max_edge
    if dx < 0:
        dx, dy = -dx, -dy
    angle_rad = -(math.atan2(dy, dx) + math.pi/2)
    while angle_rad > math.pi/2:
        angle_rad -= math.pi
    while angle_rad < -math.pi/2:
        angle_rad += math.pi
    return angle_rad

# ========== 点云接口 ==========
@app.route('/pointcloud')
def pointcloud():
    return jsonify({'error': 'Fusion 模式请使用 /api/plan'}), 410
    global processed_frame, current_mask, depth_scale
    start_time = time.time()
    with frame_lock:
        if latest_color_frame is None or latest_depth_frame is None:
            return jsonify({"error": "相机未就绪"}), 500
        if current_mask is None:
            return jsonify({"error": "没有有效的掩码，请先执行SAM"}), 400
        if np.sum(current_mask) == 0:
            return jsonify({"error": "掩码为空"}), 500
        img = latest_color_frame.copy()
        depth = latest_depth_frame.copy()
        mask = current_mask.copy()
    center, normal, uv, obj_pts = get_mask_pointcloud_center_and_normal_optimized(
        depth, mask, intr, depth_scale
    )
    processing_time = time.time() - start_time
    print(f"点云处理耗时: {processing_time*1000:.0f}ms")
    if center is None:
        return jsonify({"status": "no_object"})
    x, y, z = center
    u, v = uv
    grasp_theta = get_grasp_angle_from_mask(mask)
    if grasp_theta is None:
        return jsonify({"status": "angle_error", "error": "无法计算抓取角度"}), 500
    point_cam = np.array([x, y, z, 1])
    point_tool = T_cam_to_tool @ point_cam
    tx, ty, tz = point_tool[:3]
    print("\n====== 点云检测结果 ======")
    print(f"像素坐标 (u, v): ({u}, {v})")
    print(f"相机坐标 (x, y, z): [{x:.6f}, {y:.6f}, {z:.6f}]")
    print(f"法向量 (nx, ny, nz): [{normal[0]:.6f}, {normal[1]:.6f}, {normal[2]:.6f}]")
    print(f"抓取角度 (rad): {grasp_theta:.4f}")
    print("------ 坐标变换 ------")
    print(f"工具坐标 (x, y, z): [{tx:.6f}, {ty:.6f}, {tz:.6f}]")
    print(f"总耗时: {(time.time()-start_time)*1000:.0f}ms")
    vis = img.copy()
    if 0 <= u < 640 and 0 <= v < 480:
        cv2.circle(vis, (u, v), 6, (0, 255, 0), -1)
        scale = 80
        dx = int(np.cos(grasp_theta) * scale)
        dy = int(np.sin(grasp_theta) * scale)
        cv2.arrowedLine(vis, (u, v), (u+dx, v+dy), (255, 0, 0), 2)
        cv2.putText(vis, f"theta:{grasp_theta:.2f}", (u+10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
    with frame_lock:
        processed_frame = vis
    return jsonify({
        "status": "ok",
        "center_camera": {"x": float(x), "y": float(y), "z": float(z)},
        "normal": {"nx": float(normal[0]), "ny": float(normal[1]), "nz": float(normal[2])},
        "tool_xyz": {"x": float(tx), "y": float(ty), "z": float(tz)},
        "theta_rad": grasp_theta,
        "processing_time_ms": round(processing_time*1000, 0)
    })

# ========== 相机线程（优化） ==========
def camera_thread():
    global latest_color_frame, latest_depth_frame, latest_frame_bundle
    global camera_context, intr, depth_scale, pipeline, camera_last_error
    pipeline_started = False
    reconnect_attempts = 0
    max_reconnect_attempts = 5
    while not camera_stop_event.is_set():
        try:
            print("正在初始化RealSense相机...")
            profile = pipeline.start(build_stream_config(FUSION_SETTINGS['camera']))
            pipeline_started = True
            reconnect_attempts = 0
            align = rs.align(rs.stream.color)
            device = profile.get_device()
            depth_scale = device.first_depth_sensor().get_depth_scale()
            actual_camera_settings = apply_camera_settings(device, FUSION_SETTINGS['camera'])
            camera_context = {
                'serial': device.get_info(rs.camera_info.serial_number),
                'camera_settings': actual_camera_settings,
            }
            camera_last_error = None
            print(f"相机序列号: {camera_context['serial']}")
            print(f"深度比例: {depth_scale}")
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            print(f"相机内参: fx={intr.fx}, fy={intr.fy}, cx={intr.ppx}, cy={intr.ppy}")
            print("相机初始化成功，开始采集...")

            def frame_meta(frame):
                return {'frame_number': int(frame.get_frame_number()),
                        'timestamp_ms': float(frame.get_timestamp()),
                        'timestamp_domain': str(frame.get_frame_timestamp_domain())}

            frame_interval = 1.0 / max(1, int(FUSION_SETTINGS['camera']['fps']))
            last_frame_time = time.time()
            while not camera_stop_event.is_set():
                try:
                    frames = pipeline.wait_for_frames(timeout_ms=5000)
                    color_frame = frames.get_color_frame()
                    if not color_frame:
                        time.sleep(0.01)
                        continue
                    aligned_frames = align.process(frames)
                    color_frame = aligned_frames.get_color_frame()
                    depth_frame = aligned_frames.get_depth_frame()
                    if not color_frame or not depth_frame:
                        time.sleep(0.01)
                        continue
                    color_image = np.asanyarray(color_frame.get_data())
                    depth_image = np.asanyarray(depth_frame.get_data())
                    frame_bundle = {
                        'color': color_image.copy(), 'depth': depth_image.copy(),
                        'color_meta': frame_meta(color_frame), 'depth_meta': frame_meta(depth_frame),
                        'received_at': time.monotonic(),
                    }
                    with frame_lock:
                        latest_color_frame = color_image.copy()
                        latest_depth_frame = depth_image.copy()
                        latest_frame_bundle = frame_bundle
                    camera_ready_event.set()
                    camera_last_error = None
                    elapsed = time.time() - last_frame_time
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)
                    last_frame_time = time.time()
                except RuntimeError as e:
                    if camera_stop_event.is_set():
                        break
                    camera_last_error = f'读取帧失败：{e}'
                    print(f"相机读取异常: {e}")
                    time.sleep(1)
                except Exception as e:
                    if camera_stop_event.is_set():
                        break
                    camera_last_error = f'处理帧失败：{e}'
                    print(f"处理帧时异常: {e}")
                    time.sleep(0.5)
        except Exception as e:
            if camera_stop_event.is_set():
                break
            camera_last_error = f'{type(e).__name__}: {e}'
            camera_ready_event.clear()
            print(f"相机初始化失败: {e}")
            import traceback; traceback.print_exc()
            if pipeline_started:
                try:
                    pipeline.stop()
                except:
                    pass
                pipeline_started = False
            reconnect_attempts += 1
            if reconnect_attempts > max_reconnect_attempts:
                wait_s = 30
                print(f"相机重连失败 {reconnect_attempts} 次，等待{wait_s}秒后重试...")
                reconnect_attempts = 0
            else:
                wait_s = 5
                print(f"{wait_s}秒后重试连接 ({reconnect_attempts}/{max_reconnect_attempts})...")
            if camera_stop_event.wait(wait_s):
                break
            try:
                pipeline = rs.pipeline()
            except:
                pass
        finally:
            if pipeline_started:
                try:
                    pipeline.stop()
                    print("相机管道已停止")
                except Exception as e:
                    print(f"停止相机管道时出错: {e}")
                pipeline_started = False
    print("相机线程已退出")

# ========== Flask 路由 ==========
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    """Read-only readiness for the demo launcher; never triggers inference or motion."""
    with frame_lock:
        camera_ready = (latest_frame_bundle is not None and intr is not None and
                        time.monotonic() - latest_frame_bundle['received_at'] < 2.0)
    grasp_process_alive = execution_lock.locked()
    model_loaded = model is not None and processor is not None
    robot_ready = robot_recovery_state.get('phase') == 'ready'
    ready = model_loaded and camera_ready
    return jsonify({
        "status": "ok" if ready else "degraded",
        "model_loaded": model_loaded,
        "camera_ready": camera_ready,
        "robot_ready": robot_ready,
        "camera_error": camera_last_error,
        "grasp_process_alive": grasp_process_alive,
    }), 200 if ready else 503


def build_fusion_plan(recognition_mode, grasp_mode='Vertical'):
    global latest_plan, processed_frame
    if recognition_mode not in ('Single', 'All'):
        raise ValueError('recognition 只能是 Single 或 All')
    if grasp_mode not in ('Vertical', 'SixDof'):
        raise ValueError('grasp_mode 只能是 Vertical 或 SixDof')
    if not planning_lock.acquire(blocking=False):
        raise RuntimeError('已有 Fusion 规划正在运行')
    try:
        robot_ip = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))['robot']['ip']
        from Run import current_pose
        robot = robot_session
        pose_reader = ((lambda: current_pose(robot)) if robot is not None
                       else (lambda: read_robot_pose(robot_ip)))
        pose_before = pose_reader()
        with frame_lock:
            if latest_frame_bundle is None or camera_context is None or intr is None:
                raise RuntimeError('相机尚未就绪')
            if time.monotonic() - latest_frame_bundle['received_at'] > 1.0:
                raise RuntimeError('相机帧已经过期')
            bundle = latest_frame_bundle.copy()
            context = camera_context.copy()
            intrinsics = {key: float(getattr(intr, key)) for key in ('fx', 'fy', 'ppx', 'ppy')}
            scale = float(depth_scale)
        pose_after = pose_reader()
        version = FUSION_SETTINGS['active_background_version']
        task_path = save_task_snapshot(
            color_bgr=bundle['color'], depth_raw=bundle['depth'],
            color_frame=bundle['color_meta'], depth_frame=bundle['depth_meta'],
            pose_before=pose_before, pose_after=pose_after,
            camera_serial=context['serial'], intrinsics=intrinsics,
            depth_scale=scale, camera_settings=context['camera_settings'],
            settings=FUSION_SETTINGS,
            background_path=MODEL_DIR / f'{version}.json', handeye_path=HANDEYE,
            algorithm_mode='Fusion', recognition_mode=recognition_mode,
            grasp_mode=grasp_mode)
        plan_timings = {}

        def timed_phase(name, function):
            started = time.perf_counter()
            result = function()
            plan_timings[name] = round((time.perf_counter() - started) * 1000, 1)
            return result

        with SAM_MODEL_LOCK:
            timed_phase('sam3_analyze', lambda: analyze(task_path, FUSION_PROMPTS, True, processor=processor))
        fusion_dir = timed_phase('fuse', lambda: fuse(task_path, FUSION_SETTINGS))
        fusion_dir, fallback_applied = timed_phase(
            'fallback', lambda: retry_for_missing_pass(task_path, FUSION_SETTINGS))
        if fallback_applied:
            report('同帧 13 mm 几何回退增加 PASS 候选且保留原有 PASS，严格结果已留档')
        reconstruction_dir = timed_phase('reconstruct', lambda: reconstruct(task_path))
        candidates_path = timed_phase(
            'propose', lambda: propose(task_path, reconstruction_dir / 'objects.json'))
        reach_path = task_path.parent / 'analysis' / 'reconstruction' / 'reachability.json'
        timed_phase('ik', lambda: check_reachability(
            candidates_path, reach_path, robot=robot_session,
            include_tilted=(grasp_mode == 'SixDof')))
        fused = json.loads((fusion_dir / 'instances.json').read_text(encoding='utf-8'))
        reconstructed = json.loads((reconstruction_dir / 'objects.json').read_text(encoding='utf-8'))
        grasps = json.loads(candidates_path.read_text(encoding='utf-8'))
        reach = json.loads(reach_path.read_text(encoding='utf-8'))
        reachable = {row['instance_id']: row for row in reach['candidates']}
        by_id = {row['instance_id']: row for row in grasps['candidates']}
        from Run import select_sixdof_route
        items = []
        for item in fused['instances']:
            identity = item['instance_id']
            ik = reachable.get(identity)
            candidate = by_id.get(identity)
            clearance_ok = (candidate is not None and
                            candidate['pose_sequence'].get('descend_clearance_ok', False))
            tilted = []
            if candidate is not None and ik is not None:
                ik_by_posture = {row['posture_id']: row for row in ik.get('tilted_postures', [])}
                tilted = [{
                    'posture_id': posture['posture_id'],
                    'source': posture['source'],
                    'normal_tilt_degrees': posture['normal_tilt_degrees'],
                    'geometry_score': posture['geometry_score'],
                    'grasp_quality_score': posture.get('grasp_quality_score'),
                    'plane_rms_m': posture['plane_rms_m'],
                    'support_points': posture['support_points'],
                    'collision_evidence': posture.get('collision_evidence'),
                    'surface_normal_base': posture['surface_normal_base'],
                    'grasp_pose': posture['grasp_pose'],
                    'ik_status': ik_by_posture.get(posture['posture_id'], {}).get('sequence_status', 'NOT_CHECKED'),
                    'can_execute': (ik_by_posture.get(posture['posture_id'], {}).get('sequence_status') ==
                                    'ALL_WAYPOINTS_IK_SOLVED' and
                                    posture.get('collision_evidence', {}).get('status') == 'CLEAR'),
                    'reason': posture['reason'],
                } for posture in candidate.get('tilted_postures', [])]
                tilted.sort(key=lambda row: (
                    row['can_execute'], row['grasp_quality_score'] or 0.0), reverse=True)
            route_kind, selected = (select_sixdof_route(candidate, ik)
                                    if grasp_mode == 'SixDof' and candidate is not None and ik is not None
                                    else (None, None))
            insertion_ok = (candidate is not None and
                            candidate['pose_sequence'].get('surface_insertion_margin_m') is not None and
                            candidate['pose_sequence']['surface_insertion_margin_m'] > 0)
            can_execute = (item['status'] == 'PASS' and clearance_ok and ik is not None and
                           (ik['sequence_status'] == 'ALL_WAYPOINTS_IK_SOLVED' if grasp_mode == 'Vertical'
                            else selected is not None and insertion_ok))
            reasons = list(item.get('reasons', []))
            if item['status'] == 'PASS' and not can_execute and candidate is not None:
                sequence = candidate['pose_sequence']
                if (sequence['descend_tcp_height_above_table_m'] <
                        sequence['minimum_descend_clearance_m'] - 1e-6):
                    reasons.append(
                        f"抓取位距桌面 {sequence['descend_tcp_height_above_table_m'] * 1000:.2f} mm，"
                        f"要求至少 {sequence['minimum_descend_clearance_m'] * 1000:.0f} mm")
                elif not clearance_ok:
                    reasons.append('抓取位进入物体表面的余量不足')
                if grasp_mode == 'Vertical' and (ik is None or ik['sequence_status'] != 'ALL_WAYPOINTS_IK_SOLVED'):
                    reasons.append('垂直抓取路径 IK 未全部求解')
            if grasp_mode == 'SixDof' and item['status'] == 'PASS' and not can_execute:
                if not clearance_ok or not insertion_ok:
                    reasons.append('PCA 下降位桌面净空或表面插入余量不足')
                elif selected is None:
                    reasons.append('PCA 与垂直回退均未通过夹爪包络、净空及 IK 检查')
            items.append({
                'instance_id': identity, 'status': item['status'],
                'reasons': reasons, 'bbox_xyxy': item.get('bbox_xyxy'),
                'selected_sam_id': item.get('selected_sam_id'),
                'grasp_point': candidate['grasp_point_evidence'] if candidate else None,
                'grasp_pose': candidate['pose_sequence']['grasp_pose'] if candidate else None,
                'tilted_postures': tilted,
                'selected_route_kind': route_kind,
                'selected_posture_id': selected['posture_id'] if route_kind == 'PCA' else None,
                'ik_status': ik['sequence_status'] if ik else 'NOT_CHECKED',
                'descend_clearance_m': (candidate['pose_sequence']['descend_tcp_height_above_table_m']
                                        if candidate else None),
                'can_execute': can_execute,
            })
        height_by_id = {row['instance_id']: float(row['table_distance_median_m'])
                        for row in reconstructed['objects'] if row.get('table_distance_median_m') is not None}
        with np.load(fusion_dir / 'instance_masks.npz', allow_pickle=False) as mask_file:
            masks_for_order = {identity: mask_file[identity].astype(bool)
                               for identity in mask_file.files}
        items = order_grasps(items, masks_for_order, height_by_id)
        latest_plan = {'task_id': task_path.parent.name, 'recognition': recognition_mode,
                       'grasp_mode': grasp_mode, 'timings_ms': plan_timings,
                       'items': items, 'created_at': time.time()}
        print(f"[规划] {task_path.parent.name} 耗时(ms): {plan_timings}", flush=True)
        try:
            result_overlay = read_png(fusion_dir / 'fusion_pass_overlay.png')
        except (OSError, ValueError):
            logger.exception('读取融合结果预览失败，暂时显示本次 RGB 快照')
            result_overlay = bundle['color'].copy()
        with frame_lock:
            processed_frame = result_overlay
        return latest_plan
    finally:
        planning_lock.release()


@app.route('/api/status')
def fusion_status():
    with frame_lock:
        camera_ready = latest_frame_bundle is not None and time.monotonic() - latest_frame_bundle['received_at'] < 1.0
    with output_lock:
        output = recent_run_output[-12:]
    feedback_attempts = []
    if not execution_lock.locked() and execution_state.get('run_id'):
        from grasp_feedback import read_feedback
        run_path = ROOT / 'fusion_runs' / f"{execution_state['run_id']}.json"
        if run_path.is_file():
            run_data = json.loads(run_path.read_text(encoding='utf-8'))
            for attempt in run_data.get('grasp_attempts', []):
                feedback_attempts.append({
                    'task_id': attempt['task_id'], 'instance_id': attempt['instance_id'],
                    'outcome': attempt['outcome'],
                    'feedback': read_feedback(ROOT, attempt['task_id'], attempt['instance_id'])})
    return jsonify({'mode': 'Fusion', 'camera_ready': camera_ready,
                    'camera_settings': (camera_context or {}).get('camera_settings'),
                    'camera_error': camera_last_error,
                    'model_ready': model is not None,
                    'planning': planning_lock.locked(),
                    'executing': execution_lock.locked(),
                    'robot_initializing': robot_init_lock.locked(),
                    'execution': execution_state.copy(),
                    'plan': latest_plan, 'recent_output': output,
                    'feedback_attempts': feedback_attempts,
                    'robot_connected': robot_session is not None and robot_session.is_connected(),
                    'robot_recovery': robot_recovery_state.copy()})


@app.route('/api/robot/recover', methods=['POST'])
def recover_robot():
    """Start an exclusive, asynchronous power-on and photo-position recovery.

    网页初始化入口：上电使能、回拍照位、读取实际状态确认到位。
    """
    global robot_recovery_state, latest_plan
    if not robot_init_lock.acquire(blocking=False):
        return jsonify({'error': '机械臂正在初始化恢复，请稍候'}), 409
    if execution_lock.locked() or planning_lock.locked():
        robot_init_lock.release()
        return jsonify({'error': '抓取或规划正在运行，请等待当前任务结束后恢复'}), 409
    robot_recovery_state = {'phase': 'initializing',
                            'message': '正在上电使能并回到拍照位，请在现场监看机械臂'}
    latest_plan = None
    try:
        threading.Thread(target=manual_robot_recovery, daemon=True).start()
    except Exception as exc:
        robot_recovery_state = {'phase': 'blocked', 'message': f'恢复任务启动失败：{exc}'}
        robot_init_lock.release()
        return jsonify({'error': robot_recovery_state['message']}), 500
    return jsonify({'status': 'initializing', 'message': '已启动机械臂初始化恢复'}), 202


@app.route('/api/grasp_feedback', methods=['POST'])
def fusion_grasp_feedback():
    from grasp_feedback import save_feedback
    body = request.get_json(silent=True) or {}
    try:
        result = save_feedback(ROOT, body.get('task_id', ''),
                               body.get('instance_id', ''), body.get('label', ''))
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 404
    return jsonify(result)


@app.route('/api/plan', methods=['POST'])
def fusion_plan():
    return jsonify({'error': '请使用 /api/start；启动后自动拍照分析'}), 410


@app.route('/api/start', methods=['POST'])
def fusion_start():
    global latest_plan
    body = request.get_json(silent=True) or {}
    mode = body.get('recognition')
    if mode not in ('Single', 'All'):
        return jsonify({'error': '请选择 Single 或 All'}), 400
    grasp_mode = body.get('grasp_mode', 'Vertical')
    if grasp_mode not in ('Vertical', 'SixDof'):
        return jsonify({'error': '请选择 Vertical 或 SixDof'}), 400
    one_cycle = body.get('one_cycle', False)
    if not isinstance(one_cycle, bool):
        return jsonify({'error': 'one_cycle 必须是布尔值'}), 400
    if model is None or processor is None:
        return jsonify({'error': 'SAM3 模型尚未加载完成，请稍候'}), 409
    if not robot_init_lock.acquire(blocking=False):
        return jsonify({'error': '机械臂正在初始化，请稍后重试'}), 409
    try:
        if robot_recovery_state.get('phase') != 'ready':
            return jsonify({'error': robot_recovery_state.get('message', '机械臂尚未就绪')}), 409
        if not execution_lock.acquire(blocking=False):
            return jsonify({'error': '抓取任务仍在运行'}), 409
    finally:
        robot_init_lock.release()
    execution_stop.clear()
    latest_plan = None
    run_id = uuid.uuid4().hex
    requested_at_utc = datetime.now(timezone.utc).isoformat()
    execution_state.update(phase='starting', mode=mode, grasp_mode=grasp_mode,
                           completed=0, error=None,
                           run_id=run_id, requested_at_utc=requested_at_utc)
    with output_lock:
        recent_run_output.clear()
    try:
        threading.Thread(target=run_fusion,
                         args=(mode, run_id, requested_at_utc, one_cycle, grasp_mode), daemon=True).start()
    except Exception:
        execution_lock.release()
        raise
    return jsonify({'status': 'started', 'recognition': mode, 'run_id': run_id,
                    'one_cycle': one_cycle, 'grasp_mode': grasp_mode})


@app.route('/api/stop', methods=['POST'])
def fusion_stop():
    if not execution_lock.locked():
        return jsonify({'status': 'idle'})
    execution_stop.set()
    return jsonify({'status': 'stop_requested', 'message': '当前抓放周期结束后停止'})


@app.route('/api/overlay/<task_id>')
def fusion_overlay(task_id):
    if len(task_id) != 32 or any(c not in '0123456789abcdef' for c in task_id):
        return jsonify({'error': '无效任务 ID'}), 400
    filename = 'fusion_overlay.png' if request.args.get('review') == '1' else 'fusion_pass_overlay.png'
    path = ROOT / 'tasks' / task_id / 'analysis' / 'fusion' / filename
    if not path.is_file():
        return jsonify({'error': '结果不存在'}), 404
    return send_file(path, mimetype='image/png', max_age=0)

@app.route('/capture')
def capture():
    global processed_frame
    with frame_lock:
        if latest_color_frame is None:
            return jsonify({"error": "相机未就绪"}), 500
        processed_frame = latest_color_frame.copy()
    return jsonify({"status": "ok"})

@app.route('/roi', methods=['GET', 'POST'])
def set_roi():
    global ROI_ENABLED, ROI_TOP, ROI_BOTTOM, ROI_LEFT, ROI_RIGHT
    if request.method == 'GET':
        return jsonify({
            "roi_enabled": ROI_ENABLED,
            "roi_top": ROI_TOP,
            "roi_bottom": ROI_BOTTOM,
            "roi_left": ROI_LEFT,
            "roi_right": ROI_RIGHT,
            "image_size": {"width": 640, "height": 480},
            "roi_pixels": {
                "top": int(480*ROI_TOP),
                "bottom": int(480*ROI_BOTTOM),
                "left": int(640*ROI_LEFT),
                "right": int(640*ROI_RIGHT)
            }
        })
    data = request.get_json()
    if 'enabled' in data:
        ROI_ENABLED = bool(data['enabled'])
    if 'top' in data:
        ROI_TOP = max(0.0, min(1.0, float(data['top'])))
    if 'bottom' in data:
        ROI_BOTTOM = max(0.0, min(1.0, float(data['bottom'])))
    if 'left' in data:
        ROI_LEFT = max(0.0, min(1.0, float(data['left'])))
    if 'right' in data:
        ROI_RIGHT = max(0.0, min(1.0, float(data['right'])))
    print(f"ROI已更新: enabled={ROI_ENABLED}, top={ROI_TOP:.2f}, bottom={ROI_BOTTOM:.2f}")
    return jsonify({"status": "ok", "roi_enabled": ROI_ENABLED, "roi_top": ROI_TOP,
                    "roi_bottom": ROI_BOTTOM, "roi_left": ROI_LEFT, "roi_right": ROI_RIGHT})

@app.route('/restart_run')
def restart_run():
    return jsonify({'error': '请从 Fusion 页面选择模式并开始抓取'}), 410

@app.route('/gpu_status')
def gpu_status():
    if torch.cuda.is_available():
        allocated, cached = check_gpu_memory()
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return jsonify({
            "gpu_available": True,
            "allocated_gb": round(allocated, 2),
            "cached_gb": round(cached, 2),
            "total_gb": round(total, 2),
            "free_gb": round(total - allocated, 2),
            "usage_percent": round((allocated/total)*100, 1),
            "sam_calls": SAM_CALL_COUNTER,
            "max_calls_before_reset": SAM_MAX_CALLS
        })
    else:
        return jsonify({"gpu_available": False, "error": "CUDA不可用"})

@app.route('/clear_cache')
def clear_cache():
    success = clear_sam_cache()
    return jsonify({
        "status": "ok" if success else "error",
        "message": "缓存已清理" if success else "清理失败"
    })

# ========== 视频流 ==========
def generate_video(frame_getter, quality=80):
    while True:
        frame = frame_getter()
        if frame is None:
            time.sleep(0.01)
            continue
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
        ret, jpeg = cv2.imencode('.jpg', frame, encode_param)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
        else:
            time.sleep(0.01)

@app.route('/video_feed')
def video_feed():
    def get_raw_frame():
        with frame_lock:
            if latest_color_frame is None:
                return None
            return latest_color_frame.copy()
    return Response(generate_video(get_raw_frame, quality=85),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/processed_feed')
def processed_feed():
    def get_processed_frame():
        with frame_lock:
            if processed_frame is None:
                return None
            return processed_frame.copy()
    return Response(generate_video(get_processed_frame, quality=85),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ========== 启动 ==========
# 服务地址配置：默认监听所有网卡(0.0.0.0)，方便展厅电脑任何网络环境都能访问
# 如需固定 IP，可设置环境变量 DETECT_HOST（例如 192.168.2.70）
HOST = os.environ.get("DETECT_HOST", "0.0.0.0")
PORT = int(os.environ.get("DETECT_PORT", "1234"))


def get_lan_ip():
    """获取本机局域网 IP（用于展示局域网访问地址）。"""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def open_browser_after_start(url, timeout=180):
    """等待 Flask 服务就绪后自动打开浏览器。"""
    import socket
    from urllib.parse import urlsplit
    parsed = urlsplit(url)
    host, port = parsed.hostname, parsed.port
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    try:
        webbrowser.open(url)
        print(f"[浏览器] 已自动打开: {url}")
    except Exception as e:
        print(f"[浏览器] 自动打开失败: {e}")


if __name__ == '__main__':
    # Keep startup phases visible when stdout is redirected to the launcher log.
    # 统一入口会重定向 stdout；行缓冲让启动各阶段立即出现在日志中。
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    threading.Thread(target=cleanup_forever, args=(ROOT / 'logs',), daemon=True).start()
    threading.Thread(target=camera_thread, daemon=True).start()
    # Finish the first robot check before declaring the page ready.
    # 首次机械臂状态检查先于网页就绪；后台线程负责后续状态恢复。
    robot_started = time.monotonic()
    refresh_robot_recovery(force=True)
    print(f"[初始化] 机械臂检查完成，用时 {time.monotonic() - robot_started:.1f}s", flush=True)
    threading.Thread(target=robot_recovery_loop, daemon=True).start()
    model_started = time.monotonic()
    load_sam_model()
    print(f"[初始化] SAM3 加载完成，用时 {time.monotonic() - model_started:.1f}s", flush=True)
    if camera_ready_event.is_set():
        print("相机初始化成功")
    else:
        print("警告：相机尚未成功初始化，请检查相机连接")
    os.makedirs('static', exist_ok=True)
    print("Fusion 服务就绪；选择模式后点击开始抓取。")
    if torch.cuda.is_available():
        allocated, cached = check_gpu_memory()
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU显存: 总计 {total:.2f}GB, 已分配 {allocated:.2f}GB, 已缓存 {cached:.2f}GB")
    local_url = f"http://127.0.0.1:{PORT}"
    print(f"服务启动(本机): {local_url}")
    lan_ip = get_lan_ip()
    if lan_ip:
        print(f"局域网访问(其他设备): http://{lan_ip}:{PORT}")
    print(f"GPU状态监控: http://127.0.0.1:{PORT}/gpu_status")
    print(f"手动清理缓存: http://127.0.0.1:{PORT}/clear_cache")
    if os.environ.get('DETECT_OPEN_BROWSER', '1') != '0':
        print("服务就绪后将自动打开浏览器...")
        threading.Thread(target=open_browser_after_start, args=(local_url,), daemon=True).start()
    try:
        app.run(host=HOST, port=PORT, threaded=True)
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        camera_stop_event.set()
        try:
            pipeline.stop()
        except:
            pass
        print("服务已关闭")
