import os
import sys
import cv2
import math
import time
import subprocess
import threading
import webbrowser
import numpy as np
import open3d as o3d
import pyrealsense2 as rs
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from Log.logger import get_logger
from camera_settings import (
    build_stream_config,
    load_camera_serial,
    verify_opened_serial,
)
from flask import Flask, Response, jsonify, render_template, request

# 日志
logger = get_logger(__name__)

# ── SAM3 推荐开启 TF32 ──
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# 加载 SAM3 模型
print("[SAM3] 正在加载模型...")
model = build_sam3_image_model(
    checkpoint_path=r"sam3.pt",
    load_from_HF=False,
)
processor = Sam3Processor(model, confidence_threshold=0.3)
print("[SAM3] 模型加载完成")

# 预热
print("[SAM3] 预热中...")
try:
    image = Image.open("./test_image/test_multi_object.jpg")
    # 预热时也使用 bfloat16
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inference_state = processor.set_image(image)
        processor.set_text_prompt(state=inference_state, prompt="object")
    print("[SAM3] 预热完成")
except Exception as e:
    print(f"[SAM3] 预热失败: {e}")

app = Flask(__name__)

# ========== 全局变量 ==========
processed_frame = None
current_mask = None
latest_color_frame = None
latest_depth_frame = None
intr = None
depth_scale = None
frame_lock = threading.Lock()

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

# ========== Run.py 子进程管理 ==========
run_process = None
RUN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Run.py')
STOP_REQUEST_DIR = os.path.join(os.path.dirname(RUN_SCRIPT), '.demo_stop_requests')
WATCHDOG_TIMEOUT = 90
last_output_time = time.time()
output_lock = threading.Lock()

def _stdout_reader():
    global last_output_time
    while True:
        try:
            if run_process is None:
                time.sleep(1)
                continue
            line = run_process.stdout.readline()
            if line:
                try:
                    print(f"[抓取] {line.rstrip()}")
                except UnicodeEncodeError:
                    print(f"[抓取] {line.rstrip().encode('utf-8', errors='replace').decode('utf-8', errors='replace')}")
                with output_lock:
                    last_output_time = time.time()
            else:
                time.sleep(1)
        except (ValueError, OSError):
            time.sleep(1)
        except Exception as e:
            print(f"stdout读取异常: {e}")
            time.sleep(1)

def _watchdog():
    global last_output_time
    while True:
        time.sleep(5)
        try:
            if run_process is None or run_process.poll() is not None:
                continue
            if os.path.isfile(os.path.join(STOP_REQUEST_DIR, f'{run_process.pid}.request')):
                continue
            with output_lock:
                elapsed = time.time() - last_output_time
            if elapsed > WATCHDOG_TIMEOUT:
                print(f"看门狗触发：Run.py 已 {elapsed:.0f} 秒无输出，自动重启...")
                start_run_script()
                with output_lock:
                    last_output_time = time.time()
        except Exception as e:
            print(f"看门狗异常: {e}")

def start_run_script():
    global run_process, last_output_time
    try:
        if run_process is not None:
            print("正在终止旧的 Run.py 进程...")
            run_process.terminate()
            try:
                run_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print("进程未响应，强制结束...")
                run_process.kill()
                run_process.wait(timeout=3)
            print("旧进程已终止")
        print(f"正在启动 Run.py: {RUN_SCRIPT}")
        # 强制子进程以 UTF-8 输出并实时刷新，避免中文乱码（与 PyCharm 行为一致）
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUNBUFFERED"] = "1"
        run_process = subprocess.Popen(
            [sys.executable, "-u", RUN_SCRIPT],
            cwd=os.path.dirname(RUN_SCRIPT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=child_env
        )
        print(f"Run.py 已启动，PID: {run_process.pid}")
        with output_lock:
            last_output_time = time.time()
        return True
    except Exception as e:
        print(f"启动 Run.py 失败: {e}")
        return False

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
# 现场同时接入两台 D435（254522074535 / 254522074364）。不能让 SDK 自己挑
# 设备：按 config.json 的 camera.serial_number（缺省 254522074364）固定相机，
# 序列号对不上时直接报错并列出可用序列号，见 camera_settings.py。
CAMERA_SERIAL = load_camera_serial()
camera_serial = None  # 实际打开的相机序列号，/health 用来核对
pipeline = rs.pipeline()

T_cam_to_tool = np.array([
    [1, 0, 0, -0.045],
    [0, 1, 0, -0.06],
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
SAM3_PROMPTS = ["cell phone", "mouse", "object", "objects on the green table","objects on the green background"]

@app.route('/sam')
def sam():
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
    global latest_color_frame, latest_depth_frame, intr, depth_scale, pipeline
    global camera_serial
    pipeline_started = False
    reconnect_attempts = 0
    max_reconnect_attempts = 5
    while True:
        try:
            print(f"正在初始化RealSense相机（序列号 {CAMERA_SERIAL}）...")
            profile = pipeline.start(build_stream_config())
            pipeline_started = True
            reconnect_attempts = 0
            camera_serial = verify_opened_serial(profile, CAMERA_SERIAL)
            print(f"相机序列号: {camera_serial}")
            align_to = rs.stream.color
            align = rs.align(align_to)
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = depth_sensor.get_depth_scale()
            print(f"深度比例: {depth_scale}")
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            print(f"相机内参: fx={intr.fx}, fy={intr.fy}, cx={intr.ppx}, cy={intr.ppy}")
            print("相机初始化成功，开始采集...")
            frame_interval = 1.0 / 30.0
            last_frame_time = time.time()
            while True:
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
                    with frame_lock:
                        latest_color_frame = color_image.copy()
                        latest_depth_frame = depth_image.copy()
                    elapsed = time.time() - last_frame_time
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)
                    last_frame_time = time.time()
                except RuntimeError as e:
                    print(f"相机读取异常: {e}")
                    time.sleep(1)
                    continue
                except Exception as e:
                    print(f"处理帧时异常: {e}")
                    time.sleep(0.5)
                    continue
        except Exception as e:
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
                print(f"相机重连失败 {reconnect_attempts} 次，等待30秒后重试...")
                time.sleep(30)
                reconnect_attempts = 0
            else:
                print(f"5秒后重试连接 ({reconnect_attempts}/{max_reconnect_attempts})...")
                time.sleep(5)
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
                camera_serial = None
                time.sleep(1)

# ========== Flask 路由 ==========
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    """Read-only readiness for the demo launcher; never triggers inference or motion."""
    with frame_lock:
        camera_ready = latest_color_frame is not None and latest_depth_frame is not None and intr is not None
    grasp_process_alive = run_process is not None and run_process.poll() is None
    model_loaded = model is not None and processor is not None
    ready = model_loaded and camera_ready and grasp_process_alive
    return jsonify({
        "status": "ok" if ready else "degraded",
        "model_loaded": model_loaded,
        "camera_ready": camera_ready,
        "camera_serial": camera_serial,
        "expected_camera_serial": CAMERA_SERIAL,
        "grasp_process_alive": grasp_process_alive,
    }), 200 if ready else 503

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
    success = start_run_script()
    return jsonify({
        "status": "ok" if success else "error",
        "message": "Run.py 已重新启动" if success else "启动失败"
    })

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
PORT = int(os.environ.get("DETECT_PORT", "1233"))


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
    threading.Thread(target=camera_thread, daemon=False).start()
    print("等待相机初始化...")
    time.sleep(3)
    with frame_lock:
        if latest_color_frame is None:
            print("警告：相机尚未成功初始化，请检查相机连接")
        else:
            print("相机初始化成功")
    os.makedirs('static', exist_ok=True)
    print("正在自动启动抓取系统 Run.py...")
    start_run_script()
    threading.Thread(target=_stdout_reader, daemon=True).start()
    threading.Thread(target=_watchdog, daemon=True).start()
    print(f"看门狗已启动，超时阈值: {WATCHDOG_TIMEOUT}s")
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
    print("服务就绪后将自动打开浏览器...")
    threading.Thread(target=open_browser_after_start, args=(local_url,), daemon=True).start()
    try:
        app.run(host=HOST, port=PORT, threaded=True)
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        try:
            pipeline.stop()
        except:
            pass
        print("服务已关闭")
