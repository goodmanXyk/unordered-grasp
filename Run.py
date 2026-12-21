import lebai_sdk
lebai_sdk.init()
from Log.logger import get_logger
logger = get_logger(__name__)
import requests
import time
import threading
import os
from pathlib import Path

STOP_REQUEST = Path(__file__).resolve().parent / ".demo_stop_requests" / f"{os.getpid()}.request"


def stop_requested():
    """The launcher requests a stop after the current grasp cycle finishes."""
    return STOP_REQUEST.is_file()


# todo 机械臂相关配置
ROBOT_IP = '192.168.10.88'
mode = False
acc_speed = 6
v_speed = 0.8
move_t = 0
move_r = 0
# 原先基于base坐标系的坐标点
# PHOTO_POS = {"x": 0.121, "y": -0.186, "z": 0.702, "rx": -3.14, "ry": 0.0, "rz": -2.36}
# PUT_POS = {"x": 0.501, "y": -0.06, "z": 0.303, "rx": -3.14, "ry": 0.0, "rz": -2.36}
# 现基于工具坐标系下运动的点
PHOTO_POS = {"x": 0.121, "y": -0.320, "z": 0.508, "rx": -3.14, "ry": 0.0, "rz": -3.14}
GUODU_POS = {}
# 可自行定义
PUT_POS = {"x": 0.680, "y": -0.130, "z": 0.169, "rx": -3.14, "ry": 0.0, "rz": -3.14}


# todo Z轴偏移配置：避免平面物体抓取时碰到桌面
NORMAL_Z_OFFSET = 0.012       # 正常固定Z偏移（m）
FLAT_Z_OFFSET = 0.005         # 平面物体减小后的Z偏移（m）
FLAT_THRESHOLD = 0.02         # 判断是否接近桌面的阈值（m），即 ±2cm

# todo 重试机制
def request_with_retry(url, retries=2, timeout=30, name="接口"):
    for i in range(retries):
        try:
            print(f"🔄 请求{name} 第 {i + 1}/{retries} 次")
            resp = requests.get(url, timeout=timeout)

            if resp.status_code == 200:
                return resp.json()
            else:
                print(f"{name} 状态码异常: {resp.status_code}")

        except requests.exceptions.Timeout:
            print(f"{name} 超时")
        except Exception as e:
            print(f"{name} 异常: {e}")

        time.sleep(1.5)  # 每次重试间隔

    print(f"{name} 多次重试失败")
    return None


# todo 乐白机械臂连接
robot = None
is_connected = False
def connect_robot(ip):
    global robot, is_connected
    try:
        robot = lebai_sdk.connect(ip, mode)
        robot.start_sys()
        is_connected = True
        print("机械臂连接成功")
        logger.info("机械臂连接成功，并以启动")
        return True
    except Exception as e:
        print(f"连接失败: {e}")
        logger.info(f"连接失败: {e}")
        is_connected = False
        return False


def disconnect_robot():
    global robot, is_connected
    if robot and is_connected:
        try:
            robot.stop_sys()
        except Exception as e:
            print(f"停止系统出错: {e}")
            logger.info(f"停止系统出错: {e}")
        is_connected = False
        print("已断开连接")
        logger.info("已断开连接")


# todo 初始化时就连接机械臂
connect_robot(ROBOT_IP)
print("机械臂初始化成功")


# todo 机械臂运动控制函数（笛卡尔位姿运动） （代码复用）
def move_to_pose(pose, wait=True, timeout=30.0):
    """
    移动到指定位姿（笛卡尔），带超时保护
    pose: dict {'x':, 'y':, 'z':, 'rx':, 'ry':, 'rz':}
    wait: 是否等待完成
    timeout: 等待超时（秒），默认30秒
    """
    if not is_connected:
        raise RuntimeError("机械臂未连接")
    try:
        move_id = robot.movel(pose, acc_speed, v_speed, move_t, move_r)
        if wait:
            done = [False]
            error = [None]

            def _wait():
                try:
                    robot.wait_move(move_id)
                    done[0] = True
                except Exception as e:
                    error[0] = e

            t = threading.Thread(target=_wait, daemon=True)
            t.start()
            t.join(timeout=timeout)

            if not done[0] and error[0] is None:
                print(f"运动超时 ({timeout}s)，机械臂可能卡住")
                raise TimeoutError(f"运动超时 ({timeout}s)")
            if error[0]:
                raise error[0]
        return True
    except TimeoutError:
        raise  # 向上传递给 execute_grasp 处理
    except Exception as e:
        print(f"运动失败: {e}")
        return False


# todo 机械臂夹爪控制函数 （代码复用）
def set_gripper(force=100, position=100, timeout=5.0):
    """设置夹爪 force(0-100), position(0=闭合,100=张开)"""
    if not is_connected:
        raise RuntimeError("机械臂未连接")
    try:
        done = [False]
        error = [None]

        def _call():
            try:
                robot.set_claw(force, position)
                done[0] = True
            except Exception as e:
                error[0] = e

        t = threading.Thread(target=_call, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if not done[0] and error[0] is None:
            print(f"夹爪控制超时 ({timeout}s)")
            return False
        if error[0]:
            raise error[0]
        return True
    except Exception as e:
        print(f"夹爪控制失败: {e}")
        return False

# todo 获取机械臂夹爪状态
def get_claw_status(timeout=5.0):
    if not is_connected:
        raise RuntimeError("机械臂未连接")
    try:
        done = [False]
        result = [None]
        error = [None]

        def _call():
            try:
                status = robot.get_claw()
                result[0] = status["amplitude"]
                done[0] = True
            except Exception as e:
                error[0] = e

        t = threading.Thread(target=_call, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if not done[0] and error[0] is None:
            print(f"获取夹爪状态超时 ({timeout}s)")
            return 0  # 超时默认返回0，视为未抓取
        if error[0]:
            raise error[0]
        return result[0]
    except Exception as e:
        print(f"夹爪状态获取失败:{e}")
        return 0

# todo 打开夹爪
def open_gripper(force=10):
    return set_gripper(force, 100)


# todo 关闭夹爪
def close_gripper(force=10):
    return set_gripper(force, 0)


# ======================
# todo 基于偏移量的完整抓取流程（已处理 SAM → PointCloud 依赖）
# ======================
def execute_grasp():
    """执行一次抓取：自动先跑SAM再跑PointCloud"""
    global robot

    if not is_connected:
        print("机械臂未连接")
        logger.error("机械臂未连接，无法抓取")
        return False
    open_gripper()
    print("开始自动抓取流程...")

    try:
        # Step 1: 先回到拍照位姿（确保基准正确）
        print("→ 1. 移动到拍照位姿 PHOTO_POS")
        if not move_to_pose(PHOTO_POS, wait=True):
            raise RuntimeError("回到拍照位姿失败")
        time.sleep(1)
        # Step 2: 先触发 SAM 分割（必须先有掩码）
        print("→ 2. 请求 SAM 分割接口 /sam")
        sam_data = request_with_retry(
            "http://192.168.2.128:1233/sam",
            retries=1,
            timeout=30,
            name="SAM接口"
        )
        if sam_data is None:
            raise RuntimeError("SAM失败")

        if sam_data.get("status") != "sam_done":
            raise RuntimeError(f"SAM异常: {sam_data}")

        time.sleep(0.3)

        # Step 3: 再请求点云处理（此时已有掩码）
        print("→ 3. 请求点云处理接口 /pointcloud")
        data = request_with_retry(
            "http://192.168.2.128:1233/pointcloud",
            retries=1,
            timeout=30,
            name="点云接口"
        )

        if data is None:
            raise RuntimeError("点云失败")

        if data.get("status") != "ok":
            error_msg = data.get("error", "未知错误")
            print(f"点云处理失败: {error_msg}")
            raise RuntimeError("点云返回异常")

        # 获取偏移量
        dx = data.get("tool_xyz", {}).get("x", 0.0)
        dy = data.get("tool_xyz", {}).get("y", 0.0)
        dz = data.get("tool_xyz", {}).get("z", 0.0)
        theta_rad = data.get("theta_rad", 0.0)

        print(f"收到视觉偏移量: dx={dx:.6f}, dy={dy:.6f}, dz={dz:.6f}, theta={theta_rad:.4f} rad")

        # Step 4: 在 PHOTO_POS 基础上计算抓取位姿
        grasp_pose = PHOTO_POS.copy()
        grasp_pose["x"] = float(grasp_pose["x"] - dx)
        grasp_pose["y"] = float(grasp_pose["y"] + dy)
        grasp_pose["z"] = float(grasp_pose["z"] - dz)
        grasp_pose["rz"] = float(grasp_pose["rz"] + theta_rad)

        # 接近位姿（上方 10cm）
        approach_pose = grasp_pose.copy()
        approach_pose["z"] += 0.10
        # 只动rz
        rz_pose = {"x": PHOTO_POS["x"], "y": PHOTO_POS["y"], "z": PHOTO_POS["z"], "rx": PHOTO_POS["rx"],
                   "ry": PHOTO_POS["ry"], "rz": grasp_pose["rz"]}
        print(rz_pose)
        x_pose = {"x": grasp_pose["x"], "y": PHOTO_POS["y"], "z": PHOTO_POS["z"], "rx": PHOTO_POS["rx"],
                  "ry": PHOTO_POS["ry"], "rz": grasp_pose["rz"]}
        print(x_pose)
        y_pose = {"x": grasp_pose["x"], "y": grasp_pose["y"], "z": PHOTO_POS["z"], "rx": PHOTO_POS["rx"],
                  "ry": PHOTO_POS["ry"], "rz": grasp_pose["rz"]}
        print(y_pose)
        # todo 根据物体厚度动态选择Z偏移：接近桌面时减小偏移，避免碰到桌面
        if abs(grasp_pose["z"]) < FLAT_THRESHOLD:
            z_offset = FLAT_Z_OFFSET
            print(f"→ 平面物体检测：grasp_z={grasp_pose['z']:.4f} 接近桌面，使用减小偏移 {z_offset:.3f}m")
        else:
            z_offset = NORMAL_Z_OFFSET
            print(f"→ 厚物体：grasp_z={grasp_pose['z']:.4f}，使用正常偏移 {z_offset:.3f}m")

        z_pose = {"x": grasp_pose["x"], "y": grasp_pose["y"], "z": grasp_pose["z"] - z_offset, "rx": PHOTO_POS["rx"],
                  "ry": PHOTO_POS["ry"], "rz": grasp_pose["rz"]}
        print(z_pose)
        print(
            f"→ 计算得到抓取位姿: x={grasp_pose['x']:.4f}, y={grasp_pose['y']:.4f}, z={grasp_pose['z']:.4f}, rz={grasp_pose['rz']:.4f}")
        move_to_pose(rz_pose, wait=True)
        move_to_pose(x_pose, wait=True)
        move_to_pose(y_pose, wait=True)
        print("→ 4. 移动到接近点（上方）")

        move_to_pose(approach_pose, wait=True)

        print("→ 5. 张开夹爪")

        open_gripper(force=25)

        print("→ 6. 缓慢下降到抓取高度")

        move_to_pose(z_pose, wait=True)

        print("→ 7. 闭合夹爪抓取物体")

        close_gripper(force=75)
        time.sleep(1)


        print("→ 8. 抬起物体")

        move_to_pose(approach_pose, wait=True)


        print("→ 9. 移动到拍照姿态")

        move_to_pose(PHOTO_POS, wait=True)

        # todo 检查夹爪状态，判断是否抓取到物体
        claw_pos = get_claw_status()
        print(f"夹爪当前位置: {claw_pos}")
        if claw_pos <= 0:
            print("夹爪完全闭合，未抓取到物体，返回拍照位姿重试")
            open_gripper()
            move_to_pose(PHOTO_POS, wait=True)
            logger.warning("未抓取到物体，夹爪位置为0")
            return False

        print("→ 10. 移动到放置位姿 PUT_POS")

        move_to_pose(PUT_POS, wait=True)

        print("→ 11. 打开夹爪放置物体")

        open_gripper(force=30)
        time.sleep(0.5)

        print("→ 12. 返回拍照准备位姿")

        move_to_pose(PHOTO_POS, wait=True)

        print("完整抓取放置流程执行成功！")
        logger.info("execute_grasp 成功完成")
        return True

    except Exception as e:
        print(f"抓取流程异常: {e}")
        logger.error(f"execute_grasp 失败: {e}")

        # 安全恢复
        try:
            open_gripper()
            move_to_pose(PHOTO_POS, wait=True)
        except:
            pass
        return False


if __name__ == '__main__':
    print("自动抓取系统启动...")

    try:
        while not stop_requested():
            try:
                success = execute_grasp()
                if stop_requested():
                    print("收到停止请求，本轮抓取已结束。")
                    break
                if success:
                    print("本次抓取完成，等待下一次...")
                    time.sleep(2)
                else:
                    print("抓取失败，准备重试...")
                    time.sleep(2)
            except Exception as e:
                print(f"主循环异常: {e}")
                if stop_requested():
                    break
                print("自动恢复中...")
                time.sleep(3)
    finally:
        disconnect_robot()
        STOP_REQUEST.unlink(missing_ok=True)
