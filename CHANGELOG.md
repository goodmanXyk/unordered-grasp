# 无序抓取项目变更记录

## 2026-11-25：按序列号固定相机 / Pin the camera by serial number

- 现场接入两台 D435（`254522074535`、`254522074364`）。`detect.py` 原先直接 `pipeline.start(rs.config())`，只会打开先枚举到的设备；本次改为按序列号固定 `254522074364`，避免视觉结果与手眼标定、背景模型记录的相机不一致。`detect.py` used to open whichever D435 enumerated first; it now pins the configured serial.
- 新增 `camera_settings.py`：`load_camera_serial()` 读取 `config.json` 的 `camera.serial_number`（缺省即展厅相机 `254522074364`），`select_camera_serial()` 在打开前核对序列号并在缺失时报错、列出当前可用序列号，`build_stream_config()` 返回 `enable_device(serial)` 后的 640×480@30 彩色/深度配置，`verify_opened_serial()` 在 `start()` 后复核实际设备。A new helper module pins the device, fails with the attached serial list instead of silently choosing another camera, and re-checks the opened device.
- `detect.py` 每次重连都重新构建固定序列号的配置，启动日志打印实际序列号；`GET /health` 增加 `camera_serial` 与 `expected_camera_serial`，统一入口可直接看到当前连着哪台相机。Each reconnect rebuilds the pinned config, the startup log prints the real serial, and `/health` reports both values.
- `config.json` 的 `camera.serial_number` 由空值填为 `254522074364`，`calibrate.py` 也随之使用同一台相机标定。The local camera config now names the same camera, so calibration uses it too.
- 真机只读校验：两台相机枚举为 `['254522074535', '254522074364']`，按 `254522074364` 成功打开 640×480 彩色与深度帧；请求不存在的序列号会直接报错。未重启演示服务，未触发机械臂动作。Hardware check opened the pinned camera and rejected an unplugged serial; no service restart or robot motion was commanded.

## 2026-10-12：展厅演示版本同步

对比基线：`b2c0a67`（原 GitLab `main`）。代码同步提交：`7e8e494`；补充忽略规则提交：`6e2e14f`。以下说明针对这两个提交的实际文件差异，不代表完成了机械臂现场验收。

| 文件 | 用途与本次变更 |
| --- | --- |
| `Run.py` | 机械臂抓取循环。新增按进程 PID 命名的 `.demo_stop_requests/<PID>.request` 检查：收到停止请求后，不再开始下一轮抓取，并在当前轮结束时退出；无论正常退出还是异常退出，都执行 `disconnect_robot()` 并清理请求文件。新增 `robot`、`is_connected` 初始值，便于连接失败时安全执行清理。现场配置的加速度由 `5` 调为 `6`、速度由 `0.5` 调为 `0.8`；SAM 分割和点云接口地址由 `192.168.2.56:1233` 改为 `192.168.2.128:1233`。这些数值和地址均为当前展厅配置，迁移设备时必须重新核对。 |
| `detect.py` | SAM3、相机、Flask 视觉服务和 `Run.py` 子进程的管理入口。新增只读 `GET /health`：报告模型是否加载、RGB-D 画面是否就绪、抓取子进程是否存活；全部就绪返回 HTTP 200，否则返回 HTTP 503。看门狗发现该子进程已有停止请求时跳过无输出自动重启，避免停止过程中重新启动抓取。 |
| `stop_detect.bat` | 给现场人员和统一入口使用的一键停止入口。调用同目录的 `stop_detect.ps1`，并将 PowerShell 的退出码返回给调用方。 |
| `stop_detect.ps1` | 停止执行逻辑。按项目脚本路径识别启动器、`detect.py` 和 `Run.py` 进程；给抓取进程写入 PID 对应的停止请求，最多等待 120 秒让当前动作结束。若超时，保留请求并报错，不强杀仍在执行动作的 `Run.py`。之后清理视觉服务与启动器，核对相关进程以及 1233 端口是否释放，向调用方返回成功或失败。 |
| `calibrate.py` | 新增乐白机械臂与 RealSense D435 的手眼标定工具。读取配置中的机械臂位姿，逐点移动并采集实际 TCP 位姿和 ArUco 标记板画面；样本不足或识别超时会报错。采集完成后使用 OpenCV 的 Tsai 方法求相机到 TCP 的变换，并将采样数据、图像和标定结果写入本地文件。该工具会驱动真实机械臂，运行前必须人工确认标定板、工作区和目标位姿安全。 |
| `config.json` | 新增手眼标定配置，包含机械臂连接及运动参数、D435 分辨率与帧率、ArUco 标记规格、采样数量和 16 个标定位姿。这里的 IP、姿态和运动参数属于当前展厅配置；在其他现场不能直接照搬执行。 |
| `test/test_image.py` | 将测试模型路径从旧电脑的绝对路径改为项目上级相对路径，将样例图片路径指向 `test_image` 目录，便于在当前项目布局下运行离线图片检查。 |
| `README.md` | 补充启动、停止、`/health` 和本地数据说明；依赖清单中移除一条 `triton-windows==3.7.1` 记录。原有 `start_detect.bat` 未修改。 |
| `.gitignore` | 新增 Git 忽略规则：排除 3.45 GB 的 `sam3.pt`、IDE 缓存、停止请求、日志、标定采样图片与结果、测试输出和其他运行产物，避免后续误上传。 |

### 启停关系

`start_detect.bat` 仍负责启动 `detect.py`，后者管理 `Run.py`。停止时由 `stop_detect.bat` 调用 `stop_detect.ps1`，先请求 `Run.py` 在动作边界退出，再关闭 `detect.py`，最后确认 1233 端口释放。`/health` 仅供统一入口读取服务状态。

### 未上传的本机文件

`sam3.pt`、`calibration_images/`、`handeye_samples.json`、`handeye_result.json`、运行日志和测试输出均为模型或现场生成数据，保留在演示机器上。GitLab 中的 `config.json` 是标定工具配置，不是已测得的手眼标定结果。
