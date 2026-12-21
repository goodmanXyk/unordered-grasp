# 无序抓取项目变更记录

## 2026-11-27：动作速度调整与现场单轮验证 / Faster motion and live single-cycle check

- 行程速度由 `acc=6 / v=0.8` 调整为 `acc=8 / v=1.0`；6DoF 接近/撤离由 `0.4` 提到 `0.5 m/s`，下降由 `0.1` 提到 `0.12 m/s`，仍保持慢速下降；回拍照位由 `0.05` 提到 `0.1 m/s`、加速度 `0.25 → 0.5`。Travel speed is now `acc=8 / v=1.0`; 6DoF approach/retreat use `0.5 m/s`, descend `0.12 m/s`, and recovery `0.1 m/s`.
- 控制器当前全局速度因子仍为 `80%`，实际速度在此基础上再乘 0.8；本次没有修改全局因子，避免影响共用控制器的其他演示。The controller velocity factor remains 80%; it was not changed.
- 现场按授权执行了一次 Vertical / Single 单轮抓取：任务 `7da96d6a4fd14a9db0492fc6862a1a6d` 的 I4 完成，夹爪闭合读数 52，执行记录 `COMPLETED`，无错误；执行段耗时约 15.4 s，规划阶段耗时 `sam3_analyze=838 ms`、`fuse=701 ms`、`fallback=730 ms`、`ik=350 ms`。A live Vertical/Single cycle completed on task `7da96d6a...` I4 with a closed-gripper reading of 52 and no error.
- 单轮验证不能替代多物体、不同高度和边界姿态的连续验证；继续使用前仍需现场监看。One cycle does not replace multi-object and edge-case validation.
- 69 项离线测试通过。69 offline tests passed.

## 2026-11-27：SAM3 与规划耗时优化 / SAM3 and planning latency

- 实测多物体场景中 SAM3 本体约 0.4–0.7 s，完整的“拍照到候选”约 3–5 s，主要时间在 fusion、13 mm 回退和 IK。On a multi-object scene SAM3 itself measured about 0.4–0.7 s; the full photo-to-candidates plan took 3–5 s, mostly in fusion, fallback and IK.
- 几何 box prompt 现在会跳过“单张文本掩码已与几何区高度重合（IoU ≥ 0.8）”的区域，并按候选优先限制最多 16 个；阈值和上限可在 `background_config.json` 的 `sam3_box_prompt_min_text_iou`、`sam3_box_prompt_max` 调整。Geometry box prompts now skip regions already covered by one text mask (IoU ≥ 0.8) and are capped at 16; both are configurable.
- `/analysis/sam3.json` 记录 `image_ms`、`text_ms`、`box_ms`、prompt 数量与跳过数量；`/api/status` 的 `plan` 和终端日志记录各规划阶段耗时；启动预热同时覆盖 box prompt 的几何分支。Per-stage timings are recorded in `sam3.json` and in the returned plan; startup warm-up now also covers the box-prompt geometry path.
- Vertical 模式不再生成 6DoF 倾斜姿态，也不再对这些姿态做 IK；`SixDof` 模式保持原行为。本机样例任务的热态完整规划从约 5 s 降到约 2.1 s（SAM3 约 0.42 s、fusion 0.49 s、回退 0.57 s、IK 0.28 s），A/B 复核中 PASS 结果保持一致。Vertical mode no longer generates or IK-checks 6DoF tilted postures; SixDof is unchanged. A warm sample plan dropped from about 5 s to about 2.1 s with unchanged PASS results in A/B checks.
- 新增 box prompt 选择、Vertical/SixDoF IK 路径测试；69 项离线测试通过。未重启运行中的服务，未触发机械臂动作。Added box-prompt and IK-mode tests; 69 offline tests passed. The running service was not restarted and no robot motion was commanded.

## 2026-11-27：启动与初始化巡检优化 / Startup and initialization checks

- 机械臂后台巡检在已就绪时改为只读检查状态和拍照位，不再每 5 秒重复调用 `start_sys` 或夹爪指令；只有状态或位姿变化时才执行完整恢复。The 5 s watchdog now probes state and photo pose read-only while ready; full recovery runs only when that check fails.
- 相机线程增加停止与就绪事件：启动阶段不再固定 `sleep(3)` 等待，停止服务时能结束采集循环而不会自动重连；相机失败原因写入 `/health` 和 `/api/status`。Camera startup and shutdown use events, so stopping the service no longer restarts capture, and camera errors are visible.
- `/health` 以最近 2 秒内的新帧判定相机就绪，并新增 `robot_ready`、`camera_error`；机械臂连接创建加锁，避免巡检与抓取同时建立连接。Health reports freshness, robot readiness and the last camera error; robot connection creation is serialized.
- 启动日志分别记录机械臂检查与 SAM3 加载耗时，并将 stdout 设为行缓冲，统一入口重定向的日志能立即看到各阶段；SAM3 预热图片改为相对项目根目录解析。Startup logs phase durations with line-buffered stdout so launcher logs show progress immediately; SAM3 warm-up resolves its image from the project root.
- `/api/start` 在模型未加载完成时返回 409；页面把“设备未就绪”细分为相机、模型和机械臂，并显示相机错误。The page now separates camera/model/robot readiness and shows camera failures.
- 64 项离线测试通过；未重启运行中的服务，未触发机械臂动作。64 offline tests passed; the running service was not restarted and no robot motion was commanded.

## 2026-11-25：按序列号固定相机 / Pin the camera by serial number

- 现场接入两台 D435（`254522074535`、`254522074364`）时，`detect.py` 原先只按分辨率打开默认设备，可能连到错误的相机，且与已批准背景模型记录的 `254522074364` 不一致。`detect.py` now pins the camera serial from `background_config.json` instead of opening whichever device is enumerated first.
- 新增 `camera_settings.build_stream_config()` 与 `select_camera_serial()`：显式 `enable_device(serial)`，序列号缺失或未接入时直接报错并列出可用序列号；服务、任务快照、背景采集和背景复核共用同一入口。Added a shared stream builder that enables the configured device and fails with the available serials instead of silently choosing another camera.
- `detect.py` 的相机流分辨率/帧率改为读取 `background_config.json` 的 `camera` 配置（当前仍为 640×480@30），启动日志打印实际序列号。Stream profile now comes from the same config; startup logs the actual serial.
- 本机 `config.json` 的 `camera.serial_number` 填入 `254522074364`，`calibrate.py` 也会按该序列号选择标定相机。The local calibration config now names the same camera.
- 61 项离线测试通过；真机只读验证列出两台相机并成功按 `254522074364` 打开 640×480 彩色/深度流。未重启服务，未触发机械臂动作。61 offline tests passed; a hardware read-only check selected the configured camera. No service restart or robot motion was commanded.

## 2026-11-06：中心抓取点下移 / Lower grasp anchor below object center

- 规则表面与起伏物体的抓取锚点统一在表面/桌面深度中点基础上，沿桌面法向再下移 15 mm；垂直与 6DoF 共用同一抓取点。Both vertical and 6DoF modes now lower the shared grasp anchor 15 mm from the surface/table midpoint along the table normal.
- 下移量受 6 mm 桌面净空约束，浅物体会自动减小，并在候选证据中记录请求量、实际下移量和是否触发净空限制。The 6 mm table-clearance floor clamps the offset for shallow objects; candidate evidence records requested and applied offsets and whether clamping occurred.
- 旧抓取候选会因规划器源文件哈希变化而要求重新分析。Existing grasp plans require re-analysis because the planner source hash changed.

## 2026-11-03：急停后的上电初始化顺序 / Emergency-stop startup ordering

- `detect.py` 的恢复路径现在与 V1 一样，在静止可启动状态下调用 `start_sys()`，并在读取 TCP/夹爪之前确认进入 `IDLE`。这也覆盖 `SYSTEM`、`MANUAL` 软件急停；此前的原因白名单会在调用 SDK 前直接退出，导致 V2 重启后无法重新上电使能。V2 now mirrors v1 by calling `start_sys()` from stable startable states and confirming `IDLE` before reading TCP or gripper data. This includes `SYSTEM` and `MANUAL` stops; the old reason filter returned before calling the SDK.
- 上电使能确认后，自动回拍照位：先沿基座 Z 轴抬至拍照高度，再在高位调整姿态、横移并到达拍照点。急停恢复时保留夹爪当前开度，避免自动松开被夹物体。After enable is confirmed, recovery returns to the photo pose by lifting along base Z, aligning and traversing at photo height, then moving to the target. It preserves the claw opening after an interruption.
- 硬件急停按钮仍按下时，SDK 拒绝启动，服务每 5 秒重试；其余启动故障会显示原因。A pressed hardware e-stop is rejected and retried every five seconds; other startup failures report their cause.
- 更新已有恢复回归检查的急停模拟；未运行测试，未重启服务或向机械臂发送命令。The existing recovery fixture now models a pressed hardware e-stop; tests were not run, and no service or robot command was issued.

## 2026-11-02：多实例分割与提示词性能调整 / Multi-instance splitting and prompt performance

- 默认 SAM3 提示词由 11 条精简为 5 条；旧 179 份可审计快照中，6 条删除词没有产生独立 SELECTED 候选。保留有独立候选贡献的黑色板擦、白色长方体及通用场景词。Reduced the default prompt set from 11 to 5; six removed prompts had no independently selected result in 179 auditable snapshots.
- 冻结篮子快照对比显示，五条默认词只产生 3 个 REVIEW；追加一条 `objects in a basket` 后得到 18 PASS、6 REVIEW；27 条扩展词得到 15 PASS、6 REVIEW。SAM 分析耗时分别约 0.69–1.07 秒和 1.82 秒，均不含模型加载。审计状态是门控代理，不是人工标注精度。A frozen basket replay gave 3 REVIEW with five prompts; adding one basket-context prompt yielded 18 PASS and 6 REVIEW, while the 27-prompt set yielded 15 PASS and 6 REVIEW. SAM analysis took about 0.69–1.07 s versus 1.82 s, excluding model load. These are gate proxies, not labeled accuracy.
- 只有最大 RGB-D 几何连通区达到工作区 ROI 的 10% 时，才追加 `objects in a basket`；普通分散物体仍用五条基础词。Only large connected geometry regions trigger the extra broad basket prompt; ordinary separated scenes use five prompts.
- 一个几何连通区域现在可拆成多个有深度支撑的 SAM3 实例；按掩码去重、抑制覆盖多个子实例的集合掩码，不再要求两个掩码覆盖几乎整个连通区域。A connected geometry region can yield multiple depth-supported SAM3 instances, with duplicate and aggregate masks filtered.
- 早期水果类别词试验曾报告 18 个几何子实例、14 PASS、7 REVIEW；本次当前代码回放的 27 词结果为 18 个子实例、15 PASS、6 REVIEW，整篮泛化掩码被作为集合区域抑制。An earlier fruit-prompt trial reported 18 geometry instances, 14 PASS and 7 REVIEW; the current-source 27-prompt replay produced 18 instances, 15 PASS and 6 REVIEW while suppressing the basket-wide aggregate mask.
- 仍使用空桌面背景，没有新增空篮背景模型或网页背景选择项。The empty-table background remains active; no container background or UI selector was added.
- 未运行自动化测试；修改尚未加载到运行服务，也未触发机械臂动作。Automated tests were not run; the running service was not reloaded and no robot motion was commanded.

## 2026-10-22：V2.0 GitLab 整理 / V2.0 repository cleanup

- 保留 Fusion 正式流程、v1 Baseline 单轮入口、标定诊断和离线测试；移除不再调用的一次性现场运动脚本及旧示例图。Kept production Fusion, baseline, setup diagnostics and offline tests; removed obsolete one-off motion scripts and sample images.
- 增加中英文模块说明、精简运行依赖、整理 README，并添加 `config.example.json`。Added bilingual module headers, direct dependencies, a concise README and an example configuration.
- 本机 `config.json`、模型权重、空桌面背景、任务快照和运行日志不进入 Git；当前 `origin` 仍指向本地 v1.0 副本，尚未配置 GitLab 远端。Site configuration and generated data stay local; the GitLab remote has not been configured.
- 45 项离线测试通过；服务重启后相机、模型及机械臂状态均为就绪。本次未触发抓取。All 45 offline tests passed; camera, model and robot were ready after restart. No grasp was commanded.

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
