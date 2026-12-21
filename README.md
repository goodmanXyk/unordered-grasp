# Fusion 无序抓取 V2.0 / RGB-D + SAM3 grasping

此仓库是现场 Fusion 版本。v1.0 Baseline 在独立副本运行；本仓库不会在 Fusion 页面切换到 Baseline。

This repository contains the Fusion system. The v1.0 baseline runs from a separate checkout.

## 运行流程 / Workflow

1. D435 同帧采集 RGB 和对齐深度，并与已批准的空桌面模型比较。Capture aligned RGB-D and compare it with the approved empty-table model.
2. SAM3 与深度几何生成、融合实例；大面积连通区域可按多个有深度支撑的掩码拆成实例；浅物体使用同帧回退，明显阴影进入复核。Large connected regions can split into multiple depth-supported instances. Review weak shadow evidence.
3. 重建点云，生成垂直或 PCA 6DoF 姿态，检查夹爪包络、桌面净空和 IK。Reconstruct point clouds, score grasp poses, and check collision, clearance and IK.
4. Single 每抓一件重新拍照；All 默认使用同帧候选，遇堆叠或漏抓时重新识别。Single replans after each pick; All uses one frame except stack or miss recovery.
5. 每件抓取可人工标注成功、失败或不确定；导出数据用于将来的离线训练。Operator feedback can be exported for future offline training. **当前没有已训练的抓取评分模型。 / No learned grasp scorer is deployed.**

## 抓取点选择 / Grasp point selection

规则、平整或圆滑物体沿用完整实例掩码的中心；中心原始深度缺失时，使用中心附近有效表面点的 10–90% 截尾中位深度。先取该像素处物体表面与桌面平面交点深度的中点，再沿桌面法向下移 15 mm；实际下移受 6 mm 最小桌面净空约束，薄物体会自动减小下移量。垂直和 6DoF 共用这个下移后的抓取锚点。对于明显起伏的物体，若相对桌面的高处区域比中心高至少 8 mm、形成至少 80 像素的连续区域，且不是规则轮廓的平整顶面或另一实例的重叠区域，则把抓取锚点移到该区域内部。6DoF 的局部 PCA 姿态以新锚点为中心计算，之后仍需通过夹爪包络、净空和 IK 检查。单个最高深度点不会直接成为抓取点。

Regular flat or smoothly curved objects retain the instance-mask center. Missing center depth is inferred from a trimmed median of nearby valid surface points. The initial TCP anchor is the midpoint between the measured surface and table-plane depth along the camera ray, then lowered 15 mm along the table normal. A 6 mm minimum table clearance clamps the lowering for shallow objects. Vertical and 6DoF modes share this adjusted anchor. On a clearly uneven object, a coherent high patch may become the new anchor when it rises at least 8 mm above the center, contains at least 80 pixels, and is neither a flat regular top nor another instance's overlapping surface. Local 6DoF PCA then uses this anchor; collision, clearance, and IK checks still apply. The single highest pixel is never selected directly.

## 目录与入口 / Files

| 文件 / Path | 用途 / Purpose |
| --- | --- |
| `detect.py`, `templates/index.html` | Fusion 服务、相机与页面 / service, camera and UI |
| `Run.py`, `robot_recovery.py` | 已验证路线执行与启动恢复 / route execution and guarded startup recovery |
| `background_model.py`, `background_capture.py`, `background_config.json` | 空桌面模型 / empty-table reference |
| `task_snapshot.py`, `analyze_task.py`, `fuse_candidates.py`, `geometry_fallback.py` | 同帧识别和实例融合 / frozen-frame analysis and fusion |
| `reconstruct_objects.py`, `propose_grasps.py`, `posture_candidates.py`, `gripper_collision.py`, `check_reachability.py` | 三维抓取规划 / 3-D grasp planning |
| `fusion_flow.py`, `grasp_order.py`, `grasp_feedback.py`, `export_grasp_experiences.py` | 调度、顺序与反馈 / scheduling, ordering and feedback |
| `calibrate.py`, `query_realsense_exposure.py`, `verify_background.py`, `inspect_gripper_step.py` | 现场配置与离线诊断 / setup and offline diagnostics |
| `test/` | 离线回归检查 / offline regression checks |
| `V2_PLAN.md`, `CHANGELOG.md` | 历史实施记录 / historical implementation notes |

Python 文件顶部提供中英文模块说明。JSON 不支持注释，配置字段由本文件和 `V2_PLAN.md` 说明。

Python modules contain bilingual header descriptions. JSON has no comment syntax; configuration is documented here and in `V2_PLAN.md`.

## 密集物体实例拆分 / Dense-scene instance splitting

几何连通区域用于限制 SAM3 的场景范围。默认使用五条提示词：`black rectangular eraser`、`white rectangular object`、`object`、`objects on the green table`、`objects on the green background`。若最大几何连通区达到工作区 ROI 的 10%，额外加入一条泛化提示词 `objects in a basket`；不会追加水果名称列表。离线篮子快照中，这条条件提示词比 10 条水果类别词产生了更多融合 PASS，且提示词数量更少；普通分散物体不会触发。融合阶段可将一个大几何区域按多个 SAM3 掩码拆分，进行掩码去重，并要求每个拆分区域有足够的桌面上方深度支持。覆盖多个子实例的集合掩码不会再作为单件候选。该逻辑仍使用空桌面深度背景；篮子自身的背景配置尚未启用。审计中的 SELECTED/PASS 是门控代理指标，不是人工标注的分割准确率。

RGB-D connected components define the search region. Five generic prompts are always used. If the largest geometry component covers at least 10% of the workspace ROI, the system adds one broad `objects in a basket` prompt; it does not append a list of fruit names. On the frozen basket replay this conditional prompt produced more fused PASS candidates than ten fruit-specific prompts while using fewer prompts. Ordinary separated objects do not trigger it. Fusion can split a large geometry region into multiple SAM3-mask instances, deduplicate them and require raised-depth support for each; a mask covering multiple split instances is treated as an aggregate. SELECTED/PASS audit counts are gating proxies, not manually labeled segmentation accuracy. This still uses the empty-table depth model; container-specific backgrounds are not enabled.

## 安装与现场配置 / Setup

当前展厅环境使用 Python 3.12、CUDA 版 PyTorch 2.10、SAM3、`requirements.txt` 中列出的直接依赖。SAM3 权重 `sam3.pt` 应放在项目根目录，模型及权重依照其原项目说明安装。`start_detect.bat` 会优先使用本机 `sam3` Conda 环境；迁移机器时核对其 Python 路径。

The current installation uses Python 3.12, CUDA PyTorch 2.10, SAM3, and the pinned direct dependencies in `requirements.txt`. Install SAM3 and place `sam3.pt` at the repository root. Update the Python path in `start_detect.bat` when moving to another computer.

1. 将 `config.example.json` 复制为本地 `config.json`，填写机器人 IP、相机和标定采样位姿。Copy the example to local `config.json` and fill in site settings.
2. 核对 `config.json` 的机器人 IP、`Run.py` 的 `PHOTO_POS` 与 `PUT_POS`，以及 `detect.py` 的 `T_cam_to_tool`；这些值与现场机器人和工具 TCP 绑定。Verify the robot IP, poses and hand-eye transform against the physical cell.
3. 核对 `background_config.json` 的相机序列号、固定曝光和观察位，采集并批准当前工位的空桌面模型；`background_models/` 不随 Git 上传。Capture and approve a new empty-table model for this cell.
4. 运行 `start_detect.bat`，访问 `http://127.0.0.1:1234`。初始化会先调用 `start_sys()` 上电使能，再读取夹爪和位姿。Run the launcher and wait for camera, model and robot readiness; initialization starts the arm before reading the gripper and pose.
5. 通过页面选择 Single/All 与垂直/6DoF 后开始抓取；`stop_detect.bat` 在当前周期结束后停止服务。Choose the modes on the page; the stop launcher waits for the active cycle.

一键启动会在机械臂处于静止可启动状态时调用 `start_sys()`，确认进入 `IDLE` 后再读取 TCP 和夹爪状态，随后恢复到拍照位。回位路径先沿基座 Z 轴抬到拍照高度，再在高位调整姿态和横移；会先对各段采样检查 IK。急停恢复时保留夹爪当前状态，不自动释放可能夹住的物体。若硬件急停按钮仍按下，控制器会拒绝启动，后台每 5 秒重试；路径 IK 或运动命令失败时，页面和终端显示阻塞原因。

One-click startup calls `start_sys()` in stable startable states, confirms `IDLE`, then reads TCP or gripper state and returns to the photo pose. Recovery first lifts along base Z to photo height, aligns and traverses at height, and samples IK along each segment. After an emergency stop it preserves the claw state, avoiding an automatic release of a held object. If the hardware button remains pressed, the controller rejects startup and the service retries every five seconds; IK or motion failures are reported in the page and console.

服务启动时先完成一次机械臂检查，再加载 SAM3；启动日志记录两阶段耗时。后台每 5 秒巡检机械臂，已就绪时只读取控制器状态和 TCP，不重复上电或发夹爪指令；发现状态、位姿变化才重新恢复。相机在独立线程中启动，停止服务时会结束采集，不自动重连；`/health` 和 `/api/status` 会报告相机错误与机械臂就绪状态。

Startup logs the duration of the guarded robot check and SAM3 load. The 5 s watchdog probes controller state and TCP read-only while ready; it runs full recovery only after a state or pose change. The camera thread stops with the service, and health/status expose camera errors and robot readiness.

网页的“初始化恢复”按钮可独立触发上电使能和回拍照位，无须开始抓取。恢复过程中禁止同时启动抓取；最终读取控制器 `IDLE` 状态和实际 TCP 位姿确认完成。若机械臂已在拍照高度附近（不低于拍照高度 20 mm），但伸展姿态无法先抬升或原地旋转，程序尝试同时收回和调整姿态的备用路线；仍须先通过整条路线的采样 IK 检查。低位恢复继续先垂直抬升，全部路线无解时显示失败段与采样点。

The **Initialize / Recover** button powers and enables the arm, returns it to the photo pose, and verifies the actual controller state and TCP. Recovery excludes concurrent grasping. Near photo height, a fully sampled combined return can recover an extended pose when the lift/align route has no IK solution. Low poses still require the lift route; failures identify the segment and sample.

固定白平衡在 `background_config.json` 的 `camera.color_white_balance_value` 中设置，当前为 4000 K；服务、背景采集和任务快照共用同一设置，并记录实际色温。白平衡字段仅用于 RGB 审计，不令旧深度背景失效。融合可以用强 RGB 完整轮廓和连续局部深度块共同确认物体，抓取点移到可靠深度区域；下降高度自适应调整并为坐标换算预留 1 mm 净空余量。

Set fixed color temperature under `camera.color_white_balance_value` (4000 K) in `background_config.json`. All capture paths record the actual white balance; this RGB setting does not invalidate a depth background. Strong complete RGB masks may use a coherent local depth patch for grasping. Adaptive grasp depth reserves 1 mm above the execution clearance limit.

SAM3 只对未被单张文本掩码高度覆盖（IoU < 0.8）的几何区追加 box prompt，垂直抓取不再生成或检查 6DoF 倾斜姿态；每次规划的 `image_ms`、`text_ms`、`box_ms` 和 fusion/IK 各阶段耗时会写入 `analysis/sam3.json` 与页面返回的 plan。SAM3 only adds a box prompt for geometry regions not already covered by one text mask (IoU < 0.8), and vertical grasping no longer generates or IK-checks 6DoF tilted postures; per-stage timings are recorded for diagnosis.

`Run.py` 当前行程参数为 `acc=8 / v=1.0`，6DoF 接近/撤离 `0.5 m/s`、下降 `0.12 m/s`，回拍照位 `0.1 m/s`；现场控制器全局速度因子为 80%，实际速度按该因子缩放。Current travel parameters are `acc=8 / v=1.0`, with 6DoF approach/retreat `0.5 m/s`, descend `0.12 m/s`, and recovery `0.1 m/s`; the controller's 80% velocity factor still scales the actual speed.

## GitLab 提交范围 / Repository scope

`sam3.pt`、`config.json`、`handeye_result.json`、`calibration/`、`background_models/`、`tasks/`、`fusion_runs/`、日志和 `output/` 均留在本机并由 `.gitignore` 排除。首次克隆后须重新放置模型、填写配置并建立背景。运行前先检查 `git status` 和 `git remote -v`；本仓库 `origin` 指向 GitLab `robot-dev/CZ_zhanting/UnorderPick`，本地 v1.0 副本保留为 `v1-local` 远端。

Weights, site calibration, snapshots and logs remain local. `origin` points to the GitLab `robot-dev/CZ_zhanting/UnorderPick` repository; the local v1.0 copy is kept as the `v1-local` remote. Before pushing, inspect the staged diff.

离线检查 / Offline checks:

```powershell
& 'C:\Users\admin\miniconda3\envs\sam3\python.exe' -m unittest discover -s test -p 'test_*.py'
```
