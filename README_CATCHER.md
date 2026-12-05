# 基于腕部单目相机的六自由度机械臂动态接球系统

面向 **鹿明 Lumos Touch（StarTouch）六自由度机械臂 + Eye-in-Hand 腕部单目 RGB 相机** 的实时视觉检测、无尺子物理半径标定、二维视觉伺服（IBVS）、单目三维定位、抛体轨迹预测与动态接球系统。

> **安全说明**：实机机械臂运动**默认关闭**。不加 `--execute` 参数时，所有涉及机械臂的运行模式均在安全的离线仿真模型下运行，不会向 CAN 总线发送运动指令。

---

## 一、项目文件结构

| 模块文件 | 功能说明 |
| :--- | :--- |
| `main.py` | 主程序入口、交互式中文控制台菜单、多线程实时管线与全命令行模式 |
| `config_manager.py` / `config.json` | 统一 JSON 配置管理（球半径、内参、手眼外参、HSV 阈值、伺服与接球参数） |
| `camera.py` | 多线程异步摄像头采集（最新帧优先、防缓存堆积、精确曝光时间戳、跨平台兼容） |
| `ball_detector.py` | **第一阶段**：HSV 环绕分割、鼠标点击采色、自适应阈值、RANSAC 圆拟合、多候选综合评分、卡尔曼滤波 + ROI 局部搜索 + 丢帧全图回退、夹爪排除区域、失败原因诊断、可选 YOLO 后备 |
| `radius_estimator.py` | **第二阶段**：无尺子物理半径标定（方案 A 机械臂多视角运动三角测量与非线性最小二乘、方案 B 倾斜 A4 纸参考平面 + 球心高度偏置、方案 C 人工输入与交互确认） |
| `camera_calibration.py` | 棋盘格相机内参标定与重投影误差评估 |
| `handeye_calibration.py` | Eye-in-Hand 手眼外参标定 `T_end_camera`（基于 `cv2.calibrateHandEye`） |
| `coordinate_transform.py` | **第四阶段**：精确球体单目测距、Base/End/Camera/Ball 坐标变换、带时间戳机械臂位姿 SLERP 插值缓存（补偿相机自身运动） |
| `visual_servo.py` | **第三阶段**：二维 IBVS 视觉伺服（PID、死区、速度/加速度限幅、指令平滑、目标丢失停机与软启动恢复、支持无物理半径运行） |
| `robot_controller.py` | Lumos Touch (`startouch_sdk`) 机械臂接口封装（仅调用已验证 API：`SingleArm` / `get_joint_positions` / `set_joint_raw` / `set_joint_waypoints` / `cleanup`）、URDF 正逆运动学与雅可比、后台状态读取线程 |
| `trajectory_predictor.py` | **第五阶段**：带重力模型三维卡尔曼滤波 + 滑动窗口抛物线拟合 + 异常点门限剔除 + 系统延迟补偿 + 固定平面/可达空间接球点规划 |
| `visualization.py` | OpenCV 实时调试界面（原图 + HSV 掩膜拼接、轮廓/中心十字/死区/误差箭头/ROI/3D 坐标/预测轨迹/接球点/FPS 与延迟/失败原因） |
| `simulation.py` | 无硬件端到端仿真与合成视频基准测试 |
| `ball_tracker.py` | 原有 RDK S100 六轴 Web UI 跟踪程序（完整保留兼容） |
| `tests/test_catcher_system.py` | 覆盖一至五阶段的自动化单元测试与端到端视频管线测试 |

---

## 二、依赖安装

```bash
pip install -r requirements_catcher.txt
```

在连接 Lumos Touch 实机的 Linux 主机上，请确保官方 `startouch_sdk` 已放置在 `~/startouch_sdk`（或通过 `config.json` 中 `robot.sdk_dir` 指定），且 SocketCAN 接口（默认 `can0`）已配置启动。

---

## 三、运行模式与使用说明

### RDK S100 夹取桌面上的球

```bash
cd ~/arm_catcher
python3 main.py --mode grasp --web-port 8771 --headless --execute
```

打开 Web 控制台，保存实际球直径，并完成下方说明中的相机内参与手眼标定。手动将腕部移动到桌面上方，让夹爪朝下、相机能俯视放球区域。停稳后点「保存俯视位」。每次点击「夹取小球」，机械臂都会先让六轴回到 0°，再前往保存的俯视位。张开夹爪并确认球心稳定后，它会保持高度移到球正上方，垂直下探、合爪并抬升。再次点击按钮或点击「停止并手动」可结束动作。

下探的起点沿用俯视时的高度，并至少比球心高 50 mm。合爪后抬升 50 mm，关节速度上限为 15°/s，可在 `config.json` 的 `grasp` 中调整。`robot.grasp_offset_end_m` 应与实际夹爪 TCP 一致。程序根据球心高度减去球半径估算桌面高度，实机调试时需要核对夹爪指尖与桌面的间隙。动作完成后界面会提示检查夹持结果。

对于 70 mm 球，TypeLJ 夹爪默认请求张开至 80 mm，SDK 回读至少 72 mm 后才允许下探。合爪目标为 69 mm，预留 1 mm 的夹持预紧量，球夹住时指尖间距约为 70 mm。状态区同时显示 SDK 开度回读，首次使用时可与实际指尖间距核对。只需让关节回到 0° 时，点击「归0位」即可。

省略 `--execute` 可进入离线机械臂模式。使用本地 OpenCV 窗口时，按 `V` 保存俯视位，按 `G` 开始或停止夹取。

### RDK S100 接球和手动控制

```bash
cd ~/arm_catcher
python3 main.py --mode catch --web-port 8771 --headless --execute
```

`config.json` 的默认图像源是腕部相机 `/dev/v4l/by-id/usb-ZC_USB_Camera_200901010001-video-index0`。浏览器经 SSH 转发访问 `http://127.0.0.1:8771`。启动后机械臂处于待命。即使球半径尚未配置，画面也能显示二维短时外推。

1. 在 Web 控制台填写已知球直径（毫米），点击「保存直径」。系统以直径的一半作为单目测距的实际半径。
2. 使用 9×6 内角点棋盘格。固定棋盘，填写已知方格边长，手动调整机械臂。每次停稳后点「采样当前棋盘格」，采集至少 8 组不同腕部位置和角度。依次点击「求相机内参」「求手眼外参」。采样期间棋盘保持固定。重新求内参后再求手眼外参。
3. 点「张开夹爪」和「合拢夹爪」核对手动控制。点「开始接球」后，夹爪预张开并等待有效轨迹。机械臂到达预定平面上的目标位置后，在预测时刻附近发送合拢指令。可通过 `catcher.catch_plane_x_m` 配置接球平面，`robot.grasp_offset_end_m` 使用板卡官方 SDK 的 TypeLJ 工具偏置。Web 状态显示未启动和未合拢的原因。
4. 点「停止并手动」结束自动动作，机械臂停在当前关节位置，方向键和按住移动按钮可以继续调整。松开停止，手动操作也会取消当前接球。

轨迹链路参考 Cigliano 等人的腕部单目方案，先按帧时间把球观测转到基座，再用重力模型生成初值，随后在各帧相机坐标系内迭代修正投影误差。已知球径为初始深度和优化提供尺度。当前版本采用固定平面和固定拦截姿态。 [论文](https://iris.unina.it/handle/11588/613511)

### 1. 启动交互式控制台菜单

```bash
python main.py
```

启动后将显示交互界面：
- `[1]` 自动估算小球实际半径（方案 A 机械臂多视角 / 方案 B A4 纸 / 方案 C 手动输入）
- `[2]` 手动输入小球实际半径
- `[3]` 使用上一次保存的半径进入三维定位与预测
- `[4]` 仅运行二维识别与跟随（无需物理半径）
- `[5]` 重新标定相机（棋盘格）
- `[6]` 仅运行小球识别（无需机械臂与半径）
- `[7]` 运行无硬件端到端仿真测试
- `[8]` 用机械臂夹取静止球

### 2. 命令行直接启动各模式

```bash
# 第一阶段：仅识别小球（无需机械臂，无需真实半径；可传 --source 指定摄像头编号或视频文件）
python main.py --mode detect --source 0

# 第二阶段：无尺子自动估计小球真实半径并人工确认保存
python main.py --mode calibrate-radius --source 0

# 相机内参棋盘格标定
python main.py --mode calibrate-camera --source 0

# 第三阶段：二维视觉伺服跟随（默认安全仿真，连接实机需显式加 --execute）
python main.py --mode follow --source 0
python main.py --mode follow --source 0 --execute

# 第四阶段：单目三维空间定位（需已标定或输入物理半径）
python main.py --mode position --source 0

# 第五阶段：抛体轨迹预测
python main.py --mode predict --source 0

# 完整动态接球（默认安全仿真，连接实机需显式加 --execute）
python main.py --mode catch --web-port 8771
python main.py --mode catch --web-port 8771 --headless --execute

# 无硬件仿真验证与性能基准（加 --gui 可实时观看仿真窗口）
python main.py --mode simulation
python main.py --mode simulation --gui
```

### 3. OpenCV 调试窗口交互操作

- **鼠标左键点击画面中的小球**：自动采样该点圆形区域的 HSV 分布（支持红色/橙色 H 跨 0/180 环绕）并立即生效。
- `S`：保存当前标定与 HSV 阈值参数到 `config.json`
- `R`：重置卡尔曼跟踪器并执行全图重新搜索
- `C`：进入小球半径重新标定流程
- `T`：开启或关闭视觉跟随
- `P`：开启或关闭轨迹预测
- `Space`：暂停 / 恢复画面处理
- `Q` / `Esc`：安全退出并释放资源

---

## 四、运行测试

```bash
python -m pytest tests/test_catcher_system.py -v
```

> 所有测试和 `simulation` 模式的结果均为**合成视频 / 无硬件仿真验证结果**，实机部署时请在低速限幅下验证相机坐标系与机械臂运动方向，并完成真实相机内参标定与 Eye-in-Hand 手眼标定。
