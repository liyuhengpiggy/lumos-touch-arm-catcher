# Agent Handover Guide · Lumos Touch (RDK S100) 桌面抓球系统

> 本文档面向**接手本工程的队友及其 AI Agent**，用于快速了解实机硬件环境、当前已验证状态、关键安全红线、文件职责、部署命令与后续开发入口。

---

## 1. 当前状态总览（可直接实机运行）

- **目标平台**：地瓜机器人 **RDK S100** + 鹿明 **Lumos Touch（StarTouch）六自由度机械臂** + TypeLJ 两指夹爪 + Eye-in-Hand 腕部 USB 单目相机（`/dev/v4l/by-id/usb-ZC_USB_Camera_200901010001-video-index0`）。
- **已验证通过的功能**：
  1. **相机内参标定**：已完成并保存至 RDK `config.json`（本地备份见 `config.rdk.json`），重投影误差 **`0.7842 px`**，`fx=264.85, fy=265.11, cx=324.98, cy=225.32`。
  2. **Eye-in-Hand 手眼外参（`T_end_camera`）**：已完成并保存（相机在法兰上方约 `14.6 cm`，光轴沿末端前向并下俯 `21.4°`）。
  3. **高处俯视位（`lookdown_joints_deg`）**：已示教保存为 `[1.5, 62.0, -62.3, 61.7, 9.9, 2.0]°`。
  4. **桌面高精度抓取闭环**：
     - 六轴归 `0°` → 前往高处俯视位 → 开爪至 `80 mm` → 桌面射线求交定位（`fixed_grasp_z_m: "ball_radius"`，按当前球径 `83.0 mm` 自动锁定球心高度 `z = 41.5 mm`）；
     - 保持高度横移到球正上方 → **正上方最多 2 轮迭代精瞄**（消除左右侧边斜视视差，收敛至 `≤ 8 mm`）；
     - 垂直下探中段（`z > ball_z + 25 mm`）**实时低通闭环 XY 纠偏** → `3 mm` 精度到位 → 合爪 → 抬升 `50 mm`。
  5. **滚球稳定性机制**：
     - 俯视/横移/精瞄期间检测到球滚动 → 原地停住等待球完全静止（`wait_still`），停稳后重新移向球正上方并完整走精瞄抓取；
     - 已经在垂直下探阶段检测到球滚动 → 保持安全高度水平跟随（`track_rolling`），等球停稳后再重新精瞄下探抓取。
  6. **每轮夹取自动日志**：每次点击「夹取小球」自动在 RDK `/home/sunrise/arm_catcher/grasp_logs/grasp_YYYYMMDD_HHMMSS.log` 记录完整轨迹、位姿与状态切换。
  7. **重力补偿手动掰动 + 专用标定控制台**：已接入 `startouch_sdk` 官方 `SingleArm.gravity_compensation()`，支持 Web 一键切换自由拖拽/锁定姿态；本地配套 `handeye_control.py`（端口 `8772`）提供实时 9×6 棋盘格检测与静止自动抓拍。
  8. **自动化测试**：`python -m pytest tests/test_catcher_system.py -q` 全部 **15 passed**。

---

## 2. 关键安全红线（接手 Agent 务必遵守）

1. **重启实机服务前必须先让用户确认机械臂有稳固支撑**：
   - `startouch_sdk` 重连 CAN 瞬间电机可能短暂失去保持力，**严禁未经用户确认擅自重启或 kill RDK 上的 `main.py` 进程**。
2. **所有实机动作按用户明确指示触发**：
   - 不要在后台自行调用 `/api/action` 触发机械臂运动或夹爪开合（只读 `/api/status` 和读日志可以随时执行）。
3. **默认球直径保持 `83.0 mm`（`ball.radius_mm = 41.5`）不变**：
   - 现有 TypeLJ 夹爪 SDK 最大开度为 `80 mm`，代码已移除直径超限阻塞，按最大开度 `80 mm` 张开并合爪至 `75 mm` 验证碰球/夹持。
4. **避免 J5 接近 `±90°` 奇异区**：
   - `robot_controller.py` 中 `SAFE_JOINT_LIMITS_DEG` 已配置为：`J1 ±120°`、`J2 [-5°, 135°]`、`J3 [-145°, -1°]`、`J4 ±90°`、`J5 ±78°`、`J6 ±45°`。
5. **保留 RDK 上的 `config.json`**：
   - 严禁用本地默认 `config.json` 直接覆盖 RDK 的 `/home/sunrise/arm_catcher/config.json`，以免丢失已标定的内参、手眼外参和俯视位（本仓库已将最新实机配置备份为 `config.rdk.json`）。

---

## 3. 核心文件与模块职责

| 文件 | 职责说明 |
| :--- | :--- |
| `main.py` | 主入口、50 Hz 机械臂控制线程、视觉管线、Web 调试服务（`:8771`）、`/api/status` / `/api/action` / `/api/manual` 接口 |
| `grasp_execution.py` | 桌面抓取状态机（`home` → `view` → `open/opening` → `waiting` → `raise` → `approach` → `refine` → `final` → `closing` → `lifting`，含 `wait_still` / `track_rolling` 与 `grasp_logs/` 自动日志） |
| `coordinate_transform.py` | 单目球体三维定位 + **桌面已知高度射线求交（`plane_z_m`）** + 带时间戳机械臂位姿 SLERP 插值缓存 |
| `robot_controller.py` | Lumos Touch (`startouch_sdk`) 封装、官方 URDF 正逆运动学、双轴反向环绕手动控制、`step_gravity_compensation()` 重力补偿接口 |
| `ball_detector.py` | HSV 颜色分割 + RANSAC 圆拟合 + 卡尔曼跟踪，支持 `extra_targets` 多颜色目标扩展 |
| `camera_calibration.py` / `handeye_calibration.py` | 9×6 内角点棋盘格内参标定与 Eye-in-Hand `cv2.calibrateHandEye` 手眼标定 |
| `handeye_control.py` | 本地独立运行的**手眼标定专用 Web 控制台**（`http://127.0.0.1:8772/`），代理转发至 `:8771`，支持实时 9×6 角点绿框预览、重力补偿拖拽按钮、静止自动抓拍（无需重启 RDK） |
| `checkerboard_9x6.html` | 1:1 物理尺寸标定板网页（支持全屏与 A4 打印） |
| `config.rdk.json` | RDK S100 实机当前已标定并验证通过的完整配置快照（含内参、手眼外参、俯视位、`ball.radius_mm=41.5`、`fixed_grasp_z_m="ball_radius"`） |
| `tests/test_catcher_system.py` | 15 项自动化单元测试与端到端合成视频管线测试 |
| `README_CATCHER.md` | 完整项目架构与各模式命令行说明 |

---

## 4. RDK S100 环境与常用命令

### 4.1 目录与启动命令（RDK 上）
- 项目路径：`/home/sunrise/arm_catcher`
- SDK 路径：`/home/sunrise/startouch_sdk`
- CAN 接口：`can0`（波特率 `1000000`）
- 实机运行命令：
  ```bash
  cd /home/sunrise/arm_catcher
  nohup python3 -u /home/sunrise/arm_catcher/main.py \
    --mode grasp --web-port 8771 --headless --execute \
    --config /home/sunrise/arm_catcher/config.json \
    >/home/sunrise/arm_catcher/grasp.log 2>&1 </dev/null &
  ```

### 4.2 本机 SSH 隧道与控制台访问
- 建立端口转发后访问主控制台：`http://127.0.0.1:8771/`
  ```bash
  ssh -N -L 127.0.0.1:8771:127.0.0.1:8771 sunrise@<RDK_IP>
  ```
- 快速核对实机在线状态（只读安全）：
  ```bash
  curl -s http://127.0.0.1:8771/api/status
  ```
- 启动本地标定/拖拽专用控制台（免重启 RDK）：
  ```bash
  python handeye_control.py --upstream http://127.0.0.1:8771 --port 8772
  # 浏览器访问 http://127.0.0.1:8772/
  ```

### 4.3 同步代码到 RDK 与日志排查
```bash
# 仅同步改动过的 Python 文件（不要覆盖 RDK 上的 config.json）
scp grasp_execution.py main.py robot_controller.py coordinate_transform.py ball_detector.py \
    sunrise@<RDK_IP>:/home/sunrise/arm_catcher/

# 查看最近一轮夹取的逐帧日志
ssh sunrise@<RDK_IP> 'F=$(ls -t /home/sunrise/arm_catcher/grasp_logs/grasp_*.log | head -n 1); echo "$F"; tail -n 40 "$F"'
```

### 4.4 本地回归测试
```bash
python -m pytest tests/test_catcher_system.py -q
```
（修改代码后必须保证 15 项测试全部通过后再同步到 RDK。）

---

## 5. 接手后的建议扩展方向

- **换小直径球完成完整带球抓起搬运**：目前默认 `83 mm` 球大于夹爪 `80 mm` 最大开度；换一颗 `60–75 mm` 实测直径的红球并在页面保存实际直径即可完整抓起并搬运至指定放置点。
- **动态抛球接球模式（`--mode catch`）**：内参和手眼外参已标定完毕，可直接复用于 `trajectory_predictor.py` + `catch_execution.py` 的抛体轨迹预测与固定平面拦截。
- **多目标抓取切换**：`ball_detector.py` 已支持 `extra_targets` 多颜色通道，可按需在 `config.json` 中启用纸杯/其他颜色目标。
