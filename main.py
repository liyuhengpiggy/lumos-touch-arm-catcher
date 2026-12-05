#!/usr/bin/env python3
"""基于腕部单目相机的六自由度机械臂动态接球系统 — 主程序入口。

支持命令行模式：
  python main.py --mode detect            # 仅识别小球（无需机械臂，无需真实半径）
  python main.py --mode calibrate-radius  # 无尺子自动估计小球真实半径（方案A/方案B/人工确认）
  python main.py --mode calibrate-camera  # 棋盘格相机内参标定
  python main.py --mode follow            # 二维视觉伺服跟随（默认仿真空跑，加 --execute 启用实机）
  python main.py --mode position          # 单目三维空间定位（相机系 + 机械臂基座系）
  python main.py --mode predict           # 抛体轨迹预测
  python main.py --mode grasp             # 定位静止球并用夹爪夹取
  python main.py --mode catch             # 动态接球（默认仿真空跑，加 --execute 启用实机）
  python main.py --mode simulation        # 无硬件端到端仿真与性能评估
  python main.py                          # 进入交互式中文控制台菜单
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from ball_detector import BallDetector, DetectionResult
from camera import CameraStream
from camera_calibration import (
    apply_camera_calibration_to_config,
    calibrate_camera_from_corners,
    detect_chessboard,
)
from catch_execution import CatchExecution
from config_manager import DEFAULT_CONFIG_PATH, RDK_WRIST_CAMERA, load_config, save_config
from coordinate_transform import Ball3DPosition, MonocularBallLocalizer
from grasp_execution import GraspExecution, ball_gripper_gaps_mm, check_lookdown_pose
from handeye_calibration import apply_hand_eye_to_config, solve_hand_eye_eye_in_hand
from radius_estimator import (
    MultiViewObservation,
    RadiusEstimateResult,
    aggregate_plane_estimates,
    apply_radius_to_config,
    detect_a4_paper_corners,
    estimate_radius_from_reference_plane,
    estimate_radius_multiview_motion,
    interactive_confirm_radius,
)
from robot_controller import RobotController
from simulation import run_full_simulation
from trajectory_predictor import BallTrajectoryPredictor, CatchPlan
from visual_servo import IBVSController, ServoOutput
from visualization import DebugVisualizer, SystemMetrics


def print_main_menu(cfg: dict[str, Any]) -> str:
    """打印交互式控制台启动菜单。"""
    saved_r = cfg.get("ball", {}).get("radius_mm")
    saved_str = f"（当前已保存：{saved_r:.2f} mm）" if saved_r is not None else "（尚未标定）"
    print("\n========================================")
    print("       单目机械臂智能接球系统")
    print("========================================\n")
    print("[1] 自动估算小球实际半径")
    print("[2] 手动输入小球实际半径")
    print(f"[3] 使用上一次保存的半径 {saved_str}")
    print("[4] 仅运行二维识别与跟随")
    print("[5] 重新标定相机")
    print("[6] 仅运行小球识别（无需机械臂与半径）")
    print("[7] 运行无硬件端到端仿真测试")
    print("[8] 用机械臂夹取静止球")
    print("[0] 退出\n")
    return input("请选择模式：").strip()


def run_camera_calibration_flow(cfg: dict[str, Any], source: Any, config_path: Path) -> None:
    """交互式棋盘格相机内参标定流程。"""
    cam_cfg = cfg["camera"]
    stream = CameraStream(source=source, width=cam_cfg["width"], height=cam_cfg["height"], fps=cam_cfg["fps"])
    if not stream.start():
        print(f"[错误] {stream.last_error}")
        return

    print("\n[相机标定] 请将 9x6 棋盘格置于镜头前，按 Space 采集有效帧（建议 12~18 帧），按 C 执行标定，按 Q 退出。")
    corners_list: list[np.ndarray] = []
    img_size = (cam_cfg["width"], cam_cfg["height"])
    last_id = -1
    win = "Camera Calibration | Space:Capture  C:Calibrate  Q:Quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            pkt = stream.read_latest(last_id, timeout=0.2)
            if pkt is None:
                continue
            last_id = pkt.frame_id
            frame = pkt.frame
            img_size = (frame.shape[1], frame.shape[0])
            found, corners = detect_chessboard(frame, board_size=(9, 6))
            vis = frame.copy()
            if found and corners is not None:
                cv2.drawChessboardCorners(vis, (9, 6), corners, found)
            cv2.putText(
                vis,
                f"Captured: {len(corners_list)} | Chessboard: {'OK' if found else 'NOT FOUND'}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if found else (0, 165, 255),
                2,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found and corners is not None:
                corners_list.append(corners)
                print(f"已采集第 {len(corners_list)} 帧棋盘格。")
            elif key in (ord("c"), ord("C")):
                res = calibrate_camera_from_corners(corners_list, img_size, board_size=(9, 6), square_size_mm=25.0)
                print(res.message)
                if res.success:
                    apply_camera_calibration_to_config(cfg, res)
                    save_config(cfg, config_path)
                    print(f"相机内参已保存到 {config_path}")
                    break
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        stream.stop()
        cv2.destroyWindow(win)


def run_radius_calibration_flow(
    cfg: dict[str, Any],
    source: Any,
    config_path: Path,
    enable_real_arm: bool = False,
) -> Optional[float]:
    """第二阶段：无尺子自动估计小球物理半径（支持方案 A 机械臂多视角 / 方案 B A4 纸）+ 控制台确认保存。"""
    print("\n请选择无尺子半径估算方案：")
    print("[A] 方案A：机械臂多视角运动标定（将小球静止放在桌面，移动末端获取多视角视差）")
    print("[B] 方案B：标准 A4 纸参考平面标定（将小球直接放在白色 A4 纸上，镜头同时看到纸张四角与小球）")
    print("[M] 方案C：直接手动输入小球实际半径 (mm)")
    choice = input("请选择 [A/B/M]（默认 B）：").strip().upper() or "B"

    if choice == "M":
        while True:
            raw = input("请输入小球实际半径（单位 mm，例如乒乓球 20，网球 33）：").strip()
            try:
                val = float(raw)
                if 3.0 <= val <= 200.0:
                    apply_radius_to_config(cfg, val, None, "方案C：人工手动输入", 1)
                    save_config(cfg, config_path)
                    print(f"已保存手动半径：{val:.2f} mm -> {config_path}")
                    return val
            except ValueError:
                pass
            print("请输入 3 ~ 200 之间的有效数值。")

    cam_cfg = cfg["camera"]
    K = np.asarray(cam_cfg["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cam_cfg["dist_coeffs"], dtype=np.float64)
    T_ec = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=np.float64)

    while True:
        stream = CameraStream(source=source, width=cam_cfg["width"], height=cam_cfg["height"], fps=cam_cfg["fps"])
        if not stream.start():
            print(f"[错误] {stream.last_error}")
            res = RadiusEstimateResult(success=False, message=stream.last_error)
            action, val = interactive_confirm_radius(res)
            if action == "accept" and val is not None:
                apply_radius_to_config(cfg, val, None, "方案C：人工输入（无相机）", 1)
                save_config(cfg, config_path)
                return val
            if action == "retry":
                continue
            return None

        detector = BallDetector(cfg["detector"])
        robot = RobotController(cfg["robot"], enable_real_arm=enable_real_arm) if choice == "A" else None
        if robot is not None:
            robot.connect()

        win = "Radius Calibration | Click:PickBall  Space:Capture  Enter:Solve  Q:Cancel"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        latest_frame_ref: list[Optional[np.ndarray]] = [None]

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN and latest_frame_ref[0] is not None:
                detector.sample_color_at(latest_frame_ref[0], x, y)
                print(f"[采样] 已采集点击点 ({x}, {y}) 的小球颜色 HSV={cfg['detector']['hsv_lower']}~{cfg['detector']['hsv_upper']}")

        cv2.setMouseCallback(win, on_mouse)

        mv_obs: list[MultiViewObservation] = []
        plane_res: list[RadiusEstimateResult] = []
        last_id = -1

        print("\n[操作提示] 点击画面中的小球自动采集颜色；按 Space 采集一个视角样本；按 Enter 开始计算；按 Q 退出。")
        try:
            while True:
                pkt = stream.read_latest(last_id, timeout=0.2)
                if pkt is None:
                    continue
                last_id = pkt.frame_id
                frame = pkt.frame
                latest_frame_ref[0] = frame
                det = detector.detect(frame, pkt.timestamp)
                vis = frame.copy()

                quad = detect_a4_paper_corners(frame) if choice == "B" else None
                if quad is not None:
                    cv2.polylines(vis, [quad.astype(np.int32)], True, (255, 200, 0), 2)
                if det.detected:
                    cv2.circle(vis, (int(det.u), int(det.v)), int(det.radius_px), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        f"r={det.radius_px:.1f}px conf={det.confidence:.2f}",
                        (int(det.u) - 50, max(20, int(det.v - det.radius_px - 8))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
                cnt_samples = len(mv_obs) if choice == "A" else len(plane_res)
                cv2.putText(
                    vis,
                    f"Method {choice} | Samples: {cnt_samples} | Space:Capture  Enter:Solve  Q:Cancel",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" ") and det.detected:
                    if choice == "A" and robot is not None:
                        pose = robot.pose_buffer.query_pose(pkt.timestamp)
                        T_be = pose.T_base_end if pose is not None else robot.get_end_pose()
                        mv_obs.append(
                            MultiViewObservation(
                                u=det.u,
                                v=det.v,
                                radius_px=det.radius_px,
                                T_base_camera=T_be @ T_ec,
                                confidence=det.confidence,
                            )
                        )
                        print(f"已采集多视角样本 #{len(mv_obs)}：r={det.radius_px:.1f} px")
                    elif choice == "B" and quad is not None:
                        r_one = estimate_radius_from_reference_plane(
                            det.u, det.v, det.radius_px, quad, K, dist, 210.0, 297.0
                        )
                        if r_one.success:
                            plane_res.append(r_one)
                            print(f"已采集 A4 纸参考样本 #{len(plane_res)}：估算={r_one.radius_mm:.2f} mm (r={det.radius_px:.1f} px)")
                        else:
                            print(f"本帧参考平面求解失败：{r_one.message}")
                    else:
                        print("当前帧未同时满足检测条件（方案 B 需要同时检测到白色 A4 纸四边形和小球）。")
                elif key in (13, 10):  # Enter
                    break
                elif key in (ord("q"), ord("Q"), 27):
                    return None
        finally:
            stream.stop()
            if robot is not None:
                robot.close()
            cv2.destroyWindow(win)

        if choice == "A":
            result = estimate_radius_multiview_motion(mv_obs, K, dist)
        else:
            result = aggregate_plane_estimates(plane_res)

        action, confirmed_mm = interactive_confirm_radius(result)
        if action == "retry":
            continue
        if action == "accept" and confirmed_mm is not None:
            method_label = result.method if (result.success and confirmed_mm == result.radius_mm) else f"{result.method}（人工修正）"
            apply_radius_to_config(cfg, confirmed_mm, result.uncertainty_mm, method_label, max(1, result.valid_samples))
            save_config(cfg, config_path)
            print(f"已将小球物理半径 {confirmed_mm:.2f} mm 保存到 {config_path}")
            return confirmed_mm
        return None


WEB_DEBUG_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单目机械臂接球系统 — 实时视觉与六轴控制台</title>
<style>
  body { margin:0; font-family:system-ui,sans-serif; background:#0f172a; color:#e2e8f0; padding:14px; }
  .wrap { max-width:1280px; margin:0 auto; display:grid; grid-template-columns:1.65fr 1fr; gap:14px; }
  @media (max-width:900px){ .wrap{ grid-template-columns:1fr; } }
  .card { background:#1e293b; border-radius:12px; padding:14px; box-shadow:0 4px 16px rgba(0,0,0,.35); }
  h2 { margin:0 0 8px; font-size:16px; color:#f8fafc; }
  .bar { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; align-items:center; }
  .row { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:7px 0; font-size:13px; }
  input[type=range] { flex:1; }
  button { border:0; border-radius:8px; padding:8px 11px; font-weight:600; cursor:pointer; color:#fff; background:#2563eb; }
  button.on { background:#10b981; }
  button.warn { background:#f59e0b; }
  button.stop { background:#ef4444; width:100%; margin-top:8px; }
  button.dir { background:#3b82f6; font-size:12px; padding:6px 9px; }
  .pad { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin:8px 0; user-select:none; }
  .pad button { background:#334155; padding:10px 6px; font-size:13px; touch-action:none; }
  .pad button:hover { background:#475569; }
  .pad button:active, .pad button.active { background:#2563eb; }
  .pad .sub { background:#1e3a8a; font-size:12px; }
  img { width:100%; border-radius:8px; background:#000; cursor:crosshair; display:block; }
  .hint { font-size:12px; color:#94a3b8; margin:4px 0 8px; }
  .mono { font-family:ui-monospace,monospace; font-size:12px; background:#0f172a; padding:8px; border-radius:8px; white-space:pre-wrap; }
  #msg { font-size:12px; color:#38bdf8; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h2>腕部摄像头实时画面（左键点击左侧小球采色）</h2>
    <div class="bar">
      <button class="on" onclick="act('save')">保存参数 (S)</button>
      <button onclick="act('reset')">重置跟踪 (R)</button>
      <button class="warn" onclick="act('pause')">暂停/恢复画面</button>
      <span id="msg">已连接实时视频流</span>
    </div>
    <img id="stream" src="/stream.mjpg" alt="live stream">
  </div>
  <div class="card">
    <h2>机械臂控制与手动遥控</h2>
    <div class="row">
      <button id="followBtn" class="on" onclick="act('toggle_follow')">暂停跟随</button>
      <button id="depthBtn" class="dir" onclick="act('toggle_depth')">前后伸展:关</button>
      <button id="predBtn" class="dir" onclick="act('toggle_predict')">轨迹预测:关</button>
    </div>
    <div class="row">
      <button id="graspBtn" class="on" onclick="act('toggle_grasp')">夹取小球</button>
      <button id="homeBtn" class="dir" onclick="act('toggle_home')">归0位</button>
      <button class="dir" onclick="act('save_lookdown')">保存俯视位</button>
      <button id="catchBtn" class="on" onclick="act('toggle_catch')">开始接球</button>
      <button class="dir" onclick="act('gripper_open')">张开夹爪</button>
      <button class="dir" onclick="act('gripper_close')">合拢夹爪</button>
    </div>
    <div class="row">
      <label for="ballDiameter">球直径 mm</label>
      <input id="ballDiameter" type="number" min="6" max="400" step="0.1" placeholder="输入已知直径">
      <button onclick="act('set_diameter', {value: Number(document.getElementById('ballDiameter').value)})">保存直径</button>
    </div>
    <div class="row">
      <label for="squareSize">棋盘格边长 mm</label>
      <input id="squareSize" type="number" min="5" max="100" value="25" step="0.1">
      <button onclick="act('calibration_sample')">采样当前棋盘格</button>
      <button onclick="act('calibrate_camera', {square_mm: Number(document.getElementById('squareSize').value)})">求相机内参</button>
      <button onclick="act('calibrate_hand_eye', {square_mm: Number(document.getElementById('squareSize').value)})">求手眼外参</button>
      <button onclick="act('calibration_clear')">清空样本</button>
    </div>
    <div class="row">
      <button class="dir" onclick="act('flip_yaw')">翻转左右(Yaw)</button>
      <button class="dir" onclick="act('flip_pitch')">翻转上下(Pitch)</button>
    </div>
    <h2 style="margin-top:10px">手动六轴遥控（停止跟随后可用，按住移动、松开即停）</h2>
    <div class="hint">按任意方向会自动暂停跟随；键盘支持：方向键 / W S 前后 / Q E 滚转 / 空格切换跟随</div>
    <div class="pad">
      <button class="sub" data-cmd='{"roll":-1}'>↺ 左滚(Q)</button>
      <button data-cmd='{"pitch":-1}'>↑ 上仰</button>
      <button class="sub" data-cmd='{"roll":1}'>↻ 右滚(E)</button>
      <button data-cmd='{"yaw":-1}'>← 左转</button>
      <button style="background:#475569" onclick="stopManual(); act('stop_motion')">■ 停止并手动</button>
      <button data-cmd='{"yaw":1}'>→ 右转</button>
      <button class="sub" data-cmd='{"reach":1}'>▲ 前伸(W)</button>
      <button data-cmd='{"pitch":1}'>↓ 下俯</button>
      <button class="sub" data-cmd='{"reach":-1}'>▼ 后缩(S)</button>
    </div>
    <div class="row"><span>最大速度 (°/s)</span><input id="max_vel" type="range" min="10" max="120" step="5" onchange="setParam('max_joint_vel_deg_s',this.value)"><span id="max_vel_v"></span></div>
    <div class="row"><span>左右增益 Kp_x</span><input id="kp_x" type="range" min="0.1" max="2.5" step="0.05" onchange="setParam('kp_x',this.value)"><span id="kp_x_v"></span></div>
    <div class="row"><span>上下增益 Kp_y</span><input id="kp_y" type="range" min="0.1" max="2.5" step="0.05" onchange="setParam('kp_y',this.value)"><span id="kp_y_v"></span></div>
    <div class="row"><span>饱和度下限 S_min</span><input id="s_min" type="range" min="60" max="230" step="5" onchange="setParam('s_min',this.value)"><span id="s_min_v"></span></div>
    <div class="row"><span>最小半径 (px)</span><input id="min_r" type="range" min="8" max="45" step="1" onchange="setParam('min_radius_px',this.value)"><span id="min_r_v"></span></div>
    <button class="stop" onclick="estop()">急停并释放机械臂 (E-STOP)</button>
    <h2 style="margin-top:12px">实时状态</h2>
    <div id="status" class="mono">加载中...</div>
  </div>
</div>
<script>
const img = document.getElementById('stream');
const msg = document.getElementById('msg');
let manualTimer = null, manualCmd = null, activeKey = null;

img.addEventListener('click', async (e) => {
  const rect = img.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;
  if (nx >= 2/3) { msg.textContent = '请点击左侧彩色画面中的小球'; return; }
  const r = await fetch('/api/pick', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({u_norm: nx / (2/3), v_norm: ny})
  });
  const j = await r.json();
  msg.textContent = j.message || '已采样';
});

async function act(name, fields = {}) {
  if (name === 'toggle_follow') stopManual();
  const r = await fetch('/api/action', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: name, ...fields})
  });
  const j = await r.json();
  msg.textContent = j.message || '完成';
  poll();
}

async function setParam(key, val) {
  await fetch('/api/action', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: 'set_param', key, value: Number(val)})
  });
  poll();
}

async function sendManual(cmd) {
  try {
    await fetch('/api/manual', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(cmd)
    });
  } catch (e) {}
}

function startManual(cmd, btn) {
  stopManual();
  manualCmd = cmd;
  if (btn) btn.classList.add('active');
  sendManual(cmd);
  manualTimer = setInterval(() => sendManual(manualCmd), 110);
}

function stopManual() {
  if (manualTimer) { clearInterval(manualTimer); manualTimer = null; }
  if (manualCmd) { manualCmd = null; sendManual({yaw:0, pitch:0, reach:0, roll:0}); }
  document.querySelectorAll('.pad button.active').forEach(b => b.classList.remove('active'));
}

document.querySelectorAll('.pad button[data-cmd]').forEach(btn => {
  const cmd = JSON.parse(btn.dataset.cmd);
  btn.addEventListener('pointerdown', e => { e.preventDefault(); btn.setPointerCapture(e.pointerId); startManual(cmd, btn); });
  btn.addEventListener('pointerup', () => stopManual());
  btn.addEventListener('pointercancel', () => stopManual());
});
window.addEventListener('blur', stopManual);

const keyMap = {
  ArrowUp:{pitch:-1}, ArrowDown:{pitch:1}, ArrowLeft:{yaw:-1}, ArrowRight:{yaw:1},
  KeyW:{reach:1}, KeyS:{reach:-1}, KeyQ:{roll:-1}, KeyE:{roll:1}
};
window.addEventListener('keydown', e => {
  if (e.target && ['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); act('toggle_follow'); return; }
  if (keyMap[e.code] && activeKey !== e.code) {
    e.preventDefault(); activeKey = e.code; startManual(keyMap[e.code], null);
  }
});
window.addEventListener('keyup', e => {
  if (e.code === activeKey) { activeKey = null; stopManual(); }
});

function estop() {
  if (confirm('确认急停并释放机械臂？')) { stopManual(); act('estop'); }
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const fb = document.getElementById('followBtn');
    fb.textContent = s.follow_enabled ? '暂停跟随' : '开启跟随';
    fb.className = s.follow_enabled ? 'warn' : 'on';
    document.getElementById('depthBtn').textContent = '前后伸展:' + (s.depth_enabled ? '开' : '关');
    document.getElementById('predBtn').textContent = '轨迹预测:' + (s.predict_enabled ? '开' : '关');
    document.getElementById('catchBtn').textContent = s.catch_armed ? '停止接球' : '开始接球';
    document.getElementById('graspBtn').textContent = s.grasp_active ? '停止夹取' : '夹取小球';
    document.getElementById('homeBtn').textContent = s.home_active ? '停止归零' : '归0位';
    const diameter = document.getElementById('ballDiameter');
    if (!diameter.value && s.ball_diameter_mm !== null && document.activeElement !== diameter) diameter.value = s.ball_diameter_mm;
    const pairs = [['max_vel', s.max_joint_vel_deg_s], ['kp_x', s.kp_x], ['kp_y', s.kp_y], ['s_min', s.s_min], ['min_r', s.min_radius_px]];
    for (const [id, v] of pairs) {
      if (document.activeElement.id !== id) document.getElementById(id).value = v;
      document.getElementById(id + '_v').textContent = v;
    }
    document.getElementById('status').textContent =
      `运行模式: ${s.mode} | 实机控制: ${s.real_arm ? '已启用(CAN)' : '仿真/安全空跑'}\n` +
      `机械臂状态: ${s.arm_phase} | 方向: yaw=${s.yaw_sign>0?'+':'-'} pitch=${s.pitch_sign>0?'+':'-'}\n` +
      `帧率: Cam ${s.camera_fps} / Det ${s.detect_fps} FPS | 延迟: ${s.total_latency_ms} ms\n` +
      `小球: ${s.ball ? `(${s.ball.u}, ${s.ball.v}) r=${s.ball.r}px conf=${s.ball.conf}` : ('未检出: ' + s.fail_reason)}\n` +
      `相机: ${s.camera_source} | 标定样本: ${s.calibration_samples}\n` +
      `夹爪指令: ${s.gripper_command} | SDK 开度: ${s.gripper_gap_mm == null ? '-' : s.gripper_gap_mm.toFixed(1) + ' mm'}\n` +
      `预测: ${s.prediction_status}\n` +
      `夹取与归零: ${s.grasp_status} | 俯视位: ${s.lookdown_saved ? '已保存' : '待设置'}\n` +
      `接球: ${s.catch_status}\n` +
      `六轴(°): ${s.joints_deg ? s.joints_deg.join(', ') : '-'}`;
  } catch (e) {}
}
setInterval(poll, 350);
poll();
</script>
</body>
</html>"""


class _WebFrameHub:
    """线程安全的最新 JPEG 帧分发器（用于 Web 实时调试画面）。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._seq = 0

    def publish(self, bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 1.5) -> tuple[int, Optional[bytes]]:
        with self._cond:
            self._cond.wait_for(lambda: self._jpeg is not None and self._seq != last_seq, timeout=timeout)
            if self._seq == last_seq:
                return last_seq, None
            return self._seq, self._jpeg


def _start_web_debug_server(
    port: int,
    hub: _WebFrameHub,
    on_pick: Any,
    on_action: Any,
    on_manual: Any,
    get_status: Any,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, WEB_DEBUG_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                body = json.dumps(get_status(), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, jpg = hub.wait_next(seq, timeout=1.5)
                        if jpg is None:
                            continue
                        hdr = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(hdr + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/pick":
                msg = on_pick(float(body.get("u_norm", 0.5)), float(body.get("v_norm", 0.5)))
                self._send(200, json.dumps({"message": msg}, ensure_ascii=False).encode("utf-8"), "application/json")
            elif self.path == "/api/action":
                msg = on_action(body)
                self._send(200, json.dumps({"message": msg}, ensure_ascii=False).encode("utf-8"), "application/json")
            elif self.path == "/api/manual":
                on_manual(
                    float(body.get("yaw", 0.0)),
                    float(body.get("pitch", 0.0)),
                    float(body.get("reach", 0.0)),
                    float(body.get("roll", 0.0)),
                    float(body.get("orbit_yaw", 0.0)),
                    float(body.get("orbit_pitch", 0.0)),
                )
                self._send(200, b'{"ok":true}', "application/json")
            else:
                self.send_error(404)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, name="web_debug_ui", daemon=True).start()
    return server


def run_realtime_pipeline(
    mode: str,
    cfg: dict[str, Any],
    source: Any,
    config_path: Path,
    enable_real_arm: bool = False,
    headless: bool = False,
    max_frames: int = 0,
    web_port: int = 0,
) -> SystemMetrics:
    """运行实时多线程视觉检测 / 视觉伺服跟随 / 三维定位 / 轨迹预测 / 动态接球管线。"""
    cam_cfg = cfg["camera"]
    K = np.asarray(cam_cfg["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cam_cfg["dist_coeffs"], dtype=np.float64)
    T_ec = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=np.float64)

    need_radius = mode in ("position", "predict", "catch", "grasp")
    ball_radius_mm = cfg.get("ball", {}).get("radius_mm")
    if need_radius and ball_radius_mm is None:
        print(f"\n[提示] 模式 `{mode}` 需要小球真实物理半径 (mm)，但当前 config.json 中尚未标定。")
        print("请先运行 `python main.py --mode calibrate-radius` 完成无尺子半径估算或手动输入。")
        print("当前将自动降级为仅显示二维检测结果（不伪造 3D 尺度）。\n")

    stream = CameraStream(source=source, width=cam_cfg["width"], height=cam_cfg["height"], fps=cam_cfg["fps"])
    if not stream.start():
        raise RuntimeError(stream.last_error)

    detector = BallDetector(cfg["detector"])
    localizer = MonocularBallLocalizer(K, dist, T_ec)
    servo = IBVSController(cfg["visual_servo"], K)
    predictor = BallTrajectoryPredictor(cfg["catcher"])
    visualizer = DebugVisualizer()
    metrics = SystemMetrics()

    use_robot = mode in ("follow", "position", "predict", "catch", "grasp") or web_port > 0 or enable_real_arm
    robot: Optional[RobotController] = None
    if use_robot:
        robot = RobotController(cfg["robot"], enable_real_arm=enable_real_arm)
        if not robot.connect():
            if mode == "grasp":
                stream.stop()
                error = robot.error_msg
                robot.close()
                raise RuntimeError(error)
            print(f"[警告] {robot.error_msg} -> 自动回退到离线仿真机械臂模型。")
            robot = RobotController(cfg["robot"], enable_real_arm=False)
            robot.connect()

    # 共享状态：解耦视觉检测线程与 50 Hz 机械臂控制线程
    shared_lock = threading.RLock()
    shared: dict[str, Any] = {
        "det": DetectionResult(detected=False, fail_reason="初始化中"),
        "pos_3d": None,
        "servo_out": None,
        "catch_plan": None,
        "catch_armed": False,
        "catch_status": "待命",
        "grasp_status": "待命",
        "gripper_request": None,
        "gripper_command": "未下发",
        "prediction_status": "等待小球",
        "reset_prediction": False,
        "follow_enabled": mode == "follow",
        "predict_enabled": mode in ("predict", "catch"),
        "paused": False,
        "drag_mode": False,
        "manual_cmd": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "manual_until": 0.0,
        "arm_phase": "ready",
        "img_size": (cam_cfg["width"], cam_cfg["height"]),
        "status_banner": f"RealArm={'ON' if (robot and robot.enable_real_arm) else 'OFF(Sim)'}",
    }
    stop_evt = threading.Event()
    catch_execution: Optional[CatchExecution] = None
    grasp_execution: Optional[GraspExecution] = None

    def standby() -> None:
        nonlocal grasp_execution
        if grasp_execution is not None:
            grasp_execution.close_log("手动中断或切换模式")
            shared["grasp_status"] = "已停止归零" if grasp_execution.home_only else "已停止夹取"
            grasp_execution = None
        shared["catch_armed"] = False
        shared["follow_enabled"] = False
        shared["catch_plan"] = None
        shared["reset_prediction"] = True
        shared["gripper_request"] = None
        shared["drag_mode"] = False
        shared["manual_cmd"] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        shared["manual_until"] = 0.0

    def gripper_task_blocker() -> Optional[str]:
        if robot is None or not robot.connected or robot.estopped:
            return "机械臂未连接或已急停"
        if not cfg["robot"].get("gripper", False):
            return "夹爪未启用"
        if ball_radius_mm is None or not np.isfinite(ball_radius_mm) or ball_radius_mm <= 0:
            return "请先保存已知球直径（mm）"
        if not cam_cfg.get("calibrated") or not cfg["hand_eye"].get("calibrated"):
            return "请完成腕部相机内参和手眼标定"
        if robot.enable_real_arm and not robot.kinematics.using_urdf:
            return "实机定位夹爪需要官方 URDF"
        if shared["img_size"] != (cam_cfg["width"], cam_cfg["height"]):
            return "当前取流分辨率与相机标定尺寸不同"
        if shared["paused"]:
            return "请先恢复画面"
        return None

    def toggle_grasp(*, home_only: bool = False) -> str:
        nonlocal grasp_execution
        if grasp_execution is not None:
            standby()
            return shared["grasp_status"]
        if home_only:
            blocker = "机械臂未连接或已急停" if robot is None or not robot.connected or robot.estopped else None
        else:
            blocker = gripper_task_blocker()
        if blocker:
            shared["grasp_status"] = blocker
            return blocker
        try:
            execution = GraspExecution(
                time.monotonic(),
                cfg,
                home_only=home_only,
                log_dir=config_path.parent / "grasp_logs",
            )
        except (TypeError, ValueError) as exc:
            shared["grasp_status"] = f"夹取配置无效：{exc}"
            return shared["grasp_status"]
        standby()
        shared["catch_status"] = "待命"
        shared["predict_enabled"] = False
        grasp_execution = execution
        shared["grasp_status"] = "准备归零" if home_only else "准备归零，完成后开始夹取"
        return shared["grasp_status"]

    def save_lookdown() -> str:
        if robot is None or not robot.connected or robot.estopped:
            return "机械臂未连接或已急停"
        if not cfg["hand_eye"].get("calibrated"):
            return "请先完成手眼标定，以便核对相机朝向"
        if robot.enable_real_arm and not robot.kinematics.using_urdf:
            return "保存实机俯视位需要官方 URDF"
        if shared["arm_phase"] != "paused" or grasp_execution is not None or shared["catch_armed"]:
            return "请先停止机械臂，待机械臂稳定后保存俯视位"
        feedback = robot.pose_buffer.latest()
        if feedback is None or time.monotonic() - feedback.timestamp > 0.12:
            return "机械臂反馈超时，请重试"
        try:
            check_lookdown_pose(robot, feedback.joints_rad, np.asarray(cfg["robot"]["grasp_offset_end_m"]), T_ec)
        except ValueError as exc:
            return str(exc)
        cfg["grasp"]["lookdown_joints_deg"] = np.rad2deg(feedback.joints_rad).tolist()
        save_config(cfg, config_path)
        shared["grasp_status"] = "已保存俯视位，下次归零后将前往该姿态"
        return shared["grasp_status"]

    # 独立机械臂 50 Hz 控制线程（防止视觉耗时阻塞控制周期）
    def control_loop() -> None:
        nonlocal catch_execution
        if robot is None:
            return
        hz = float(cfg["robot"].get("control_hz", 50.0))
        period = 1.0 / max(hz, 20.0)
        prev_t = time.monotonic()
        while not stop_evt.is_set():
            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now
            metrics.control_period_ms = dt * 1000.0
            metrics.comm_latency_ms = robot.comm_latency_ms

            with shared_lock:
                try:
                    if robot.estopped:
                        shared["arm_phase"] = "estop"
                    else:
                        control_step(now, dt)
                except Exception as exc:
                    was_grasping = grasp_execution is not None
                    standby()
                    catch_execution = None
                    status_key = "grasp_status" if was_grasping else "catch_status"
                    shared[status_key] = f"机械臂指令失败：{exc}"
                    shared["arm_phase"] = "fault"
                    try:
                        robot.hold_current_position()
                    except Exception:
                        pass

            remain = period - (time.monotonic() - now)
            if remain > 0.0:
                stop_evt.wait(remain)

    def control_step(now: float, dt: float) -> None:
        nonlocal catch_execution, grasp_execution
        if not shared["catch_armed"]:
            catch_execution = None
        gripper_request = shared["gripper_request"]
        if gripper_request is not None:
            shared["gripper_request"] = None
            if gripper_request:
                gap = float(cfg["catcher"]["gripper_max_opening_mm"])
                robot.set_gripper_gap_mm(gap)
                shared["gripper_command"] = f"张开至 {gap:g} mm"
            elif ball_radius_mm is not None:
                maximum, _, gap = ball_gripper_gaps_mm(cfg, 2.0 * ball_radius_mm)
                gap = min(gap, max(1.0, maximum - 5.0))
                robot.set_gripper_gap_mm(gap)
                shared["gripper_command"] = f"合拢至 {gap:g} mm"
            else:
                robot.set_gripper_open(False)
                shared["gripper_command"] = "合拢"

        previous = shared["arm_phase"]
        if shared["drag_mode"]:
            if not robot.step_gravity_compensation():
                shared["drag_mode"] = False
                robot.hold_current_position()
                shared["arm_phase"] = "paused"
            else:
                shared["arm_phase"] = "drag"
            return
        if previous == "drag":
            robot.hold_current_position()

        if now <= shared["manual_until"]:
            if previous != "manual":
                robot.hold_current_position()
            yaw, pitch, reach, roll, orbit_yaw, orbit_pitch = shared["manual_cmd"]
            servo_cfg = cfg["visual_servo"]
            command = robot.compute_manual_joint_vel_deg_s(
                yaw, pitch, reach, roll,
                max_speed_deg_s=float(servo_cfg["max_joint_vel_deg_s"]),
                yaw_sign=float(servo_cfg["yaw_sign"]), pitch_sign=float(servo_cfg["pitch_sign"]),
                base_yaw_share=float(servo_cfg["base_yaw_share"]),
                orbit_yaw=orbit_yaw,
                orbit_pitch=orbit_pitch,
            )
            robot.send_joint_velocity_deg_s(command, dt)
            shared["arm_phase"] = "manual"
            return

        det = shared["det"]
        if grasp_execution is not None:
            observation = shared["pos_3d"] if shared["img_size"] == (cam_cfg["width"], cam_cfg["height"]) else None
            shared["grasp_status"] = grasp_execution.step(robot, observation, now, dt)
            if grasp_execution.gripper_target_mm is not None:
                direction = "张开" if grasp_execution.gripper_open else "合拢"
                shared["gripper_command"] = f"{direction}至 {grasp_execution.gripper_target_mm:g} mm"
            if not grasp_execution.finished:
                shared["arm_phase"] = "homing" if grasp_execution.home_only else "grasping"
                return
            if previous not in ("grasping", "homing"):
                robot.hold_current_position()
            grasp_execution = None

        if shared["catch_armed"]:
            plan: Optional[CatchPlan] = shared["catch_plan"]
            if (plan is not None and plan.feasible and plan.catch_pos_base_m is not None
                    and plan.arrival_timestamp is not None and plan.arrival_timestamp > now
                    and now - det.timestamp <= 0.12):
                rotation = (catch_execution.rotation if catch_execution is not None
                            else robot.get_end_pose()[:3, :3].copy())
                if catch_execution is None or catch_execution.arrival - now > 0.10:
                    catch_execution = CatchExecution(plan.catch_pos_base_m, rotation, plan.arrival_timestamp, det.timestamp)
                elif np.linalg.norm(catch_execution.point - plan.catch_pos_base_m) <= float(cfg["catcher"]["grasp_tolerance_m"]):
                    catch_execution.observed_at = det.timestamp
            if catch_execution is not None:
                phase = catch_execution.step(robot, now, dt, cfg)
                shared["catch_status"] = {
                    "intercepting": "移动到预测接球点", "waiting_ball": "已到位，等待来球",
                    "closed": "已下发合爪指令", "missed": "未能及时到达接球点",
                    "unreachable": "夹爪目标无法到达", "stale": "末段球轨迹过期",
                }[phase]
                if phase in ("intercepting", "waiting_ball"):
                    shared["arm_phase"] = "catching"
                    return
                if phase == "closed":
                    shared["gripper_command"] = "合拢"
                standby()
                catch_execution = None

        if shared["follow_enabled"] and not shared["paused"]:
            pos_3d = shared["pos_3d"]
            q_rad = robot.get_joints_rad()
            servo_out = servo.compute(
                detected=det.detected and now - det.timestamp <= 0.12,
                u=det.u, v=det.v, radius_px=det.radius_px, image_size=shared["img_size"], dt=dt,
                current_joints_deg=np.rad2deg(q_rad),
                jacobian_pos=robot.kinematics.jacobian(q_rad) if robot.kinematics.using_urdf else None,
                T_base_camera=robot.get_end_pose() @ T_ec,
                estimated_depth_m=float(pos_3d.pos_camera_m[2]) if pos_3d is not None else None,
            )
            robot.send_joint_velocity_deg_s(servo_out.joint_vel_deg_s, dt)
            shared["servo_out"] = servo_out
            shared["arm_phase"] = "tracking"
            return

        if previous in ("manual", "tracking", "catching", "grasping", "homing"):
            robot.hold_current_position()
            servo.reset()
        shared["servo_out"] = None
        shared["arm_phase"] = "paused"

    ctrl_thread = threading.Thread(target=control_loop, name="robot_control", daemon=True)
    if robot is not None:
        ctrl_thread.start()

    win = f"Monocular Arm Catcher [{mode.upper()}]"
    latest_frame_ref: list[Optional[np.ndarray]] = [None]
    latest_packet = None
    calibration_samples: list[tuple[np.ndarray, Optional[np.ndarray], tuple[int, int]]] = []

    web_hub: Optional[_WebFrameHub] = None
    web_server: Optional[ThreadingHTTPServer] = None
    if web_port > 0:
        web_hub = _WebFrameHub()

        def _web_pick(u_norm: float, v_norm: float) -> str:
            fr = latest_frame_ref[0]
            if fr is None:
                return "尚未收到摄像头画面"
            h_f, w_f = fr.shape[:2]
            px = int(np.clip(u_norm * w_f, 0, w_f - 1))
            py = int(np.clip(v_norm * h_f, 0, h_f - 1))
            detector.sample_color_at(fr, px, py)
            txt = f"Picked ({px},{py}) HSV: {cfg['detector']['hsv_lower']}..{cfg['detector']['hsv_upper']}"
            with shared_lock:
                shared["status_banner"] = txt
            return txt

        def _web_action(body: dict[str, Any]) -> str:
            nonlocal ball_radius_mm, K, dist, T_ec
            act = str(body.get("action", ""))
            if act == "set_diameter":
                diameter = float(body.get("value", 0))
                if not 6.0 <= diameter <= 400.0:
                    return "请输入 6–400 mm 范围内的实际球直径"
                with shared_lock:
                    standby()
                    ball_radius_mm = diameter / 2.0
                    apply_radius_to_config(cfg, ball_radius_mm, None, "人工确认：由已知直径换算", 1)
                    save_config(cfg, config_path)
                return f"已保存直径 {diameter:g} mm（半径 {diameter / 2:g} mm）"
            if act in ("toggle_grasp", "toggle_home"):
                with shared_lock:
                    return toggle_grasp(home_only=act == "toggle_home")
            if act == "save_lookdown":
                with shared_lock:
                    return save_lookdown()
            if act in ("stop_motion", "toggle_catch", "gripper_open", "gripper_close"):
                with shared_lock:
                    if act == "toggle_catch" and not shared["catch_armed"]:
                        blocker = gripper_task_blocker()
                        if blocker:
                            shared["catch_status"] = blocker
                            return blocker
                        standby()
                        shared["predict_enabled"] = True
                        shared["gripper_request"] = True
                        shared["catch_armed"] = True
                        shared["catch_status"] = "准备开爪，等待有效来球"
                        return shared["catch_status"]
                    standby()
                    shared["catch_status"] = "已停止自动动作，可手动调整"
                    if act in ("gripper_open", "gripper_close"):
                        if robot is None or robot.estopped or not cfg["robot"].get("gripper"):
                            return "夹爪未启用或机械臂已急停"
                        shared["gripper_request"] = act == "gripper_open"
                        return "夹爪指令已排队"
                    return shared["catch_status"]
            if act == "calibration_clear":
                with shared_lock:
                    calibration_samples.clear()
                return "已清空标定样本"
            if act == "calibration_sample":
                with shared_lock:
                    if shared["arm_phase"] != "paused":
                        return "请先停止机械臂，待画面稳定后采样"
                    packet = latest_packet
                if packet is None or time.monotonic() - packet.timestamp > 0.3:
                    return "没有新鲜图像"
                found, corners = detect_chessboard(packet.frame)
                if not found or corners is None:
                    return "未识别到 9×6 内角点棋盘格"
                pose = robot.pose_buffer.query_pose(packet.timestamp) if robot is not None else None
                with shared_lock:
                    if len(calibration_samples) >= 40:
                        return "已采集 40 组，请先求解或清空"
                    if calibration_samples and np.mean(np.linalg.norm(corners - calibration_samples[-1][0], axis=-1)) < 4:
                        return "取景变化过小，请改变位置和角度"
                    calibration_samples.append((corners, pose.T_base_end.copy() if pose is not None else None,
                                                (packet.frame.shape[1], packet.frame.shape[0])))
                    return f"已采样 {len(calibration_samples)} 组"
            if act in ("calibrate_camera", "calibrate_hand_eye"):
                square_mm = float(body.get("square_mm", 25.0))
                if not 5 <= square_mm <= 100:
                    return "请输入已知的棋盘格边长，单位 mm"
                with shared_lock:
                    standby()
                    samples = list(calibration_samples)
                if len(samples) < 8 or len({sample[2] for sample in samples}) != 1:
                    return "请采集至少 8 组不同角度、相同分辨率的棋盘格画面"
                if act == "calibrate_camera":
                    result = calibrate_camera_from_corners([s[0] for s in samples], samples[0][2], square_size_mm=square_mm)
                    if (not result.success or not np.isfinite(result.camera_matrix).all()
                            or not np.isfinite(result.dist_coeffs).all() or result.reprojection_error_px > 1.5):
                        return "相机内参求解质量不足，请重新采样"
                    with shared_lock:
                        apply_camera_calibration_to_config(cfg, result)
                        cfg["hand_eye"]["calibrated"] = False
                        K = np.asarray(cam_cfg["camera_matrix"], dtype=float)
                        dist = np.asarray(cam_cfg["dist_coeffs"], dtype=float)
                        localizer.update_calibration(camera_matrix=K, dist_coeffs=dist)
                        servo.update_camera_matrix(K)
                        save_config(cfg, config_path)
                    return result.message
                if not cam_cfg.get("calibrated"):
                    return "请先求相机内参"
                if robot is None or not robot.enable_real_arm or not robot.kinematics.using_urdf:
                    return "手眼标定需要实机反馈和官方 URDF"
                pattern = np.zeros((54, 3), dtype=np.float32)
                pattern[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * (square_mm / 1000.0)
                tool_poses, board_poses = [], []
                for corners, tool_pose, _ in samples:
                    if tool_pose is None:
                        continue
                    ok, rvec, tvec = cv2.solvePnP(pattern, corners, K, dist)
                    if ok and float(tvec[2, 0]) > 0:
                        board_pose = np.eye(4)
                        board_pose[:3, :3] = cv2.Rodrigues(rvec)[0]
                        board_pose[:3, 3] = tvec[:, 0]
                        tool_poses.append(tool_pose)
                        board_poses.append(board_pose)
                result = solve_hand_eye_eye_in_hand(tool_poses, board_poses)
                if (not result.success or not np.isfinite(result.T_end_camera).all()
                        or not np.isfinite(result.position_std_m) or result.position_std_m > 0.020):
                    return "手眼求解质量不足，请固定棋盘并采集不同腕部位置和转角"
                with shared_lock:
                    apply_hand_eye_to_config(cfg, result)
                    T_ec = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=float)
                    localizer.update_calibration(T_end_camera=T_ec)
                    save_config(cfg, config_path)
                return result.message
            if act == "save":
                save_config(cfg, config_path)
                return f"已保存到 {config_path.name}"
            if act == "reset":
                detector.reset_tracker()
                with shared_lock:
                    standby()
                visualizer.clear_trail()
                return "已重置跟踪器并触发全图搜索"
            if act == "pause":
                with shared_lock:
                    standby()
                    shared["paused"] = not shared["paused"]
                    return "画面已暂停" if shared["paused"] else "画面已恢复"
            if act == "toggle_follow":
                with shared_lock:
                    follow = not shared["follow_enabled"]
                    standby()
                    shared["follow_enabled"] = follow
                    return "已开启自动跟随" if shared["follow_enabled"] else "已暂停跟随（可手动遥控机械臂）"
            if act == "toggle_depth":
                cfg["visual_servo"]["depth_enabled"] = not bool(cfg["visual_servo"].get("depth_enabled", False))
                return f"前后伸展: {'开' if cfg['visual_servo']['depth_enabled'] else '关'}"
            if act == "toggle_predict":
                with shared_lock:
                    enabled = not shared["predict_enabled"]
                    standby()
                    shared["predict_enabled"] = enabled
                    return f"轨迹预测: {'开' if shared['predict_enabled'] else '关'}"
            if act == "flip_yaw":
                cfg["visual_servo"]["yaw_sign"] = -float(cfg["visual_servo"].get("yaw_sign", -1.0))
                return f"Yaw 方向已翻转为 {cfg['visual_servo']['yaw_sign']:+.0f}"
            if act == "flip_pitch":
                cfg["visual_servo"]["pitch_sign"] = -float(cfg["visual_servo"].get("pitch_sign", 1.0))
                return f"Pitch 方向已翻转为 {cfg['visual_servo']['pitch_sign']:+.0f}"
            if act == "set_param":
                k = str(body.get("key", ""))
                v = float(body.get("value", 0.0))
                if k in ("max_joint_vel_deg_s", "kp_x", "kp_y"):
                    cfg["visual_servo"][k] = v
                    return f"{k} = {v}"
                if k == "s_min":
                    iv = int(np.clip(v, 40, 240))
                    cfg["detector"]["hsv_lower"][1] = iv
                    cfg["detector"]["hsv_lower_wrap"][1] = max(iv, cfg["detector"]["hsv_lower_wrap"][1])
                    return f"S_min = {iv}"
                if k == "min_radius_px":
                    cfg["detector"]["min_radius_px"] = float(np.clip(v, 6.0, 80.0))
                    return f"min_radius_px = {cfg['detector']['min_radius_px']:.0f} px"
            if act in ("toggle_drag", "set_drag"):
                if robot is None or robot.estopped:
                    return "机械臂未连接或已急停"
                with shared_lock:
                    target = (not shared["drag_mode"]) if act == "toggle_drag" else bool(body.get("enabled", False))
                    if target:
                        standby()
                        shared["drag_mode"] = True
                        shared["arm_phase"] = "drag"
                        return "已开启手动掰动（重力补偿中），摆好姿态后点击「锁定姿态」或直接按空格采样"
                    shared["drag_mode"] = False
                    robot.hold_current_position()
                    shared["arm_phase"] = "paused"
                    return "已锁定当前机械臂姿态"
            if act == "estop":
                with shared_lock:
                    standby()
                    if robot is not None:
                        robot.estop()
                return "已触发急停并释放机械臂"
            return "未知操作"

        def _web_manual(
            yaw: float,
            pitch: float,
            reach: float,
            roll: float,
            orbit_yaw: float = 0.0,
            orbit_pitch: float = 0.0,
        ) -> None:
            with shared_lock:
                if any(abs(v) > 1e-3 for v in (yaw, pitch, reach, roll, orbit_yaw, orbit_pitch)):
                    if shared["follow_enabled"] or shared["catch_armed"] or grasp_execution is not None or shared["drag_mode"]:
                        standby()
                        shared["catch_status"] = "已切换到手动调整"
                    shared["manual_cmd"] = (
                        max(-1.0, min(1.0, yaw)),
                        max(-1.0, min(1.0, pitch)),
                        max(-1.0, min(1.0, reach)),
                        max(-1.0, min(1.0, roll)),
                        max(-1.0, min(1.0, orbit_yaw)),
                        max(-1.0, min(1.0, orbit_pitch)),
                    )
                    shared["manual_until"] = time.monotonic() + 0.35
                else:
                    shared["manual_cmd"] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    shared["manual_until"] = 0.0

        def _web_status() -> dict[str, Any]:
            with shared_lock:
                det_s: DetectionResult = shared["det"]
                follow_on = shared["follow_enabled"]
                pred_on = shared["predict_enabled"]
                arm_phase = shared["arm_phase"]
                catch_armed = shared["catch_armed"]
                catch_status = shared["catch_status"]
                home_active = grasp_execution is not None and grasp_execution.home_only
                grasp_active = grasp_execution is not None and not home_active
                grasp_status = shared["grasp_status"]
                lookdown_saved = cfg["grasp"]["lookdown_joints_deg"] is not None
                prediction_status = shared["prediction_status"]
                gripper_command = shared["gripper_command"]
                drag_mode = shared["drag_mode"]
                sample_count = len(calibration_samples)
            joints = [round(float(x), 1) for x in robot.get_joints_deg()] if robot is not None else None
            gripper_gap_mm = robot.get_gripper_gap_mm() if robot is not None else None
            return {
                "mode": mode,
                "drag_mode": drag_mode,
                "camera_source": str(source),
                "ball_diameter_mm": 2 * ball_radius_mm if ball_radius_mm is not None else None,
                "catch_armed": catch_armed,
                "catch_status": catch_status,
                "grasp_active": grasp_active,
                "home_active": home_active,
                "grasp_status": grasp_status,
                "lookdown_saved": lookdown_saved,
                "prediction_status": prediction_status,
                "gripper_command": gripper_command,
                "gripper_gap_mm": gripper_gap_mm,
                "calibration_samples": sample_count,
                "real_arm": bool(robot is not None and robot.enable_real_arm),
                "arm_phase": arm_phase,
                "follow_enabled": follow_on,
                "predict_enabled": pred_on,
                "depth_enabled": bool(cfg["visual_servo"].get("depth_enabled", False)),
                "yaw_sign": float(cfg["visual_servo"].get("yaw_sign", -1.0)),
                "pitch_sign": float(cfg["visual_servo"].get("pitch_sign", 1.0)),
                "max_joint_vel_deg_s": float(cfg["visual_servo"].get("max_joint_vel_deg_s", 60.0)),
                "kp_x": float(cfg["visual_servo"].get("kp_x", 0.85)),
                "kp_y": float(cfg["visual_servo"].get("kp_y", 0.85)),
                "s_min": int(cfg["detector"]["hsv_lower"][1]),
                "min_radius_px": float(cfg["detector"].get("min_radius_px", 12.0)),
                "camera_fps": round(metrics.camera_fps, 1),
                "detect_fps": round(metrics.detect_fps, 1),
                "total_latency_ms": round(metrics.total_latency_ms, 1),
                "ball": (
                    {
                        "u": round(det_s.u, 1),
                        "v": round(det_s.v, 1),
                        "r": round(det_s.radius_px, 1),
                        "conf": round(det_s.confidence, 2),
                    }
                    if det_s.detected
                    else None
                ),
                "fail_reason": det_s.fail_reason,
                "joints_deg": joints,
            }

        web_server = _start_web_debug_server(web_port, web_hub, _web_pick, _web_action, _web_manual, _web_status)
        print(f"[实时调试台] 请在浏览器打开: http://127.0.0.1:{web_port} （局域网可用 http://<本机IP>:{web_port}）", flush=True)

    if not headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN and latest_frame_ref[0] is not None:
                h_f, w_f = latest_frame_ref[0].shape[:2]
                if 0 <= x < w_f and 0 <= y < h_f:
                    detector.sample_color_at(latest_frame_ref[0], x, y)
                    with shared_lock:
                        shared["status_banner"] = f"Picked HSV: {cfg['detector']['hsv_lower']}..{cfg['detector']['hsv_upper']}"

        cv2.setMouseCallback(win, on_mouse)

    last_frame_id = -1
    det_fps_cnt = 0
    det_fps_t0 = time.monotonic()

    try:
        while not stop_evt.is_set():
            pkt = stream.read_latest(last_frame_id, timeout=0.2)
            if pkt is None:
                if max_frames > 0 and metrics.total_frames >= max_frames:
                    break
                continue
            last_frame_id = pkt.frame_id
            frame = pkt.frame
            latest_frame_ref[0] = frame

            with shared_lock:
                latest_packet = pkt
                paused = shared["paused"]
                pred_on = shared["predict_enabled"]
                shared["img_size"] = (frame.shape[1], frame.shape[0])
                reset_prediction = shared["reset_prediction"]
                shared["reset_prediction"] = False
                radius_for_frame = ball_radius_mm
                calibrated = (cam_cfg.get("calibrated") and cfg["hand_eye"].get("calibrated")
                              and shared["img_size"] == (cam_cfg["width"], cam_cfg["height"]))
            if reset_prediction:
                predictor.reset()

            if not paused:
                det = detector.detect(frame, pkt.timestamp)
                metrics.total_frames += 1
                metrics.capture_latency_ms = pkt.capture_latency_ms
                metrics.detect_time_ms = det.process_time_ms
                metrics.camera_fps = stream.actual_fps
                metrics.total_latency_ms = metrics.capture_latency_ms + metrics.detect_time_ms + metrics.comm_latency_ms

                if det.detected:
                    metrics.detected_frames += 1
                    metrics.consecutive_lost = 0
                else:
                    metrics.consecutive_lost += 1
                    metrics.max_consecutive_lost = max(metrics.max_consecutive_lost, metrics.consecutive_lost)

                det_fps_cnt += 1
                now_fps = time.monotonic()
                if now_fps - det_fps_t0 >= 0.5:
                    metrics.detect_fps = det_fps_cnt / (now_fps - det_fps_t0)
                    det_fps_cnt = 0
                    det_fps_t0 = now_fps

                pos_3d = None
                catch_plan = None
                prediction_status = "已关闭" if not pred_on else "等待球进入画面"
                if pred_on and det.detected:
                    if radius_for_frame is None:
                        prediction_status = "二维预览 · 请填写球直径启用 3D"
                    elif not calibrated:
                        prediction_status = "二维预览 · 等待有效的相机内参与手眼标定"
                    else:
                        prediction_status = "二维预览 · 等待时间对齐的机械臂位姿"
                if det.detected and radius_for_frame is not None:
                    use_raw = det.raw_radius_px > 1.0
                    sample = robot.pose_buffer.query_pose(pkt.timestamp) if calibrated and robot is not None else None
                    fixed_z = cfg["grasp"].get("fixed_grasp_z_m") if mode == "grasp" else None
                    if fixed_z == "ball_radius":
                        plane_z = float(radius_for_frame) / 1000.0
                    elif fixed_z is not None:
                        plane_z = float(fixed_z)
                    else:
                        plane_z = None
                    pos_3d = localizer.localize_in_base(
                        det.raw_u if use_raw else det.u,
                        det.raw_v if use_raw else det.v,
                        det.raw_radius_px if use_raw else det.radius_px,
                        float(radius_for_frame),
                        pkt.timestamp,
                        T_base_end=sample.T_base_end if sample is not None else None,
                        plane_z_m=plane_z,
                    )
                    if pred_on and pos_3d is not None and pos_3d.pos_base_m is not None and robot is not None:
                        # 按图像时间获取的相机位姿先消去腕部自身运动，再拟合基座系抛体轨迹。
                        trajectory = predictor.update(
                            pos_3d.pos_base_m, pkt.timestamp,
                            T_base_camera=sample.T_base_end @ T_ec if sample is not None else None,
                            pos_camera_m=pos_3d.pos_camera_m,
                        )
                        tool_offset = robot.get_end_pose()[:3, :3] @ np.asarray(cfg["robot"]["grasp_offset_end_m"])
                        catch_plan = predictor.plan_catch(
                            lambda ball: robot.is_reachable(ball - tool_offset),
                            latency_override_sec=max(time.monotonic() - pkt.timestamp, 0.0)
                            + float(cfg["catcher"]["system_latency_sec"]),
                            fixed_plane_only=True,
                        )
                        prediction_status = f"3D · {trajectory.num_points} 帧 · {catch_plan.reason}"
                        if catch_plan.feasible:
                            prediction_status += f" · 球到达 {catch_plan.time_to_catch_sec:.2f} s"

                with shared_lock:
                    shared["det"] = det
                    shared["pos_3d"] = pos_3d
                    if not shared["reset_prediction"]:
                        shared["catch_plan"] = catch_plan
                        shared["prediction_status"] = prediction_status

            if not headless or web_hub is not None:
                with shared_lock:
                    det_show = shared["det"]
                    pos_show = shared["pos_3d"]
                    servo_show = shared["servo_out"]
                    plan_show = shared["catch_plan"]
                    follow_on = shared["follow_enabled"]
                    pred_on = shared["predict_enabled"]
                    paused_show = shared["paused"]
                    banner = shared["grasp_status"] if mode == "grasp" else shared["status_banner"]

                frame_pose = robot.pose_buffer.query_pose(pkt.timestamp) if robot is not None else None
                T_bc = frame_pose.T_base_end @ T_ec if frame_pose is not None else None
                panel = visualizer.render(
                    frame_bgr=frame,
                    det=det_show,
                    metrics=metrics,
                    mode_name=mode,
                    ball_radius_mm=ball_radius_mm,
                    pos_3d=pos_show,
                    servo_out=servo_show,
                    catch_plan=plan_show,
                    T_base_camera=T_bc,
                    K=K,
                    dist=dist,
                    follow_enabled=follow_on,
                    predict_enabled=pred_on,
                    paused=paused_show,
                    deadband_px=float(cfg["visual_servo"].get("deadband_px", 10.0)),
                    exclusion_zones_norm=cfg["detector"].get("exclusion_zones_norm"),
                    status_banner=banner,
                )
                if web_hub is not None:
                    web_hub.publish(panel)
                if not headless:
                    cv2.imshow(win, panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    elif key in (ord("s"), ord("S")):
                        save_config(cfg, config_path)
                        with shared_lock:
                            shared["status_banner"] = f"Saved -> {config_path.name}"
                    elif key in (ord("r"), ord("R")):
                        detector.reset_tracker()
                        predictor.reset()
                        visualizer.clear_trail()
                        with shared_lock:
                            if grasp_execution is not None:
                                standby()
                            shared["status_banner"] = "Tracker reset (Full-frame search)"
                    elif key in (ord("g"), ord("G")):
                        with shared_lock:
                            print(toggle_grasp(), flush=True)
                    elif key in (ord("v"), ord("V")) and mode == "grasp":
                        with shared_lock:
                            print(save_lookdown(), flush=True)
                    elif key in (ord("t"), ord("T")):
                        with shared_lock:
                            if grasp_execution is not None:
                                standby()
                            shared["follow_enabled"] = not shared["follow_enabled"]
                            shared["status_banner"] = f"Follow: {'ON' if shared['follow_enabled'] else 'OFF'}"
                    elif key in (ord("p"), ord("P")):
                        with shared_lock:
                            shared["predict_enabled"] = not shared["predict_enabled"]
                            shared["status_banner"] = f"Predict: {'ON' if shared['predict_enabled'] else 'OFF'}"
                    elif key == ord(" "):
                        with shared_lock:
                            if grasp_execution is not None:
                                standby()
                            shared["paused"] = not shared["paused"]
                    elif key in (ord("c"), ord("C")):
                        # 暂停当前窗口并重新标定半径
                        with shared_lock:
                            if grasp_execution is not None:
                                standby()
                        stream.stop()
                        cv2.destroyWindow(win)
                        new_r = run_radius_calibration_flow(cfg, source, config_path, enable_real_arm=enable_real_arm)
                        if new_r is not None:
                            ball_radius_mm = new_r
                        stream.start()
                        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

            if max_frames > 0 and metrics.total_frames >= max_frames:
                break
    finally:
        stop_evt.set()
        if web_server is not None:
            web_server.shutdown()
            web_server.server_close()
        if robot is not None:
            ctrl_thread.join(timeout=1.5)
            robot.close()
        stream.stop()
        if not headless:
            cv2.destroyAllWindows()

    return metrics


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="基于腕部单目相机的六自由度机械臂动态接球系统")
    p.add_argument(
        "--mode",
        choices=["menu", "detect", "calibrate-radius", "calibrate-camera", "follow", "position", "predict", "grasp", "catch", "simulation"],
        default="menu",
        help="运行模式（默认进入控制台交互菜单）",
    )
    p.add_argument("--source", default=None, help="摄像头编号（如 0）、设备路径或测试视频文件路径")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="配置文件路径（默认 config.json）")
    p.add_argument("--execute", action="store_true", help="显式启用 Lumos Touch 实机 CAN 运动（默认关闭，仅仿真/安全空跑）")
    p.add_argument("--headless", action="store_true", help="无窗口模式运行（适合命令行测试）")
    p.add_argument("--gui", action="store_true", help="在 simulation 模式下显示仿真可视化窗口")
    p.add_argument("--max-frames", type=int, default=0, help="最多处理帧数（0 表示持续运行）")
    p.add_argument("--web-port", type=int, default=0, help="可选：开启 Web 实时调试画面端口（例如 8771）")
    args = p.parse_args(argv)
    if args.mode == "grasp" and args.headless and not args.web_port:
        p.error("无窗口夹取模式需要 --web-port，以便在 Web 控制台开始或停止夹取")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    source = args.source if args.source is not None else cfg["camera"].get("source", RDK_WRIST_CAMERA)

    if args.mode == "simulation":
        run_full_simulation(show_gui=args.gui)
        return 0

    if args.mode == "menu":
        while True:
            sel = print_main_menu(cfg)
            if sel == "0":
                return 0
            elif sel == "1":
                run_radius_calibration_flow(cfg, source, args.config, enable_real_arm=args.execute)
            elif sel == "2":
                raw = input("请输入小球实际半径（单位 mm）：").strip()
                try:
                    val = float(raw)
                    if 3.0 <= val <= 200.0:
                        apply_radius_to_config(cfg, val, None, "方案C：人工手动输入", 1)
                        save_config(cfg, args.config)
                        print(f"已保存小球半径：{val:.2f} mm")
                    else:
                        print("半径超出合理范围（3 ~ 200 mm）。")
                except ValueError:
                    print("无效数字。")
            elif sel == "3":
                r_saved = cfg.get("ball", {}).get("radius_mm")
                if r_saved is None:
                    print("尚未保存任何小球半径，请先选择 [1] 或 [2]。")
                else:
                    print(f"已加载上次保存的半径：{r_saved:.2f} mm，进入三维定位与预测模式...")
                    run_realtime_pipeline("predict", cfg, source, args.config, args.execute, args.headless, args.max_frames)
            elif sel == "4":
                run_realtime_pipeline("follow", cfg, source, args.config, args.execute, args.headless, args.max_frames)
            elif sel == "5":
                run_camera_calibration_flow(cfg, source, args.config)
            elif sel == "6":
                run_realtime_pipeline("detect", cfg, source, args.config, False, args.headless, args.max_frames)
            elif sel == "7":
                run_full_simulation(show_gui=args.gui)
            elif sel == "8":
                if args.headless and not args.web_port:
                    print("无窗口夹取模式需要 --web-port。")
                    continue
                run_realtime_pipeline(
                    "grasp", cfg, source, args.config, args.execute, args.headless, args.max_frames, web_port=args.web_port,
                )
            else:
                print("无效选项，请输入 0~8。")
    elif args.mode == "calibrate-radius":
        run_radius_calibration_flow(cfg, source, args.config, enable_real_arm=args.execute)
        return 0
    elif args.mode == "calibrate-camera":
        run_camera_calibration_flow(cfg, source, args.config)
        return 0
    else:
        run_realtime_pipeline(
            args.mode, cfg, source, args.config, args.execute, args.headless, args.max_frames, web_port=args.web_port
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
