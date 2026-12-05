#!/usr/bin/env python3
"""Visual servoing 6-axis orange-ball tracker for D-Robotics RDK S100 + StarTouch arm.

Upgraded features:
  - Robust dual-band HSV + RGB orange feature detector with convex-hull repair
    (handles glare, shadows, white markings, hand occlusion, and frame edges).
  - Full 6-axis coordinated tracking:
      J1 (Base Yaw) + J5 (Wrist Yaw) for fast wide-range horizontal tracking
      J4 (Wrist Pitch) + J3 (Elbow Pitch) + J2 (Shoulder Pitch) for vertical & depth tracking
      J6 (Wrist Roll) gentle coordinated posture follow
  - 50 Hz high-responsiveness servo loop with velocity feedforward.
  - Built-in live Web UI (MJPEG stream + real-time sliders & direction flip & E-stop).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CAMERA = '/dev/v4l/by-id/usb-ZC_USB_Camera_200901010001-video-index0'
DEFAULT_SDK = Path.home() / 'startouch_sdk'
DEFAULT_PORT = 8770
FRAME_W = 640
FRAME_H = 480

# Conservative safe workspace limits (degrees) intersected with URDF bounds
SAFE_LIMITS_FALLBACK = [
    [-120.0, 120.0],  # joint1: Base Yaw
    [-5.0, 85.0],     # joint2: Shoulder Pitch (0=folded, + = lift/reach forward)
    [-115.0, -1.0],   # joint3: Elbow Pitch (0=folded, - = unfold/lift)
    [-78.0, 78.0],    # joint4: Wrist Pitch (+ = pitch down, - = pitch up)
    [-78.0, 78.0],    # joint5: Wrist Yaw (+ = left, - = right)
    [-45.0, 45.0],    # joint6: Wrist Roll
]


def load_safe_joint_limits(sdk_dir: Path) -> list[list[float]]:
    urdf = sdk_dir / 'src/config/FastTouchV2.SLDASM.urdf'
    if not urdf.exists():
        return [lim[:] for lim in SAFE_LIMITS_FALLBACK]
    root = ET.parse(urdf).getroot()
    limits = []
    for i in range(1, 7):
        lim = root.find(f"./joint[@name='joint{i}']/limit")
        lo = math.degrees(float(lim.get('lower')))
        hi = math.degrees(float(lim.get('upper')))
        safe_lo, safe_hi = SAFE_LIMITS_FALLBACK[i - 1]
        limits.append([max(lo + 2.0, safe_lo), min(hi - 2.0, safe_hi)])
    return limits


class TrackerConfig:
    """Thread-safe runtime parameters (editable live from the Web UI)."""

    def __init__(self, args: argparse.Namespace):
        self.lock = threading.Lock()
        self.tracking_enabled = not args.paused
        self.yaw_sign = -1.0 if not args.invert_yaw else 1.0
        self.pitch_sign = 1.0 if not args.invert_pitch else -1.0
        self.kp_yaw = float(args.kp_yaw)
        self.kp_pitch = float(args.kp_pitch)
        self.kp_depth = float(args.kp_depth)
        self.target_radius = float(args.target_radius)
        self.depth_enabled = not args.no_depth
        self.max_speed = float(args.max_speed)
        self.deadband = float(args.deadband)
        self.base_yaw_share = float(args.base_yaw_share)
        # HSV bounds (robust orange including bright glare & red-orange edge)
        self.h_min = int(args.h_min)
        self.h_max = int(args.h_max)
        self.s_min = int(args.s_min)
        self.v_min = int(args.v_min)
        self.min_radius = int(args.min_radius)
        self.estop = False
        # Manual joystick command (active when tracking is paused or user presses pad)
        self.manual_yaw = 0.0     # -1 left, +1 right (screen direction)
        self.manual_pitch = 0.0   # -1 up, +1 down (screen direction)
        self.manual_reach = 0.0   # +1 forward, -1 backward
        self.manual_roll = 0.0    # -1 ccw, +1 cw
        self.manual_until = 0.0

    def set_manual(self, yaw: float = 0.0, pitch: float = 0.0, reach: float = 0.0, roll: float = 0.0, ttl: float = 0.35) -> None:
        with self.lock:
            if any(abs(v) > 1e-3 for v in (yaw, pitch, reach, roll)):
                self.tracking_enabled = False
                self.manual_yaw = max(-1.0, min(1.0, float(yaw)))
                self.manual_pitch = max(-1.0, min(1.0, float(pitch)))
                self.manual_reach = max(-1.0, min(1.0, float(reach)))
                self.manual_roll = max(-1.0, min(1.0, float(roll)))
                self.manual_until = time.monotonic() + max(0.1, min(1.0, float(ttl)))
            else:
                self.manual_yaw = 0.0
                self.manual_pitch = 0.0
                self.manual_reach = 0.0
                self.manual_roll = 0.0
                self.manual_until = 0.0

    def get_manual(self, now: float) -> tuple[float, float, float, float]:
        with self.lock:
            if now > self.manual_until:
                return 0.0, 0.0, 0.0, 0.0
            return self.manual_yaw, self.manual_pitch, self.manual_reach, self.manual_roll

    def to_dict(self) -> dict:
        with self.lock:
            return {
                'tracking_enabled': self.tracking_enabled,
                'yaw_sign': self.yaw_sign,
                'pitch_sign': self.pitch_sign,
                'kp_yaw': self.kp_yaw,
                'kp_pitch': self.kp_pitch,
                'kp_depth': self.kp_depth,
                'target_radius': self.target_radius,
                'depth_enabled': self.depth_enabled,
                'max_speed': self.max_speed,
                'deadband': self.deadband,
                'base_yaw_share': self.base_yaw_share,
                'h_min': self.h_min,
                'h_max': self.h_max,
                's_min': self.s_min,
                'v_min': self.v_min,
                'min_radius': self.min_radius,
                'estop': self.estop,
            }

    def update(self, patch: dict) -> None:
        with self.lock:
            if 'tracking_enabled' in patch:
                self.tracking_enabled = bool(patch['tracking_enabled'])
            if 'depth_enabled' in patch:
                self.depth_enabled = bool(patch['depth_enabled'])
            if 'yaw_sign' in patch:
                self.yaw_sign = 1.0 if float(patch['yaw_sign']) >= 0 else -1.0
            if 'pitch_sign' in patch:
                self.pitch_sign = 1.0 if float(patch['pitch_sign']) >= 0 else -1.0
            if 'kp_yaw' in patch:
                self.kp_yaw = max(0.0, min(180.0, float(patch['kp_yaw'])))
            if 'kp_pitch' in patch:
                self.kp_pitch = max(0.0, min(180.0, float(patch['kp_pitch'])))
            if 'kp_depth' in patch:
                self.kp_depth = max(0.0, min(80.0, float(patch['kp_depth'])))
            if 'target_radius' in patch:
                self.target_radius = max(20.0, min(120.0, float(patch['target_radius'])))
            if 'max_speed' in patch:
                self.max_speed = max(5.0, min(140.0, float(patch['max_speed'])))
            if 'deadband' in patch:
                self.deadband = max(0.01, min(0.25, float(patch['deadband'])))
            if 'base_yaw_share' in patch:
                self.base_yaw_share = max(0.0, min(1.0, float(patch['base_yaw_share'])))
            if 'h_min' in patch:
                self.h_min = max(0, min(179, int(patch['h_min'])))
            if 'h_max' in patch:
                self.h_max = max(0, min(179, int(patch['h_max'])))
            if 's_min' in patch:
                self.s_min = max(20, min(255, int(patch['s_min'])))
            if 'v_min' in patch:
                self.v_min = max(20, min(255, int(patch['v_min'])))
            if 'estop' in patch and patch['estop']:
                self.estop = True
                self.tracking_enabled = False


class SharedState:
    def __init__(self, control_mode: bool, limits: list[list[float]]):
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.control_mode = control_mode
        self.limits = limits
        self.phase = 'starting' if control_mode else 'dry-run'
        self.error_msg = ''
        self.joints_deg: list[float] | None = None
        self.target_deg: list[float] | None = None
        self.ball: dict | None = None
        self.last_seen = 0.0
        self.fps = 0.0
        self.jpeg: bytes | None = None
        self.seq = 0

    def set_frame(self, jpeg_bytes: bytes) -> None:
        with self.frame_cond:
            self.jpeg = jpeg_bytes
            self.seq += 1
            self.frame_cond.notify_all()

    def get_frame(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self.frame_cond:
            self.frame_cond.wait_for(lambda: self.jpeg is not None and self.seq != last_seq, timeout=timeout)
            if self.seq == last_seq:
                return last_seq, None
            return self.seq, self.jpeg

    def snapshot(self, cfg: TrackerConfig) -> dict:
        with self.lock:
            age = (time.monotonic() - self.last_seen) if self.last_seen > 0 else None
            return {
                'control_mode': self.control_mode,
                'phase': self.phase,
                'error': self.error_msg,
                'joints_deg': [round(x, 2) for x in self.joints_deg] if self.joints_deg else None,
                'target_deg': [round(x, 2) for x in self.target_deg] if self.target_deg else None,
                'limits': [[round(a, 1), round(b, 1)] for a, b in self.limits],
                'ball': self.ball,
                'ball_age_sec': round(age, 2) if age is not None else None,
                'fps': round(self.fps, 1),
                'config': cfg.to_dict(),
            }


class OrangeBallDetector:
    """Robust orange-ball detector: dual-band HSV + RGB dominance + convex hull."""

    def __init__(self):
        self.prev_xy: tuple[float, float] | None = None
        self.smooth_xy: tuple[float, float] | None = None
        self.smooth_r: float | None = None
        self.lost_frames = 0
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    def detect(self, frame_bgr: np.ndarray, cfg: TrackerConfig) -> tuple[dict | None, np.ndarray]:
        c = cfg.to_dict()
        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Strict dual-band orange HSV (excludes warm-yellow walls, wood, skin)
        m1 = cv2.inRange(
            hsv,
            np.array([c['h_min'], c['s_min'], c['v_min']], dtype=np.uint8),
            np.array([c['h_max'], 255, 255], dtype=np.uint8),
        )
        m2 = cv2.inRange(
            hsv,
            np.array([173, max(130, c['s_min']), c['v_min']], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        mask_hsv = cv2.bitwise_or(m1, m2)

        # Must ALSO satisfy strong orange R-G and R-B dominance (bitwise AND)
        b_ch, g_ch, r_ch = cv2.split(blurred)
        r_i = r_ch.astype(np.int16)
        g_i = g_ch.astype(np.int16)
        b_i = b_ch.astype(np.int16)
        orange_dom = ((r_i > 110) & ((r_i - g_i) >= 48) & ((r_i - b_i) >= 85)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask_hsv, orange_dom)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame_bgr.shape[:2]
        candidates = []

        for cnt in contours:
            raw_area = cv2.contourArea(cnt)
            if raw_area < 220:
                continue
            # Convex hull repairs minor white logo / glare notches, while solidity rejects hollow/ribbon noise
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            perim = cv2.arcLength(hull, True)
            if perim <= 0 or hull_area < 220:
                continue
            solidity = raw_area / hull_area
            if solidity < 0.70:
                continue

            bx, by, bw, bh = cv2.boundingRect(hull)
            aspect = bw / max(float(bh), 1.0)
            if aspect < 0.60 or aspect > 1.65:
                continue

            (x, y), radius = cv2.minEnclosingCircle(hull)
            if radius < c['min_radius'] or radius > min(w, h) * 0.42:
                continue

            circle_area = math.pi * radius * radius
            fill_ratio = raw_area / max(circle_area, 1.0)
            circularity = 4.0 * math.pi * hull_area / (perim * perim)
            if circularity < 0.58 or fill_ratio < 0.52:
                continue

            # Measure orange purity inside bounding box
            roi_r = r_i[by:by + bh, bx:bx + bw]
            roi_b = b_i[by:by + bh, bx:bx + bw]
            roi_m = mask[by:by + bh, bx:bx + bw] > 0
            if not np.any(roi_m):
                continue
            orange_strength = float(np.mean(roi_r[roi_m] - roi_b[roi_m]))
            if orange_strength < 90.0:
                continue

            score = (raw_area ** 0.85) * (circularity ** 1.3) * fill_ratio * solidity * (orange_strength / 100.0)
            if self.prev_xy is not None:
                dist = math.hypot(x - self.prev_xy[0], y - self.prev_xy[1])
                score *= 1.0 + 1.5 * math.exp(-dist / 160.0)
            candidates.append((score, x, y, radius, circularity, fill_ratio))

        if not candidates:
            self.lost_frames += 1
            if self.lost_frames > 18:
                self.prev_xy = None
                self.smooth_xy = None
                self.smooth_r = None
            return None, mask

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, x, y, r, circ, fill = candidates[0]
        self.lost_frames = 0
        self.prev_xy = (x, y)

        # Snappy EMA filter (alpha=0.65 for fast tracking)
        alpha = 0.65
        if self.smooth_xy is None:
            self.smooth_xy = (x, y)
            self.smooth_r = r
        else:
            self.smooth_xy = (
                alpha * x + (1.0 - alpha) * self.smooth_xy[0],
                alpha * y + (1.0 - alpha) * self.smooth_xy[1],
            )
            self.smooth_r = alpha * r + (1.0 - alpha) * (self.smooth_r or r)

        sx, sy = self.smooth_xy
        sr = self.smooth_r
        ex = (sx - w / 2.0) / (w / 2.0)
        ey = (sy - h / 2.0) / (h / 2.0)
        return {
            'x': round(sx, 1),
            'y': round(sy, 1),
            'r': round(sr, 1),
            'ex': round(ex, 3),
            'ey': round(ey, 3),
            'circularity': round(circ, 2),
            'fill': round(fill, 2),
        }, mask


def draw_overlay(frame: np.ndarray, ball: dict | None, state: SharedState, cfg: TrackerConfig) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    c = cfg.to_dict()

    db_x = int(c['deadband'] * w / 2)
    db_y = int(c['deadband'] * h / 2)
    cv2.rectangle(out, (cx - db_x, cy - db_y), (cx + db_x, cy + db_y), (180, 180, 180), 1)
    cv2.line(out, (cx - 12, cy), (cx + 12, cy), (200, 200, 200), 1)
    cv2.line(out, (cx, cy - 12), (cx, cy + 12), (200, 200, 200), 1)

    if ball is not None:
        bx, by, br = int(ball['x']), int(ball['y']), int(ball['r'])
        cv2.circle(out, (bx, by), br, (0, 255, 0), 3)
        cv2.circle(out, (bx, by), 4, (0, 0, 255), -1)
        cv2.arrowedLine(out, (cx, cy), (bx, by), (0, 255, 255), 2, tipLength=0.15)
        label = f"BALL ex={ball['ex']:+.2f} ey={ball['ey']:+.2f} r={br}"
        cv2.putText(out, label, (max(8, bx - 75), max(22, by - br - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    with state.lock:
        phase = state.phase
        fps = state.fps
        joints = state.joints_deg

    status_color = (0, 255, 0) if (c['tracking_enabled'] and phase == 'tracking') else (0, 200, 255)
    mode_txt = f"{phase.upper()} | track={'ON' if c['tracking_enabled'] else 'PAUSED'} | {fps:.1f} FPS"
    cv2.putText(out, mode_txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    if joints is not None:
        jtxt = ' '.join(f"J{i+1}:{joints[i]:+.0f}" for i in range(6))
        cv2.putText(out, jtxt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return out


def camera_loop(device: str, state: SharedState, cfg: TrackerConfig, stop: threading.Event) -> None:
    detector = OrangeBallDetector()
    cap = None
    fps_count = 0
    fps_t0 = time.monotonic()

    try:
        while not stop.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
                if not cap.isOpened():
                    with state.lock:
                        state.error_msg = f'Cannot open camera {device}'
                    stop.wait(1.0)
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                cap = None
                stop.wait(0.2)
                continue

            ball, _ = detector.detect(frame, cfg)
            now = time.monotonic()
            fps_count += 1
            if now - fps_t0 >= 1.0:
                fps = fps_count / (now - fps_t0)
                fps_count = 0
                fps_t0 = now
                with state.lock:
                    state.fps = fps

            with state.lock:
                state.ball = ball
                if ball is not None:
                    state.last_seen = now

            vis = draw_overlay(frame, ball, state, cfg)
            ok, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                state.set_frame(buf.tobytes())
    finally:
        if cap is not None:
            cap.release()


def apply_deadband(val: float, deadband: float) -> float:
    if abs(val) <= deadband:
        return 0.0
    return math.copysign((abs(val) - deadband) / max(1e-6, 1.0 - deadband), val)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def arm_control_loop(
    sdk_dir: Path,
    go_home: bool,
    state: SharedState,
    cfg: TrackerConfig,
    stop: threading.Event,
) -> None:
    os.chdir(sdk_dir)
    sys.path[:0] = [str(sdk_dir), str(sdk_dir / 'interface_py')]
    from hold_zero import read_motor_positions
    from startouchclass import SingleArm

    try:
        initial_rad = read_motor_positions()
    except Exception as exc:
        with state.lock:
            state.phase = 'error'
            state.error_msg = f'CAN precheck failed: {exc}'
        stop.set()
        return

    initial_deg = np.rad2deg(initial_rad).tolist()
    urdf = ET.parse(sdk_dir / 'src/config/FastTouchV2.SLDASM.urdf')
    for i in range(6):
        lim = urdf.find(f"./joint[@name='joint{i + 1}']/limit")
        lo = math.degrees(float(lim.get('lower')))
        hi = math.degrees(float(lim.get('upper')))
        if not math.isfinite(initial_deg[i]) or not (lo - 2.0 <= initial_deg[i] <= hi + 2.0):
            with state.lock:
                state.phase = 'error'
                state.error_msg = f'Joint {i + 1} out of URDF bounds at startup: {initial_deg[i]:.1f} deg'
            stop.set()
            return

    arm = SingleArm(can_interface_='can0', gripper=False, enable_fd_=False)
    rx_path = Path('/sys/class/net/can0/statistics/rx_packets')

    def read_feedback_deg() -> list[float]:
        q = np.asarray(arm.get_joint_positions(), dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise RuntimeError('Invalid SDK joint feedback')
        return np.rad2deg(q).tolist()

    try:
        if stop.wait(0.7):
            return
        q = read_feedback_deg()
        if max(abs(a - b) for a, b in zip(q, initial_deg)) > 15.0:
            raise RuntimeError(f'Encoder mismatch after enable: fb={q}, pre={initial_deg}')

        if go_home:
            with state.lock:
                state.phase = 'homing'
            arm.set_joint_waypoints([[0.0] * 6], time_sec=8.0)
            if stop.wait(0.6):
                return
            q = read_feedback_deg()
            target = [0.0] * 6
        else:
            target = list(q)

        with state.lock:
            state.joints_deg = list(q)
            state.target_deg = list(target)
            state.phase = 'tracking'

        last_rx = int(rx_path.read_text())
        last_rx_change = time.monotonic()
        prev_t = last_rx_change
        vel_deg = [0.0] * 6
        last_ball = None

        while not stop.is_set():
            now = time.monotonic()
            dt = min(0.06, max(0.005, now - prev_t))
            prev_t = now

            q = read_feedback_deg()
            rx_packets = int(rx_path.read_text())
            if rx_packets != last_rx:
                last_rx_change = now
            if now - last_rx_change > 1.5:
                raise RuntimeError('CAN receive heartbeat stopped')
            if max(abs(a - b) for a, b in zip(q, target)) > 18.0:
                raise RuntimeError('Joint tracking error exceeded 18 deg safety limit')
            last_rx = rx_packets

            c = cfg.to_dict()
            if c['estop']:
                with state.lock:
                    state.phase = 'estop'
                break

            with state.lock:
                ball = state.ball
                ball_age = now - state.last_seen if state.last_seen > 0 else 999.0

            if ball is not None:
                last_ball = ball

            des_vel = [0.0] * 6
            m_yaw, m_pitch, m_reach, m_roll = cfg.get_manual(now)
            manual_active = (not c['tracking_enabled']) and any(
                abs(v) > 1e-3 for v in (m_yaw, m_pitch, m_reach, m_roll)
            )
            if manual_active:
                max_spd = c['max_speed']
                man_spd = max_spd * 0.7
                v_yaw = clamp(c['yaw_sign'] * man_spd * m_yaw, -max_spd, max_spd)
                v_pitch = clamp(c['pitch_sign'] * man_spd * m_pitch, -max_spd, max_spd)
                v_reach = clamp(man_spd * 0.65 * m_reach, -max_spd * 0.65, max_spd * 0.65)
                v_roll = clamp(man_spd * 0.65 * m_roll, -max_spd * 0.65, max_spd * 0.65)

                share1 = c['base_yaw_share']
                share5 = 1.0 - share1
                v1 = v_yaw * share1
                v5 = v_yaw * share5
                lo5, hi5 = state.limits[4]
                if (target[4] <= lo5 + 1.0 and v5 < 0) or (target[4] >= hi5 - 1.0 and v5 > 0):
                    v1 = v_yaw
                    v5 = 0.0

                v4 = v_pitch * 0.58 - v_reach * 0.20
                v3 = v_pitch * 0.28 - v_reach * 0.55
                v2 = -v_pitch * 0.22 + v_reach * 0.75
                des_vel = [
                    clamp(v1, -max_spd, max_spd),
                    clamp(v2, -max_spd * 0.75, max_spd * 0.75),
                    clamp(v3, -max_spd * 0.85, max_spd * 0.85),
                    clamp(v4, -max_spd, max_spd),
                    clamp(v5, -max_spd, max_spd),
                    clamp(v_roll, -max_spd * 0.65, max_spd * 0.65),
                ]
            elif c['tracking_enabled'] and last_ball is not None and ball_age < 0.45:
                # Decay velocity smoothly if ball briefly occluded for a few frames
                decay = 1.0 if ball_age < 0.12 else max(0.0, 1.0 - (ball_age - 0.12) / 0.33)
                ex = apply_deadband(last_ball['ex'], c['deadband']) * decay
                ey = apply_deadband(last_ball['ey'], c['deadband']) * decay
                max_spd = c['max_speed']

                # 1) Horizontal tracking: J1 (base yaw) + J5 (wrist yaw)
                # Plus gentle recentering of J5 onto J1 so wrist doesn't stay twisted
                v_yaw = clamp(c['yaw_sign'] * c['kp_yaw'] * ex, -max_spd, max_spd)
                share1 = c['base_yaw_share']
                share5 = 1.0 - share1
                recenter_v = clamp(target[4] * 0.45, -max_spd * 0.3, max_spd * 0.3) if abs(target[4]) > 15.0 else 0.0
                v1 = v_yaw * share1 + recenter_v
                v5 = v_yaw * share5 - recenter_v * 0.7

                # Overflow remaining yaw to J1 if J5 hits soft limit
                lo5, hi5 = state.limits[4]
                if (target[4] <= lo5 + 1.0 and v5 < 0) or (target[4] >= hi5 - 1.0 and v5 > 0):
                    v1 = v_yaw
                    v5 = 0.0

                # 2) Vertical tracking: J4 (wrist pitch) + J3 (elbow pitch) + J2 (shoulder pitch)
                # pitch_sign * ey > 0 means pitch DOWN (J4+, J3+, J2-)
                # pitch_sign * ey < 0 means pitch UP   (J4-, J3-, J2+)
                v_pitch = clamp(c['pitch_sign'] * c['kp_pitch'] * ey, -max_spd, max_spd)
                v4 = v_pitch * 0.58
                v3 = v_pitch * 0.28
                v2 = -v_pitch * 0.22

                # 3) Depth / reach tracking via apparent ball radius r
                if c['depth_enabled']:
                    r_err = (c['target_radius'] - last_ball['r']) / max(c['target_radius'], 20.0)
                    # >0: ball too small/far -> reach forward (J2+, J3-)
                    # <0: ball too big/close -> pull back (J2-, J3+)
                    r_eff = apply_deadband(r_err, 0.20) * decay
                    v_reach = clamp(c['kp_depth'] * r_eff, -max_spd * 0.55, max_spd * 0.55)
                    v2 += v_reach * 0.75
                    v3 -= v_reach * 0.55
                    # Compensate wrist pitch slightly when extending/retracting
                    v4 -= v_reach * 0.20

                # 4) Gentle J6 (wrist roll) coordinated posture follow
                j6_goal = clamp(-0.22 * target[4], state.limits[5][0], state.limits[5][1])
                v6 = clamp((j6_goal - target[5]) * 2.0, -max_spd * 0.4, max_spd * 0.4)

                des_vel = [
                    clamp(v1, -max_spd, max_spd),
                    clamp(v2, -max_spd * 0.75, max_spd * 0.75),
                    clamp(v3, -max_spd * 0.85, max_spd * 0.85),
                    clamp(v4, -max_spd, max_spd),
                    clamp(v5, -max_spd, max_spd),
                    clamp(v6, -max_spd * 0.5, max_spd * 0.5),
                ]

            # Smooth velocity command; if already outside soft limit at startup, allow moving back inward without jumping
            for i in range(6):
                vel_deg[i] = 0.55 * des_vel[i] + 0.45 * vel_deg[i]
                lo, hi = state.limits[i]
                cand = target[i] + vel_deg[i] * dt
                if target[i] < lo:
                    next_pos = max(target[i], min(hi, cand))
                elif target[i] > hi:
                    next_pos = min(target[i], max(lo, cand))
                else:
                    next_pos = clamp(cand, lo, hi)
                if next_pos == target[i]:
                    vel_deg[i] = 0.0
                target[i] = next_pos

            arm.set_joint_raw(
                [math.radians(a) for a in target],
                [math.radians(v) for v in vel_deg],
            )
            with state.lock:
                state.joints_deg = list(q)
                state.target_deg = list(target)
                state.phase = 'tracking' if c['tracking_enabled'] else ('manual' if manual_active else 'paused')

            stop.wait(0.02)
    except Exception as exc:
        with state.lock:
            state.phase = 'error'
            state.error_msg = str(exc)
        print(f'[ERROR] {exc}', file=sys.stderr, flush=True)
        stop.set()
    finally:
        with state.lock:
            if state.phase not in ('error', 'estop'):
                state.phase = 'offline'
        arm.cleanup()


WEB_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RDK S100 六轴橙球视觉跟随</title>
<style>
  body { margin:0; font-family:system-ui,sans-serif; background:#111827; color:#e5e7eb; }
  .wrap { max-width:1040px; margin:16px auto; padding:0 14px; display:grid; grid-template-columns:1.5fr 1fr; gap:14px; }
  @media (max-width:820px){ .wrap{ grid-template-columns:1fr; } }
  .card { background:#1f2937; border-radius:12px; padding:14px; box-shadow:0 4px 16px rgba(0,0,0,.35); }
  h2 { margin:0 0 10px; font-size:16px; color:#f9fafb; }
  img { width:100%; border-radius:8px; background:#000; display:block; }
  .row { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:7px 0; font-size:13px; }
  input[type=range] { flex:1; }
  button { border:0; border-radius:8px; padding:8px 11px; font-weight:600; cursor:pointer; color:#fff; }
  .btn-on { background:#10b981; }
  .btn-pause { background:#f59e0b; }
  .btn-stop { background:#ef4444; width:100%; margin-top:8px; }
  .btn-dir { background:#3b82f6; font-size:12px; padding:6px 9px; }
  .pad { display:grid; grid-template-columns:repeat(3, 1fr); gap:6px; margin:8px 0; user-select:none; }
  .pad button { background:#374151; padding:10px 6px; font-size:13px; touch-action:none; }
  .pad button:hover { background:#4b5563; }
  .pad button:active, .pad button.active { background:#2563eb; }
  .pad .pad-sub { background:#1e3a8a; font-size:12px; }
  .hint { font-size:11px; color:#9ca3af; margin:2px 0 6px; }
  .mono { font-family:ui-monospace,monospace; font-size:12px; background:#111827; padding:8px; border-radius:8px; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h2>腕部摄像头实时画面（六轴联动追踪）</h2>
    <img src="/stream.mjpg" alt="camera stream">
  </div>
  <div class="card">
    <h2>视觉跟随控制</h2>
    <div class="row">
      <button id="toggleBtn" class="btn-on" onclick="toggleTrack()">暂停跟随</button>
      <button id="depthBtn" class="btn-dir" onclick="toggleDepth()">前后伸展:开</button>
    </div>
    <div class="row">
      <button class="btn-dir" onclick="flip('yaw_sign')">翻转左右(Yaw)</button>
      <button class="btn-dir" onclick="flip('pitch_sign')">翻转上下(Pitch)</button>
    </div>
    <h2 style="margin-top:10px">手动方向遥控（按住移动，松开即停）</h2>
    <div class="hint">点击任意方向会自动暂停跟随；也支持键盘：方向键 / W S 前后 / Q E 滚转 / 空格切换跟随</div>
    <div class="pad">
      <button class="pad-sub" data-cmd='{"roll":-1}'>↺ 左滚(Q)</button>
      <button data-cmd='{"pitch":-1}'>↑ 上仰</button>
      <button class="pad-sub" data-cmd='{"roll":1}'>↻ 右滚(E)</button>
      <button data-cmd='{"yaw":-1}'>← 左转</button>
      <button style="background:#4b5563" onclick="stopManual()">■ 停止</button>
      <button data-cmd='{"yaw":1}'>→ 右转</button>
      <button class="pad-sub" data-cmd='{"reach":1}'>▲ 前伸(W)</button>
      <button data-cmd='{"pitch":1}'>↓ 下俯</button>
      <button class="pad-sub" data-cmd='{"reach":-1}'>▼ 后缩(S)</button>
    </div>
    <div class="row"><span>最大速度 (°/s)</span><input id="max_speed" type="range" min="10" max="140" step="5" onchange="setNum('max_speed',this.value)"><span id="max_speed_v"></span></div>
    <div class="row"><span>左右增益 Kp</span><input id="kp_yaw" type="range" min="10" max="160" step="5" onchange="setNum('kp_yaw',this.value)"><span id="kp_yaw_v"></span></div>
    <div class="row"><span>上下增益 Kp</span><input id="kp_pitch" type="range" min="10" max="160" step="5" onchange="setNum('kp_pitch',this.value)"><span id="kp_pitch_v"></span></div>
    <div class="row"><span>前后缩放 Kp</span><input id="kp_depth" type="range" min="0" max="70" step="5" onchange="setNum('kp_depth',this.value)"><span id="kp_depth_v"></span></div>
    <div class="row"><span>饱和度下限 S</span><input id="s_min" type="range" min="40" max="200" step="5" onchange="setNum('s_min',this.value)"><span id="s_min_v"></span></div>
    <button class="btn-stop" onclick="estop()">急停并释放机械臂</button>
    <h2 style="margin-top:12px">实时状态</h2>
    <div id="status" class="mono">加载中...</div>
  </div>
</div>
<script>
let lastCfg = {};
let manualTimer = null;
let manualCmd = null;

async function postCfg(obj){
  await fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj)});
  poll();
}
async function sendManual(cmd){
  try{
    await fetch('/api/manual',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cmd)});
  }catch(e){}
}
function startManual(cmd, btn){
  stopManual();
  manualCmd = cmd;
  if(btn) btn.classList.add('active');
  sendManual(cmd);
  manualTimer = setInterval(()=>sendManual(manualCmd), 110);
}
function stopManual(){
  if(manualTimer){ clearInterval(manualTimer); manualTimer = null; }
  if(manualCmd){ manualCmd = null; sendManual({yaw:0,pitch:0,reach:0,roll:0}); }
  document.querySelectorAll('.pad button.active').forEach(b=>b.classList.remove('active'));
}
document.querySelectorAll('.pad button[data-cmd]').forEach(btn=>{
  const cmd = JSON.parse(btn.dataset.cmd);
  btn.addEventListener('pointerdown', e=>{ e.preventDefault(); btn.setPointerCapture(e.pointerId); startManual(cmd, btn); });
  btn.addEventListener('pointerup', ()=>stopManual());
  btn.addEventListener('pointercancel', ()=>stopManual());
});
window.addEventListener('blur', stopManual);

const keyMap = {
  ArrowUp:{pitch:-1}, ArrowDown:{pitch:1}, ArrowLeft:{yaw:-1}, ArrowRight:{yaw:1},
  KeyW:{reach:1}, KeyS:{reach:-1}, KeyQ:{roll:-1}, KeyE:{roll:1}
};
let activeKey = null;
window.addEventListener('keydown', e=>{
  if(e.target && ['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  if(e.code === 'Space'){ e.preventDefault(); toggleTrack(); return; }
  if(keyMap[e.code] && activeKey !== e.code){
    e.preventDefault();
    activeKey = e.code;
    startManual(keyMap[e.code], null);
  }
});
window.addEventListener('keyup', e=>{
  if(e.code === activeKey){ activeKey = null; stopManual(); }
});

function toggleTrack(){ stopManual(); postCfg({tracking_enabled: !lastCfg.tracking_enabled}); }
function toggleDepth(){ postCfg({depth_enabled: !lastCfg.depth_enabled}); }
function flip(k){ postCfg({[k]: -(lastCfg[k] || 1)}); }
function setNum(k,v){ postCfg({[k]: Number(v)}); }
function estop(){ if(confirm('确认急停并卸力？')) postCfg({estop:true}); }
async function poll(){
  try{
    const r = await fetch('/api/status');
    const s = await r.json();
    lastCfg = s.config || {};
    const btn = document.getElementById('toggleBtn');
    btn.textContent = lastCfg.tracking_enabled ? '暂停跟随' : '恢复跟随';
    btn.className = lastCfg.tracking_enabled ? 'btn-pause' : 'btn-on';
    document.getElementById('depthBtn').textContent = lastCfg.depth_enabled ? '前后伸展:开' : '前后伸展:关';
    for(const k of ['max_speed','kp_yaw','kp_pitch','kp_depth','s_min']){
      if(document.activeElement.id !== k) document.getElementById(k).value = lastCfg[k];
      document.getElementById(k+'_v').textContent = lastCfg[k];
    }
    document.getElementById('status').textContent =
      `模式: ${s.control_mode ? '实机控制(六轴)' : '纯视觉预览(dry-run)'}\n`+
      `状态: ${s.phase}${s.error ? ' ('+s.error+')' : ''}\n`+
      `帧率: ${s.fps} FPS\n`+
      `方向: yaw=${lastCfg.yaw_sign>0?'+':'-'} pitch=${lastCfg.pitch_sign>0?'+':'-'}\n`+
      `橙球: ${s.ball ? `(${s.ball.x}, ${s.ball.y}) r=${s.ball.r} ex=${s.ball.ex} ey=${s.ball.ey}` : '未检测到'}\n`+
      `六轴(°): ${s.joints_deg ? s.joints_deg.join(', ') : '-'}`;
  }catch(e){}
}
setInterval(poll, 350);
poll();
</script>
</body>
</html>
"""


def make_handler(state: SharedState, cfg: TrackerConfig):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, data: bytes, ctype: str):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                self._send(200, WEB_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            elif self.path == '/api/status':
                body = json.dumps(state.snapshot(cfg), ensure_ascii=False).encode('utf-8')
                self._send(200, body, 'application/json; charset=utf-8')
            elif self.path == '/frame.jpg':
                _, jpg = state.get_frame(-1, timeout=2.0)
                if jpg:
                    self._send(200, jpg, 'image/jpeg')
                else:
                    self.send_error(503)
            elif self.path == '/stream.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, jpg = state.get_frame(seq, timeout=2.0)
                        if jpg is None:
                            continue
                        header = (
                            b'--frame\r\n'
                            b'Content-Type: image/jpeg\r\n'
                            + f'Content-Length: {len(jpg)}\r\n\r\n'.encode('ascii')
                        )
                        self.wfile.write(header + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in ('/api/config', '/api/manual'):
                self.send_error(404)
                return
            length = int(self.headers.get('Content-Length', '0'))
            if not 1 <= length <= 2048:
                self.send_error(400)
                return
            try:
                patch = json.loads(self.rfile.read(length))
                if self.path == '/api/manual':
                    cfg.set_manual(
                        yaw=patch.get('yaw', 0.0),
                        pitch=patch.get('pitch', 0.0),
                        reach=patch.get('reach', 0.0),
                        roll=patch.get('roll', 0.0),
                    )
                else:
                    cfg.update(patch)
            except Exception as exc:
                self._send(400, json.dumps({'error': str(exc)}).encode('utf-8'), 'application/json')
                return
            body = json.dumps(state.snapshot(cfg), ensure_ascii=False).encode('utf-8')
            self._send(200, body, 'application/json; charset=utf-8')

        def log_message(self, fmt, *args):
            return

    return Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='RDK S100 6-axis orange-ball visual servoing tracker')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--control', action='store_true', help='Enable real StarTouch arm motion via can0')
    mode.add_argument('--dry-run', action='store_true', help='Vision + Web UI only, no arm motion (default)')
    p.add_argument('--home', action='store_true', help='Move arm slowly to zero pose (8s) before tracking')
    p.add_argument('--paused', action='store_true', help='Start with tracking paused (enable in Web UI)')
    p.add_argument('--camera', default=DEFAULT_CAMERA, help='V4L2 camera device path')
    p.add_argument('--sdk', type=Path, default=DEFAULT_SDK, help='Path to startouch_sdk')
    p.add_argument('--port', type=int, default=DEFAULT_PORT, help='Web UI / MJPEG port')
    p.add_argument('--kp-yaw', type=float, default=90.0, help='Yaw proportional gain (deg/s at full offset)')
    p.add_argument('--kp-pitch', type=float, default=80.0, help='Pitch proportional gain (deg/s at full offset)')
    p.add_argument('--kp-depth', type=float, default=35.0, help='Depth reach gain (deg/s)')
    p.add_argument('--target-radius', type=float, default=55.0, help='Target apparent ball radius in pixels')
    p.add_argument('--no-depth', action='store_true', help='Disable J2/J3 depth reach tracking')
    p.add_argument('--max-speed', type=float, default=75.0, help='Max joint angular speed (deg/s)')
    p.add_argument('--deadband', type=float, default=0.035, help='Normalized center deadband')
    p.add_argument('--base-yaw-share', type=float, default=0.45, help='Share of yaw sent to joint1 vs joint5')
    p.add_argument('--invert-yaw', action='store_true', help='Invert horizontal tracking direction')
    p.add_argument('--invert-pitch', action='store_true', help='Invert vertical tracking direction')
    p.add_argument('--h-min', type=int, default=2)
    p.add_argument('--h-max', type=int, default=17)
    p.add_argument('--s-min', type=int, default=120)
    p.add_argument('--v-min', type=int, default=70)
    p.add_argument('--min-radius', type=int, default=9)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    control_mode = bool(args.control)
    limits = load_safe_joint_limits(args.sdk)
    cfg = TrackerConfig(args)
    state = SharedState(control_mode, limits)
    stop = threading.Event()

    def _sig(*_):
        stop.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    cam_thread = threading.Thread(target=camera_loop, args=(args.camera, state, cfg, stop), daemon=True)
    cam_thread.start()

    server = ThreadingHTTPServer(('0.0.0.0', args.port), make_handler(state, cfg))
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()

    print(f'[ball_tracker] Web UI: http://0.0.0.0:{args.port} (mode={"CONTROL" if control_mode else "DRY-RUN"})', flush=True)

    try:
        if control_mode:
            arm_control_loop(args.sdk.resolve(), args.home, state, cfg, stop)
        else:
            while not stop.is_set():
                stop.wait(0.5)
    finally:
        stop.set()
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
