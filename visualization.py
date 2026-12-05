"""可视化调试界面模块：基于 OpenCV 实时绘制检测状态、HSV 掩膜、误差向量、3D 坐标、轨迹预测与延迟统计。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from ball_detector import DetectionResult
from coordinate_transform import Ball3DPosition
from trajectory_predictor import CatchPlan
from visual_servo import ServoOutput


@dataclass
class SystemMetrics:
    """实时性能与延迟统计。"""

    camera_fps: float = 0.0
    detect_fps: float = 0.0
    capture_latency_ms: float = 0.0
    detect_time_ms: float = 0.0
    comm_latency_ms: float = 0.0
    control_period_ms: float = 0.0
    total_latency_ms: float = 0.0
    total_frames: int = 0
    detected_frames: int = 0
    consecutive_lost: int = 0
    max_consecutive_lost: int = 0


def project_3d_points_to_image(
    points_base_m: Sequence[np.ndarray],
    T_base_camera: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> list[tuple[int, int]]:
    """将基座系三维轨迹点投影到当前相机图像平面用于叠加显示。"""
    if not points_base_m:
        return []
    T_cb = np.linalg.inv(T_base_camera)
    R_cb = T_cb[:3, :3]
    t_cb = T_cb[:3, 3]
    pts_2d: list[tuple[int, int]] = []
    for p in points_base_m:
        p_cam = R_cb @ np.asarray(p, dtype=np.float64) + t_cb
        if p_cam[2] <= 0.05:
            continue
        proj, _ = cv2.projectPoints(
            p_cam.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            K,
            dist,
        )
        u, v = float(proj[0, 0, 0]), float(proj[0, 0, 1])
        if -2000 < u < 4000 and -2000 < v < 4000:
            pts_2d.append((int(round(u)), int(round(v))))
    return pts_2d


class DebugVisualizer:
    """OpenCV 实时可视化调试面板（主画面 + HSV 二值掩膜拼接）。"""

    def __init__(self, trail_len: int = 40) -> None:
        self._trail_2d: deque[tuple[int, int]] = deque(maxlen=trail_len)

    def clear_trail(self) -> None:
        self._trail_2d.clear()

    def render(
        self,
        frame_bgr: np.ndarray,
        det: DetectionResult,
        metrics: SystemMetrics,
        mode_name: str,
        ball_radius_mm: Optional[float] = None,
        pos_3d: Optional[Ball3DPosition] = None,
        servo_out: Optional[ServoOutput] = None,
        catch_plan: Optional[CatchPlan] = None,
        T_base_camera: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        dist: Optional[np.ndarray] = None,
        follow_enabled: bool = False,
        predict_enabled: bool = False,
        paused: bool = False,
        deadband_px: float = 10.0,
        exclusion_zones_norm: Optional[list[list[float]]] = None,
        status_banner: str = "",
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2

        # 1. 绘制夹爪/机械臂排除区域
        if exclusion_zones_norm:
            for z in exclusion_zones_norm:
                if len(z) == 4:
                    cv2.rectangle(
                        canvas,
                        (int(z[0] * w), int(z[1] * h)),
                        (int(z[2] * w), int(z[3] * h)),
                        (70, 70, 160),
                        1,
                    )

        # 2. 绘制图像中心十字与死区方框
        db = int(round(deadband_px))
        cv2.rectangle(canvas, (cx - db, cy - db), (cx + db, cy + db), (170, 170, 170), 1)
        cv2.line(canvas, (cx - 14, cy), (cx + 14, cy), (220, 220, 220), 1)
        cv2.line(canvas, (cx, cy - 14), (cx, cy + 14), (220, 220, 220), 1)

        # 3. 绘制 ROI 局部搜索框
        if det.roi_box is not None:
            rx1, ry1, rx2, ry2 = det.roi_box
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (255, 200, 0), 1)

        # 4. 绘制历史二维轨迹
        if det.detected:
            self._trail_2d.append((int(round(det.u)), int(round(det.v))))
        for i in range(1, len(self._trail_2d)):
            thickness = max(1, int(2.5 * i / len(self._trail_2d)))
            cv2.line(canvas, self._trail_2d[i - 1], self._trail_2d[i], (0, 210, 255), thickness)

        # 5. 绘制当前检测目标轮廓、圆与中心十字
        if det.detected:
            if det.contour is not None:
                cv2.drawContours(canvas, [det.contour], -1, (255, 120, 0), 1)
            bu, bv, br = int(round(det.u)), int(round(det.v)), max(2, int(round(det.radius_px)))
            cv2.circle(canvas, (bu, bv), br, (0, 255, 0), 2)
            cv2.line(canvas, (bu - 8, bv), (bu + 8, bv), (0, 0, 255), 2)
            cv2.line(canvas, (bu, bv - 8), (bu, bv + 8), (0, 0, 255), 2)
            cv2.arrowedLine(canvas, (cx, cy), (bu, bv), (0, 255, 255), 2, tipLength=0.14)

            info_txt = f"u={det.u:.1f} v={det.v:.1f} r={det.radius_px:.1f}px conf={det.confidence:.2f}"
            cv2.putText(
                canvas,
                info_txt,
                (max(6, bu - 105), max(22, bv - br - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        else:
            # 每次识别失败输出具体原因
            fail_txt = f"MISS: {det.fail_reason}"
            cv2.rectangle(canvas, (8, h - 56), (w - 8, h - 30), (30, 30, 120), -1)
            cv2.putText(canvas, fail_txt, (14, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        # 6. 绘制预测轨迹与预测接球点
        if predict_enabled and det.detected and (catch_plan is None or not catch_plan.predicted_points_base_m):
            # 无 3D 尺度时只预览二维卡尔曼速度的短时外推。
            pt0 = (round(det.u), round(det.v))
            for dt in (0.04, 0.08, 0.12, 0.16, 0.20):
                pt = (round(det.u + dt * det.vu), round(det.v + dt * det.vv))
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    cv2.line(canvas, pt0, pt, (255, 0, 255), 2)
                    pt0 = pt

        if catch_plan is not None and T_base_camera is not None and K is not None and dist is not None:
            proj_pts = project_3d_points_to_image(catch_plan.predicted_points_base_m, T_base_camera, K, dist)
            for i in range(1, len(proj_pts)):
                cv2.line(canvas, proj_pts[i - 1], proj_pts[i], (255, 0, 255), 2)
            if catch_plan.feasible and catch_plan.catch_pos_base_m is not None:
                c2d = project_3d_points_to_image([catch_plan.catch_pos_base_m], T_base_camera, K, dist)
                if c2d:
                    cu, cv_y = c2d[0]
                    cv2.circle(canvas, (cu, cv_y), 10, (0, 0, 255), 2)
                    cv2.putText(
                        canvas,
                        f"CATCH t={catch_plan.time_to_catch_sec:.2f}s",
                        (cu + 12, cv_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2,
                    )

        # 7. 顶部半透明信息栏
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 118), (15, 20, 28), -1)
        canvas = cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0.0)

        r_real_str = f"{ball_radius_mm:.1f}mm" if ball_radius_mm is not None else "N/A"
        line1 = (
            f"MODE:{mode_name.upper()} | FOLLOW:{'ON' if follow_enabled else 'OFF'} | "
            f"PRED:{'ON' if predict_enabled else 'OFF'} | {'PAUSED' if paused else 'RUN'}"
        )
        line2 = (
            f"CamFPS:{metrics.camera_fps:.1f} DetFPS:{metrics.detect_fps:.1f} | "
            f"Det:{metrics.detect_time_ms:.1f}ms Cap:{metrics.capture_latency_ms:.1f}ms "
            f"Tot:{metrics.total_latency_ms:.1f}ms"
        )
        det_rate = (100.0 * metrics.detected_frames / max(metrics.total_frames, 1))
        line3 = (
            f"R_real:{r_real_str} | ROI:{'YES' if det.used_roi else 'FULL'} | "
            f"Rate:{det_rate:.1f}% Lost:{metrics.consecutive_lost}(max {metrics.max_consecutive_lost})"
        )
        cv2.putText(canvas, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, line3, (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 230, 255), 1, cv2.LINE_AA)

        if pos_3d is not None:
            pc = pos_3d.pos_camera_m
            txt3d = f"Cam3D: ({pc[0]:+.3f}, {pc[1]:+.3f}, {pc[2]:+.3f})m"
            if pos_3d.pos_base_m is not None:
                pb = pos_3d.pos_base_m
                txt3d += f" | Base3D: ({pb[0]:+.3f}, {pb[1]:+.3f}, {pb[2]:+.3f})m"
            cv2.putText(canvas, txt3d, (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 120), 1, cv2.LINE_AA)
        elif servo_out is not None:
            txts = f"Err: ex={servo_out.ex_px:+.1f}px ey={servo_out.ey_px:+.1f}px | Vmax={np.max(np.abs(servo_out.joint_vel_deg_s)):.1f}deg/s"
            cv2.putText(canvas, txts, (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 230, 255), 1, cv2.LINE_AA)

        if status_banner:
            cv2.putText(canvas, status_banner, (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA)

        # 底部快捷键提示
        cv2.putText(
            canvas,
            "Click:PickColor | S:Save | R:Reset | C:CalibR | T:Follow | P:Predict | Space:Pause | Q:Quit",
            (8, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

        # 8. 右侧拼接 HSV 二值化掩膜小窗（便于实时诊断光照与阈值问题）
        mask_vis = np.zeros((h, w // 2, 3), dtype=np.uint8)
        if det.mask is not None:
            m_resized = cv2.resize(det.mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            mask_vis[0 : h // 2, :] = cv2.cvtColor(m_resized, cv2.COLOR_GRAY2BGR)
        cv2.putText(mask_vis, "HSV Mask", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # 下半区显示状态详情与接球计划
        y_info = h // 2 + 24
        details = [
            f"Circ: {det.circularity:.2f}  Fill: {det.fill_ratio:.2f}",
            f"Solid: {det.solidity:.2f}  Color: {det.color_score:.2f}",
            f"CommLat: {metrics.comm_latency_ms:.1f}ms",
            f"CtrlDt:  {metrics.control_period_ms:.1f}ms",
        ]
        if catch_plan is not None:
            details.append(f"Catch: {'YES' if catch_plan.feasible else 'NO'}")
            if catch_plan.feasible and catch_plan.catch_pos_base_m is not None:
                cp = catch_plan.catch_pos_base_m
                details.append(f"Pos: ({cp[0]:.2f},{cp[1]:.2f},{cp[2]:.2f})")
                details.append(f"TTC:{catch_plan.time_to_catch_sec:.2f}s Arm:{catch_plan.arm_travel_time_sec:.2f}s")
            else:
                details.append(f"Info: {catch_plan.reason[:26]}")
        for line in details:
            cv2.putText(mask_vis, line, (8, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
            y_info += 22

        return np.hstack([canvas, mask_vis])
