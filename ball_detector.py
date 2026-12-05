"""第一阶段核心模块：单目彩色小球鲁棒检测与二维卡尔曼跟踪。

解决原有检测流程的问题：
1. 任意颜色支持：支持鼠标点击小球自动采集颜色（含红色/橙色 H 跨 0/180 环绕），以及光照自适应 HSV 更新。
2. 抗干扰与抗背景误检：禁止仅按最大面积选目标，采用多维度候选目标评分（颜色匹配、圆度、填充率、半径合理性、预测位置连续性、运动连续性）。
3. 抗运动模糊/高光缺口/部分遮挡：结合凸包与 RANSAC 圆拟合，抑制最小外接圆在模糊或反光时的半径跳变。
4. 低延迟与防丢帧：基于卡尔曼滤波提供 ROI 局部搜索，ROI 未命中或目标丢失时自动回退全图搜索。
5. 夹爪/机械臂自身排除：支持在画面中配置排除区域（exclusion_zones_norm）。
6. 失败原因诊断：每次未检测到目标时输出具体原因（颜色不匹配、面积过小、圆度不足、运动模糊、置信度不足等）。
7. 可选轻量级 YOLO 后备方案（仅在启用且安装 ultralytics 时加载）。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class DetectionResult:
    """单帧小球检测结果（像素坐标与像素半径，单位均为 px）。"""

    detected: bool
    u: float = 0.0                  # 图像横坐标 (px)
    v: float = 0.0                  # 图像纵坐标 (px)
    radius_px: float = 0.0          # 小球像素半径 (px)
    raw_u: float = 0.0              # 滤波前中心 u (px)
    raw_v: float = 0.0              # 滤波前中心 v (px)
    raw_radius_px: float = 0.0      # 滤波前像素半径 (px)
    vu: float = 0.0                 # 像素水平速度 (px/s)
    vv: float = 0.0                 # 像素垂直速度 (px/s)
    confidence: float = 0.0         # 综合置信度 [0, 1]
    circularity: float = 0.0        # 圆度 [0, 1]
    fill_ratio: float = 0.0         # 轮廓填充率 [0, 1]
    solidity: float = 0.0           # 凸包密实度 [0, 1]
    color_score: float = 0.0        # 颜色匹配度 [0, 1]
    fail_reason: str = ""           # 检测失败时的具体原因
    used_roi: bool = False          # 本帧是否命中 ROI 局部搜索
    roi_box: Optional[tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    contour: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    process_time_ms: float = 0.0
    source: str = "hsv"             # "hsv" 或 "yolo"
    candidates_count: int = 0
    timestamp: float = field(default_factory=time.monotonic)


class KalmanBallTracker2D:
    """二维图像空间卡尔曼滤波器：状态量 [u, v, vu, vv, r, vr]。

    同时提供：
    - 下一帧预测位置与预测半径（用于 ROI 局部搜索与候选目标连续性评分）
    - 静止目标微小抖动抑制，降低中心坐标与像素半径 RMS 抖动
    """

    def __init__(self) -> None:
        self.kf = cv2.KalmanFilter(6, 3)
        # 观测矩阵 H: 观测 [u, v, r]
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0],
            ],
            dtype=np.float32,
        )
        # 过程噪声 Q
        self.kf.processNoiseCov = np.diag([1.5, 1.5, 180.0, 180.0, 0.8, 35.0]).astype(np.float32)
        # 测量噪声 R
        self.kf.measurementNoiseCov = np.diag([4.0, 4.0, 3.0]).astype(np.float32)
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 50.0

        self.initialized = False
        self.last_timestamp: Optional[float] = None
        self.lost_frames = 0
        self.predicted_uvr: Optional[tuple[float, float, float]] = None

    def reset(self) -> None:
        self.initialized = False
        self.last_timestamp = None
        self.lost_frames = 0
        self.predicted_uvr = None

    def _set_transition(self, dt: float) -> None:
        dt = float(np.clip(dt, 1e-3, 0.25))
        F = np.eye(6, dtype=np.float32)
        F[0, 2] = dt
        F[1, 3] = dt
        F[4, 5] = dt
        # 速度轻微阻尼，防止丢帧期间预测飞出画面
        F[2, 2] = 0.98
        F[3, 3] = 0.98
        F[5, 5] = 0.92
        self.kf.transitionMatrix = F

    def predict(self, timestamp: float) -> Optional[tuple[float, float, float, float, float]]:
        """预测当前时刻的 (u, v, r, vu, vv)。未初始化时返回 None。"""
        if not self.initialized:
            return None
        dt = (timestamp - self.last_timestamp) if self.last_timestamp is not None else (1.0 / 60.0)
        self._set_transition(dt)
        pred = self.kf.predict()
        u, v, vu, vv, r = float(pred[0, 0]), float(pred[1, 0]), float(pred[2, 0]), float(pred[3, 0]), float(pred[4, 0])
        r = max(2.0, r)
        self.predicted_uvr = (u, v, r)
        return u, v, r, vu, vv

    def update(self, u: float, v: float, r: float, timestamp: float, confidence: float = 1.0) -> tuple[float, float, float, float, float]:
        """用新观测值更新卡尔曼滤波状态，返回滤波后的 (u, v, r, vu, vv)。"""
        if not self.initialized:
            self.kf.statePost = np.array([[u], [v], [0.0], [0.0], [r], [0.0]], dtype=np.float32)
            self.kf.errorCovPost = np.diag([9.0, 9.0, 100.0, 100.0, 4.0, 25.0]).astype(np.float32)
            self.initialized = True
            self.last_timestamp = timestamp
            self.lost_frames = 0
            return u, v, r, 0.0, 0.0

        # 根据检测置信度自适应调整测量噪声：置信度低时更信任运动模型
        scale = float(np.clip(1.2 / max(confidence, 0.25), 0.6, 4.0))
        self.kf.measurementNoiseCov = np.diag([3.5 * scale, 3.5 * scale, 2.5 * scale]).astype(np.float32)

        meas = np.array([[np.float32(u)], [np.float32(v)], [np.float32(r)]], dtype=np.float32)
        est = self.kf.correct(meas)
        self.last_timestamp = timestamp
        self.lost_frames = 0

        fu = float(est[0, 0])
        fv = float(est[1, 0])
        fvu = float(est[2, 0])
        fvv = float(est[3, 0])
        fr = max(2.0, float(est[4, 0]))
        return fu, fv, fr, fvu, fvv

    def mark_lost(self, max_lost: int = 15) -> None:
        self.lost_frames += 1
        if self.lost_frames > max_lost:
            self.reset()


def fit_circle_ransac(
    contour: np.ndarray,
    iterations: int = 24,
    inlier_thresh_px: float = 2.5,
    rng: Optional[np.random.Generator] = None,
) -> Optional[tuple[float, float, float, float]]:
    """对轮廓边界点执行轻量级 RANSAC 圆拟合，返回 (cx, cy, radius, inlier_ratio)。

    相比 minEnclosingCircle，RANSAC 能够有效抵抗运动模糊拖尾、高光缺口和局部遮挡导致的半径膨胀。
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 8:
        return None
    if rng is None:
        rng = np.random.default_rng(42)

    # 若轮廓点过多，均匀下采样到最多 60 个点保证实时性
    if n > 60:
        idx = np.linspace(0, n - 1, 60, dtype=int)
        pts = pts[idx]
        n = len(pts)

    best_inliers = 0
    best_mask = None
    best_circle = None

    for _ in range(iterations):
        sample_idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts[sample_idx[0]], pts[sample_idx[1]], pts[sample_idx[2]]

        # 三点求外接圆
        temp = p2[0] ** 2 + p2[1] ** 2
        bc = (p1[0] ** 2 + p1[1] ** 2 - temp) / 2.0
        cd = (temp - p3[0] ** 2 - p3[1] ** 2) / 2.0
        det = (p1[0] - p2[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p2[1])
        if abs(det) < 1e-5:
            continue

        cx = (bc * (p2[1] - p3[1]) - cd * (p1[1] - p2[1])) / det
        cy = ((p1[0] - p2[0]) * cd - (p2[0] - p3[0]) * bc) / det
        r = math.hypot(cx - p1[0], cy - p1[1])
        if not math.isfinite(r) or r < 3.0 or r > 600.0:
            continue

        dists = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inliers = dists <= inlier_thresh_px
        cnt_inliers = int(np.sum(inliers))
        if cnt_inliers > best_inliers:
            best_inliers = cnt_inliers
            best_mask = inliers
            best_circle = (cx, cy, r)

    if best_circle is None or best_mask is None or best_inliers < 5:
        return None

    # 用所有内点做一次线性最小二乘精修 (Kasa 近似)
    in_pts = pts[best_mask]
    A = np.column_stack([2.0 * in_pts[:, 0], 2.0 * in_pts[:, 1], np.ones(len(in_pts))])
    b = in_pts[:, 0] ** 2 + in_pts[:, 1] ** 2
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r_sq = float(sol[2] + cx * cx + cy * cy)
        if r_sq <= 4.0:
            cx, cy, r = best_circle
        else:
            r = math.sqrt(r_sq)
    except np.linalg.LinAlgError:
        cx, cy, r = best_circle

    return cx, cy, r, float(best_inliers) / float(n)


class BallDetector:
    """第一阶段高精度实时小球检测器（HSV + 形态学 + RANSAC 圆拟合 + 多候选评分 + 卡尔曼 ROI）。"""

    def __init__(self, detector_cfg: dict[str, Any]) -> None:
        self.cfg = detector_cfg
        self.tracker = KalmanBallTracker2D()
        self.rng = np.random.default_rng(2025)

        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        # 记录初始采样颜色作为自适应漂移锚点，防止自适应偏移到背景
        self._anchor_hsv_lower = np.array(self.cfg["hsv_lower"], dtype=np.float32)
        self._anchor_hsv_upper = np.array(self.cfg["hsv_upper"], dtype=np.float32)
        self._target_hue: float = self._compute_target_hue()

        # 可选轻量级 YOLO 模型（延迟加载）
        self._yolo_model = None
        if self.cfg.get("yolo_enabled", False):
            self._init_yolo()

    def _compute_target_hue(self) -> float:
        lo_h = float(self.cfg["hsv_lower"][0])
        hi_h = float(self.cfg["hsv_upper"][0])
        return 0.5 * (lo_h + hi_h)

    def _init_yolo(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            self._yolo_model = YOLO(self.cfg.get("yolo_model", "yolov8n.pt"))
        except Exception:
            self._yolo_model = None

    def reset_tracker(self) -> None:
        """重置卡尔曼跟踪器并强制下一帧进行全图搜索。"""
        self.tracker.reset()

    def sample_color_at(self, frame_bgr: np.ndarray, x: int, y: int, patch_radius: int = 8) -> dict[str, Any]:
        """鼠标点击小球后自动采集 HSV 阈值（稳健统计中位数与四分位距，支持 H 环绕）。"""
        h_img, w_img = frame_bgr.shape[:2]
        x = int(np.clip(x, 0, w_img - 1))
        y = int(np.clip(y, 0, h_img - 1))

        x1 = max(0, x - patch_radius)
        y1 = max(0, y - patch_radius)
        x2 = min(w_img, x + patch_radius + 1)
        y2 = min(h_img, y + patch_radius + 1)

        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return self.cfg

        blurred = cv2.GaussianBlur(patch, (5, 5), 0)
        hsv_patch = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # 使用圆形掩膜仅取点击中心区域
        yy, xx = np.ogrid[y1:y2, x1:x2]
        circle_mask = (xx - x) ** 2 + (yy - y) ** 2 <= patch_radius ** 2
        pixels = hsv_patch[circle_mask]
        if len(pixels) == 0:
            pixels = hsv_patch.reshape(-1, 3)

        # 色相 H 属于环形量 [0, 180)，采用单位圆平均求中心色相
        angles = pixels[:, 0].astype(np.float64) * (2.0 * math.pi / 180.0)
        mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
        if mean_angle < 0:
            mean_angle += 2.0 * math.pi
        h_center = mean_angle * (180.0 / (2.0 * math.pi))

        # 计算色相环形偏差（收紧窗口，防止肤色/背景串色）
        dh = np.abs(pixels[:, 0].astype(np.float64) - h_center)
        dh = np.minimum(dh, 180.0 - dh)
        h_margin = float(np.clip(np.percentile(dh, 85) * 1.3 + 5.0, 7.0, 14.0))

        s_med = float(np.median(pixels[:, 1]))
        v_med = float(np.median(pixels[:, 2]))
        s_iqr = float(np.percentile(pixels[:, 1], 75) - np.percentile(pixels[:, 1], 25))
        v_iqr = float(np.percentile(pixels[:, 2], 75) - np.percentile(pixels[:, 2], 25))

        s_min = int(np.clip(s_med - max(30.0, 1.8 * s_iqr), 90, 220))
        v_min = int(np.clip(v_med - max(40.0, 2.0 * v_iqr), 70, 210))

        lo_h = h_center - h_margin
        hi_h = h_center + h_margin

        if lo_h < 0.0:
            self.cfg["hsv_lower"] = [0, s_min, v_min]
            self.cfg["hsv_upper"] = [int(round(hi_h)), 255, 255]
            self.cfg["hsv_lower_wrap"] = [int(round(180.0 + lo_h)), s_min, v_min]
            self.cfg["hsv_upper_wrap"] = [179, 255, 255]
            self.cfg["use_wrap_band"] = True
        elif hi_h > 179.0:
            self.cfg["hsv_lower"] = [int(round(lo_h)), s_min, v_min]
            self.cfg["hsv_upper"] = [179, 255, 255]
            self.cfg["hsv_lower_wrap"] = [0, s_min, v_min]
            self.cfg["hsv_upper_wrap"] = [int(round(hi_h - 180.0)), 255, 255]
            self.cfg["use_wrap_band"] = True
        else:
            self.cfg["hsv_lower"] = [int(round(lo_h)), s_min, v_min]
            self.cfg["hsv_upper"] = [int(round(hi_h)), 255, 255]
            self.cfg["use_wrap_band"] = False

        self._anchor_hsv_lower = np.array(self.cfg["hsv_lower"], dtype=np.float32)
        self._anchor_hsv_upper = np.array(self.cfg["hsv_upper"], dtype=np.float32)
        self._target_hue = h_center
        self.reset_tracker()
        return self.cfg

    def _build_hsv_mask(self, hsv_img: np.ndarray) -> np.ndarray:
        lo1 = np.array(self.cfg["hsv_lower"], dtype=np.uint8)
        hi1 = np.array(self.cfg["hsv_upper"], dtype=np.uint8)
        mask = cv2.inRange(hsv_img, lo1, hi1)
        if self.cfg.get("use_wrap_band", False):
            lo2 = np.array(self.cfg["hsv_lower_wrap"], dtype=np.uint8)
            hi2 = np.array(self.cfg["hsv_upper_wrap"], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, lo2, hi2))
        return mask

    def _apply_exclusion_zones(self, mask: np.ndarray, full_w: int, full_h: int, offset_x: int = 0, offset_y: int = 0) -> None:
        """屏蔽机械臂自身或夹爪固定出现在画面中的区域。"""
        zones = self.cfg.get("exclusion_zones_norm") or []
        mh, mw = mask.shape[:2]
        for z in zones:
            if len(z) != 4:
                continue
            x1 = int(round(z[0] * full_w)) - offset_x
            y1 = int(round(z[1] * full_h)) - offset_y
            x2 = int(round(z[2] * full_w)) - offset_x
            y2 = int(round(z[3] * full_h)) - offset_y
            x1, x2 = max(0, x1), min(mw, x2)
            y1, y2 = max(0, y1), min(mh, y2)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0

    def _adapt_hsv_threshold(self, hsv_img: np.ndarray, mask_full: np.ndarray, u: float, v: float, r: float) -> None:
        """对高置信度目标的中心区域做轻微光照自适应，并严格限制最大漂移量。"""
        if not self.cfg.get("adaptive_hsv", True):
            return
        h_img, w_img = hsv_img.shape[:2]
        inner_r = max(3, int(r * 0.55))
        x1, y1 = max(0, int(u - inner_r)), max(0, int(v - inner_r))
        x2, y2 = min(w_img, int(u + inner_r)), min(h_img, int(v + inner_r))
        if x2 <= x1 or y2 <= y1:
            return
        roi_hsv = hsv_img[y1:y2, x1:x2]
        roi_m = mask_full[y1:y2, x1:x2] > 0
        if int(np.sum(roi_m)) < 15:
            return

        pix = roi_hsv[roi_m]
        s_p15 = float(np.percentile(pix[:, 1], 15))
        v_p15 = float(np.percentile(pix[:, 2], 15))
        alpha = float(self.cfg.get("adaptive_alpha", 0.06))

        cur_lo = np.array(self.cfg["hsv_lower"], dtype=np.float32)
        target_s = float(np.clip(s_p15 - 35.0, self._anchor_hsv_lower[1] - 30.0, self._anchor_hsv_lower[1] + 25.0))
        target_v = float(np.clip(v_p15 - 40.0, self._anchor_hsv_lower[2] - 35.0, self._anchor_hsv_lower[2] + 25.0))
        cur_lo[1] = (1.0 - alpha) * cur_lo[1] + alpha * target_s
        cur_lo[2] = (1.0 - alpha) * cur_lo[2] + alpha * target_v
        self.cfg["hsv_lower"] = [
            int(self.cfg["hsv_lower"][0]),
            int(np.clip(cur_lo[1], 25, 220)),
            int(np.clip(cur_lo[2], 25, 220)),
        ]

    def _search_region(
        self,
        frame_bgr: np.ndarray,
        roi_box: Optional[tuple[int, int, int, int]],
        pred_state: Optional[tuple[float, float, float, float, float]],
    ) -> tuple[Optional[dict[str, Any]], np.ndarray, str, int]:
        """在指定区域（ROI 或全图）中执行分割、轮廓提取、圆拟合和多候选评分。"""
        full_h, full_w = frame_bgr.shape[:2]
        if roi_box is not None:
            ox, oy, x2, y2 = roi_box
            sub = frame_bgr[oy:y2, ox:x2]
        else:
            ox, oy = 0, 0
            sub = frame_bgr

        blurred = cv2.GaussianBlur(sub, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = self._build_hsv_mask(hsv)

        # 通用色度差约束 (max(R,G,B) - min(R,G,B) >= min_chroma_diff)：排除低饱和肤色、木纹、灰暗反光
        min_chroma = int(self.cfg.get("min_chroma_diff", 75))
        b_ch, g_ch, r_ch = cv2.split(blurred)
        r_i = r_ch.astype(np.int16)
        g_i = g_ch.astype(np.int16)
        b_i = b_ch.astype(np.int16)
        if min_chroma > 0:
            max_rgb = np.maximum(np.maximum(r_i, g_i), b_i)
            min_rgb = np.minimum(np.minimum(r_i, g_i), b_i)
            chroma_mask = ((max_rgb - min_rgb) >= min_chroma).astype(np.uint8) * 255
            # 针对橙/红球额外要求 R 通道显著占优，彻底排除肤色与暖黄背景字
            if self._target_hue <= 22.0 or self._target_hue >= 168.0:
                orange_dom = ((r_i > 120) & ((r_i - g_i) >= 45) & ((r_i - b_i) >= 85)).astype(np.uint8) * 255
                chroma_mask = cv2.bitwise_and(chroma_mask, orange_dom)
            mask = cv2.bitwise_and(mask, chroma_mask)

        # 可选多颜色目标（例如同时支持红球 + 牛皮纸杯），按各自色度门限独立分割后合并
        for extra in self.cfg.get("extra_targets") or []:
            lo_e = np.array(extra["hsv_lower"], dtype=np.uint8)
            hi_e = np.array(extra["hsv_upper"], dtype=np.uint8)
            em = cv2.inRange(hsv, lo_e, hi_e)
            e_chroma = int(extra.get("min_chroma_diff", 0))
            if e_chroma > 0:
                max_rgb = np.maximum(np.maximum(r_i, g_i), b_i)
                min_rgb = np.minimum(np.minimum(r_i, g_i), b_i)
                em = cv2.bitwise_and(em, ((max_rgb - min_rgb) >= e_chroma).astype(np.uint8) * 255)
            min_rb = int(extra.get("min_r_minus_b", 0))
            min_rg = int(extra.get("min_r_minus_g", 0))
            if min_rb > 0 or min_rg > 0:
                em = cv2.bitwise_and(
                    em,
                    (((r_i - b_i) >= min_rb) & ((r_i - g_i) >= min_rg)).astype(np.uint8) * 255,
                )
            mask = cv2.bitwise_or(mask, em)

        self._apply_exclusion_zones(mask, full_w, full_h, ox, oy)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)

        fg_pixels = int(cv2.countNonZero(mask))
        if fg_pixels < 30:
            return None, mask, "颜色不匹配（前景像素过少）", 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, mask, "颜色不匹配（无有效轮廓）", 0

        min_r = float(self.cfg.get("min_radius_px", 7.0))
        max_r = min(full_w, full_h) * float(self.cfg.get("max_radius_ratio", 0.42))
        min_area = max(45.0, math.pi * (min_r * 0.72) ** 2)
        min_circ = float(self.cfg.get("min_circularity", 0.50))
        min_fill = float(self.cfg.get("min_fill_ratio", 0.48))
        min_sol = float(self.cfg.get("min_solidity", 0.65))
        use_ransac = bool(self.cfg.get("use_ransac_circle", True))

        candidates: list[dict[str, Any]] = []
        reject_stats = {
            "area_small": 0,
            "radius_out": 0,
            "motion_blur": 0,
            "circularity": 0,
            "fill_ratio": 0,
            "solidity": 0,
            "low_conf": 0,
        }

        for cnt in contours:
            raw_area = cv2.contourArea(cnt)
            if raw_area < min_area:
                reject_stats["area_small"] += 1
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            perim = cv2.arcLength(hull, True)
            if perim <= 1e-3 or hull_area < min_area:
                reject_stats["area_small"] += 1
                continue

            solidity = raw_area / hull_area
            if solidity < min_sol:
                reject_stats["solidity"] += 1
                continue

            bx, by, bw, bh = cv2.boundingRect(hull)
            aspect = bw / max(float(bh), 1.0)
            # 运动模糊时圆会拉长成椭圆；若纵横比极端异常则判为变形/条状干扰
            is_elongated = aspect < 0.50 or aspect > 2.0
            if is_elongated:
                reject_stats["motion_blur"] += 1
                continue

            (enc_x, enc_y), enc_r = cv2.minEnclosingCircle(hull)
            # 结合等面积半径与 RANSAC 圆拟合，抑制外接圆在模糊或毛刺时的半径膨胀
            equiv_r = math.sqrt(hull_area / math.pi)
            cx_local, cy_local, radius = enc_x, enc_y, enc_r
            ransac_inlier = 0.0
            if use_ransac and len(cnt) >= 10:
                fit = fit_circle_ransac(cnt, iterations=20, inlier_thresh_px=max(2.0, enc_r * 0.08), rng=self.rng)
                if fit is not None:
                    rx, ry, rr, inlier_ratio = fit
                    # 仅在 RANSAC 结果合理且与外接圆中心接近时采用
                    if inlier_ratio >= 0.45 and math.hypot(rx - enc_x, ry - enc_y) <= enc_r * 0.45 and 0.65 * equiv_r <= rr <= 1.25 * enc_r:
                        cx_local, cy_local, radius = rx, ry, rr
                        ransac_inlier = inlier_ratio
                    else:
                        # 轻微运动模糊时，用最小外接圆与等面积圆加权折中
                        radius = 0.55 * enc_r + 0.45 * equiv_r
                else:
                    radius = 0.55 * enc_r + 0.45 * equiv_r

            if radius < min_r or radius > max_r:
                reject_stats["radius_out"] += 1
                continue

            circle_area = math.pi * radius * radius
            fill_ratio = min(1.0, raw_area / max(circle_area, 1.0))
            circularity = min(1.0, 4.0 * math.pi * hull_area / (perim * perim))

            if circularity < min_circ:
                reject_stats["circularity"] += 1
                continue
            if fill_ratio < min_fill:
                reject_stats["fill_ratio"] += 1
                continue

            # 颜色匹配度评分（基于轮廓内部像素的色相一致性与饱和度）
            roi_hsv = hsv[by : by + bh, bx : bx + bw]
            roi_m = mask[by : by + bh, bx : bx + bw] > 0
            if not np.any(roi_m):
                continue
            pix = roi_hsv[roi_m]
            dh = np.abs(pix[:, 0].astype(np.float32) - self._target_hue)
            dh = np.minimum(dh, 180.0 - dh)
            mean_dh = float(np.mean(dh))
            hue_score = float(np.clip(1.0 - mean_dh / 28.0, 0.0, 1.0))
            sat_score = float(np.clip(np.mean(pix[:, 1]) / 180.0, 0.2, 1.0))
            color_score = 0.65 * hue_score + 0.35 * sat_score

            u = cx_local + ox
            v = cy_local + oy

            # 半径合理性评分（偏好中等清晰尺度，避免仅按最大面积选中大块背景）
            if pred_state is not None:
                pred_u, pred_v, pred_r, _, _ = pred_state
                dist = math.hypot(u - pred_u, v - pred_v)
                max_jump = max(120.0, pred_r * 5.0)
                pos_score = math.exp(-dist / max_jump)
                r_rel_err = abs(radius - pred_r) / max(pred_r, 8.0)
                radius_score = math.exp(-r_rel_err / 0.45)
            else:
                pos_score = 0.75
                # 首次检测时，适度偏好像素半径 12~120px 的清晰球体，而非越大越好
                radius_score = 1.0 if (10.0 <= radius <= 130.0) else max(0.35, 1.0 - abs(radius - 50.0) / 250.0)

            shape_score = 0.40 * circularity + 0.35 * fill_ratio + 0.25 * solidity
            if ransac_inlier > 0.0:
                shape_score = 0.80 * shape_score + 0.20 * ransac_inlier

            # 综合置信度（严禁按轮廓面积线性放大）
            confidence = (
                0.30 * color_score
                + 0.32 * shape_score
                + 0.16 * radius_score
                + 0.22 * pos_score
            )
            confidence = float(np.clip(confidence, 0.0, 1.0))

            if confidence < float(self.cfg.get("min_confidence", 0.35)):
                reject_stats["low_conf"] += 1
                continue

            cnt_global = cnt + np.array([[[ox, oy]]], dtype=cnt.dtype)
            candidates.append(
                {
                    "u": u,
                    "v": v,
                    "radius_px": radius,
                    "confidence": confidence,
                    "circularity": circularity,
                    "fill_ratio": fill_ratio,
                    "solidity": solidity,
                    "color_score": color_score,
                    "contour": cnt_global,
                }
            )

        if not candidates:
            reason = self._summarize_failure(reject_stats)
            return None, mask, reason, 0

        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        return candidates[0], mask, "", len(candidates)

    @staticmethod
    def _summarize_failure(stats: dict[str, int]) -> str:
        if stats["motion_blur"] > 0:
            return "运动模糊导致轮廓变形"
        if stats["circularity"] > 0:
            return "圆度不足"
        if stats["fill_ratio"] > 0 or stats["solidity"] > 0:
            return "轮廓填充率或密实度不足"
        if stats["low_conf"] > 0:
            return "置信度不足"
        if stats["radius_out"] > 0:
            return "目标半径超出合理范围"
        if stats["area_small"] > 0:
            return "面积过小"
        return "目标超出画面或未检出"

    def _detect_yolo_fallback(self, frame_bgr: np.ndarray) -> Optional[dict[str, Any]]:
        if self._yolo_model is None:
            return None
        try:
            results = self._yolo_model.predict(frame_bgr, classes=[32], conf=0.35, verbose=False)
            if not results or len(results[0].boxes) == 0:
                return None
            boxes = results[0].boxes
            best_i = int(np.argmax(boxes.conf.cpu().numpy()))
            xyxy = boxes.xyxy[best_i].cpu().numpy()
            conf = float(boxes.conf[best_i].cpu().numpy())
            x1, y1, x2, y2 = xyxy
            u = 0.5 * (x1 + x2)
            v = 0.5 * (y1 + y2)
            r = 0.25 * ((x2 - x1) + (y2 - y1))
            return {
                "u": float(u),
                "v": float(v),
                "radius_px": float(r),
                "confidence": conf,
                "circularity": 0.9,
                "fill_ratio": 0.85,
                "solidity": 0.95,
                "color_score": conf,
                "contour": None,
            }
        except Exception:
            return None

    def detect(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> DetectionResult:
        """执行单帧检测与卡尔曼跟踪，返回 DetectionResult。"""
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else time.monotonic()
        h, w = frame_bgr.shape[:2]

        pred_state = self.tracker.predict(ts)
        roi_box: Optional[tuple[int, int, int, int]] = None
        used_roi = False
        best = None
        fail_reason = ""
        cand_count = 0
        full_mask = np.zeros((h, w), dtype=np.uint8)

        # 1. 若卡尔曼已锁定目标且丢帧较少，优先在 ROI 内局部搜索
        max_lost_roi = int(self.cfg.get("max_lost_for_roi", 8))
        if pred_state is not None and self.tracker.lost_frames <= max_lost_roi:
            pu, pv, pr, _, _ = pred_state
            half = max(
                int(self.cfg.get("roi_min_half_size", 90)),
                int(pr * float(self.cfg.get("roi_scale", 3.5))),
            )
            # 丢帧时扩大 ROI 半径
            half = int(half * (1.0 + 0.35 * self.tracker.lost_frames))
            x1 = max(0, int(pu - half))
            y1 = max(0, int(pv - half))
            x2 = min(w, int(pu + half))
            y2 = min(h, int(pv + half))
            if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                roi_box = (x1, y1, x2, y2)
                best, sub_mask, fail_reason, cand_count = self._search_region(frame_bgr, roi_box, pred_state)
                full_mask[y1:y2, x1:x2] = sub_mask
                if best is not None:
                    used_roi = True

        # 2. ROI 未命中或未锁定时，自动回退全图搜索
        if best is None:
            best, full_mask, fail_reason, cand_count = self._search_region(frame_bgr, None, pred_state)
            roi_box = None
            used_roi = False

        source = "hsv"
        # 3. 可选轻量级 YOLO 后备检测
        if best is None and self._yolo_model is not None:
            best = self._detect_yolo_fallback(frame_bgr)
            if best is not None:
                source = "yolo"
                fail_reason = ""

        proc_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            self.tracker.mark_lost(max_lost=18)
            return DetectionResult(
                detected=False,
                fail_reason=fail_reason or "未检测到目标",
                used_roi=used_roi,
                roi_box=roi_box,
                mask=full_mask,
                process_time_ms=proc_ms,
                candidates_count=cand_count,
                timestamp=ts,
            )

        raw_u, raw_v, raw_r = best["u"], best["v"], best["radius_px"]
        fu, fv, fr, fvu, fvv = self.tracker.update(raw_u, raw_v, raw_r, ts, confidence=best["confidence"])

        # 高置信度时执行光照自适应微调
        if source == "hsv" and best["confidence"] >= 0.72:
            hsv_full = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
            self._adapt_hsv_threshold(hsv_full, full_mask, raw_u, raw_v, raw_r)

        return DetectionResult(
            detected=True,
            u=fu,
            v=fv,
            radius_px=fr,
            raw_u=raw_u,
            raw_v=raw_v,
            raw_radius_px=raw_r,
            vu=fvu,
            vv=fvv,
            confidence=best["confidence"],
            circularity=best["circularity"],
            fill_ratio=best["fill_ratio"],
            solidity=best["solidity"],
            color_score=best["color_score"],
            fail_reason="",
            used_roi=used_roi,
            roi_box=roi_box,
            contour=best["contour"],
            mask=full_mask,
            process_time_ms=proc_ms,
            source=source,
            candidates_count=cand_count,
            timestamp=ts,
        )
