"""第四阶段核心模块：单目三维定位、坐标系变换（Base / End / Camera / Ball）与带时间戳位姿插值缓存。

实现：
1. 去畸变后的精确球体轮廓单目测距（同时兼容远距离近似 Z = f * R / r，并修正近距离球体投影外扩与偏离光轴误差）。
2. Eye-in-Hand 坐标变换：
   T_base_camera(t) = T_base_end(t) @ T_end_camera
   P_base_ball(t)   = T_base_camera(t) @ P_camera_ball(t)
3. 带时间戳的机械臂位姿环形缓存：按图像曝光时间戳 t_img 插值（平移线性插值 + 旋转 SLERP），
   精确补偿机械臂运动过程中相机自身位移与转动引入的视觉位置误差。
"""

from __future__ import annotations

import bisect
import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


def rotation_error_rad(target: np.ndarray, measured: np.ndarray) -> float:
    """返回两姿态之间的最短旋转角。"""
    cosine = (np.trace(target @ measured.T) - 1.0) * 0.5
    return math.acos(float(np.clip(cosine, -1.0, 1.0)))


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵转单位四元数 [w, x, y, z]。"""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """单位四元数 [w, x, y, z] 转 3x3 旋转矩阵。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """四元数球面线性插值 (SLERP)。"""
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        res = q0 + alpha * (q1 - q0)
        return res / max(np.linalg.norm(res), 1e-12)
    theta_0 = math.acos(dot)
    sin_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return s0 * q0 + s1 * q1


def interpolate_se3(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray:
    """在两个 SE(3) 刚体变换矩阵之间进行平滑插值（平移线性 + 旋转 SLERP）。"""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    q = slerp_quat(rot_to_quat(T0[:3, :3]), rot_to_quat(T1[:3, :3]), alpha)
    T[:3, :3] = quat_to_rot(q)
    return T


@dataclass
class PoseSample:
    """带时间戳的机械臂位姿样本。"""

    timestamp: float
    joints_rad: np.ndarray
    T_base_end: np.ndarray


class TimestampedPoseBuffer:
    """线程安全的带时间戳机械臂位姿缓存，支持按图像时间戳插值查询历史位姿。"""

    def __init__(self, maxlen: int = 300) -> None:
        self._lock = threading.Lock()
        self._times: deque[float] = deque(maxlen=maxlen)
        self._samples: deque[PoseSample] = deque(maxlen=maxlen)

    def push(self, timestamp: float, joints_rad: np.ndarray, T_base_end: np.ndarray) -> None:
        with self._lock:
            self._times.append(float(timestamp))
            self._samples.append(
                PoseSample(
                    timestamp=float(timestamp),
                    joints_rad=np.asarray(joints_rad, dtype=np.float64).copy(),
                    T_base_end=np.asarray(T_base_end, dtype=np.float64).copy(),
                )
            )

    def latest(self) -> Optional[PoseSample]:
        with self._lock:
            if not self._samples:
                return None
            return self._samples[-1]

    def query_pose(self, target_time: float, max_extrapolation_sec: float = 0.08) -> Optional[PoseSample]:
        """按给定时间戳插值获取机械臂末端位姿 T_base_end(t)。"""
        with self._lock:
            n = len(self._samples)
            if n == 0:
                return None
            if n == 1:
                s = self._samples[0]
                return s if abs(target_time - s.timestamp) <= max_extrapolation_sec else None

            times_list = list(self._times)
            if target_time <= times_list[0]:
                return self._samples[0] if times_list[0] - target_time <= max_extrapolation_sec else None
            if target_time >= times_list[-1]:
                return self._samples[-1] if target_time - times_list[-1] <= max_extrapolation_sec else None

            idx = bisect.bisect_right(times_list, target_time)
            s0 = self._samples[idx - 1]
            s1 = self._samples[idx]
            dt = s1.timestamp - s0.timestamp
            if dt <= 1e-6:
                return s1
            alpha = (target_time - s0.timestamp) / dt
            T_interp = interpolate_se3(s0.T_base_end, s1.T_base_end, alpha)
            q_interp = (1.0 - alpha) * s0.joints_rad + alpha * s1.joints_rad
            return PoseSample(timestamp=target_time, joints_rad=q_interp, T_base_end=T_interp)


@dataclass
class Ball3DPosition:
    """小球三维定位结果。"""

    pos_camera_m: np.ndarray            # 相机坐标系下 [X, Y, Z] (m)
    pos_base_m: Optional[np.ndarray]    # 基座坐标系下 [X, Y, Z] (m)
    distance_m: float                   # 球心到相机光心欧氏距离 (m)
    timestamp: float
    radius_mm_used: float
    pose_sync_dt_ms: float = 0.0        # 图像时间戳与机械臂位姿时间戳的对齐残差


class MonocularBallLocalizer:
    """单目球体三维定位与 Eye-in-Hand 坐标变换器。"""

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        T_end_camera: np.ndarray,
    ) -> None:
        self.K = np.asarray(camera_matrix, dtype=np.float64)
        self.dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        self.T_end_camera = np.asarray(T_end_camera, dtype=np.float64)

    def update_calibration(
        self,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        T_end_camera: Optional[np.ndarray] = None,
    ) -> None:
        if camera_matrix is not None:
            self.K = np.asarray(camera_matrix, dtype=np.float64)
        if dist_coeffs is not None:
            self.dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if T_end_camera is not None:
            self.T_end_camera = np.asarray(T_end_camera, dtype=np.float64)

    def localize_in_camera(
        self,
        u: float,
        v: float,
        radius_px: float,
        ball_radius_mm: float,
        use_exact_sphere_model: bool = True,
    ) -> Optional[np.ndarray]:
        """根据像素中心 (u, v)、像素半径 r_px 和物理半径 R_mm 计算相机坐标系下的三维位置 [X, Y, Z] (m)。"""
        if radius_px <= 1.0 or ball_radius_mm <= 0.0:
            return None

        R_m = ball_radius_mm / 1000.0
        f = 0.5 * (float(self.K[0, 0]) + float(self.K[1, 1]))

        # 去畸变并求单位视线方向
        pt = np.array([[[u, v]]], dtype=np.float64)
        undist = cv2.undistortPoints(pt, self.K, self.dist)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])

        if not use_exact_sphere_model:
            # 远距离近似模型: Z = f * R / r, X = xn * Z, Y = yn * Z
            Z = f * R_m / radius_px
            return np.array([xn * Z, yn * Z, Z], dtype=np.float64)

        # 精确球体投影模型（修正偏离光轴角 theta 与近距离球面切线外扩）
        ray = np.array([xn, yn, 1.0], dtype=np.float64)
        ray_norm = float(np.linalg.norm(ray))
        ray_unit = ray / ray_norm
        # cos(theta) = 1 / ray_norm => off_axis_factor = sqrt(d / z) = sqrt(ray_norm)
        off_axis_factor = math.sqrt(ray_norm)
        tan_alpha = radius_px / max(f * off_axis_factor, 1e-6)
        sin_alpha = tan_alpha / math.sqrt(1.0 + tan_alpha * tan_alpha)
        if sin_alpha <= 1e-6:
            return None
        d = R_m / sin_alpha
        return d * ray_unit

    def localize_in_base(
        self,
        u: float,
        v: float,
        radius_px: float,
        ball_radius_mm: float,
        timestamp: float,
        T_base_end: Optional[np.ndarray] = None,
        pose_buffer: Optional[TimestampedPoseBuffer] = None,
        plane_z_m: Optional[float] = None,
    ) -> Optional[Ball3DPosition]:
        """计算目标在相机系和机械臂基座系下的三维坐标，支持按时间戳对齐位姿或桌面固定高度射线求交。"""
        sync_dt_ms = 0.0
        if T_base_end is None and pose_buffer is not None:
            sample = pose_buffer.query_pose(timestamp)
            if sample is not None:
                T_base_end = sample.T_base_end
                sync_dt_ms = abs(timestamp - sample.timestamp) * 1000.0

        # 桌面已知高度模式：相机光心射线与水平面 z = plane_z_m 直接求交，摆脱非球体半径测距误差
        if plane_z_m is not None and T_base_end is not None:
            pt = np.array([[[u, v]]], dtype=np.float64)
            undist = cv2.undistortPoints(pt, self.K, self.dist)
            xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
            ray_cam = np.array([xn, yn, 1.0], dtype=np.float64)
            ray_cam /= np.linalg.norm(ray_cam)
            T_base_camera = T_base_end @ self.T_end_camera
            origin = T_base_camera[:3, 3]
            ray_base = T_base_camera[:3, :3] @ ray_cam
            if ray_base[2] < -1e-4:
                t_hit = (float(plane_z_m) - origin[2]) / ray_base[2]
                if 0.05 <= t_hit <= 1.5:
                    p_base = origin + t_hit * ray_base
                    p_cam = t_hit * ray_cam
                    return Ball3DPosition(
                        pos_camera_m=p_cam,
                        pos_base_m=p_base,
                        distance_m=float(t_hit),
                        timestamp=timestamp,
                        radius_mm_used=ball_radius_mm,
                        pose_sync_dt_ms=sync_dt_ms,
                    )
            return None

        p_cam = self.localize_in_camera(u, v, radius_px, ball_radius_mm)
        if p_cam is None:
            return None

        p_base = None
        if T_base_end is not None:
            T_base_camera = T_base_end @ self.T_end_camera
            p_base = T_base_camera[:3, :3] @ p_cam + T_base_camera[:3, 3]

        return Ball3DPosition(
            pos_camera_m=p_cam,
            pos_base_m=p_base,
            distance_m=float(np.linalg.norm(p_cam)),
            timestamp=timestamp,
            radius_mm_used=ball_radius_mm,
            pose_sync_dt_ms=sync_dt_ms,
        )
