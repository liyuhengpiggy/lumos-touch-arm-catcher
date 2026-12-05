"""第三阶段核心模块：基于图像的视觉伺服控制器 (IBVS)。

特点：
1. 在二维跟随阶段无需真实物理半径即可工作（基于相机内参归一化图像坐标与像素误差）。
2. 支持 P / PID 控制、误差死区、速度限幅、加速度限幅、指令平滑。
3. 支持目标丢失后平滑停机、重新识别后软启动恢复（防止瞬时猛冲）。
4. 支持固定末端姿态跟随（使用相机标定内参 + 手眼外参 + 机械臂雅可比矩阵将相机速度旋量映射到关节速度，
   并在仅需快速云台式跟随时提供协调关节伺服模式）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class ServoOutput:
    """单周期视觉伺服输出。"""

    joint_vel_deg_s: np.ndarray        # 6 轴目标关节角速度 (deg/s)
    ex_px: float                       # 水平像素误差 u - u0 (px)
    ey_px: float                       # 垂直像素误差 v - v0 (px)
    ex_norm: float                     # 归一化图像平面误差 (u - u0) / fx
    ey_norm: float                     # 归一化图像平面误差 (v - v0) / fy
    active: bool                       # 当前是否处于有效跟随输出
    recovery_scale: float              # 重捕获软启动系数 [0, 1]


class IBVSController:
    """基于图像的视觉伺服控制器（支持 PID + 死区 + 速度/加速度限幅 + 平滑恢复）。"""

    def __init__(self, servo_cfg: dict[str, Any], camera_matrix: np.ndarray) -> None:
        self.cfg = servo_cfg
        self.K = np.asarray(camera_matrix, dtype=np.float64)

        self._int_x = 0.0
        self._int_y = 0.0
        self._prev_ex = 0.0
        self._prev_ey = 0.0
        self._filt_dex = 0.0
        self._filt_dey = 0.0
        self._prev_joint_vel = np.zeros(6, dtype=np.float64)
        self._was_lost = True
        self._recovery_elapsed = 0.0

    def reset(self) -> None:
        self._int_x = 0.0
        self._int_y = 0.0
        self._prev_ex = 0.0
        self._prev_ey = 0.0
        self._filt_dex = 0.0
        self._filt_dey = 0.0
        self._prev_joint_vel[:] = 0.0
        self._was_lost = True
        self._recovery_elapsed = 0.0

    def update_camera_matrix(self, camera_matrix: np.ndarray) -> None:
        self.K = np.asarray(camera_matrix, dtype=np.float64)

    @staticmethod
    def _apply_deadband(err: float, deadband: float) -> float:
        if abs(err) <= deadband:
            return 0.0
        return math.copysign(abs(err) - deadband, err)

    def _rate_limit_and_smooth(self, desired_vel_deg_s: np.ndarray, dt: float) -> np.ndarray:
        max_v = float(self.cfg.get("max_joint_vel_deg_s", 60.0))
        max_a = float(self.cfg.get("max_joint_acc_deg_s2", 180.0))
        alpha = float(np.clip(self.cfg.get("cmd_smooth_alpha", 0.45), 0.05, 1.0))

        clipped = np.clip(desired_vel_deg_s, -max_v, max_v)
        # 一阶低通平滑
        smoothed = alpha * clipped + (1.0 - alpha) * self._prev_joint_vel
        # 加速度限制（斜坡限幅）
        max_dv = max_a * max(dt, 1e-3)
        dv = np.clip(smoothed - self._prev_joint_vel, -max_dv, max_dv)
        out = np.clip(self._prev_joint_vel + dv, -max_v, max_v)
        self._prev_joint_vel = out.copy()
        return out

    def compute(
        self,
        detected: bool,
        u: float,
        v: float,
        radius_px: float,
        image_size: tuple[int, int],
        dt: float,
        current_joints_deg: Optional[np.ndarray] = None,
        jacobian_pos: Optional[np.ndarray] = None,
        T_base_camera: Optional[np.ndarray] = None,
        estimated_depth_m: Optional[float] = None,
    ) -> ServoOutput:
        """计算单步关节角速度控制量 (deg/s)。

        若提供机械臂位置雅可比 `jacobian_pos` (3x6) 和 `T_base_camera` 且开启 `fixed_orientation`，
        则采用标准固定姿态 IBVS（通过相机内参反投影与雅可比阻尼伪逆求解关节速度）；
        否则使用基于相机内参标定的 6 轴协调角度视觉伺服（不把像素直接当物理位移，而是按视场角弧度计算）。
        """
        dt = float(np.clip(dt, 1e-3, 0.1))
        w, h = image_size
        u0 = float(self.cfg.get("target_u_norm", 0.5)) * w
        v0 = float(self.cfg.get("target_v_norm", 0.5)) * h
        fx = max(float(self.K[0, 0]), 1.0)
        fy = max(float(self.K[1, 1]), 1.0)

        if not detected:
            self._was_lost = True
            self._recovery_elapsed = 0.0
            # 目标丢失后积分缓慢衰减，速度平滑降到 0
            self._int_x *= 0.85
            self._int_y *= 0.85
            zero_vel = self._rate_limit_and_smooth(np.zeros(6, dtype=np.float64), dt)
            return ServoOutput(
                joint_vel_deg_s=zero_vel,
                ex_px=0.0,
                ey_px=0.0,
                ex_norm=0.0,
                ey_norm=0.0,
                active=False,
                recovery_scale=0.0,
            )

        # 重新捕获后 0.35s 线性软启动恢复，避免冲击
        if self._was_lost:
            self._was_lost = False
            self._recovery_elapsed = 0.0
            self._prev_ex = 0.0
            self._prev_ey = 0.0
        self._recovery_elapsed = min(1.0, self._recovery_elapsed + dt / 0.35)
        rec = self._recovery_elapsed

        ex_px = float(u - u0)
        ey_px = float(v - v0)
        deadband_px = float(self.cfg.get("deadband_px", 10.0))

        ex_eff_px = self._apply_deadband(ex_px, deadband_px)
        ey_eff_px = self._apply_deadband(ey_px, deadband_px)

        # 使用相机内参将像素误差转换为归一化平面角误差 (rad 近似)
        ex_norm = ex_eff_px / fx
        ey_norm = ey_eff_px / fy

        # PID 计算（含积分抗饱和与微分低通滤波）
        self._int_x = float(np.clip(self._int_x + ex_norm * dt, -0.35, 0.35))
        self._int_y = float(np.clip(self._int_y + ey_norm * dt, -0.35, 0.35))
        dex = (ex_norm - self._prev_ex) / dt
        dey = (ey_norm - self._prev_ey) / dt
        self._filt_dex = 0.35 * dex + 0.65 * self._filt_dex
        self._filt_dey = 0.35 * dey + 0.65 * self._filt_dey
        self._prev_ex = ex_norm
        self._prev_ey = ey_norm

        kp_x = float(self.cfg.get("kp_x", 0.85))
        ki_x = float(self.cfg.get("ki_x", 0.05))
        kd_x = float(self.cfg.get("kd_x", 0.08))
        kp_y = float(self.cfg.get("kp_y", 0.85))
        ki_y = float(self.cfg.get("ki_y", 0.05))
        kd_y = float(self.cfg.get("kd_y", 0.08))

        ux = (kp_x * ex_norm + ki_x * self._int_x + kd_x * self._filt_dex) * rec
        uy = (kp_y * ey_norm + ki_y * self._int_y + kd_y * self._filt_dey) * rec

        # 可选前后距离维持（仅基于像素半径比例误差，可选开关）
        uz = 0.0
        if bool(self.cfg.get("depth_enabled", False)) and radius_px > 2.0:
            r_tgt = max(float(self.cfg.get("target_radius_px", 55.0)), 15.0)
            r_err = (r_tgt - radius_px) / r_tgt
            if abs(r_err) > 0.15:
                uz = float(self.cfg.get("kp_z", 0.40)) * math.copysign(abs(r_err) - 0.15, r_err) * rec

        # 路径 A：基于完整 6-DOF 雅可比的固定末端姿态 IBVS（将相机系线速度旋量映射到关节速度）
        if (
            bool(self.cfg.get("fixed_orientation", True))
            and jacobian_pos is not None
            and T_base_camera is not None
            and jacobian_pos.shape == (6, 6)
        ):
            # 若未知真实深度，取安全标称交互深度 Z_hat = 0.45 m（用于比例缩放）
            z_hat = float(np.clip(estimated_depth_m if estimated_depth_m else 0.45, 0.15, 1.5))
            # 相机系目标速度：球在图像右侧 (ex > 0) -> 相机需向 +X_cam 移动以将球拉回中心
            v_cam = np.array([ux * z_hat, uy * z_hat, uz * z_hat], dtype=np.float64)
            v_base = T_base_camera[:3, :3] @ v_cam
            # 固定末端姿态：角速度期望为 0
            twist_base = np.concatenate([v_base, np.zeros(3, dtype=np.float64)])
            # 阻尼最小二乘伪逆 (DLS): dq = J^T (J J^T + lambda^2 I)^-1 twist
            lam = 0.06
            JJt = jacobian_pos @ jacobian_pos.T + (lam * lam) * np.eye(6, dtype=np.float64)
            dq_rad_s = jacobian_pos.T @ np.linalg.solve(JJt, twist_base)
            des_vel_deg_s = np.rad2deg(dq_rad_s)
        else:
            # 路径 B：基于标定焦距视场角误差的 6 轴协调角速度伺服（兼容无 URDF 或快速凝视跟踪）
            yaw_sign = float(self.cfg.get("yaw_sign", -1.0))
            pitch_sign = float(self.cfg.get("pitch_sign", 1.0))
            share1 = float(np.clip(self.cfg.get("base_yaw_share", 0.45), 0.0, 1.0))
            share5 = 1.0 - share1

            # ux, uy 是归一化平面弧度速率，转为度/秒
            v_yaw = yaw_sign * math.degrees(ux) * 1.4
            v_pitch = pitch_sign * math.degrees(uy) * 1.4
            v_reach = math.degrees(uz) * 0.6

            j5_cur = float(current_joints_deg[4]) if current_joints_deg is not None else 0.0
            recenter_v = float(np.clip(j5_cur * 0.35, -18.0, 18.0)) if abs(j5_cur) > 15.0 else 0.0

            v1 = v_yaw * share1 + recenter_v
            v5 = v_yaw * share5 - recenter_v * 0.7
            v4 = v_pitch * 0.58 - v_reach * 0.20
            v3 = v_pitch * 0.28 - v_reach * 0.55
            v2 = -v_pitch * 0.22 + v_reach * 0.75
            v6 = 0.0
            des_vel_deg_s = np.array([v1, v2, v3, v4, v5, v6], dtype=np.float64)

        cmd_vel = self._rate_limit_and_smooth(des_vel_deg_s, dt)
        return ServoOutput(
            joint_vel_deg_s=cmd_vel,
            ex_px=ex_px,
            ey_px=ey_px,
            ex_norm=ex_norm,
            ey_norm=ey_norm,
            active=True,
            recovery_scale=rec,
        )
