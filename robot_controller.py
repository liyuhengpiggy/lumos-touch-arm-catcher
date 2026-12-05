"""机械臂运动学与控制接口模块：适配鹿明 Lumos Touch (StarTouch) 六自由度机械臂官方 Python SDK。

重要安全与接口规范：
1. 仅调用项目中已验证存在的官方 `startouch_sdk` 接口：
   - `SingleArm(can_interface_=..., gripper=..., enable_fd_=False)`
   - `arm.get_joint_positions()`（单位：rad）
   - `arm.set_joint_raw(pos_rad, vel_rad)`（50 Hz 实时伺服控制）
   - `arm.set_joint_waypoints(waypoints_rad, time_sec=...)`
   - `arm.setGripperPosition(1.0)` / `arm.closeGripper()`
   - `arm.setGripperDistance(distance_m)` / `arm.get_gripper_distance()`
   - `arm.gravity_compensation()`
   - `arm.cleanup()`
2. 严禁凭空编造未验证的 SDK API。正运动学 (FK)、几何雅可比 (Jacobian) 和阻尼最小二乘逆运动学 (IK)
   直接从官方 `src/config/FastTouchV2.SLDASM.urdf` 解析计算；无 URDF 时（如 Windows 仿真）采用内置 6-DOF 仿真运动学模型并明确标注。
3. 默认关闭实机运动（`enable_real_arm=False`），必须通过明确运行模式和参数启用。
4. 内置后台状态读取线程与 `TimestampedPoseBuffer`，记录 CAN 通信延迟并提供按时间戳插值的历史末端位姿。
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from coordinate_transform import TimestampedPoseBuffer, rotation_error_rad

# 与现有 ball_tracker.py 一致的保守关节安全软限位（度）
SAFE_JOINT_LIMITS_DEG = [
    [-120.0, 120.0],  # J1: Base Yaw (硬件 ±162°)
    [-5.0, 135.0],    # J2: Shoulder Pitch (硬件 -12°~201°，桌面下探需 >85°)
    [-145.0, -1.0],   # J3: Elbow Pitch (硬件 -183°~0°)
    [-90.0, 90.0],    # J4: Wrist Pitch (硬件 ±98°)
    [-78.0, 78.0],    # J5: Wrist Yaw (避开 ±90° 腕部奇异)
    [-45.0, 45.0],    # J6: Wrist Roll
]
STRICT_IK_ROTATION_TOL_RAD = 0.025


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def _make_tf(R: np.ndarray, xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


@dataclass
class JointDef:
    name: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower_rad: float
    upper_rad: float
    urdf_limits_rad: tuple[float, float] | None = None


class ArmKinematics:
    """6-DOF 机械臂运动学求解器（优先解析官方 URDF，无 URDF 时提供仿真运动学模型）。"""

    def __init__(self, urdf_path: Optional[Path] = None) -> None:
        self.using_urdf = False
        self.joints: list[JointDef] = []
        if urdf_path is not None and urdf_path.is_file():
            try:
                self.joints = self._parse_urdf(urdf_path)
                self.using_urdf = len(self.joints) == 6
            except Exception:
                self.using_urdf = False

        if not self.using_urdf:
            self.joints = self._default_sim_joints()

    @staticmethod
    def _parse_urdf(urdf_path: Path) -> list[JointDef]:
        root = ET.parse(urdf_path).getroot()
        defs: list[JointDef] = []
        for i in range(1, 7):
            j_el = root.find(f"./joint[@name='joint{i}']")
            if j_el is None:
                raise ValueError(f"URDF 缺少 joint{i}")
            origin = j_el.find("origin")
            xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            axis_el = j_el.find("axis")
            axis = [float(x) for x in axis_el.get("xyz", "0 0 1").split()] if axis_el is not None else [0.0, 0.0, 1.0]
            lim_el = j_el.find("limit")
            lo = float(lim_el.get("lower", str(math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][0])))) if lim_el is not None else math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][0])
            hi = float(lim_el.get("upper", str(math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][1])))) if lim_el is not None else math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][1])
            safe_lo = math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][0])
            safe_hi = math.radians(SAFE_JOINT_LIMITS_DEG[i - 1][1])
            defs.append(
                JointDef(
                    name=f"joint{i}",
                    xyz=np.array(xyz, dtype=np.float64),
                    rpy=np.array(rpy, dtype=np.float64),
                    axis=np.array(axis, dtype=np.float64),
                    lower_rad=max(lo + math.radians(2.0), safe_lo),
                    upper_rad=min(hi - math.radians(2.0), safe_hi),
                    urdf_limits_rad=(lo, hi),
                )
            )
        return defs

    @staticmethod
    def _default_sim_joints() -> list[JointDef]:
        """无实机 URDF 时用于离线仿真与测试的标准 6-DOF 桌面机械臂运动学模型。"""
        specs = [
            ("joint1", [0.0, 0.0, 0.12], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),      # Base Yaw
            ("joint2", [0.0, 0.0, 0.05], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),      # Shoulder Pitch
            ("joint3", [0.0, 0.0, 0.28], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),      # Elbow Pitch
            ("joint4", [0.24, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),      # Wrist Pitch
            ("joint5", [0.08, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),      # Wrist Yaw
            ("joint6", [0.06, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),      # Wrist Roll
        ]
        defs = []
        for idx, (name, xyz, rpy, axis) in enumerate(specs):
            lo, hi = SAFE_JOINT_LIMITS_DEG[idx]
            defs.append(
                JointDef(
                    name=name,
                    xyz=np.array(xyz, dtype=np.float64),
                    rpy=np.array(rpy, dtype=np.float64),
                    axis=np.array(axis, dtype=np.float64),
                    lower_rad=math.radians(lo),
                    upper_rad=math.radians(hi),
                )
            )
        return defs

    def joint_limits_deg(self) -> list[list[float]]:
        return [[math.degrees(j.lower_rad), math.degrees(j.upper_rad)] for j in self.joints]

    def clamp_joints_rad(self, q_rad: Sequence[float]) -> np.ndarray:
        out = np.asarray(q_rad, dtype=np.float64).copy()
        for i, j in enumerate(self.joints):
            out[i] = float(np.clip(out[i], j.lower_rad, j.upper_rad))
        return out

    def forward_kinematics(self, q_rad: Sequence[float]) -> np.ndarray:
        """计算基座到末端的 4x4 齐次变换矩阵 T_base_end(q)。"""
        T = np.eye(4, dtype=np.float64)
        for i, j in enumerate(self.joints):
            T_origin = _make_tf(_rpy_to_rot(*j.rpy), j.xyz)
            T_rot = _make_tf(_axis_angle_to_rot(j.axis, float(q_rad[i])), [0.0, 0.0, 0.0])
            T = T @ T_origin @ T_rot
        return T

    def jacobian(self, q_rad: Sequence[float]) -> np.ndarray:
        """计算 6x6 几何雅可比矩阵 J(q)（前 3 行为末端线速度，后 3 行为末端角速度，均在基座坐标系下）。"""
        T = np.eye(4, dtype=np.float64)
        p_joints = []
        z_axes = []
        for i, j in enumerate(self.joints):
            T_origin = _make_tf(_rpy_to_rot(*j.rpy), j.xyz)
            T = T @ T_origin
            p_joints.append(T[:3, 3].copy())
            z_axes.append((T[:3, :3] @ j.axis).copy())
            T_rot = _make_tf(_axis_angle_to_rot(j.axis, float(q_rad[i])), [0.0, 0.0, 0.0])
            T = T @ T_rot

        p_end = T[:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z = z_axes[i]
            J[:3, i] = np.cross(z, p_end - p_joints[i])
            J[3:, i] = z
        return J

    def solve_ik(
        self,
        target_pos_m: np.ndarray,
        q_init_rad: Sequence[float],
        target_rot: Optional[np.ndarray] = None,
        max_iter: int = 35,
        pos_tol_m: float = 0.003,
        strict_pose: bool = False,
    ) -> tuple[bool, np.ndarray, float]:
        """阻尼最小二乘逆运动学求解（支持仅位置或位置+固定姿态约束，带收敛早停保证实时性）。"""
        q = self.clamp_joints_rad(q_init_rad)
        target_pos_m = np.asarray(target_pos_m, dtype=np.float64).reshape(3)
        lam = 0.04
        rotation_tol = STRICT_IK_ROTATION_TOL_RAD if strict_pose else 0.05

        for _ in range(max_iter):
            T = self.forward_kinematics(q)
            pos_err = target_pos_m - T[:3, 3]
            err_norm = float(np.linalg.norm(pos_err))

            if target_rot is None:
                if err_norm <= pos_tol_m:
                    return True, q, err_norm
                J = self.jacobian(q)[:3, :]
                JJt = J @ J.T + (lam * lam) * np.eye(3)
                dq = J.T @ np.linalg.solve(JJt, pos_err)
            else:
                R_err = target_rot @ T[:3, :3].T
                # 轴角近似旋转误差
                rot_err = 0.5 * np.array(
                    [
                        R_err[2, 1] - R_err[1, 2],
                        R_err[0, 2] - R_err[2, 0],
                        R_err[1, 0] - R_err[0, 1],
                    ],
                    dtype=np.float64,
                )
                if err_norm <= pos_tol_m and rotation_error_rad(target_rot, T[:3, :3]) <= rotation_tol:
                    return True, q, err_norm
                err6 = np.concatenate([pos_err, 0.35 * rot_err])
                J = self.jacobian(q)
                if strict_pose:
                    J[3:, :] *= 0.35
                JJt = J @ J.T + (lam * lam) * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, err6)

            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q_next = self.clamp_joints_rad(q + dq)
            if float(np.linalg.norm(q_next - q)) < 1e-4:
                q = q_next
                break
            q = q_next

        final_pose = self.forward_kinematics(q)
        final_err = float(np.linalg.norm(target_pos_m - final_pose[:3, 3]))
        if strict_pose:
            rotation_ok = target_rot is None or rotation_error_rad(target_rot, final_pose[:3, :3]) <= rotation_tol
            return final_err <= pos_tol_m and rotation_ok, q, final_err
        return final_err <= max(pos_tol_m * 3.0, 0.015), q, final_err


class RobotController:
    """Lumos Touch 六自由度机械臂统一控制器（支持实机 CAN 控制与离线仿真模式）。"""

    def __init__(
        self,
        robot_cfg: dict[str, Any],
        enable_real_arm: bool = False,
    ) -> None:
        self.cfg = robot_cfg
        self.enable_real_arm = bool(enable_real_arm)
        self.sdk_dir = Path(robot_cfg.get("sdk_dir", str(Path.home() / "startouch_sdk")))
        urdf_path = self.sdk_dir / "src" / "config" / "FastTouchV2.SLDASM.urdf"
        self.kinematics = ArmKinematics(urdf_path if urdf_path.is_file() else None)
        self.pose_buffer = TimestampedPoseBuffer(maxlen=400)

        self._lock = threading.Lock()
        self._command_lock = threading.Lock()
        self._stop = threading.Event()
        self._state_thread: Optional[threading.Thread] = None
        self._arm = None

        ready_deg = robot_cfg.get("ready_joints_deg", [0.0, 20.0, -45.0, 25.0, 0.0, 0.0])
        self._joints_rad = self.kinematics.clamp_joints_rad(np.deg2rad(ready_deg))
        self._target_rad = self._joints_rad.copy()
        self._vel_rad_s = np.zeros(6, dtype=np.float64)
        self._sim_gripper_gap_mm = 0.0
        self._comm_latency_ms = 0.0
        self._connected = False
        self._estopped = False
        self._error_msg = ""

        # 立即写入初始位姿到时间缓存
        self.pose_buffer.push(time.monotonic(), self._joints_rad, self.kinematics.forward_kinematics(self._joints_rad))

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def estopped(self) -> bool:
        return self._estopped

    def estop(self) -> None:
        """急停并释放机械臂（切断后续下发并调用 SDK cleanup）。"""
        with self._lock:
            self._estopped = True
            self._vel_rad_s[:] = 0.0
        with self._command_lock:
            if self._arm is not None:
                try:
                    self._arm.cleanup()
                except Exception:
                    pass
                self._arm = None

    def set_gripper_open(self, opened: bool) -> None:
        """下发一次开合命令，成功下发后由上层更新状态。"""
        with self._command_lock:
            if self._estopped or not self.cfg.get("gripper", False):
                raise RuntimeError("夹爪未启用或机械臂已急停")
            if self.enable_real_arm:
                if self._arm is None:
                    raise RuntimeError("夹爪控制器未连接")
                if opened:
                    self._arm.setGripperPosition(1.0)
                else:
                    self._arm.closeGripper()

    def set_gripper_gap_mm(self, gap_mm: float) -> None:
        """按指尖开度下发夹爪命令。SDK 接口使用米。"""
        if not np.isfinite(gap_mm) or gap_mm < 0.0:
            raise ValueError("夹爪开度必须是非负有限值")
        with self._command_lock:
            if self._estopped or not self.cfg.get("gripper", False):
                raise RuntimeError("夹爪未启用或机械臂已急停")
            if not self.enable_real_arm:
                self._sim_gripper_gap_mm = gap_mm
            elif self._arm is None:
                raise RuntimeError("夹爪控制器未连接")
            elif not self._arm.setGripperDistance(gap_mm / 1000.0):
                raise RuntimeError("SDK 未接收夹爪开度指令")

    def get_gripper_gap_mm(self) -> float | None:
        """读取 SDK 报告的夹爪开度。"""
        with self._command_lock:
            if self._estopped or not self.cfg.get("gripper", False):
                return None
            if not self.enable_real_arm:
                return self._sim_gripper_gap_mm
            if self._arm is None:
                return None
            try:
                gap_mm = float(self._arm.get_gripper_distance()) * 1000.0
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return None
            return gap_mm if np.isfinite(gap_mm) and gap_mm >= 0.0 else None

    def hold_current_position(self) -> None:
        """在当前关节反馈处停止，清空上一控制模式积累的目标。"""
        with self._lock:
            joints = self._joints_rad.copy()
            self._target_rad = joints.copy()
            self._vel_rad_s[:] = 0.0
        with self._command_lock:
            if self.enable_real_arm and self._arm is not None and not self._estopped:
                self._arm.set_joint_raw(joints.tolist(), [0.0] * 6)

    def step_gravity_compensation(self) -> bool:
        """执行一次重力补偿（自由拖拽示教模式），允许人工直接掰动机械臂。"""
        with self._lock:
            joints = self._joints_rad.copy()
            self._target_rad = joints.copy()
            self._vel_rad_s[:] = 0.0
            estopped = self._estopped
        if estopped:
            return False
        with self._command_lock:
            if not self.enable_real_arm or self._arm is None:
                return True
            fn = getattr(self._arm, "gravity_compensation", None)
            if fn is None:
                return False
            fn()
            return True

    def compute_manual_joint_vel_deg_s(
        self,
        yaw: float = 0.0,
        pitch: float = 0.0,
        reach: float = 0.0,
        roll: float = 0.0,
        max_speed_deg_s: float = 60.0,
        yaw_sign: float = -1.0,
        pitch_sign: float = 1.0,
        base_yaw_share: float = 0.45,
        orbit_yaw: float = 0.0,
        orbit_pitch: float = 0.0,
    ) -> np.ndarray:
        """将手动遥控量 (yaw, pitch, reach, roll, orbit_yaw, orbit_pitch ∈ [-1, 1]) 映射为六轴关节角速度 (deg/s)。

        其中 orbit_yaw / orbit_pitch 为手眼标定专用双轴反向环绕：
        - orbit_yaw:   J1 与 J5 反向联动（约 0.38 : -1.0），末端左右摆动同时腕部回转，保持前方约 34 cm 目标点不动；
        - orbit_pitch: J2 与 J4 反向联动（约 -0.52 : +1.0），机械臂升降同时腕部反向俯仰，保持前方约 34 cm 目标点不动。
        """
        man_spd = max_speed_deg_s * 0.7
        v_yaw = float(np.clip(yaw_sign * man_spd * yaw, -max_speed_deg_s, max_speed_deg_s))
        v_pitch = float(np.clip(pitch_sign * man_spd * pitch, -max_speed_deg_s, max_speed_deg_s))
        v_reach = float(np.clip(man_spd * 0.65 * reach, -max_speed_deg_s * 0.65, max_speed_deg_s * 0.65))
        v_roll = float(np.clip(man_spd * 0.65 * roll, -max_speed_deg_s * 0.65, max_speed_deg_s * 0.65))
        v_oy = float(np.clip(man_spd * orbit_yaw, -max_speed_deg_s, max_speed_deg_s))
        v_op = float(np.clip(man_spd * orbit_pitch, -max_speed_deg_s, max_speed_deg_s))

        share1 = float(np.clip(base_yaw_share, 0.0, 1.0))
        share5 = 1.0 - share1
        v1 = v_yaw * share1 + v_oy * 0.38
        v5 = v_yaw * share5 - v_oy * 1.00

        # 若 J5 接近软限位，常规偏航溢出给底座 J1；环绕模式则限幅停止该侧
        q_deg = self.get_joints_deg()
        lo5, hi5 = self.kinematics.joint_limits_deg()[4]
        if (q_deg[4] <= lo5 + 1.5 and v5 < 0.0) or (q_deg[4] >= hi5 - 1.5 and v5 > 0.0):
            if abs(v_oy) > 1e-3 and abs(v_yaw) <= 1e-3:
                v1 = 0.0
                v5 = 0.0
            else:
                v1 = v_yaw
                v5 = 0.0

        v4 = v_pitch * 0.58 - v_reach * 0.20 + v_op * 1.00
        v3 = v_pitch * 0.28 - v_reach * 0.55
        v2 = -v_pitch * 0.22 + v_reach * 0.75 - v_op * 0.52
        return np.array(
            [
                np.clip(v1, -max_speed_deg_s, max_speed_deg_s),
                np.clip(v2, -max_speed_deg_s * 0.75, max_speed_deg_s * 0.75),
                np.clip(v3, -max_speed_deg_s * 0.85, max_speed_deg_s * 0.85),
                np.clip(v4, -max_speed_deg_s, max_speed_deg_s),
                np.clip(v5, -max_speed_deg_s, max_speed_deg_s),
                np.clip(v_roll, -max_speed_deg_s * 0.65, max_speed_deg_s * 0.65),
            ],
            dtype=np.float64,
        )

    @property
    def comm_latency_ms(self) -> float:
        return self._comm_latency_ms

    @property
    def error_msg(self) -> str:
        return self._error_msg

    def connect(self) -> bool:
        """连接机械臂（若 enable_real_arm=False 则进入安全仿真/空跑模式）。"""
        if not self.enable_real_arm:
            self._connected = True
            self._start_state_thread()
            return True

        if sys.platform != "linux":
            self._error_msg = "实机 CAN 控制需要带 SocketCAN 的 Linux 主机（当前为非 Linux 环境）。"
            return False

        if not (self.sdk_dir / "interface_py").is_dir():
            self._error_msg = f"未找到官方 startouch_sdk 目录：{self.sdk_dir}"
            return False

        try:
            os.chdir(self.sdk_dir)
            sys.path[:0] = [str(self.sdk_dir), str(self.sdk_dir / "interface_py")]
            from startouchclass import SingleArm  # type: ignore

            can_if = str(self.cfg.get("can_interface", "can0"))
            gripper = bool(self.cfg.get("gripper", False))
            self._arm = SingleArm(can_interface_=can_if, gripper=gripper, enable_fd_=False)
            time.sleep(0.5)
            q = np.asarray(self._arm.get_joint_positions(), dtype=np.float64)
            if q.shape != (6,) or not np.all(np.isfinite(q)):
                raise RuntimeError("SDK 关节反馈无效")
            with self._lock:
                self._joints_rad = q.copy()
                self._target_rad = q.copy()
            self.pose_buffer.push(time.monotonic(), q, self.kinematics.forward_kinematics(q))
            self._connected = True
            self._start_state_thread()
            return True
        except Exception as exc:
            self._error_msg = f"连接 Lumos Touch 机械臂失败：{exc}"
            self._connected = False
            return False

    def _start_state_thread(self) -> None:
        if self._state_thread is not None and self._state_thread.is_alive():
            return
        self._stop.clear()
        self._state_thread = threading.Thread(target=self._state_loop, name="robot_state_reader", daemon=True)
        self._state_thread.start()

    def _state_loop(self) -> None:
        hz = max(20.0, float(self.cfg.get("control_hz", 50.0)))
        period = 1.0 / hz
        while not self._stop.is_set():
            t0 = time.monotonic()
            if self.enable_real_arm and self._arm is not None:
                try:
                    q = np.asarray(self._arm.get_joint_positions(), dtype=np.float64)
                    t1 = time.monotonic()
                    if q.shape == (6,) and np.all(np.isfinite(q)):
                        with self._lock:
                            self._joints_rad = q
                            self._comm_latency_ms = (t1 - t0) * 1000.0
                        self.pose_buffer.push(0.5 * (t0 + t1), q, self.kinematics.forward_kinematics(q))
                except Exception as exc:
                    self._error_msg = f"CAN 状态读取异常：{exc}"
            else:
                with self._lock:
                    q = self._joints_rad.copy()
                    self._comm_latency_ms = 0.2
                self.pose_buffer.push(t0, q, self.kinematics.forward_kinematics(q))

            remain = period - (time.monotonic() - t0)
            if remain > 0.0:
                self._stop.wait(remain)

    def get_joints_rad(self) -> np.ndarray:
        with self._lock:
            return self._joints_rad.copy()

    def get_joints_deg(self) -> np.ndarray:
        return np.rad2deg(self.get_joints_rad())

    def get_end_pose(self) -> np.ndarray:
        return self.kinematics.forward_kinematics(self.get_joints_rad())

    def send_joint_velocity_deg_s(
        self, vel_deg_s: Sequence[float], dt: float, *, _allow_zero_pose: bool = False,
    ) -> np.ndarray:
        """按角速度指令积分一步并发送给机械臂（或更新仿真状态）。

        若机械臂启动时已处于保守软限位外侧，仅允许向软限位内侧平滑移动，禁止阶跃跳变。
        """
        if self._estopped:
            return self.get_joints_deg()
        dt = float(np.clip(dt, 1e-3, 0.08))
        vel_rad = np.deg2rad(np.asarray(vel_deg_s, dtype=np.float64))
        with self._lock:
            next_target = self._target_rad.copy()
            for i, j in enumerate(self.kinematics.joints):
                cur = float(self._target_rad[i])
                cand = cur + float(vel_rad[i]) * dt
                lo, hi = j.lower_rad, j.upper_rad
                if _allow_zero_pose:
                    lo, hi = min(lo, 0.0), max(hi, 0.0)
                if cur < lo:
                    next_target[i] = max(cur, min(hi, cand))
                elif cur > hi:
                    next_target[i] = min(cur, max(lo, cand))
                else:
                    next_target[i] = float(np.clip(cand, lo, hi))
            actual_vel = (next_target - self._target_rad) / dt
            self._target_rad = next_target
            self._vel_rad_s = actual_vel
            if not self.enable_real_arm:
                self._joints_rad = next_target.copy()

        with self._command_lock:
            if self.enable_real_arm and self._arm is not None and not self._estopped:
                self._arm.set_joint_raw(next_target.tolist(), actual_vel.tolist())
        return np.rad2deg(next_target)

    def step_toward_joint_positions(
        self, target_rad: np.ndarray, max_joint_vel_deg_s: float, dt: float,
    ) -> bool:
        """发送单步关节目标。只有全零目标可使用 URDF 允许的零位。"""
        target_rad = np.asarray(target_rad, dtype=float)
        to_zero = bool(np.all(target_rad == 0))
        if to_zero and self.enable_real_arm:
            for joint in self.kinematics.joints:
                limits = joint.urdf_limits_rad
                if limits is None or not limits[0] <= 0.0 <= limits[1]:
                    raise ValueError(f"官方 URDF 不允许 {joint.name} 回到 0°")
        dt = float(np.clip(dt, 0.001, 0.08))
        with self._lock:
            velocity = np.rad2deg(target_rad - self._target_rad) / dt
        scale = max(1.0, float(np.max(np.abs(velocity))) / max_joint_vel_deg_s)
        command = self.send_joint_velocity_deg_s(velocity / scale, dt, _allow_zero_pose=to_zero)
        return bool(np.allclose(command, np.rad2deg(target_rad), atol=1e-6))

    def move_to_joints_deg(self, target_deg: Sequence[float], time_sec: float = 2.0) -> bool:
        """平滑移动到指定关节角度（用于准备位姿、多视角标定采样或接球预位）。"""
        q_goal = self.kinematics.clamp_joints_rad(np.deg2rad(target_deg))
        if self.enable_real_arm and self._arm is not None:
            self._arm.set_joint_waypoints([q_goal.tolist()], time_sec=float(max(0.4, time_sec)))
            with self._lock:
                self._target_rad = q_goal.copy()
            return True

        # 仿真模式下直接同步更新位姿与时间缓存
        with self._lock:
            self._target_rad = q_goal.copy()
            self._joints_rad = q_goal.copy()
        self.pose_buffer.push(time.monotonic(), q_goal, self.kinematics.forward_kinematics(q_goal))
        return True

    def move_to_cartesian_pos(
        self,
        target_pos_base_m: np.ndarray,
        fixed_rot: Optional[np.ndarray] = None,
        max_joint_vel_deg_s: float = 80.0,
        dt: float = 0.02,
        strict_pose: bool = False,
    ) -> tuple[bool, float]:
        """单步伺服移动到笛卡尔目标点（用于动态接球提前就位），返回 (IK成功, 距离误差m)。"""
        q_cur = self.get_joints_rad()
        ok, q_goal, err_m = self.kinematics.solve_ik(
            target_pos_base_m, q_cur, target_rot=fixed_rot, strict_pose=strict_pose,
        )
        if not ok:
            return False, err_m

        with self._lock:
            target_rad = self._target_rad.copy()
        dq_deg = np.rad2deg(q_goal - target_rad)
        max_step = max_joint_vel_deg_s * dt
        max_abs = float(np.max(np.abs(dq_deg)))
        if max_abs > max_step and max_abs > 1e-6:
            dq_deg *= max_step / max_abs
        vel_deg_s = dq_deg / max(dt, 1e-3)
        self.send_joint_velocity_deg_s(vel_deg_s, dt)
        return True, err_m

    def is_reachable(self, pos_base_m: np.ndarray) -> tuple[bool, float]:
        """判断空间点是否位于机械臂可达工作空间，并估算机械臂从当前位置到达所需时间 (s)。"""
        pos = np.asarray(pos_base_m, dtype=np.float64).reshape(3)
        r_xy = math.hypot(float(pos[0]), float(pos[1]))
        r_3d = float(np.linalg.norm(pos))
        r_min = float(self.cfg.get("workspace_radius_min_m", 0.15))
        r_max = float(self.cfg.get("workspace_radius_max_m", 0.62))
        z_min = float(self.cfg.get("workspace_z_min_m", 0.05))
        z_max = float(self.cfg.get("workspace_z_max_m", 0.65))

        if not (r_min <= r_3d <= r_max and z_min <= float(pos[2]) <= z_max and r_xy >= 0.05):
            return False, float("inf")

        T_cur = self.get_end_pose()
        dist = float(np.linalg.norm(pos - T_cur[:3, 3]))
        est_speed = 0.75  # 保守末端有效移速 (m/s)
        est_time = dist / est_speed + 0.05
        return True, est_time

    def close(self) -> None:
        self._stop.set()
        if self._state_thread is not None:
            self._state_thread.join(timeout=1.5)
            self._state_thread = None
        if self._arm is not None:
            try:
                self._arm.cleanup()
            finally:
                self._arm = None
        self._connected = False
