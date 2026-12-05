"""单次静止球夹取。球心、路径和末端反馈统一使用机械臂基座坐标。"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from coordinate_transform import Ball3DPosition, rotation_error_rad
from robot_controller import STRICT_IK_ROTATION_TOL_RAD, RobotController


def ball_gripper_gaps_mm(cfg: dict, diameter_mm: float) -> tuple[float, float, float]:
    """给出最大开度、下探前的最小开度和带预紧的夹持目标。"""
    maximum = float(cfg["catcher"]["gripper_max_opening_mm"])
    clearance = float(cfg["grasp"]["gripper_open_clearance_mm"])
    preload = float(cfg["grasp"]["gripper_hold_preload_mm"])
    if not np.isfinite([maximum, clearance, preload, diameter_mm]).all() or min(maximum, clearance, diameter_mm) <= 0:
        raise ValueError("夹爪开度、球直径和开爪余量须为有限正数")
    if not 0 <= preload < diameter_mm:
        raise ValueError("夹持预紧量须小于球直径且为非负值")
    return maximum, diameter_mm + clearance, diameter_mm - preload


def check_lookdown_pose(robot: RobotController, joints_rad: np.ndarray, tool_offset: np.ndarray, T_end_camera: np.ndarray) -> None:
    """校验用于从高处俯视桌面的关节姿态。"""
    if joints_rad.shape != (6,) or not np.isfinite(joints_rad).all():
        raise ValueError("俯视位需要六个有效的关节角度")
    if not np.allclose(joints_rad, robot.kinematics.clamp_joints_rad(joints_rad), atol=1e-6):
        raise ValueError("俯视位超出机械臂关节软限位")
    if tool_offset.shape != (3,) or not np.isfinite(tool_offset).all() or np.linalg.norm(tool_offset) < 1e-6:
        raise ValueError("请设置有效的夹爪 TCP 偏移")
    if T_end_camera.shape != (4, 4) or not np.isfinite(T_end_camera).all():
        raise ValueError("手眼标定矩阵无效")
    end = robot.kinematics.forward_kinematics(joints_rad)
    offset = end[:3, :3] @ tool_offset
    if -offset[2] < np.cos(np.deg2rad(35.0)) * np.linalg.norm(offset):
        raise ValueError("请将夹爪调整到朝向桌面的姿态")
    if (end @ T_end_camera)[2, 2] >= 0.0:
        raise ValueError("请将腕部相机调整到朝向桌面的姿态")


class GraspExecution:
    def __init__(self, now: float, cfg: dict, *, home_only: bool = False, log_dir: Optional[Path] = None) -> None:
        self.home_only = home_only
        options = cfg["grasp"]
        self.approach_m = float(options["approach_distance_m"])
        self.lift_m = float(options["lift_distance_m"])
        self.tolerance_m = float(options["position_tolerance_m"])
        self.max_joint_speed = float(options["max_joint_vel_deg_s"])
        self.settle_sec = float(options["gripper_settle_sec"])
        self.tool_offset = np.asarray(cfg["robot"]["grasp_offset_end_m"], dtype=float)
        values = [self.approach_m, self.lift_m, self.tolerance_m, self.max_joint_speed, self.settle_sec]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("夹取距离、容差、速度与夹爪等待时间须为有限正数")
        if self.tolerance_m >= min(self.approach_m, self.lift_m):
            raise ValueError("夹取位置容差须小于预夹取距离和抬升距离")
        if (self.tool_offset.shape != (3,) or not np.isfinite(self.tool_offset).all()
                or np.linalg.norm(self.tool_offset) < 1e-6):
            raise ValueError("请设置有效的夹爪 TCP 偏移")

        self.phase = "home"
        self.finished = False
        self.gripper_open: bool | None = None
        self.gripper_target_mm: float | None = None
        if not home_only:
            if options["lookdown_joints_deg"] is None:
                raise ValueError("请先保存高处俯视位")
            self._view_joints = np.deg2rad(np.asarray(options["lookdown_joints_deg"], dtype=float))
            self._T_end_camera = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=float)
            self._diameter_mm = 2.0 * float(cfg["ball"]["radius_mm"])
            self._open_gap_mm, self._minimum_open_gap_mm, self._hold_gap_mm = ball_gripper_gaps_mm(cfg, self._diameter_mm)
            # 球径接近或超过夹爪最大开度时不再报错拦截，按最大开度张开并允许碰球合爪
            if self._minimum_open_gap_mm > self._open_gap_mm:
                self._minimum_open_gap_mm = max(1.0, self._open_gap_mm - 2.0)
                self._hold_gap_mm = min(self._hold_gap_mm, max(1.0, self._open_gap_mm - 5.0))
            self._fixed_plane = options.get("fixed_grasp_z_m") is not None
            self._max_hold_gap_mm = (
                max(self._diameter_mm + 2.0, self._open_gap_mm + 2.0)
                if (self._fixed_plane or self._diameter_mm + 2.0 > self._open_gap_mm)
                else self._diameter_mm + 2.0
            )
        self._started_at = now
        self._settled_at = now
        self._observations: deque[tuple[float, np.ndarray]] = deque()
        self._last_seen_at = now
        self._ready_to_close_at: float | None = None
        self._zero_seen_at: float | None = None
        self._motion_deadline: float | None = None
        self._vision_since = now
        self._refine_count = 0
        self._refine_since = now
        self._refine_deadline = now
        self._descent_anchor_xy: np.ndarray | None = None
        self._motion_hist: deque[tuple[float, np.ndarray]] = deque()
        self._still_since: float | None = None
        self._track_z_m: float = 0.0
        self._log_fp = None
        self._log_path: Optional[Path] = None
        self._last_log_t = -1.0
        self._last_log_key = ("", "")
        if log_dir is not None and not home_only:
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._log_path = log_dir / f"grasp_{ts}.log"
                self._log_fp = self._log_path.open("a", encoding="utf-8")
                self._log_fp.write(
                    f"=== GRASP START {datetime.now().isoformat(timespec='seconds')} ===\n"
                    f"ball_diameter_mm={self._diameter_mm:.1f} open_gap_mm={self._open_gap_mm:.1f} "
                    f"min_open_mm={self._minimum_open_gap_mm:.1f} hold_gap_mm={self._hold_gap_mm:.1f}\n"
                    f"lookdown_joints_deg={[round(float(x), 1) for x in options['lookdown_joints_deg']]}\n"
                    f"tool_offset_m={np.round(self.tool_offset, 5).tolist()}\n"
                )
                self._log_fp.flush()
            except OSError:
                self._log_fp = None

    def close_log(self, reason: str = "") -> None:
        if self._log_fp is None:
            return
        try:
            if reason:
                self._log_fp.write(f"=== GRASP END ({reason}) ===\n")
            self._log_fp.flush()
            self._log_fp.close()
        except OSError:
            pass
        self._log_fp = None

    def _log_step(self, robot: RobotController, observation: Ball3DPosition | None, now: float, status: str) -> None:
        if self._log_fp is None:
            return
        key = (self.phase, status)
        if not self.finished and key == self._last_log_key and (now - self._last_log_t) < 0.25:
            return
        self._last_log_key = key
        self._last_log_t = now
        try:
            t_rel = now - self._started_at
            fb = robot.pose_buffer.latest()
            joints = [round(float(x), 1) for x in np.rad2deg(fb.joints_rad)] if fb is not None else None
            tcp = (
                np.round((fb.T_base_end[:3, 3] + fb.T_base_end[:3, :3] @ self.tool_offset) * 1000.0, 1).tolist()
                if fb is not None else None
            )
            ball_mm = (
                np.round(observation.pos_base_m * 1000.0, 1).tolist()
                if (observation is not None and observation.pos_base_m is not None
                    and np.isfinite(observation.pos_base_m).all())
                else None
            )
            gap = robot.get_gripper_gap_mm()
            gap_str = f"{gap:.1f}" if gap is not None else "-"
            self._log_fp.write(
                f"t={t_rel:5.2f}s phase={self.phase:<8s} gap={gap_str:>5s}mm "
                f"joints={joints} tcp_mm={tcp} ball_mm={ball_mm} | {status}\n"
            )
            self._log_fp.flush()
            if self.finished:
                self.close_log(status)
        except OSError:
            pass

    def _update_ball_motion(self, ball: np.ndarray | None, obs_ts: float | None) -> tuple[float, float]:
        """更新近 0.28s 球心水平轨迹，返回 (水平速度 m/s, 窗口内最大水平漂移 m)。"""
        if ball is None or obs_ts is None:
            return 0.0, 0.0
        if not self._motion_hist or obs_ts > self._motion_hist[-1][0]:
            if self._motion_hist and obs_ts - self._motion_hist[-1][0] > 0.25:
                self._motion_hist.clear()
            self._motion_hist.append((obs_ts, ball[:2].copy()))
        while len(self._motion_hist) > 1 and self._motion_hist[0][0] < obs_ts - 0.28:
            self._motion_hist.popleft()
        if len(self._motion_hist) < 3:
            return 0.0, 0.0
        dt = self._motion_hist[-1][0] - self._motion_hist[0][0]
        if dt < 0.08:
            return 0.0, 0.0
        pts = np.stack([p for _, p in self._motion_hist])
        med = np.median(pts, axis=0)
        span = float(np.max(np.linalg.norm(pts - med, axis=1)))
        speed = float(np.linalg.norm(pts[-1] - pts[0])) / dt
        return speed, span

    def _plan_from_center(
        self,
        robot: RobotController,
        feedback: Any,
        center: np.ndarray,
        *,
        keep_z_min: float | None = None,
    ) -> dict[str, np.ndarray] | None:
        end = feedback.T_base_end
        offset = self._rotation @ self.tool_offset
        cur_tcp = end[:3, 3] + offset
        safe_z = max(cur_tcp[2], center[2] + self.approach_m)
        if keep_z_min is not None:
            safe_z = max(safe_z, keep_z_min)
        safe_tcp = cur_tcp.copy()
        safe_tcp[2] = safe_z
        above = center.copy()
        above[2] = safe_z
        flange = center - offset
        lifted = np.array([0.0, 0.0, self.lift_m])
        goals = {
            "raise": safe_tcp - offset,
            "approach": above - offset,
            "final": flange,
            "lifting": flange + lifted,
        }
        seed = feedback.joints_rad
        for key in ("approach", "final", "lifting"):
            target = goals[key]
            if not robot.is_reachable(target)[0]:
                return None
            ok, seed, _ = robot.kinematics.solve_ik(
                target, seed, target_rot=self._rotation, strict_pose=True, max_iter=60,
            )
            if not ok:
                return None
        return goals

    def _finish(self, status: str) -> str:
        self.finished = True
        return status

    def step(self, robot: RobotController, observation: Ball3DPosition | None, now: float, dt: float) -> str:
        status = self._step_inner(robot, observation, now, dt)
        self._log_step(robot, observation, now, status)
        return status

    def _step_inner(self, robot: RobotController, observation: Ball3DPosition | None, now: float, dt: float) -> str:
        feedback = robot.pose_buffer.latest()
        if feedback is None or now - feedback.timestamp > 0.12:
            return self._finish("机械臂反馈超时，已停止")
        if self.phase in ("home", "view"):
            return self._step_home(robot, feedback.joints_rad, now, dt)
        timeout_sec = 45.0 if getattr(self, "_fixed_plane", False) else 15.0
        if now - self._vision_since > timeout_sec:
            return self._finish("夹取动作超时，已停止")

        if self.phase == "open":
            robot.hold_current_position()
            robot.set_gripper_gap_mm(self._open_gap_mm)
            self.gripper_open = True
            self.gripper_target_mm = self._open_gap_mm
            self._settled_at = now + self.settle_sec
            self.phase = "opening"
            return "已下发开爪指令"

        ball = None
        if observation is not None and max(self._vision_since, now - 0.18) <= observation.timestamp <= now:
            if observation.pos_base_m is not None and np.isfinite(observation.pos_base_m).all():
                ball = observation.pos_base_m
        ball_speed, ball_span = self._update_ball_motion(ball, observation.timestamp if ball is not None else None)

        if self.phase == "opening":
            if now < self._settled_at:
                return "等待夹爪张开"
            gap = robot.get_gripper_gap_mm()
            if gap is None or gap < self._minimum_open_gap_mm:
                if now > self._settled_at + 2.0:
                    gap_text = "无有效回读" if gap is None else f"回读 {gap:.1f} mm"
                    return self._finish(f"夹爪开度不足（{gap_text}，需要 {self._minimum_open_gap_mm:g} mm），已停止")
                return f"等待夹爪开到至少 {self._minimum_open_gap_mm:g} mm"
            self.phase = "waiting"

        if self.phase == "waiting":
            if ball is None:
                self._observations.clear()
                return "等待可定位的静止球"
            if not self._observations or observation.timestamp > self._observations[-1][0]:
                if self._observations and observation.timestamp - self._observations[-1][0] > 0.12:
                    self._observations.clear()
                self._observations.append((observation.timestamp, ball.copy()))
            while self._observations[0][0] < observation.timestamp - 0.26:
                self._observations.popleft()
            if len(self._observations) < 4 or observation.timestamp - self._observations[0][0] < 0.14:
                return "等待球稳定"
            positions = np.stack([p for _, p in self._observations])
            center = np.median(positions, axis=0)
            if np.max(np.linalg.norm(positions - center, axis=1)) > self.tolerance_m:
                return "等待球稳定"

            end = feedback.T_base_end
            self._rotation = end[:3, :3].copy()
            offset = self._rotation @ self.tool_offset
            if -offset[2] / np.linalg.norm(offset) < np.cos(np.deg2rad(35.0)):
                return self._finish("请先手动将夹爪朝下并对准桌面上的球")
            flange = center - offset
            lifted = np.array([0.0, 0.0, self.lift_m])
            current_tcp = end[:3, 3] + offset
            self._table_z = float(center[2] - observation.radius_mm_used / 1000.0)
            if current_tcp[2] <= self._table_z:
                return self._finish("夹爪中心低于估算桌面，请先抬高夹爪")
            # 先让夹爪达到桌面上的接近高度，再横移到球正上方。
            safe_tcp = current_tcp.copy()
            safe_tcp[2] = max(current_tcp[2], center[2] + self.approach_m)
            above_ball = center.copy()
            above_ball[2] = safe_tcp[2]
            self._target_ball = center
            self._last_seen_at = observation.timestamp
            self._goals = {
                "raise": safe_tcp - offset,
                "approach": above_ball - offset,
                "final": flange,
                "lifting": flange + lifted,
            }
            seed = feedback.joints_rad
            for target in self._goals.values():
                if not robot.is_reachable(target)[0]:
                    return self._finish("夹取路径超出机械臂工作空间")
                ok, seed, _ = robot.kinematics.solve_ik(
                    target, seed, target_rot=self._rotation, strict_pose=True, max_iter=60,
                )
                if not ok:
                    return self._finish("当前腕部姿态无法完成夹取路径")
            self.phase = "raise"
            return "已定位桌面上的球，准备移到球上方"

        if self.phase == "wait_still":
            robot.hold_current_position()
            if ball is None:
                self._still_since = None
                return "检测到球在滚动，保持原地等待球静止"
            if ball_speed > 0.035 or ball_span > 0.008:
                self._still_since = None
                return f"球仍在滚动（{ball_speed * 1000:.0f} mm/s），原地等待静止"
            if self._still_since is None:
                self._still_since = now
                return "球已减速，确认完全静止中..."
            if now - self._still_since < 0.25:
                return "球已减速，确认完全静止中..."
            new_goals = self._plan_from_center(robot, feedback, ball)
            if new_goals is None:
                self._still_since = None
                return "球停在工作空间边缘，等待移动回可抓取区域"
            self._target_ball = ball.copy()
            self._goals = new_goals
            self._refine_count = 0
            self._descent_anchor_xy = ball[:2].copy()
            self.phase = "approach"
            return "球已静止，重新移向球正上方"

        if self.phase == "track_rolling":
            pose_t = feedback.T_base_end
            offset_t = self._rotation @ self.tool_offset
            tcp_t = pose_t[:3, 3] + offset_t
            if ball is None:
                robot.hold_current_position()
                self._still_since = None
                return "跟随滚动小球中，等待重新捕捉球心"
            # 保持在当前安全高度以上水平跟随，不往下压
            safe_track_z = max(self._track_z_m, ball[2] + self.approach_m)
            follow_tcp = np.array([ball[0], ball[1], safe_track_z], dtype=float)
            follow_flange = follow_tcp - offset_t
            delta_t = follow_flange - pose_t[:3, 3]
            dist_t = float(np.linalg.norm(delta_t))
            if dist_t > 0.006:
                wp = pose_t[:3, 3] + delta_t * (0.02 / max(0.02, dist_t))
                if robot.is_reachable(wp)[0]:
                    robot.move_to_cartesian_pos(
                        wp, fixed_rot=self._rotation, max_joint_vel_deg_s=self.max_joint_speed,
                        dt=dt, strict_pose=True,
                    )
                else:
                    robot.hold_current_position()
            else:
                robot.hold_current_position()
            if ball_speed > 0.035 or ball_span > 0.008:
                self._still_since = None
                return f"下降中检测到球滚动（{ball_speed * 1000:.0f} mm/s），水平跟随等待静止"
            if self._still_since is None:
                self._still_since = now
                return "滚动球已减速，跟随确认静止中..."
            if now - self._still_since < 0.25:
                return "滚动球已减速，跟随确认静止中..."
            # 球已停稳：用最新位置重新精瞄 -> 水平微调 -> 垂直下探抓取
            new_goals = self._plan_from_center(robot, feedback, ball, keep_z_min=safe_track_z)
            if new_goals is None:
                self._still_since = None
                return "球停在工作空间边缘，等待移动回可抓取区域"
            self._target_ball = ball.copy()
            self._goals = new_goals
            self._refine_count = 0
            self._descent_anchor_xy = ball[:2].copy()
            self.phase = "approach"
            return "球已静止，重新精瞄并下探抓取"

        if self.phase == "refine":
            robot.hold_current_position()
            if ball is not None and (ball_speed > 0.055 or ball_span > 0.018):
                self._still_since = None
                self.phase = "wait_still"
                return f"精瞄时检测到球在滚动（{ball_speed * 1000:.0f} mm/s），原地等待静止"
            if now < self._refine_since:
                return "已到球上方，停稳准备二次精瞄"
            if now > self._refine_deadline:
                self.phase = "final"
                return "二次精瞄超时，沿原目标垂直下探"
            if ball is None:
                return "正上方二次精瞄，等待球心图像"
            if not self._observations or observation.timestamp > self._observations[-1][0]:
                self._observations.append((observation.timestamp, ball.copy()))
            while self._observations[0][0] < observation.timestamp - 0.30:
                self._observations.popleft()
            if len(self._observations) < 4:
                return f"正上方二次精瞄采样中 ({len(self._observations)}/4)"
            positions = np.stack([p for _, p in self._observations])
            refined = np.median(positions, axis=0)
            if np.max(np.linalg.norm(positions - refined, axis=1)) > 0.015:
                return "正上方二次精瞄，等待球心稳定"

            end = feedback.T_base_end
            offset = self._rotation @ self.tool_offset
            cur_tcp = end[:3, 3] + offset
            above_refined = refined.copy()
            above_refined[2] = max(cur_tcp[2], refined[2] + self.approach_m)
            flange_refined = refined - offset
            lifted = np.array([0.0, 0.0, self.lift_m])
            new_goals = {
                "raise": self._goals["raise"],
                "approach": above_refined - offset,
                "final": flange_refined,
                "lifting": flange_refined + lifted,
            }
            seed = feedback.joints_rad
            ik_ok = True
            for key in ("approach", "final", "lifting"):
                target = new_goals[key]
                if not robot.is_reachable(target)[0]:
                    ik_ok = False
                    break
                ok, seed, _ = robot.kinematics.solve_ik(
                    target, seed, target_rot=self._rotation, strict_pose=True, max_iter=60,
                )
                if not ok:
                    ik_ok = False
                    break
            if ik_ok:
                shift_m = float(np.linalg.norm(refined[:2] - self._target_ball[:2]))
                self._target_ball = refined
                self._goals = new_goals
                self._descent_anchor_xy = refined[:2].copy()
                # 若本次修正量已小于 8 mm，说明已严丝合缝对准，直接垂直下探
                if shift_m <= 0.008:
                    self.phase = "final"
                    return f"二次精瞄已收敛（偏差 {shift_m * 1000:.1f} mm），垂直下探"
                self.phase = "approach"
                return f"第 {self._refine_count} 次精瞄完成（修正 {shift_m * 1000:.1f} mm），水平微调"
            self.phase = "final"
            return "二次精瞄受限，沿原目标垂直下探"

        if self.phase == "closing":
            if now < self._settled_at:
                return "已下发合爪指令，等待后抬升"
            gap = robot.get_gripper_gap_mm()
            if gap is None or not self._hold_gap_mm - 2.0 <= gap <= self._max_hold_gap_mm:
                if now > self._settled_at + 2.0:
                    gap_text = "无有效回读" if gap is None else f"回读 {gap:.1f} mm"
                    return self._finish(f"夹爪未到球径附近（{gap_text}），已停止")
                return "等待夹爪收到球径附近"
            self.phase = "lifting"

        if self.phase in ("raise", "approach", "final") and not self._fixed_plane:
            if ball is None:
                robot.hold_current_position()
                if now - self._last_seen_at > 0.35:
                    return self._finish("夹取前丢失球心，已停止")
                return "已暂停，等待重新定位球心"
            if np.linalg.norm(ball - self._target_ball) > 2 * self.tolerance_m:
                return self._finish("球心偏离夹取点，已停止")
            self._last_seen_at = observation.timestamp

        pose = feedback.T_base_end
        tcp = pose[:3, 3] + pose[:3, :3] @ self.tool_offset
        if tcp[2] <= self._table_z:
            return self._finish("夹爪中心接近估算桌面，已停止")

        # 稳定性升级（桌面模式）：
        # 1) 横移阶段若球明显在滚动 -> 立即原地停住，等球完全静止再重新规划；
        # 2) 垂直下探阶段若球在滚动 -> 保持安全高度水平跟随，等球静止后再精瞄下探。
        if self._fixed_plane and ball is not None:
            if self.phase in ("raise", "approach") and ball_speed > 0.085:
                robot.hold_current_position()
                self._still_since = None
                self.phase = "wait_still"
                return f"移动中检测到球在滚动（{ball_speed * 1000:.0f} mm/s），暂停等待球静止"
            if self.phase == "final" and tcp[2] > self._target_ball[2] + 0.020:
                moved_far = float(np.linalg.norm(ball[:2] - self._target_ball[:2])) > 0.032
                if ball_speed > 0.065 or moved_far:
                    self._track_z_m = max(tcp[2], ball[2] + self.approach_m)
                    self._still_since = None
                    self.phase = "track_rolling"
                    return "下降中检测到球在滚动，切换水平跟随模式"

        # 桌面精瞄模式：垂直下探中段（距球心高度 > 25 mm）实时低通闭环修正 XY，消除近距离残余视差
        if (self._fixed_plane and self.phase == "final" and ball is not None
                and tcp[2] > self._target_ball[2] + 0.025):
            anchor = self._descent_anchor_xy if self._descent_anchor_xy is not None else self._target_ball[:2]
            if float(np.linalg.norm(ball[:2] - anchor)) <= 0.035:
                offset = self._rotation @ self.tool_offset
                updated = self._target_ball.copy()
                updated[:2] = 0.78 * self._target_ball[:2] + 0.22 * ball[:2]
                flange_u = updated - offset
                if robot.is_reachable(flange_u)[0]:
                    self._target_ball = updated
                    self._goals["final"] = flange_u
                    self._goals["lifting"] = flange_u + np.array([0.0, 0.0, self.lift_m])

        goal = self._goals[self.phase]
        delta = goal - pose[:3, 3]
        distance = float(np.linalg.norm(delta))
        rotation_ok = rotation_error_rad(self._rotation, pose[:3, :3]) <= STRICT_IK_ROTATION_TOL_RAD
        reached = distance <= self.tolerance_m and rotation_ok
        if self.phase == "final":
            # 桌面精瞄模式收紧到 3 mm，消除下探提前合爪误差。
            final_tol = 0.003 if self._fixed_plane else 0.005
            reached = (reached and distance <= final_tol
                       and np.linalg.norm(tcp - self._target_ball) <= max(final_tol, 0.8 * self.tolerance_m))
        if reached:
            if self.phase == "raise":
                self.phase = "approach"
                return "移动到球正上方"
            if self.phase == "approach":
                if self._fixed_plane and self._refine_count < 2:
                    self._refine_count += 1
                    robot.hold_current_position()
                    self._observations.clear()
                    self._refine_since = now + 0.22
                    self._refine_deadline = now + 1.8
                    self.phase = "refine"
                    return f"已到球上方，停稳进行第 {self._refine_count} 次精瞄"
                self._descent_anchor_xy = self._target_ball[:2].copy()
                self.phase = "final"
                return "从球正上方垂直下探"
            if self.phase == "lifting":
                return self._finish("已合爪并抬升，夹持待确认")

            robot.hold_current_position()
            if not self._fixed_plane:
                if self._ready_to_close_at is None:
                    self._ready_to_close_at = now
                if observation is None or observation.timestamp < self._ready_to_close_at:
                    return "夹爪已到位，等待新图像确认球心"
            robot.set_gripper_gap_mm(self._hold_gap_mm)
            self.gripper_open = False
            self.gripper_target_mm = self._hold_gap_mm
            self._settled_at = now + self.settle_sec
            self.phase = "closing"
            return "已下发合爪指令，等待后抬升"

        self._ready_to_close_at = None
        # 短笛卡尔步进让最后的接近和抬升沿预期方向运动。
        waypoint = pose[:3, 3] + delta * (0.02 / max(0.02, distance))
        if not robot.is_reachable(waypoint)[0]:
            return self._finish("夹取路径超出机械臂工作空间")
        ok, _ = robot.move_to_cartesian_pos(
            waypoint, fixed_rot=self._rotation, max_joint_vel_deg_s=self.max_joint_speed,
            dt=dt, strict_pose=True,
        )
        if not ok:
            return self._finish("机械臂无法继续沿夹取路径移动")
        return {
            "raise": "抬高夹爪至下探起点高度", "approach": "保持高度移动到球正上方",
            "final": "从球正上方垂直下探", "lifting": "夹爪正在抬升",
        }[self.phase]

    def _step_home(self, robot: RobotController, joints: np.ndarray, now: float, dt: float) -> str:
        if self._motion_deadline is None:
            if not self.home_only:
                try:
                    check_lookdown_pose(robot, self._view_joints, self.tool_offset, self._T_end_camera)
                except ValueError as exc:
                    return self._finish(str(exc))
            robot.hold_current_position()
            self._motion_deadline = now + np.max(np.abs(np.rad2deg(joints))) / self.max_joint_speed + 3.0
        if now > self._motion_deadline:
            stage = "归零" if self.phase == "home" else "移动到俯视位"
            return self._finish(f"{stage}未到位，已停止")

        target = np.zeros(6) if self.phase == "home" else self._view_joints
        sent = robot.step_toward_joint_positions(target, self.max_joint_speed, dt)
        arrived = sent and np.max(np.abs(np.rad2deg(joints - target))) <= 0.5
        if self.phase == "home":
            if not arrived:
                self._zero_seen_at = None
                return "机械臂正在归零"
            if self._zero_seen_at is None:
                self._zero_seen_at = now
            if now - self._zero_seen_at >= 0.2:
                if self.home_only:
                    return self._finish("已确认六轴归零")
                self.phase = "view"
                self._motion_deadline = now + np.max(np.abs(np.rad2deg(self._view_joints))) / self.max_joint_speed + 3.0
                return "已确认六轴归零，前往保存的俯视位"
            return "六轴已到零位，等待反馈稳定"

        if arrived:
            self._vision_since = now
            self.phase = "open"
            return "已到俯视位，准备开爪定位"
        return "已归零，正在前往保存的俯视位"
