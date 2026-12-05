"""第五阶段核心模块：抛体轨迹预测与机械臂接球点规划。

核心算法：
1. 带重力加速度模型 [0, 0, -g] 的三维卡尔曼滤波（含马氏距离/残差异常点剔除）。
2. 滑动窗口加权抛物线最小二乘拟合（与卡尔曼估计融合，提升初速度估计精度）。
3. 系统总延迟补偿（图像采集 + 视觉识别 + CAN 通信延迟）。
4. 固定接球平面（x 平面或下降段 z 平面）与可达空间动态拦截点计算，
   输出预测接球位置、剩余到达时间、机械臂所需到达时间、可达性及不确定度。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class TrajectoryState:
    """小球当前估计运动状态（基座坐标系，单位 m 和 m/s）。"""

    valid: bool
    timestamp: float = 0.0
    pos_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_m_s: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    uncertainty_m: float = 1.0
    num_points: int = 0
    is_flying: bool = False


@dataclass
class CatchPlan:
    """接球规划结果。"""

    feasible: bool
    catch_pos_base_m: Optional[np.ndarray] = None
    time_to_catch_sec: float = 0.0
    arm_travel_time_sec: float = 0.0
    margin_sec: float = 0.0
    uncertainty_m: float = 1.0
    predicted_points_base_m: list[np.ndarray] = field(default_factory=list)
    reason: str = ""
    arrival_timestamp: Optional[float] = None  # 与图像帧同一单调时钟


class BallTrajectoryPredictor:
    """带重力模型的三维轨迹预测与接球点规划器。"""

    def __init__(self, catcher_cfg: dict[str, Any], window_size: int = 24) -> None:
        self.cfg = catcher_cfg
        self.g = float(catcher_cfg.get("gravity_m_s2", 9.81))
        self.window_size = int(window_size)

        # 卡尔曼状态 x = [px, py, pz, vx, vy, vz]^T
        self._x = np.zeros(6, dtype=np.float64)
        self._P = np.eye(6, dtype=np.float64) * 1.0
        self._initialized = False
        self._last_t: Optional[float] = None

        # 滑动窗口历史样本 (timestamp, pos_3d)
        self._history: deque[tuple[float, np.ndarray]] = deque(maxlen=self.window_size)
        self._visual_history: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._x[:] = 0.0
        self._P = np.eye(6, dtype=np.float64) * 1.0
        self._initialized = False
        self._last_t = None
        self._history.clear()
        self._visual_history.clear()

    def _kf_predict(self, dt: float) -> None:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # 重力加速度控制项
        u = np.array([0.0, 0.0, -0.5 * self.g * dt * dt, 0.0, 0.0, -self.g * dt], dtype=np.float64)
        self._x = F @ self._x + u

        # 过程噪声（考虑空气阻力及轻微模型误差）
        q_pos = 1e-4 + 0.02 * (dt ** 3)
        q_vel = 5e-3 + 0.35 * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        self._P = F @ self._P @ F.T + Q

    def update(self, pos_base_m: np.ndarray, timestamp: float, meas_std_m: float = 0.025, *,
               T_base_camera: Optional[np.ndarray] = None, pos_camera_m: Optional[np.ndarray] = None) -> TrajectoryState:
        """输入一帧基座系下的三维球心坐标，返回融合后的运动状态估计。"""
        z = np.asarray(pos_base_m, dtype=np.float64).reshape(3)
        t = float(timestamp)

        # 若时间间隔过大（如新一次抛球），重置滤波器
        if self._last_t is not None and (t - self._last_t) > 0.45:
            self.reset()

        if not self._initialized:
            self._x[:3] = z
            self._x[3:] = 0.0
            self._P = np.diag([0.01, 0.01, 0.01, 4.0, 4.0, 4.0])
            self._initialized = True
            self._last_t = t
            self._history.append((t, z.copy()))
            self._record_observation(t, T_base_camera, pos_camera_m)
            return self.get_state(t)

        if self._last_t is None or t <= self._last_t:
            return self.get_state()
        dt = t - self._last_t
        self._kf_predict(dt)

        # 异常点门限检查（新息过大则拒绝该离群观测）
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.eye(3, dtype=np.float64) * (meas_std_m ** 2)
        y = z - H @ self._x
        S = H @ self._P @ H.T + R
        mahal_sq = float(y.T @ np.linalg.solve(S, y))

        # 超过 4.5-sigma 门限且已有足够历史点数时，视为单帧误检/跳变异常点
        if len(self._history) >= 4 and mahal_sq > 25.0 and float(np.linalg.norm(y)) > 0.25:
            self._last_t = t
            return self.get_state(t)

        K = self._P @ H.T @ np.linalg.inv(S)
        self._x = self._x + K @ y
        self._P = (np.eye(6) - K @ H) @ self._P
        self._last_t = t
        self._history.append((t, z.copy()))
        self._record_observation(t, T_base_camera, pos_camera_m)

        # 当窗口点数足够时，用加权抛物线拟合校准速度与位置
        fit = self._fit_sliding_window(t)
        if fit is not None:
            pos_fit, vel_fit, rms_err = fit
            if rms_err < 0.12:
                pos_fit, vel_fit = self._refine_reprojection(t, pos_fit, vel_fit)
                # 融合卡尔曼与窗口抛物线拟合（窗口越大越信任抛物线全局拟合）
                w_fit = min(0.80, 0.45 + 0.025 * len(self._history))
                self._x[:3] = (1.0 - w_fit) * self._x[:3] + w_fit * pos_fit
                self._x[3:] = (1.0 - w_fit) * self._x[3:] + w_fit * vel_fit

        return self.get_state(t)

    def _record_observation(self, timestamp, T_base_camera, pos_camera_m):
        if T_base_camera is not None and pos_camera_m is not None and pos_camera_m[2] > 0.05:
            rotation = T_base_camera[:3, :3].T
            camera_from_base = np.column_stack((rotation, -rotation @ T_base_camera[:3, 3]))
            # Center bearing plus inverse depth from the known sphere size.
            observed = np.array([pos_camera_m[0], pos_camera_m[1], 0.20]) / pos_camera_m[2]
            self._visual_history.append((timestamp, camera_from_base, observed))

    def _refine_reprojection(self, timestamp, position, velocity):
        """Refine the linear ballistic estimate in each exposure's camera frame."""
        observations = list(self._visual_history)
        if len(observations) < 6 or abs(observations[-1][0] - timestamp) > 1e-6:
            return position, velocity
        offsets = np.array([sample[0] - timestamp for sample in observations])
        transforms = np.stack([sample[1] for sample in observations])
        observed = np.stack([sample[2] for sample in observations])
        gravity_term = np.zeros((len(offsets), 3))
        gravity_term[:, 2] = -0.5 * self.g * offsets**2
        rotation, translation = transforms[:, :, :3], transforms[:, :, 3]

        def residual(parameters):
            points = parameters[:3] + offsets[:, None] * parameters[3:] + gravity_term
            camera_points = np.einsum('nij,nj->ni', rotation, points) + translation
            depth = camera_points[:, 2]
            if np.any(depth <= 0.05):
                return None, None
            projected = camera_points.copy()
            projected[:, 2] = 0.20
            projected /= depth[:, None]
            derivative = -projected[:, :, None] * rotation[:, 2:3, :]
            derivative[:, :2, :] += rotation[:, :2, :]
            derivative /= depth[:, None, None]
            jac = np.concatenate((derivative, offsets[:, None, None] * derivative), axis=2)
            return (projected - observed), jac

        params = np.concatenate((position, velocity))
        for _ in range(2):
            error, jac = residual(params)
            if error is None:
                break
            weights = np.sqrt(np.minimum(1.0, 0.025 / np.maximum(np.linalg.norm(error, axis=1), 1e-9)))
            design = (jac * weights[:, None, None]).reshape(-1, 6)
            delta, _, rank, _ = np.linalg.lstsq(design, (-error * weights[:, None]).ravel(), rcond=None)
            if rank < 6 or np.linalg.norm(delta[:3]) > 0.15:
                break
            updated_error, _ = residual(params + delta)
            if updated_error is None or np.linalg.norm(updated_error * weights[:, None]) >= np.linalg.norm(error * weights[:, None]):
                break
            params += delta
        return params[:3], params[3:]

    def _fit_sliding_window(self, t_ref: float) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
        """滑动窗口加权抛物线拟合（最新观测权重更高），解析求解 t_ref 时刻的位置与速度。"""
        n = len(self._history)
        if n < int(self.cfg.get("min_track_points", 6)):
            return None

        ts = np.array([item[0] - t_ref for item in self._history], dtype=np.float64)
        pts = np.array([item[1] for item in self._history], dtype=np.float64)
        span = float(ts[-1] - ts[0])
        if span < 0.04:
            return None

        # 指数衰减权重：越接近当前时刻权重越高
        w = np.exp(ts / max(span, 0.1))
        W = np.diag(w)
        # 线性模型: x(dt) = x0 + vx * dt, y(dt) = y0 + vy * dt, z(dt) + 0.5*g*dt^2 = z0 + vz * dt
        A = np.column_stack([np.ones(n), ts])
        AtWA = A.T @ W @ A
        if np.linalg.cond(AtWA) > 1e8:
            return None

        rhs_x = pts[:, 0]
        rhs_y = pts[:, 1]
        rhs_z = pts[:, 2] + 0.5 * self.g * (ts ** 2)

        sol_x = np.linalg.solve(AtWA, A.T @ (w * rhs_x))
        sol_y = np.linalg.solve(AtWA, A.T @ (w * rhs_y))
        sol_z = np.linalg.solve(AtWA, A.T @ (w * rhs_z))

        pos_fit = np.array([sol_x[0], sol_y[0], sol_z[0]], dtype=np.float64)
        vel_fit = np.array([sol_x[1], sol_y[1], sol_z[1]], dtype=np.float64)

        # 计算拟合残差 RMS
        pred_x = sol_x[0] + sol_x[1] * ts
        pred_y = sol_y[0] + sol_y[1] * ts
        pred_z = sol_z[0] + sol_z[1] * ts - 0.5 * self.g * (ts ** 2)
        errs = np.sqrt((pred_x - pts[:, 0]) ** 2 + (pred_y - pts[:, 1]) ** 2 + (pred_z - pts[:, 2]) ** 2)
        rms_err = float(np.sqrt(np.mean(errs ** 2)))
        return pos_fit, vel_fit, rms_err

    def get_state(self, now: Optional[float] = None) -> TrajectoryState:
        if not self._initialized:
            return TrajectoryState(valid=False)
        pos = self._x[:3].copy()
        vel = self._x[3:].copy()
        t_cur = self._last_t or 0.0
        if now is not None and now > t_cur:
            dt = now - t_cur
            pos = self.predict_position(pos, vel, dt)
            vel = vel + np.array([0.0, 0.0, -self.g * dt], dtype=np.float64)
            t_cur = now

        pos_uncert = float(math.sqrt(max(0.0, np.trace(self._P[:3, :3]))))
        speed = float(np.linalg.norm(vel))
        return TrajectoryState(
            valid=True,
            timestamp=t_cur,
            pos_m=pos,
            vel_m_s=vel,
            uncertainty_m=pos_uncert,
            num_points=len(self._history),
            is_flying=speed > 0.35 and len(self._history) >= 4,
        )

    def predict_position(self, pos0: np.ndarray, vel0: np.ndarray, dt: float) -> np.ndarray:
        return np.array(
            [
                pos0[0] + vel0[0] * dt,
                pos0[1] + vel0[1] * dt,
                pos0[2] + vel0[2] * dt - 0.5 * self.g * dt * dt,
            ],
            dtype=np.float64,
        )

    def rollout_trajectory(self, horizon_sec: float = 1.2, step_sec: float = 0.04) -> list[np.ndarray]:
        """预测未来一段时间的抛体轨迹点列（基座系）。"""
        st = self.get_state()
        if not st.valid:
            return []
        pts = []
        t = 0.0
        while t <= horizon_sec + 1e-6:
            p = self.predict_position(st.pos_m, st.vel_m_s, t)
            if p[2] < -0.2:
                break
            pts.append(p)
            t += step_sec
        return pts

    def plan_catch(
        self,
        reachability_fn: Callable[[np.ndarray], tuple[bool, float]],
        latency_override_sec: Optional[float] = None,
        *,
        fixed_plane_only: bool = False,
    ) -> CatchPlan:
        """计算机械臂可达且能及时到达的接球点。

        支持：
        - fixed_plane_x：优先求解小球穿过固定接球平面 x = catch_plane_x_m 的时刻与坐标；
        - fixed_plane_z：优先求解小球下降段穿过固定高度平面 z = catch_plane_z_m 的时刻与坐标；
        - 若固定平面不可达，则沿预测轨迹搜索最优可达接球点。
        """
        st = self.get_state()
        min_pts = int(self.cfg.get("min_track_points", 6))
        if not st.valid or st.num_points < min_pts:
            return CatchPlan(feasible=False, reason=f"有效轨迹点不足（{st.num_points}/{min_pts}）")

        latency = float(
            latency_override_sec if latency_override_sec is not None else self.cfg.get("system_latency_sec", 0.045)
        )
        t_min = float(self.cfg.get("min_lead_time_sec", 0.12))
        t_max = float(self.cfg.get("max_lead_time_sec", 1.50))
        traj_pts = self.rollout_trajectory(horizon_sec=t_max, step_sec=0.04)
        if fixed_plane_only and not st.is_flying:
            return CatchPlan(False, predicted_points_base_m=traj_pts, reason="等待有效飞行轨迹")

        mode = str(self.cfg.get("catch_mode", "fixed_plane_x"))
        candidate_times: list[float] = []

        if mode == "fixed_plane_x":
            plane_x = float(self.cfg.get("catch_plane_x_m", 0.35))
            vx = float(st.vel_m_s[0])
            if abs(vx) > 0.15:
                t_hit = (plane_x - float(st.pos_m[0])) / vx
                if t_min <= t_hit <= t_max:
                    candidate_times.append(t_hit)
        elif mode == "fixed_plane_z":
            plane_z = float(self.cfg.get("catch_plane_z_m", 0.32))
            # 解方程 z0 + vz*t - 0.5*g*t^2 = plane_z，取下降段正根
            a = 0.5 * self.g
            b = -float(st.vel_m_s[2])
            c = plane_z - float(st.pos_m[2])
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                t_desc = (-b + sqrt_d) / (2.0 * a)
                if t_min <= t_desc <= t_max:
                    candidate_times.append(t_desc)

        # 同时补充时间网格候选（用于固定平面不可达时的动态接球扩展）
        if not fixed_plane_only:
            for t_grid in np.linspace(t_min, t_max, 28):
                candidate_times.append(float(t_grid))
        if not candidate_times:
            return CatchPlan(False, predicted_points_base_m=traj_pts, reason="球未在有效时间内穿过接球平面")

        best_plan: Optional[CatchPlan] = None
        for idx, t_catch in enumerate(candidate_times):
            p_catch = self.predict_position(st.pos_m, st.vel_m_s, t_catch)
            reachable, arm_time = reachability_fn(p_catch)
            if not reachable:
                continue
            margin = t_catch - arm_time - latency
            # 位置不确定度随预测时长增长
            uncert = st.uncertainty_m + 0.04 * t_catch
            if margin >= 0.0:
                plan = CatchPlan(
                    feasible=True,
                    catch_pos_base_m=p_catch,
                    time_to_catch_sec=round(t_catch, 3),
                    arm_travel_time_sec=round(arm_time, 3),
                    margin_sec=round(margin, 3),
                    uncertainty_m=round(uncert, 4),
                    predicted_points_base_m=traj_pts,
                    reason="固定平面接球" if idx == 0 and mode.startswith("fixed_plane") else "可达空间动态接球",
                    arrival_timestamp=st.timestamp + t_catch,
                )
                # 优先采用第一个满足条件的固定平面点；否则取时间裕度最稳健且不确定度较低的点
                if idx == 0 and mode.startswith("fixed_plane"):
                    return plan
                if best_plan is None or (plan.margin_sec > best_plan.margin_sec and plan.uncertainty_m < 0.15):
                    best_plan = plan

        if best_plan is not None:
            return best_plan
        return CatchPlan(
            feasible=False,
            predicted_points_base_m=traj_pts,
            uncertainty_m=round(st.uncertainty_m, 4),
            reason="预测轨迹未进入机械臂可达空间或来不及到达",
        )
