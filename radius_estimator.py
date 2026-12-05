"""第二阶段核心模块：无尺子小球物理半径估计（明确区分像素半径 px、物理半径 mm 与距离 m）。

提供三种具有真实几何依据的方案：
- 方案 A（机械臂多视角运动标定）：小球静止放置，末端携带相机在多个已知位姿观测，
  通过多视角射线三角测量 + 非线性最小二乘联合优化恢复球心三维坐标与物理半径 R。
- 方案 B（A4 纸/已知尺寸参考平面标定）：通过 solvePnP 获取参考平面位姿，
  考虑透视倾角以及球心高出参考平面 R 的几何关系，精确求解物理半径 R。
- 方案 C（人工输入与确认）：支持终端确认、覆盖、重算并保存到 config.json。

禁止在缺少物理尺度依据时返回伪造的固定半径。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class MultiViewObservation:
    """单帧多视角标定观测：像素中心 (u, v)、像素半径 r_px 及该时刻相机在基座系下的位姿 T_base_camera (4x4, m)。"""

    u: float
    v: float
    radius_px: float
    T_base_camera: np.ndarray
    confidence: float = 1.0


@dataclass
class RadiusEstimateResult:
    """半径估计结果。"""

    success: bool
    radius_mm: Optional[float] = None
    uncertainty_mm: Optional[float] = None
    mean_radius_px: float = 0.0
    valid_samples: int = 0
    total_samples: int = 0
    method: str = ""
    ball_pos_base_m: Optional[np.ndarray] = None
    reprojection_err_px: Optional[float] = None
    message: str = ""


def _undistort_pixel_to_norm(u: float, v: float, K: np.ndarray, dist: np.ndarray) -> tuple[float, float]:
    """将像素坐标去畸变并转换到归一化相机平面 (x_n, y_n)。"""
    pt = np.array([[[u, v]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, K, dist)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def _effective_focal(K: np.ndarray) -> float:
    return 0.5 * (float(K[0, 0]) + float(K[1, 1]))


def predict_pixel_radius_from_sphere(
    p_cam_m: np.ndarray,
    radius_m: float,
    K: np.ndarray,
) -> float:
    """根据精确球体圆锥投影模型预测像素半径（考虑近距离球体轮廓外扩与偏离光轴）。"""
    x, y, z = float(p_cam_m[0]), float(p_cam_m[1]), float(p_cam_m[2])
    d = math.sqrt(x * x + y * y + z * z)
    if d <= radius_m * 1.02 or z <= 1e-4:
        return 0.0
    f = _effective_focal(K)
    # 球心在相机系下距离为 d，球体切线半顶角 sin(alpha) = R / d => tan(alpha) = R / sqrt(d^2 - R^2)
    # 偏离光轴角 theta 满足 cos(theta) = z / d，投影长短轴几何平均近似 f * (R / sqrt(d^2 - R^2)) * (d / z)^0.5
    tan_alpha = radius_m / math.sqrt(max(1e-12, d * d - radius_m * radius_m))
    off_axis_factor = math.sqrt(max(1.0, d / max(z, 1e-4)))
    return f * tan_alpha * off_axis_factor


def invert_radius_from_distance(
    p_cam_m: np.ndarray,
    radius_px: float,
    K: np.ndarray,
) -> float:
    """已知球心在相机系坐标 p_cam_m 和像素半径 radius_px，反推球体物理半径 (m)。"""
    x, y, z = float(p_cam_m[0]), float(p_cam_m[1]), float(p_cam_m[2])
    d = math.sqrt(x * x + y * y + z * z)
    if d <= 1e-4 or z <= 1e-4 or radius_px <= 0.0:
        return 0.0
    f = _effective_focal(K)
    off_axis_factor = math.sqrt(max(1.0, d / max(z, 1e-4)))
    tan_alpha = radius_px / max(f * off_axis_factor, 1e-6)
    # sin(alpha) = tan(alpha) / sqrt(1 + tan^2(alpha))
    sin_alpha = tan_alpha / math.sqrt(1.0 + tan_alpha * tan_alpha)
    return d * sin_alpha


def triangulate_rays_linear(origins: np.ndarray, dirs: np.ndarray) -> Optional[np.ndarray]:
    """线性最小二乘多视角射线交汇：min sum ||(I - d_i d_i^T)(P - o_i)||^2。"""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        dn = d / max(np.linalg.norm(d), 1e-12)
        M = eye3 - np.outer(dn, dn)
        A += M
        b += M @ o
    if np.linalg.cond(A) > 1e8:
        return None
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def estimate_radius_multiview_motion(
    observations: Sequence[MultiViewObservation],
    K: np.ndarray,
    dist: np.ndarray,
    min_baseline_m: float = 0.025,
    min_parallax_deg: float = 3.0,
) -> RadiusEstimateResult:
    """方案 A：利用机械臂多视角已知运动三角测量并联合优化小球物理半径。"""
    n_total = len(observations)
    if n_total < 4:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message=f"观测样本不足（当前 {n_total} 帧，至少需要 4 帧不同视角的有效观测）。",
        )

    K = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)

    origins = []
    dirs = []
    valid_obs: list[MultiViewObservation] = []

    for obs in observations:
        if obs.radius_px <= 2.0 or obs.T_base_camera.shape != (4, 4):
            continue
        xn, yn = _undistort_pixel_to_norm(obs.u, obs.v, K, dist)
        d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)
        R_bc = obs.T_base_camera[:3, :3]
        t_bc = obs.T_base_camera[:3, 3]
        d_base = R_bc @ d_cam
        origins.append(t_bc)
        dirs.append(d_base)
        valid_obs.append(obs)

    if len(valid_obs) < 4:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message="有效样本不足 4 帧，无法建立多视角几何约束。",
        )

    origins_arr = np.asarray(origins, dtype=np.float64)
    dirs_arr = np.asarray(dirs, dtype=np.float64)

    # 1. 检查基线长度与视差角是否足够（避免静止或纯旋转导致尺度不可观）
    diffs = origins_arr[:, None, :] - origins_arr[None, :, :]
    max_baseline = float(np.max(np.linalg.norm(diffs, axis=-1)))
    if max_baseline < min_baseline_m:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message=(
                f"相机位移基线过小（仅 {max_baseline * 1000:.1f} mm < {min_baseline_m * 1000:.1f} mm），"
                "缺少横向视差，无法可靠确定物理尺度。请让机械臂产生更明显的横向移动。"
            ),
        )

    p0 = triangulate_rays_linear(origins_arr, dirs_arr)
    if p0 is None:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message="多视角射线近乎平行，无法完成三角测量。",
        )

    # 检查最大视差角
    rays_to_p0 = p0[None, :] - origins_arr
    norms = np.linalg.norm(rays_to_p0, axis=1, keepdims=True)
    if np.any(norms < 0.03):
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message="三角测量初值异常（球心过近或位于相机后方）。",
        )
    unit_rays = rays_to_p0 / norms
    cos_mat = np.clip(unit_rays @ unit_rays.T, -1.0, 1.0)
    max_parallax_deg = float(np.degrees(np.arccos(np.min(cos_mat))))
    if max_parallax_deg < min_parallax_deg:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message=f"视角张角过小（仅 {max_parallax_deg:.1f}° < {min_parallax_deg:.1f}°），无法准确恢复尺度。",
        )

    # 2. 初始半径估计（取各视角中位数）
    init_radii = []
    for obs in valid_obs:
        T_cb = np.linalg.inv(obs.T_base_camera)
        p_cam = T_cb[:3, :3] @ p0 + T_cb[:3, 3]
        if p_cam[2] > 0.03:
            r_est = invert_radius_from_distance(p_cam, obs.radius_px, K)
            if 0.003 <= r_est <= 0.25:
                init_radii.append(r_est)
    if not init_radii:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message="无法从初始三角测量结果估算合理球半径，请检查手眼外参与相机内参。",
        )
    r0 = float(np.median(init_radii))

    # 3. 非线性最小二乘联合优化 [X, Y, Z, R]，采用 soft_l1 鲁棒损失抑制异常帧
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    T_cb_list = [np.linalg.inv(obs.T_base_camera) for obs in valid_obs]

    def residuals(params: np.ndarray, subset_idx: Sequence[int]) -> np.ndarray:
        P_base = params[:3]
        R_m = params[3]
        res = []
        for idx in subset_idx:
            obs = valid_obs[idx]
            T_cb = T_cb_list[idx]
            p_cam = T_cb[:3, :3] @ P_base + T_cb[:3, 3]
            z = max(float(p_cam[2]), 1e-3)
            u_pred = fx * (p_cam[0] / z) + cx
            v_pred = fy * (p_cam[1] / z) + cy
            r_pred = predict_pixel_radius_from_sphere(p_cam, R_m, K)
            w = math.sqrt(max(obs.confidence, 0.2))
            res.append(w * (u_pred - obs.u))
            res.append(w * (v_pred - obs.v))
            res.append(w * 1.4 * (r_pred - obs.radius_px))
        return np.asarray(res, dtype=np.float64)

    all_idx = list(range(len(valid_obs)))
    x0 = np.array([p0[0], p0[1], p0[2], r0], dtype=np.float64)
    lb = np.array([-5.0, -5.0, -5.0, 0.003], dtype=np.float64)
    ub = np.array([5.0, 5.0, 5.0, 0.25], dtype=np.float64)

    sol1 = least_squares(residuals, x0, args=(all_idx,), bounds=(lb, ub), loss="soft_l1", f_scale=3.0)
    P_opt = sol1.x[:3]
    R_opt = float(sol1.x[3])

    # 4. 按重投影误差剔除异常样本，再做一次精修
    per_err = []
    for idx, obs in enumerate(valid_obs):
        T_cb = T_cb_list[idx]
        p_cam = T_cb[:3, :3] @ P_opt + T_cb[:3, 3]
        if p_cam[2] <= 0.03:
            per_err.append(1e6)
            continue
        u_pred = fx * (p_cam[0] / p_cam[2]) + cx
        v_pred = fy * (p_cam[1] / p_cam[2]) + cy
        r_pred = predict_pixel_radius_from_sphere(p_cam, R_opt, K)
        err = math.sqrt((u_pred - obs.u) ** 2 + (v_pred - obs.v) ** 2 + (r_pred - obs.radius_px) ** 2)
        per_err.append(err)

    err_arr = np.asarray(per_err, dtype=np.float64)
    med_err = float(np.median(err_arr))
    mad = float(np.median(np.abs(err_arr - med_err))) + 1e-6
    thresh = max(8.0, med_err + 3.0 * 1.4826 * mad)
    inlier_idx = [i for i, e in enumerate(per_err) if e <= thresh]

    if len(inlier_idx) < 4:
        inlier_idx = list(np.argsort(err_arr)[: max(4, len(valid_obs) // 2)])

    sol2 = least_squares(residuals, sol1.x, args=(inlier_idx,), bounds=(lb, ub), loss="linear")
    P_final = sol2.x[:3]
    R_final_m = float(sol2.x[3])

    # 5. 计算各有效样本的半径离散度（不确定度）和平均像素半径
    r_samples_mm = []
    px_samples = []
    reproj_errs = []
    for idx in inlier_idx:
        obs = valid_obs[idx]
        T_cb = T_cb_list[idx]
        p_cam = T_cb[:3, :3] @ P_final + T_cb[:3, 3]
        if p_cam[2] <= 0.03:
            continue
        r_i = invert_radius_from_distance(p_cam, obs.radius_px, K) * 1000.0
        r_samples_mm.append(r_i)
        px_samples.append(obs.radius_px)
        u_pred = fx * (p_cam[0] / p_cam[2]) + cx
        v_pred = fy * (p_cam[1] / p_cam[2]) + cy
        reproj_errs.append(math.hypot(u_pred - obs.u, v_pred - obs.v))

    if len(r_samples_mm) < 3:
        return RadiusEstimateResult(
            success=False,
            total_samples=n_total,
            method="方案A：机械臂多视角运动标定",
            message="剔除异常帧后有效样本不足，请重新采集。",
        )

    uncert_mm = float(np.std(r_samples_mm, ddof=1)) if len(r_samples_mm) > 1 else 0.0
    return RadiusEstimateResult(
        success=True,
        radius_mm=round(R_final_m * 1000.0, 2),
        uncertainty_mm=round(uncert_mm, 2),
        mean_radius_px=round(float(np.mean(px_samples)), 2),
        valid_samples=len(r_samples_mm),
        total_samples=n_total,
        method="方案A：机械臂多视角运动标定",
        ball_pos_base_m=P_final,
        reprojection_err_px=round(float(np.mean(reproj_errs)), 2),
        message=f"标定成功（最大基线 {max_baseline * 1000:.1f} mm，最大视差 {max_parallax_deg:.1f}°）。",
    )


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """将四边形四个角点按 [左上, 右上, 右下, 左下] 顺时针排序。"""
    pts = pts.reshape(4, 2).astype(np.float64)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float64)
    ordered[0] = pts[np.argmin(s)]      # TL
    ordered[2] = pts[np.argmax(s)]      # BR
    ordered[1] = pts[np.argmin(diff)]   # TR
    ordered[3] = pts[np.argmax(diff)]   # BL
    return ordered


def detect_a4_paper_corners(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """在图像中检测标准白色 A4 纸的四个角点（用于方案 B 建立物理尺度）。"""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    min_area = 0.06 * w * h

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = _order_quad_corners(approx)
    return best_quad


def estimate_radius_from_reference_plane(
    ball_u: float,
    ball_v: float,
    ball_radius_px: float,
    quad_corners_px: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    paper_width_mm: float = 210.0,
    paper_height_mm: float = 297.0,
) -> RadiusEstimateResult:
    """方案 B：基于已知尺寸参考平面（默认 A4 纸 210x297 mm）估算放置其上的小球物理半径。

    同时考虑：
    1. 参考平面的透视倾角（通过 solvePnP 获取平面在相机系下的旋转和平移）；
    2. 球心高于参考平面 +R 的高度差（即球心位于 z_plane = R 的平行平面上）。
    """
    K = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    corners = _order_quad_corners(quad_corners_px)

    # 判断图像中矩形长边方向，确保与 (paper_width_mm, paper_height_mm) 匹配
    w_px = 0.5 * (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]))
    h_px = 0.5 * (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1]))
    short_m = min(paper_width_mm, paper_height_mm) / 1000.0
    long_m = max(paper_width_mm, paper_height_mm) / 1000.0
    if w_px >= h_px:
        W_m, H_m = long_m, short_m
    else:
        W_m, H_m = short_m, long_m

    obj_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [W_m, 0.0, 0.0],
            [W_m, H_m, 0.0],
            [0.0, H_m, 0.0],
        ],
        dtype=np.float64,
    )

    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return RadiusEstimateResult(
            success=False,
            method="方案B：A4纸/参考平面尺度标定",
            message="参考平面位姿求解 (solvePnP) 失败。",
        )

    R_cp, _ = cv2.Rodrigues(rvec)
    t_cp = tvec.reshape(3)
    # 平面法向量（确保指向相机一侧，即与 -t_cp 同向，球放在面向相机的一侧）
    normal = R_cp[:, 2]
    if float(np.dot(normal, t_cp)) > 0.0:
        normal = -normal

    # 球心射线方向（相机系单位向量）
    xn, yn = _undistort_pixel_to_norm(ball_u, ball_v, K, dist)
    ray = np.array([xn, yn, 1.0], dtype=np.float64)
    ray /= np.linalg.norm(ray)

    denom = float(np.dot(normal, ray))
    if abs(denom) < 1e-4:
        return RadiusEstimateResult(
            success=False,
            method="方案B：A4纸/参考平面尺度标定",
            message="相机视线与参考平面近乎平行，无法交汇求解。",
        )

    # 平面方程: normal . (P - t_cp) = R_m  (球心在参考平面法向正侧高度 R_m 处)
    # 射线 P = s * ray  =>  s(R_m) = (normal . t_cp + R_m) / (normal . ray)
    nt = float(np.dot(normal, t_cp))

    def radius_residual(r_arr: np.ndarray) -> np.ndarray:
        R_m = float(r_arr[0])
        s = (nt + R_m) / denom
        if s <= R_m * 1.05:
            return np.array([1e3], dtype=np.float64)
        p_cam = s * ray
        r_pred = predict_pixel_radius_from_sphere(p_cam, R_m, K)
        return np.array([r_pred - ball_radius_px], dtype=np.float64)

    # 初始猜测（忽略高度差）
    s0 = nt / denom
    if s0 <= 0.05:
        return RadiusEstimateResult(
            success=False,
            method="方案B：A4纸/参考平面尺度标定",
            message="参考平面位于相机后方或过近，请调整拍摄视角。",
        )
    r_init = float(np.clip(invert_radius_from_distance(s0 * ray, ball_radius_px, K), 0.004, 0.18))
    sol = least_squares(radius_residual, np.array([r_init]), bounds=([0.003], [0.20]))
    R_final_m = float(sol.x[0])

    return RadiusEstimateResult(
        success=True,
        radius_mm=round(R_final_m * 1000.0, 2),
        uncertainty_mm=None,
        mean_radius_px=round(ball_radius_px, 2),
        valid_samples=1,
        total_samples=1,
        method="方案B：A4纸/参考平面尺度标定",
        message="已结合参考平面透视姿态与球心高度偏置完成物理半径计算。",
    )


def aggregate_plane_estimates(results: Sequence[RadiusEstimateResult]) -> RadiusEstimateResult:
    """汇总多帧 A4 纸参考平面标定结果并计算均值与不确定度。"""
    valid = [r for r in results if r.success and r.radius_mm is not None]
    if not valid:
        return RadiusEstimateResult(
            success=False,
            total_samples=len(results),
            method="方案B：A4纸/参考平面尺度标定",
            message="未采集到有效的参考平面与小球样本。",
        )
    radii = np.array([r.radius_mm for r in valid], dtype=np.float64)
    pxs = np.array([r.mean_radius_px for r in valid], dtype=np.float64)

    # MAD 剔除离群帧
    med = float(np.median(radii))
    mad = float(np.median(np.abs(radii - med))) + 1e-6
    keep = np.abs(radii - med) <= max(2.5, 3.0 * 1.4826 * mad)
    if np.sum(keep) >= 1:
        radii = radii[keep]
        pxs = pxs[keep]

    uncert = float(np.std(radii, ddof=1)) if len(radii) > 1 else 0.0
    return RadiusEstimateResult(
        success=True,
        radius_mm=round(float(np.mean(radii)), 2),
        uncertainty_mm=round(uncert, 2),
        mean_radius_px=round(float(np.mean(pxs)), 2),
        valid_samples=len(radii),
        total_samples=len(results),
        method="方案B：A4纸/参考平面尺度标定",
        message="多帧 A4 纸参考平面半径标定完成。",
    )


def apply_radius_to_config(
    cfg: dict[str, Any],
    radius_mm: float,
    uncertainty_mm: Optional[float],
    method: str,
    valid_samples: int = 1,
) -> dict[str, Any]:
    """将确认后的小球物理半径写入配置字典。"""
    cfg.setdefault("ball", {})
    cfg["ball"]["radius_mm"] = round(float(radius_mm), 2)
    cfg["ball"]["radius_uncertainty_mm"] = round(float(uncertainty_mm), 2) if uncertainty_mm is not None else None
    cfg["ball"]["calibration_method"] = method
    cfg["ball"]["calibration_samples"] = int(valid_samples)
    cfg["ball"]["calibration_time"] = datetime.now().isoformat(timespec="seconds")
    return cfg


def interactive_confirm_radius(result: RadiusEstimateResult) -> tuple[str, Optional[float]]:
    """控制台交互确认自动估算的小球物理半径。

    返回:
        ("accept", radius_mm)  用户直接回车接受或输入新数值
        ("retry", None)        用户输入 R 重新估算
        ("cancel", None)       用户取消
    """
    print("\n----------------------------------------")
    if result.success and result.radius_mm is not None:
        print("检测到小球")
        print(f"平均像素半径：{result.mean_radius_px:.2f} px")
        print(f"估算实际半径：{result.radius_mm:.2f} mm")
        if result.uncertainty_mm is not None:
            print(f"估算不确定度：{result.uncertainty_mm:.2f} mm")
        else:
            print("估算不确定度：单帧观测，建议多帧采集以评估误差")
        print(f"有效样本数量：{result.valid_samples}")
        print(f"估算方法：{result.method}")
        if result.message:
            print(f"说明：{result.message}")
    else:
        print("自动估算未能确定真实物理尺度！")
        print(f"原因：{result.message}")
        print("提示：单张普通 RGB 图像在缺少已知尺度时，无法唯一确定小球实际半径。")
    print("----------------------------------------")

    while True:
        if result.success and result.radius_mm is not None:
            prompt = (
                "请输入实际半径（单位 mm）\n"
                "直接回车使用自动估算值，输入 R 重新估算，输入 Q 取消："
            )
        else:
            prompt = (
                "请手动输入实际半径（单位 mm），输入 R 重新估算，输入 Q 取消："
            )
        try:
            raw = input(prompt).strip()
        except EOFError:
            return ("accept", result.radius_mm) if result.success else ("cancel", None)

        if raw == "":
            if result.success and result.radius_mm is not None:
                return "accept", float(result.radius_mm)
            print("当前没有可用的自动估算值，请输入有效数值（mm）或输入 R 重试。")
            continue
        if raw.lower() == "r":
            return "retry", None
        if raw.lower() == "q":
            return "cancel", None
        try:
            val = float(raw)
            if 3.0 <= val <= 200.0:
                return "accept", val
            print("输入超出合理范围（3 ~ 200 mm），请重新输入。")
        except ValueError:
            print("无效输入，请输入数字（单位 mm）、回车、R 或 Q。")
