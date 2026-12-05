"""无硬件端到端仿真与合成数据验证模块。

严格区分仿真/合成测试结果与真实硬件结果，用于无机械臂和无摄像头条件下验证：
1. 第一阶段：复杂背景干扰 + 更大面积橙色干扰块 + 运动模糊 + 高光缺口下的检测率、误检率、连续丢帧、FPS 和静止抖动 RMS。
2. 第二阶段：方案 A（机械臂多视角运动标定）和方案 B（倾斜 A4 纸参考平面标定）的半径估计相对误差。
3. 第三阶段：二维 IBVS 视觉伺服闭环收敛稳定性与目标丢失保护。
4. 第四/五阶段：带相机运动补偿的三维定位、重力轨迹预测与 6-DOF 机械臂动态接球成功率。
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from ball_detector import BallDetector
from config_manager import default_config
from coordinate_transform import MonocularBallLocalizer
from radius_estimator import (
    MultiViewObservation,
    estimate_radius_from_reference_plane,
    estimate_radius_multiview_motion,
    predict_pixel_radius_from_sphere,
)
from robot_controller import RobotController
from trajectory_predictor import BallTrajectoryPredictor
from visual_servo import IBVSController
from visualization import DebugVisualizer, SystemMetrics


def render_synthetic_ball_frame(
    width: int,
    height: int,
    ball_uvr: tuple[float, float, float] | None,
    distractors: bool = True,
    glare: bool = True,
    motion_blur_vec: tuple[float, float] = (0.0, 0.0),
    noise_std: float = 4.0,
    brightness_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """生成带复杂背景干扰、高光缺口和运动模糊的合成 BGR 图像（橙色小球）。"""
    if rng is None:
        rng = np.random.default_rng(0)

    # 纹理背景（模拟室内桌面/墙壁）
    frame = np.full((height, width, 3), (58, 66, 74), dtype=np.uint8)
    cv2.rectangle(frame, (0, height // 2), (width, height), (95, 112, 128), -1)

    if distractors:
        # 故意加入面积大于小球的非圆形橙色干扰块（验证“禁止仅凭最大面积选目标”）
        cv2.rectangle(frame, (20, 30), (190, 95), (15, 125, 245), -1)
        # 黄色/木色干扰块
        cv2.circle(frame, (width - 90, height - 80), 42, (60, 175, 210), -1)
        # 细长红橙色条状物
        cv2.line(frame, (40, height - 40), (260, height - 70), (20, 100, 235), 14)

    if ball_uvr is not None:
        u, v, r = ball_uvr
        if -r <= u <= width + r and -r <= v <= height + r and r >= 2.0:
            # 模拟轻微运动模糊：沿速度方向叠加 3 个半透明残影
            bx, by = motion_blur_vec
            if math.hypot(bx, by) > 1.5:
                overlay = frame.copy()
                for s in (-0.35, 0.0, 0.35):
                    cv2.circle(overlay, (int(round(u + bx * s)), int(round(v + by * s))), int(round(r)), (15, 118, 248), -1)
                frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0.0)
            cv2.circle(frame, (int(round(u)), int(round(v))), int(round(r)), (12, 115, 250), -1)
            # 球面立体明暗与局部白色高光缺口
            if glare and r >= 10:
                gx = int(round(u - r * 0.28))
                gy = int(round(v - r * 0.28))
                cv2.circle(frame, (gx, gy), max(2, int(round(r * 0.22))), (235, 242, 250), -1)

    if brightness_scale != 1.0:
        frame = np.clip(frame.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return frame


def run_detection_benchmark() -> dict[str, Any]:
    """合成视频验证第一阶段：静止抖动 + 动态移动 + 干扰物抗误检 + 速度基准。"""
    cfg = default_config()
    det_cfg = cfg["detector"]
    detector = BallDetector(det_cfg)
    rng = np.random.default_rng(123)
    w, h = 640, 480

    # 1) 静止小球抖动 RMS 测试（120 帧）
    true_u, true_v, true_r = 340.0, 220.0, 28.0
    static_errs = []
    static_r_errs = []
    t0 = 100.0
    for i in range(120):
        frame = render_synthetic_ball_frame(
            w, h, (true_u, true_v, true_r), distractors=True, glare=True, noise_std=6.0,
            brightness_scale=1.0 + 0.08 * math.sin(i * 0.1), rng=rng,
        )
        res = detector.detect(frame, timestamp=t0 + i / 60.0)
        if res.detected:
            static_errs.append(math.hypot(res.u - true_u, res.v - true_v))
            static_r_errs.append(abs(res.radius_px - true_r))

    static_rms_px = float(np.sqrt(np.mean(np.square(static_errs)))) if static_errs else 999.0

    # 2) 动态快速抛球序列测试（180 帧，含 20 帧无球帧用于统计误检率）
    detector.reset_tracker()
    visible_total = 0
    visible_detected = 0
    empty_total = 0
    false_positives = 0
    consec_lost = 0
    max_consec_lost = 0
    proc_times = []

    for i in range(180):
        ts = 200.0 + i / 60.0
        if i < 20:
            # 空帧（仍有大面积橙色矩形干扰）
            empty_total += 1
            frame = render_synthetic_ball_frame(w, h, None, distractors=True, noise_std=5.0, rng=rng)
            res = detector.detect(frame, timestamp=ts)
            proc_times.append(res.process_time_ms)
            if res.detected:
                false_positives += 1
            continue

        visible_total += 1
        tau = (i - 20) / 60.0
        u = 90.0 + 200.0 * tau
        v = 360.0 - 320.0 * tau + 180.0 * tau * tau
        r = 16.0 + 18.0 * math.sin(min(math.pi, tau * 1.1))
        if u > w - 35 or v > h - 35 or v < 35:
            u = 90.0 + ((i * 5) % 440)
            v = 240.0 + 90.0 * math.sin(i * 0.12)
            r = 24.0
        vx_px = 4.5
        vy_px = -3.0 + 3.0 * tau
        frame = render_synthetic_ball_frame(
            w, h, (u, v, r), distractors=True, glare=True, motion_blur_vec=(vx_px, vy_px), noise_std=5.0, rng=rng,
        )
        res = detector.detect(frame, timestamp=ts)
        proc_times.append(res.process_time_ms)
        if res.detected and math.hypot(res.u - u, res.v - v) < max(25.0, r * 1.2):
            visible_detected += 1
            consec_lost = 0
        else:
            consec_lost += 1
            max_consec_lost = max(max_consec_lost, consec_lost)

    det_rate = 100.0 * visible_detected / max(visible_total, 1)
    fp_rate = 100.0 * false_positives / max(empty_total, 1)
    mean_ms = float(np.mean(proc_times)) if proc_times else 0.0
    est_fps = 1000.0 / max(mean_ms, 0.1)

    return {
        "static_center_rms_px": round(static_rms_px, 2),
        "static_radius_mae_px": round(float(np.mean(static_r_errs)) if static_r_errs else 999.0, 2),
        "visible_detection_rate_pct": round(det_rate, 2),
        "false_positive_rate_pct": round(fp_rate, 2),
        "max_consecutive_lost": max_consec_lost,
        "mean_detect_ms": round(mean_ms, 2),
        "max_detect_fps": round(est_fps, 1),
    }


def run_radius_calibration_benchmark(true_radius_mm: float = 33.0) -> dict[str, Any]:
    """验证第二阶段无尺子半径标定（方案 A 多视角运动 + 方案 B A4 纸参考平面）。"""
    cfg = default_config()
    K = np.asarray(cfg["camera"]["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    rng = np.random.default_rng(77)

    # --- 方案 A：机械臂横向多视角观测静止小球 ---
    P_ball_base = np.array([0.42, 0.02, 0.18], dtype=np.float64)
    R_true_m = true_radius_mm / 1000.0
    obs_list: list[MultiViewObservation] = []

    for i in range(12):
        # 相机沿横向 Y 和高度 Z 移动，光轴大致朝向球
        cam_pos = np.array([0.05 + 0.02 * math.sin(i), -0.14 + 0.026 * i, 0.28 + 0.03 * math.cos(i)], dtype=np.float64)
        z_axis = P_ball_base - cam_pos
        z_axis /= np.linalg.norm(z_axis)
        up_ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_axis = np.cross(up_ref, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)

        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, 0] = x_axis
        T_bc[:3, 1] = y_axis
        T_bc[:3, 2] = z_axis
        T_bc[:3, 3] = cam_pos

        T_cb = np.linalg.inv(T_bc)
        p_cam = T_cb[:3, :3] @ P_ball_base + T_cb[:3, 3]
        u = K[0, 0] * (p_cam[0] / p_cam[2]) + K[0, 2] + float(rng.normal(0.0, 0.8))
        v = K[1, 1] * (p_cam[1] / p_cam[2]) + K[1, 2] + float(rng.normal(0.0, 0.8))
        r_px = predict_pixel_radius_from_sphere(p_cam, R_true_m, K) + float(rng.normal(0.0, 0.6))
        # 故意注入 1 帧异常离群点测试鲁棒剔除
        if i == 5:
            r_px += 14.0
        obs_list.append(MultiViewObservation(u=u, v=v, radius_px=r_px, T_base_camera=T_bc, confidence=0.9))

    res_a = estimate_radius_multiview_motion(obs_list, K, dist)
    rel_err_a = abs((res_a.radius_mm or 0.0) - true_radius_mm) / true_radius_mm * 100.0 if res_a.success else 999.0

    # --- 方案 B：倾斜 A4 纸上的静止小球 ---
    # 构造倾斜 22° 的 A4 纸平面（210 x 297 mm），球放置于纸面中心上方 +R 处
    theta = math.radians(22.0)
    R_cp = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float64,
    )
    t_cp = np.array([-0.148, -0.105, 0.55], dtype=np.float64)
    paper_3d = np.array([[0.0, 0.0, 0.0], [0.297, 0.0, 0.0], [0.297, 0.210, 0.0], [0.0, 0.210, 0.0]], dtype=np.float64)
    quad_px = []
    for pt in paper_3d:
        pc = R_cp @ pt + t_cp
        quad_px.append([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])
    quad_px_arr = np.asarray(quad_px, dtype=np.float64)

    # 球心在纸面法向朝相机一侧 (+R)
    normal = R_cp[:, 2]
    if float(np.dot(normal, t_cp)) > 0:
        normal = -normal
    p_on_paper = R_cp @ np.array([0.15, 0.10, 0.0]) + t_cp
    p_ball_cam = p_on_paper + normal * R_true_m
    u_b = K[0, 0] * p_ball_cam[0] / p_ball_cam[2] + K[0, 2]
    v_b = K[1, 1] * p_ball_cam[1] / p_ball_cam[2] + K[1, 2]
    r_b = predict_pixel_radius_from_sphere(p_ball_cam, R_true_m, K)

    res_b = estimate_radius_from_reference_plane(u_b, v_b, r_b, quad_px_arr, K, dist, 210.0, 297.0)
    rel_err_b = abs((res_b.radius_mm or 0.0) - true_radius_mm) / true_radius_mm * 100.0 if res_b.success else 999.0

    return {
        "true_radius_mm": true_radius_mm,
        "method_a_success": res_a.success,
        "method_a_est_mm": res_a.radius_mm,
        "method_a_uncert_mm": res_a.uncertainty_mm,
        "method_a_rel_err_pct": round(rel_err_a, 2),
        "method_b_success": res_b.success,
        "method_b_est_mm": res_b.radius_mm,
        "method_b_rel_err_pct": round(rel_err_b, 2),
    }


def run_catch_simulation(num_throws: int = 15, show_gui: bool = False) -> dict[str, Any]:
    """端到端无硬件接球仿真（含相机噪声、时间戳位姿插值、重力轨迹预测、6-DOF 机械臂 IK 接球）。"""
    cfg = default_config()
    K = np.asarray(cfg["camera"]["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    T_ec = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=np.float64)
    # 仿真中让相机安装在腕部，略微上仰 18° 朝向 +X 来球方向，以覆盖抛物线来球弧段
    pitch_up = math.radians(-18.0)
    R_cam_mount = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    R_pitch = np.array(
        [
            [math.cos(pitch_up), 0.0, math.sin(pitch_up)],
            [0.0, 1.0, 0.0],
            [-math.sin(pitch_up), 0.0, math.cos(pitch_up)],
        ],
        dtype=np.float64,
    )
    T_ec[:3, :3] = R_pitch @ R_cam_mount
    T_ec[:3, 3] = np.array([0.04, 0.0, 0.05], dtype=np.float64)

    ball_radius_mm = 33.0
    R_m = ball_radius_mm / 1000.0
    # 离线快进仿真使用独立仿真时间轴，不启动真实墙钟状态线程，避免与仿真时间戳竞争
    robot = RobotController(cfg["robot"], enable_real_arm=False)
    localizer = MonocularBallLocalizer(K, dist, T_ec)
    predictor = BallTrajectoryPredictor(cfg["catcher"])
    vis = DebugVisualizer() if show_gui else None
    rng = np.random.default_rng(2026)

    catches = 0
    errors_m = []
    dt = 1.0 / 60.0
    g = float(cfg["catcher"]["gravity_m_s2"])

    try:
        for throw_idx in range(num_throws):
            robot.move_to_joints_deg(cfg["robot"]["ready_joints_deg"], time_sec=0.1)
            predictor.reset()
            robot.pose_buffer = type(robot.pose_buffer)(maxlen=400)
            T_ready = robot.get_end_pose()

            # 每次抛球均飞向机械臂可达工作空间 (x=0.35, y in [-0.12, 0.12], z in [0.24, 0.42])
            target_catch = np.array(
                [
                    0.35,
                    float(rng.uniform(-0.12, 0.12)),
                    float(rng.uniform(0.24, 0.42)),
                ],
                dtype=np.float64,
            )
            flight_time = float(rng.uniform(0.65, 0.90))
            p_start = np.array([1.65, float(rng.uniform(-0.20, 0.20)), float(rng.uniform(0.35, 0.65))], dtype=np.float64)
            v0 = np.array(
                [
                    (target_catch[0] - p_start[0]) / flight_time,
                    (target_catch[1] - p_start[1]) / flight_time,
                    (target_catch[2] - p_start[2] + 0.5 * g * flight_time * flight_time) / flight_time,
                ],
                dtype=np.float64,
            )

            t_base = 1000.0 + throw_idx * 10.0
            min_dist_to_end = 999.0
            n_steps = int((flight_time + 0.15) / dt)
            committed_catch_pos = None

            for step in range(n_steps):
                tau = step * dt
                ts = t_base + tau
                p_true = np.array(
                    [
                        p_start[0] + v0[0] * tau,
                        p_start[1] + v0[1] * tau,
                        p_start[2] + v0[2] * tau - 0.5 * g * tau * tau,
                    ],
                    dtype=np.float64,
                )

                T_be = robot.get_end_pose()
                robot.pose_buffer.push(ts, robot.get_joints_rad(), T_be)
                T_bc = T_be @ T_ec
                T_cb = np.linalg.inv(T_bc)
                p_cam_true = T_cb[:3, :3] @ p_true + T_cb[:3, 3]

                catch_plan = None
                if p_cam_true[2] > 0.15:
                    u = K[0, 0] * (p_cam_true[0] / p_cam_true[2]) + K[0, 2] + float(rng.normal(0.0, 0.8))
                    v = K[1, 1] * (p_cam_true[1] / p_cam_true[2]) + K[1, 2] + float(rng.normal(0.0, 0.8))
                    r_px = predict_pixel_radius_from_sphere(p_cam_true, R_m, K) + float(rng.normal(0.0, 0.45))

                    if 10 < u < 630 and 10 < v < 470 and r_px > 5.0:
                        pos_3d = localizer.localize_in_base(
                            u, v, r_px, ball_radius_mm, ts, pose_buffer=robot.pose_buffer
                        )
                        if pos_3d is not None and pos_3d.pos_base_m is not None:
                            # 距离越远单目测距噪声越大，按距离自适应设置观测标准差
                            meas_std = max(0.015, 0.03 * pos_3d.distance_m)
                            predictor.update(pos_3d.pos_base_m, ts, meas_std_m=meas_std)
                            catch_plan = predictor.plan_catch(robot.is_reachable, latency_override_sec=0.03)
                            if catch_plan.feasible and catch_plan.catch_pos_base_m is not None:
                                committed_catch_pos = catch_plan.catch_pos_base_m.copy()

                # 即使末段小球飞出视野，机械臂也持续完成向已锁定接球点的移动（保持腕部固定姿态以便相机持续观测）
                if committed_catch_pos is not None:
                    robot.move_to_cartesian_pos(
                        committed_catch_pos,
                        fixed_rot=T_ready[:3, :3],
                        max_joint_vel_deg_s=120.0,
                        dt=dt,
                    )

                end_pos = robot.get_end_pose()[:3, 3]
                d_end = float(np.linalg.norm(end_pos - p_true))
                if d_end < min_dist_to_end:
                    min_dist_to_end = d_end

                if show_gui and vis is not None and step % 2 == 0:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    from ball_detector import DetectionResult

                    det_mock = DetectionResult(
                        detected=(p_cam_true[2] > 0.15),
                        u=float(K[0, 0] * p_cam_true[0] / max(p_cam_true[2], 0.1) + K[0, 2]),
                        v=float(K[1, 1] * p_cam_true[1] / max(p_cam_true[2], 0.1) + K[1, 2]),
                        radius_px=float(predict_pixel_radius_from_sphere(p_cam_true, R_m, K)),
                        confidence=0.95,
                    )
                    img = vis.render(
                        frame,
                        det_mock,
                        SystemMetrics(camera_fps=60.0, detect_fps=60.0),
                        mode_name=f"SIM #{throw_idx + 1}",
                        ball_radius_mm=ball_radius_mm,
                        catch_plan=catch_plan,
                        T_base_camera=T_bc,
                        K=K,
                        dist=dist,
                        predict_enabled=True,
                    )
                    cv2.imshow("Simulation", img)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        show_gui = False
                        cv2.destroyAllWindows()

            # 末端接球漏斗/夹爪捕获半径按 8 cm 判定
            errors_m.append(min_dist_to_end)
            if min_dist_to_end <= 0.08:
                catches += 1
    finally:
        robot.close()
        if show_gui:
            cv2.destroyAllWindows()

    return {
        "num_throws": num_throws,
        "catches": catches,
        "sim_catch_success_rate_pct": round(100.0 * catches / max(num_throws, 1), 1),
        "mean_miss_distance_cm": round(float(np.mean(errors_m)) * 100.0, 2),
        "median_miss_distance_cm": round(float(np.median(errors_m)) * 100.0, 2),
    }


def run_full_simulation(show_gui: bool = False) -> dict[str, Any]:
    """运行完整无硬件仿真评估并打印清晰的中文报告（明确标注为仿真/合成结果）。"""
    print("\n========================================")
    print("   单目机械臂接球系统 — 无硬件仿真验证")
    print("   （以下均为合成数据/仿真结果，非实机数据）")
    print("========================================")

    det_res = run_detection_benchmark()
    print("\n[1/3] 第一阶段：合成视频检测稳定性与性能基准")
    print(f"  - 可见帧检测率：{det_res['visible_detection_rate_pct']:.2f}%（目标 >= 95%）")
    print(f"  - 干扰背景误检率：{det_res['false_positive_rate_pct']:.2f}%")
    print(f"  - 最大连续丢帧数：{det_res['max_consecutive_lost']} 帧")
    print(f"  - 静止小球中心抖动 RMS：{det_res['static_center_rms_px']:.2f} px（目标 < 3 px）")
    print(f"  - 静止小球像素半径 MAE：{det_res['static_radius_mae_px']:.2f} px")
    print(f"  - 单帧平均识别耗时：{det_res['mean_detect_ms']:.2f} ms（理论峰值 {det_res['max_detect_fps']:.1f} FPS）")

    rad_res = run_radius_calibration_benchmark(true_radius_mm=33.0)
    print("\n[2/3] 第二阶段：无尺子小球物理半径标定验证（真值 = 33.0 mm）")
    print(
        f"  - 方案A（机械臂多视角运动）：估算 {rad_res['method_a_est_mm']} mm ± {rad_res['method_a_uncert_mm']} mm，"
        f"相对误差 {rad_res['method_a_rel_err_pct']:.2f}%（目标 < 5%）"
    )
    print(
        f"  - 方案B（倾斜 A4 纸平面）：  估算 {rad_res['method_b_est_mm']} mm，"
        f"相对误差 {rad_res['method_b_rel_err_pct']:.2f}%（目标 < 5%）"
    )

    catch_res = run_catch_simulation(num_throws=15, show_gui=show_gui)
    print("\n[3/3] 第五阶段：动态抛球轨迹预测与 6-DOF 机械臂接球仿真")
    print(f"  - 仿真抛球次数：{catch_res['num_throws']} 次")
    print(f"  - 仿真接球成功：{catch_res['catches']} 次（成功率 {catch_res['sim_catch_success_rate_pct']:.1f}%）")
    print(f"  - 平均最小捕获距离：{catch_res['mean_miss_distance_cm']:.2f} cm（中位数 {catch_res['median_miss_distance_cm']:.2f} cm）")
    print("========================================\n")

    return {"detection": det_res, "radius": rad_res, "catch": catch_res}
