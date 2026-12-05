"""单目六自由度机械臂动态接球系统综合测试套件。"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ball_detector import BallDetector
from config_manager import default_config, load_config, save_config
from coordinate_transform import Ball3DPosition, MonocularBallLocalizer, TimestampedPoseBuffer
from grasp_execution import GraspExecution
from handeye_calibration import solve_hand_eye_eye_in_hand
from main import run_realtime_pipeline
from radius_estimator import (
    MultiViewObservation,
    apply_radius_to_config,
    estimate_radius_from_reference_plane,
    estimate_radius_multiview_motion,
    predict_pixel_radius_from_sphere,
)
from robot_controller import ArmKinematics, RobotController
from simulation import (
    render_synthetic_ball_frame,
    run_catch_simulation,
    run_detection_benchmark,
    run_radius_calibration_benchmark,
)
from trajectory_predictor import BallTrajectoryPredictor
from visual_servo import IBVSController


def test_stage1_color_sampling_and_blue_ball():
    """验证鼠标点击采样任意颜色（如蓝球）并准确检出。"""
    cfg = default_config()["detector"]
    detector = BallDetector(cfg)
    frame = np.full((480, 640, 3), (60, 65, 70), dtype=np.uint8)
    # 画一个蓝色小球 (BGR: 235, 95, 20)
    cv2.circle(frame, (300, 240), 26, (235, 95, 20), -1)

    # 未采样前默认橙色阈值应检测失败并给出具体原因
    res0 = detector.detect(frame, timestamp=1.0)
    assert not res0.detected
    assert res0.fail_reason != ""

    # 模拟鼠标点击蓝球中心采样
    detector.sample_color_at(frame, 300, 240)
    res1 = detector.detect(frame, timestamp=1.02)
    assert res1.detected
    assert math.hypot(res1.u - 300.0, res1.v - 240.0) < 3.0
    assert abs(res1.radius_px - 26.0) < 3.0


def test_stage1_exclusion_zone_masks_gripper():
    """验证夹爪/机械臂静态排除区域能够有效屏蔽误检。"""
    cfg = default_config()["detector"]
    cfg["exclusion_zones_norm"] = [[0.0, 0.75, 1.0, 1.0]]
    detector = BallDetector(cfg)
    frame = np.full((480, 640, 3), (50, 50, 50), dtype=np.uint8)
    # 在底部排除区域内画一个橙色圆形（模拟夹爪上的橙色部件）
    cv2.circle(frame, (320, 420), 24, (12, 115, 250), -1)
    res = detector.detect(frame, timestamp=1.0)
    assert not res.detected


def test_stage1_detection_benchmark_meets_targets():
    """验证合成视频检测基准：检测率 >= 95%、静止中心抖动 RMS < 3 px、无误检。"""
    stats = run_detection_benchmark()
    assert stats["visible_detection_rate_pct"] >= 95.0
    assert stats["static_center_rms_px"] < 3.0
    assert stats["false_positive_rate_pct"] <= 5.0


def test_stage2_radius_calibration_accuracy_and_rejects_no_parallax():
    """验证方案 A 与方案 B 半径估计相对误差 < 5%，且无视差时明确拒绝伪造半径。"""
    bench = run_radius_calibration_benchmark(true_radius_mm=33.0)
    assert bench["method_a_success"]
    assert bench["method_a_rel_err_pct"] < 5.0
    assert bench["method_b_success"]
    assert bench["method_b_rel_err_pct"] < 5.0

    # 无基线移动（同一相机位姿重复观测）必须返回 success=False
    cfg = default_config()
    K = np.asarray(cfg["camera"]["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    T_same = np.eye(4, dtype=np.float64)
    obs_static = [MultiViewObservation(320.0, 240.0, 30.0, T_same) for _ in range(6)]
    res_bad = estimate_radius_multiview_motion(obs_static, K, dist)
    assert not res_bad.success
    assert res_bad.radius_mm is None


def test_stage2_config_persistence(tmp_path: Path):
    """验证标定参数 JSON 保存与重载。"""
    cfg_path = tmp_path / "config.json"
    cfg = default_config()
    apply_radius_to_config(cfg, 32.8, 0.45, "方案A：机械臂多视角运动标定", 12)
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded["ball"]["radius_mm"] == 32.8
    assert loaded["ball"]["radius_uncertainty_mm"] == 0.45
    assert loaded["ball"]["calibration_samples"] == 12


def test_stage3_ibvs_deadband_limits_and_recovery():
    """验证二维 IBVS 死区、限速、丢失停止与平滑恢复（无需真实半径）。"""
    cfg = default_config()
    K = np.asarray(cfg["camera"]["camera_matrix"], dtype=np.float64)
    ibvs = IBVSController(cfg["visual_servo"], K)

    # 死区内输出应为 0
    out_db = ibvs.compute(True, 324.0, 238.0, 40.0, (640, 480), dt=0.02)
    assert np.allclose(out_db.joint_vel_deg_s, 0.0)

    # 较大偏移时速度不应超过 max_joint_vel_deg_s
    max_v = cfg["visual_servo"]["max_joint_vel_deg_s"]
    for _ in range(25):
        out = ibvs.compute(True, 560.0, 80.0, 40.0, (640, 480), dt=0.02)
        assert float(np.max(np.abs(out.joint_vel_deg_s))) <= max_v + 1e-6

    # 目标丢失后速度平滑收敛到 0
    for _ in range(30):
        out_lost = ibvs.compute(False, 0.0, 0.0, 0.0, (640, 480), dt=0.02)
    assert float(np.max(np.abs(out_lost.joint_vel_deg_s))) < 0.5


def test_stage4_3d_localization_pose_interpolation_and_handeye():
    """验证单目三维测距精度、时间戳位姿插值与 Eye-in-Hand 手眼标定。"""
    cfg = default_config()
    K = np.asarray(cfg["camera"]["camera_matrix"], dtype=np.float64)
    dist = np.asarray(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    T_ec = np.asarray(cfg["hand_eye"]["T_end_camera"], dtype=np.float64)
    loc = MonocularBallLocalizer(K, dist, T_ec)

    # 精确球体投影往返验证（含偏离光轴与近距离）
    p_true = np.array([0.12, -0.08, 0.45], dtype=np.float64)
    R_mm = 33.0
    u = K[0, 0] * p_true[0] / p_true[2] + K[0, 2]
    v = K[1, 1] * p_true[1] / p_true[2] + K[1, 2]
    r_px = predict_pixel_radius_from_sphere(p_true, R_mm / 1000.0, K)
    p_est = loc.localize_in_camera(u, v, r_px, R_mm)
    assert p_est is not None
    assert float(np.linalg.norm(p_est - p_true)) < 0.003

    # 时间戳插值测试
    buf = TimestampedPoseBuffer()
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[:3, 3] = [0.2, 0.4, 0.6]
    buf.push(10.0, np.zeros(6), T0)
    buf.push(11.0, np.ones(6), T1)
    mid = buf.query_pose(10.5)
    assert mid is not None
    assert np.allclose(mid.T_base_end[:3, 3], [0.1, 0.2, 0.3], atol=1e-6)

    # Hand-Eye 标定闭环验证
    rng = np.random.default_rng(99)
    T_ec_true = np.eye(4)
    R_true, _ = cv2.Rodrigues(np.array([0.15, -0.25, 0.35]))
    T_ec_true[:3, :3] = R_true
    T_ec_true[:3, 3] = [0.03, -0.04, 0.06]
    T_base_target = np.eye(4)
    T_base_target[:3, 3] = [0.55, 0.05, 0.15]

    T_be_list = []
    T_ct_list = []
    for _ in range(10):
        R_be, _ = cv2.Rodrigues(rng.uniform(-0.8, 0.8, size=3))
        T_be = np.eye(4)
        T_be[:3, :3] = R_be
        T_be[:3, 3] = rng.uniform([0.15, -0.2, 0.2], [0.4, 0.2, 0.45])
        T_ct = np.linalg.inv(T_be @ T_ec_true) @ T_base_target
        T_be_list.append(T_be)
        T_ct_list.append(T_ct)

    he = solve_hand_eye_eye_in_hand(T_be_list, T_ct_list)
    assert he.success and he.T_end_camera is not None
    assert float(np.linalg.norm(he.T_end_camera[:3, 3] - T_ec_true[:3, 3])) < 0.005


def test_stage5_trajectory_predictor_and_catch_simulation():
    """验证重力轨迹预测、异常点剔除与端到端动态接球仿真。"""
    cfg = default_config()
    pred = BallTrajectoryPredictor(cfg["catcher"])
    p0 = np.array([1.5, 0.05, 0.50], dtype=np.float64)
    v0 = np.array([-1.6, -0.08, 2.2], dtype=np.float64)
    g = 9.81

    for i in range(12):
        t = i / 60.0
        p = np.array([p0[0] + v0[0] * t, p0[1] + v0[1] * t, p0[2] + v0[2] * t - 0.5 * g * t * t])
        if i == 7:
            # 注入大幅异常点，验证卡尔曼门限剔除
            pred.update(p + np.array([0.8, -0.8, 0.8]), t)
            continue
        st = pred.update(p, t)

    assert st.valid
    # 验证预测 t=0.7s 时的落点误差 < 4 cm
    t_last = 11 / 60.0
    dt_fut = 0.5
    p_pred = pred.predict_position(st.pos_m, st.vel_m_s, dt_fut)
    t_abs = t_last + dt_fut
    p_true = np.array([p0[0] + v0[0] * t_abs, p0[1] + v0[1] * t_abs, p0[2] + v0[2] * t_abs - 0.5 * g * t_abs * t_abs])
    assert float(np.linalg.norm(p_pred - p_true)) < 0.04

    sim = run_catch_simulation(num_throws=10, show_gui=False)
    assert sim["sim_catch_success_rate_pct"] >= 80.0


def test_realtime_detect_pipeline_on_video_file(tmp_path: Path):
    """验证主程序 detect 模式可在真实视频文件上无硬件独立运行且无需物理半径。"""
    video_path = tmp_path / "synth_ball.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
    rng = np.random.default_rng(7)
    for i in range(35):
        u = 160.0 + i * 8.0
        v = 240.0 + 40.0 * math.sin(i * 0.2)
        frame = render_synthetic_ball_frame(640, 480, (u, v, 24.0), distractors=True, glare=True, rng=rng)
        writer.write(frame)
    writer.release()

    cfg = default_config()
    cfg["ball"]["radius_mm"] = None  # 明确无物理半径
    metrics = run_realtime_pipeline(
        mode="detect",
        cfg=cfg,
        source=str(video_path),
        config_path=tmp_path / "config.json",
        enable_real_arm=False,
        headless=True,
        max_frames=30,
    )
    assert metrics.total_frames >= 25
    assert (metrics.detected_frames / max(metrics.total_frames, 1)) >= 0.90


@pytest.mark.parametrize("interruption", [None, "stale_frame", "ball_moved", "home_stuck", "gap_too_small"])
def test_tabletop_grasp_requires_fresh_ball_before_closing(monkeypatch, interruption):
    cfg = default_config()
    cfg["ball"]["radius_mm"] = 35.0
    cfg["grasp"]["lookdown_joints_deg"] = [0, 44.30, -43.66, 67.62, 0, 0]
    cfg["hand_eye"]["T_end_camera"] = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    robot = RobotController(cfg["robot"])
    robot.move_to_joints_deg([10, 20, -35, 35, 0, 0])
    view_joints = np.deg2rad(cfg["grasp"]["lookdown_joints_deg"])
    ball = np.array([0.5596, 0.008, 0.020])
    offset = np.asarray(cfg["robot"]["grasp_offset_end_m"])
    commands = []
    send_gap = robot.set_gripper_gap_mm

    def record_gripper(gap_mm):
        pose = robot.get_end_pose()
        tcp = pose[:3, 3] + pose[:3, :3] @ offset
        send_gap(gap_mm)
        commands.append((gap_mm, tcp, robot.get_joints_rad()))

    monkeypatch.setattr(robot, "set_gripper_gap_mm", record_gripper)
    if interruption == "home_stuck":
        monkeypatch.setattr(robot, "step_toward_joint_positions", lambda *_: True)
    if interruption == "gap_too_small":
        monkeypatch.setattr(robot, "get_gripper_gap_mm", lambda: 68.0)
    start = time.monotonic()
    execution = GraspExecution(start, cfg)
    frozen_at = None
    target = ball.copy()
    zero_confirmed = False
    lateral_heights = []
    for i in range(800):
        now = start + i * 0.02
        robot.pose_buffer.push(now, robot.get_joints_rad(), robot.get_end_pose())
        timestamp = now - 0.01 if frozen_at is None else frozen_at
        if interruption == "ball_moved" and execution.phase == "final":
            target = ball + [0.04, 0.0, 0.0]
        observation = Ball3DPosition(target, target, 0.2, timestamp, 35.0)
        if execution.phase == "approach":
            pose = robot.get_end_pose()
            lateral_heights.append((pose[:3, 3] + pose[:3, :3] @ offset)[2])
        status = execution.step(robot, observation, now, 0.02)
        if status.startswith("已确认六轴归零"):
            assert np.allclose(robot.get_joints_rad(), 0.0, atol=1e-8)
            assert commands == []
            zero_confirmed = True
        if interruption == "stale_frame" and status.startswith("夹爪已到位") and frozen_at is None:
            frozen_at = timestamp
        if execution.finished:
            break

    assert execution.finished
    if interruption == "home_stuck":
        assert status == "归零未到位，已停止"
        assert commands == []
        return
    assert zero_confirmed
    assert np.allclose(commands[0][2], view_joints)
    target_gaps = [gap for gap, _, _ in commands]
    if interruption == "ball_moved":
        assert status == "球心偏离夹取点，已停止"
    elif interruption == "stale_frame":
        assert frozen_at is not None
        assert status == "夹取前丢失球心，已停止"
    elif interruption == "gap_too_small":
        assert status == "夹爪开度不足（回读 68.0 mm，需要 72 mm），已停止"
    else:
        assert target_gaps == [80.0, 69.0]
        assert lateral_heights and min(lateral_heights) >= ball[2] + cfg["grasp"]["approach_distance_m"]
        assert np.ptp(lateral_heights) < cfg["grasp"]["position_tolerance_m"]
        assert np.linalg.norm(commands[-1][1] - ball) <= cfg["grasp"]["position_tolerance_m"]
        pose = robot.get_end_pose()
        tcp = pose[:3, 3] + pose[:3, :3] @ offset
        assert tcp[2] >= ball[2] + 0.035
        assert status == "已合爪并抬升，夹持待确认"
        return
    assert target_gaps == [80.0]


def test_home_only_stops_at_zero_with_no_camera_or_gripper(monkeypatch):
    cfg = default_config()
    cfg["robot"]["gripper"] = False
    robot = RobotController(cfg["robot"])
    robot.move_to_joints_deg([12, 20, -30, 25, 4, -5])
    monkeypatch.setattr(robot, "set_gripper_open", lambda _: pytest.fail("归零不应操作夹爪"))
    monkeypatch.setattr(robot, "set_gripper_gap_mm", lambda _: pytest.fail("归零不应操作夹爪"))
    start = time.monotonic()
    execution = GraspExecution(start, cfg, home_only=True)
    for i in range(250):
        now = start + i * 0.02
        robot.pose_buffer.push(now, robot.get_joints_rad(), robot.get_end_pose())
        status = execution.step(robot, None, now, 0.02)
        if execution.finished:
            break
    assert execution.finished
    assert status == "已确认六轴归零"
    assert np.allclose(robot.get_joints_rad(), 0.0, atol=1e-8)
