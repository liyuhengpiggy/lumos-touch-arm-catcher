"""系统配置管理模块：负责加载、校验和保存 JSON 配置文件。

包含：
- 小球物理半径（mm）、估计不确定度（mm）、标定方式与时间
- 相机内参矩阵、畸变参数、图像分辨率
- 手眼标定外参 T_end_camera
- HSV 颜色阈值、多候选评分权重、机械臂夹爪遮挡排除区域
- 视觉伺服 PID、速度/加速度限制、接球平面参数
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
RDK_WRIST_CAMERA = "/dev/v4l/by-id/usb-ZC_USB_Camera_200901010001-video-index0"


def default_config() -> dict[str, Any]:
    """返回默认配置字典。注意：未标定物理半径时 ball_radius_mm 为 None，禁止伪造半径。"""
    return {
        "meta": {
            "version": "1.0",
            "updated_at": None,
        },
        "camera": {
            "source": RDK_WRIST_CAMERA,
            "width": 640,
            "height": 480,
            "fps": 60,
            "calibrated": False,
            "calibration_time": None,
            "reprojection_error_px": None,
            # 默认近似内参（640x480，约 60° 水平视场角），标定后会被真实内参覆盖
            "camera_matrix": [
                [554.256, 0.0, 320.0],
                [0.0, 554.256, 240.0],
                [0.0, 0.0, 1.0],
            ],
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "hand_eye": {
            "calibrated": False,
            "calibration_time": None,
            # Eye-in-Hand 变换矩阵 T_end_camera (4x4)，单位：米
            # 默认假设相机光轴 +Z 朝末端前方，+X 向右，+Y 向下，偏置在末端上方 4cm
            "T_end_camera": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -0.04],
                [0.0, 0.0, 1.0, 0.05],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        "ball": {
            "radius_mm": None,
            "radius_uncertainty_mm": None,
            "calibration_method": None,
            "calibration_samples": 0,
            "calibration_time": None,
        },
        "detector": {
            # 默认收紧的橙色小球阈值（排除肤色、暖黄文字、木桌与暗处红斑），支持鼠标点击采集任意颜色
            "hsv_lower": [3, 135, 95],
            "hsv_upper": [17, 255, 255],
            "hsv_lower_wrap": [174, 145, 95],
            "hsv_upper_wrap": [179, 255, 255],
            "use_wrap_band": True,
            "adaptive_hsv": False,
            "adaptive_alpha": 0.04,
            "min_chroma_diff": 75,
            "min_radius_px": 12.0,
            "max_radius_ratio": 0.40,
            "min_circularity": 0.65,
            "min_fill_ratio": 0.58,
            "min_solidity": 0.78,
            "min_confidence": 0.58,
            "use_ransac_circle": True,
            "roi_scale": 3.2,
            "roi_min_half_size": 85,
            "max_lost_for_roi": 6,
            # 机械臂自身与夹爪在画面中的静态排除区域（归一化坐标 [x1, y1, x2, y2]）
            "exclusion_zones_norm": [],
            # 是否启用可选轻量级 YOLO 后备检测
            "yolo_enabled": False,
            "yolo_model": "yolov8n.pt",
        },
        "visual_servo": {
            "target_u_norm": 0.5,
            "target_v_norm": 0.5,
            "kp_x": 0.85,
            "ki_x": 0.05,
            "kd_x": 0.08,
            "kp_y": 0.85,
            "ki_y": 0.05,
            "kd_y": 0.08,
            "kp_z": 0.40,
            "target_radius_px": 55.0,
            "depth_enabled": False,
            "deadband_px": 10.0,
            "max_joint_vel_deg_s": 60.0,
            "max_joint_acc_deg_s2": 180.0,
            "cmd_smooth_alpha": 0.45,
            "yaw_sign": -1.0,
            "pitch_sign": 1.0,
            "base_yaw_share": 0.45,
            "fixed_orientation": True,
        },
        "robot": {
            "can_interface": "can0",
            "sdk_dir": str(Path.home() / "startouch_sdk"),
            "gripper": True,
            "grasp_offset_end_m": [0.17334, 0.0, 0.0],
            "control_hz": 50.0,
            "workspace_radius_min_m": 0.15,
            "workspace_radius_max_m": 0.62,
            "workspace_z_min_m": 0.05,
            "workspace_z_max_m": 0.65,
            # 默认安全准备位姿（度）
            "ready_joints_deg": [0.0, 20.0, -45.0, 25.0, 0.0, 0.0],
        },
        "catcher": {
            "gravity_m_s2": 9.81,
            "catch_plane_x_m": 0.35,
            "catch_plane_z_m": 0.32,
            "catch_mode": "fixed_plane_x",
            "system_latency_sec": 0.045,
            "min_lead_time_sec": 0.12,
            "max_lead_time_sec": 1.50,
            "max_arm_speed_m_s": 0.85,
            "min_track_points": 6,
            "grasp_tolerance_m": 0.025,
            "gripper_close_lead_sec": 0.0,
            "gripper_close_window_sec": 0.07,
            "gripper_max_opening_mm": 80.0,
        },
        "grasp": {
            "lookdown_joints_deg": None,
            "approach_distance_m": 0.05,
            "lift_distance_m": 0.05,
            "position_tolerance_m": 0.010,
            "max_joint_vel_deg_s": 15.0,
            "gripper_settle_sec": 0.6,
            "gripper_open_clearance_mm": 2.0,
            "gripper_hold_preload_mm": 1.0,
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并字典，确保新增默认字段不会丢失。"""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """从 JSON 文件加载配置；若文件不存在则返回默认配置。"""
    cfg_path = Path(path)
    base = default_config()
    if not cfg_path.is_file():
        return base
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return base
        return _deep_merge(base, data)
    except Exception:
        return base


def save_config(cfg: dict[str, Any], path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
    """将配置保存到 JSON 文件并更新时间戳。"""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    out = copy.deepcopy(cfg)
    out.setdefault("meta", {})["updated_at"] = datetime.now().isoformat(timespec="seconds")
    cfg_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg_path
