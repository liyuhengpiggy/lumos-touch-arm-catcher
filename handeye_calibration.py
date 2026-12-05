"""Eye-in-Hand 手眼标定模块：求解机械臂末端到相机的刚体变换 T_end_camera。

使用 OpenCV `cv2.calibrateHandEye`（求解 AX = XB）：
- A: 机械臂末端相对于基座的位姿 T_base_end (4x4, m)
- B: 标定板相对于相机的位姿 T_camera_target (4x4, m)
- X: 相机相对于机械臂末端的位姿 T_end_camera (4x4, m)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

import cv2
import numpy as np


@dataclass
class HandEyeResult:
    success: bool
    T_end_camera: Optional[np.ndarray] = None
    position_std_m: Optional[float] = None
    used_samples: int = 0
    method_name: str = "TSAI"
    message: str = ""


def solve_hand_eye_eye_in_hand(
    T_base_end_list: Sequence[np.ndarray],
    T_camera_target_list: Sequence[np.ndarray],
    method: int = cv2.CALIB_HAND_EYE_PARK,
) -> HandEyeResult:
    """求解 Eye-in-Hand 手眼外参 T_end_camera (4x4)。"""
    n = min(len(T_base_end_list), len(T_camera_target_list))
    if n < 5:
        return HandEyeResult(
            success=False,
            used_samples=n,
            message=f"手眼标定样本不足（当前 {n} 组，至少需要 5 组包含充分旋转和平移的位姿）。",
        )

    R_g2b = [np.asarray(T[:3, :3], dtype=np.float64) for T in T_base_end_list[:n]]
    t_g2b = [np.asarray(T[:3, 3], dtype=np.float64).reshape(3, 1) for T in T_base_end_list[:n]]
    R_t2c = [np.asarray(T[:3, :3], dtype=np.float64) for T in T_camera_target_list[:n]]
    t_t2c = [np.asarray(T[:3, 3], dtype=np.float64).reshape(3, 1) for T in T_camera_target_list[:n]]

    try:
        R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
    except cv2.error as exc:
        return HandEyeResult(
            success=False,
            used_samples=n,
            message=f"cv2.calibrateHandEye 求解失败：{exc}",
        )

    T_ec = np.eye(4, dtype=np.float64)
    T_ec[:3, :3] = R_c2g
    T_ec[:3, 3] = t_c2g.reshape(3)

    # 一致性检验：标定板在基座系下的位置 T_base_target = T_base_end @ T_end_camera @ T_camera_target 应保持静止
    target_positions = []
    for T_be, T_ct in zip(T_base_end_list[:n], T_camera_target_list[:n]):
        T_bt = T_be @ T_ec @ T_ct
        target_positions.append(T_bt[:3, 3])
    pos_arr = np.asarray(target_positions, dtype=np.float64)
    pos_std = float(np.linalg.norm(np.std(pos_arr, axis=0)))

    return HandEyeResult(
        success=True,
        T_end_camera=T_ec,
        position_std_m=round(pos_std, 5),
        used_samples=n,
        method_name="PARK" if method == cv2.CALIB_HAND_EYE_PARK else str(method),
        message=f"Eye-in-Hand 手眼标定完成（标定板基座坐标一致性标准差 = {pos_std * 1000:.2f} mm）。",
    )


def apply_hand_eye_to_config(cfg: dict[str, Any], result: HandEyeResult) -> dict[str, Any]:
    """将手眼外参写入配置字典。"""
    if not result.success or result.T_end_camera is None:
        return cfg
    he = cfg.setdefault("hand_eye", {})
    he["T_end_camera"] = [[round(float(v), 6) for v in row] for row in result.T_end_camera]
    he["calibrated"] = True
    he["calibration_time"] = datetime.now().isoformat(timespec="seconds")
    return cfg
