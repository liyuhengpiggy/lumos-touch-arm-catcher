"""相机内参标定模块：基于棋盘格实现单目相机内参与畸变参数标定，并写入 config.json。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

import cv2
import numpy as np


@dataclass
class CameraCalibrationResult:
    success: bool
    camera_matrix: Optional[np.ndarray] = None
    dist_coeffs: Optional[np.ndarray] = None
    reprojection_error_px: float = 0.0
    used_frames: int = 0
    image_size: tuple[int, int] = (640, 480)
    message: str = ""


def detect_chessboard(
    frame_bgr: np.ndarray,
    board_size: tuple[int, int] = (9, 6),
) -> tuple[bool, Optional[np.ndarray]]:
    """检测棋盘格内角点并执行亚像素精化。"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not found or corners is None:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined


def calibrate_camera_from_corners(
    corners_list: Sequence[np.ndarray],
    image_size: tuple[int, int],
    board_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> CameraCalibrationResult:
    """使用多帧棋盘格角点求解相机内参矩阵与畸变系数。"""
    n = len(corners_list)
    if n < 6:
        return CameraCalibrationResult(
            success=False,
            used_frames=n,
            image_size=image_size,
            message=f"棋盘格有效帧不足（当前 {n} 帧，建议至少 10 帧不同角度与距离）。",
        )

    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_size_mm / 1000.0)

    objpoints = [objp for _ in range(n)]
    imgpoints = [c.astype(np.float32) for c in corners_list]

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, image_size, None, None)

    # 计算平均像素重投影误差
    total_err = 0.0
    total_pts = 0
    for obj, img, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = cv2.norm(img, proj, cv2.NORM_L2)
        total_err += err * err
        total_pts += len(obj)
    mean_err = float(np.sqrt(total_err / max(total_pts, 1)))

    return CameraCalibrationResult(
        success=True,
        camera_matrix=K,
        dist_coeffs=dist.reshape(-1),
        reprojection_error_px=round(mean_err, 4),
        used_frames=n,
        image_size=image_size,
        message=f"相机内参标定完成（RMS={rms:.4f} px，平均重投影误差={mean_err:.4f} px）。",
    )


def apply_camera_calibration_to_config(
    cfg: dict[str, Any],
    result: CameraCalibrationResult,
) -> dict[str, Any]:
    """将标定后的内参写入配置字典。"""
    if not result.success or result.camera_matrix is None or result.dist_coeffs is None:
        return cfg
    cam = cfg.setdefault("camera", {})
    cam["camera_matrix"] = [[round(float(v), 6) for v in row] for row in result.camera_matrix]
    cam["dist_coeffs"] = [round(float(v), 6) for v in result.dist_coeffs.reshape(-1)]
    cam["width"] = int(result.image_size[0])
    cam["height"] = int(result.image_size[1])
    cam["calibrated"] = True
    cam["reprojection_error_px"] = result.reprojection_error_px
    cam["calibration_time"] = datetime.now().isoformat(timespec="seconds")
    return cfg
