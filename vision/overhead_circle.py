"""Mark a large circle formed by both arms above the head."""

import argparse
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import mediapipe as mp
import numpy as np


MODEL = Path(__file__).with_name("pose_landmarker_full.task")
SHOULDERS = (11, 12)
ELBOWS = (13, 14)
WRISTS = (15, 16)
EYES = (2, 5)
NOSE = 0
HAND_TIPS = ((17, 19), (18, 20))  # Pinky and index finger on each hand.


class CircleMark(NamedTuple):
    center: tuple[int, int]
    radii: tuple[int, int]
    angle: float


def find_circle(landmarks, width: int, height: int) -> CircleMark | None:
    points = np.array([(lm.x, lm.y) for lm in landmarks], dtype=float)
    visible = np.array([
        (lm.visibility is None or lm.visibility >= 0.5)
        and (lm.presence is None or lm.presence >= 0.5)
        for lm in landmarks
    ])
    visible &= np.all((points >= 0.0) & (points <= 1.0), axis=1)
    points *= (width, height)

    if not visible[list(SHOULDERS + ELBOWS + WRISTS)].all():
        return None
    if visible[list(EYES)].all():
        head = points[list(EYES)].mean(axis=0)
        head_clearance = 0.34
    elif visible[NOSE]:
        head = points[NOSE]
        head_clearance = 0.41
    else:
        return None

    # Measure in shoulder widths along the person's shoulders and upward.
    shoulders = points[list(SHOULDERS)]
    origin = shoulders.mean(axis=0)
    order = np.argsort(shoulders[:, 0])
    across = shoulders[order[1]] - shoulders[order[0]]
    shoulder_width = float(np.linalg.norm(across))
    if shoulder_width < max(14, 0.045 * min(width, height)):
        return None
    across /= shoulder_width
    up = np.array([across[1], -across[0]])
    basis = np.column_stack((across, up))
    local = (points - origin) @ basis / shoulder_width
    head_x, head_y = (head - origin) @ basis / shoulder_width
    shoulders = local[list(SHOULDERS)][order]
    elbows = local[list(ELBOWS)][order]
    wrists = local[list(WRISTS)][order]

    if head_y <= 0.18 or abs(head_x) > 0.55:
        return None
    if np.min(wrists[:, 1]) < head_y + head_clearance or np.ptp(wrists[:, 1]) > 0.45:
        return None
    if abs(wrists[:, 0].mean() - head_x) > 0.45 or wrists[0, 0] > wrists[1, 0] + 0.16:
        return None
    if elbows[0, 0] > head_x - 0.40 or elbows[1, 0] < head_x + 0.40:
        return None
    elbow_span = np.ptp(elbows[:, 0])
    if np.min(elbows[:, 1]) < max(0.16, head_y - 0.30) or elbow_span < 1.08:
        return None

    forearms = wrists - elbows
    if forearms[0, 0] < 0.12 or forearms[1, 0] > -0.12 or np.min(forearms[:, 1]) < 0.15:
        return None
    upper_arms = shoulders - elbows
    arm_lengths = np.linalg.norm(upper_arms, axis=1) * np.linalg.norm(forearms, axis=1)
    elbow_cosines = np.sum(upper_arms * forearms, axis=1) / arm_lengths
    # Straight raised arms, including an A or V shape, do not form the gesture.
    if np.any((elbow_cosines < -0.94) | (elbow_cosines > 0.62)):
        return None

    wrists_gap = np.linalg.norm(wrists[0] - wrists[1])
    tips = None
    if visible[list(HAND_TIPS[0] + HAND_TIPS[1])].all():
        candidate_tips = local[np.array(HAND_TIPS)[order]].mean(axis=1)
        if np.max(np.linalg.norm(candidate_tips - wrists, axis=1)) <= 0.75:
            tips = candidate_tips
    if wrists_gap > 0.56:
        if tips is None or wrists_gap > 0.83 * elbow_span:
            return None
        tip_offset = tips[:, 0] - wrists[:, 0]
        if tip_offset[0] < 0.05 or tip_offset[1] > -0.05:
            return None
        if np.linalg.norm(tips[0] - tips[1]) > 0.67 * elbow_span:
            return None

    contour = np.vstack((shoulders, elbows, wrists))
    if tips is not None:
        contour = np.vstack((contour, tips))
    lower = contour.min(axis=0)
    upper = contour.max(axis=0)
    center = origin + basis @ ((lower + upper) * shoulder_width / 2)
    radii = ((upper - lower) / 2 + 0.12) * shoulder_width
    angle = math.degrees(math.atan2(across[1], across[0]))
    return CircleMark(tuple(np.rint(center).astype(int)), tuple(np.ceil(radii).astype(int)), angle)


def annotate(frame, mark: CircleMark) -> None:
    green = (91, 237, 114)
    cv2.ellipse(frame, mark.center, mark.radii, mark.angle, 0, 360, (21, 44, 26), 6, cv2.LINE_AA)
    cv2.ellipse(frame, mark.center, mark.radii, mark.angle, 0, 360, green, 3, cv2.LINE_AA)
    text = "OVERHEAD CIRCLE"
    scale = min(0.72, frame.shape[1] / 430)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, scale, 2)
    cv2.rectangle(frame, (8, 8), (24 + width, 24 + height + baseline), green, cv2.FILLED)
    cv2.putText(frame, text, (16, 16 + height), font, scale, (21, 44, 26), 2, cv2.LINE_AA)


def detect_circle(landmarker, frame, timestamp_ms: int | None = None):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        result = landmarker.detect(image)
    else:
        result = landmarker.detect_for_video(image, timestamp_ms)
    if result.pose_landmarks:
        height, width = frame.shape[:2]
        return find_circle(result.pose_landmarks[0], width, height)
    return None


def run_image(landmarker, source: Path, output: Path) -> None:
    frame = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"无法解码图片 {source}")
    mark = detect_circle(landmarker, frame)
    if mark is not None:
        annotate(frame, mark)
    written, encoded = cv2.imencode(output.suffix, frame)
    if not written:
        raise OSError(f"无法编码图片 {output}")
    encoded.tofile(output)
    print(f"{'检测到头顶大圆圈' if mark else '未检测到头顶大圆圈'}。输出：{output}")


def run_camera(landmarker, camera_index: int) -> None:
    camera = cv2.VideoCapture(camera_index)
    window = "Overhead Circle | Q or Esc to exit"
    entered_at = None
    last_seen = 0
    last_mark = None
    timestamp = -1
    try:
        if not camera.isOpened():
            raise OSError(f"无法打开摄像头 {camera_index}，可用 --camera 切换设备。")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise OSError(f"无法读取摄像头 {camera_index} 的画面。")
            frame = cv2.flip(frame, 1)
            timestamp = max(timestamp + 1, time.monotonic_ns() // 1_000_000)
            mark = detect_circle(landmarker, frame, timestamp)
            if mark is not None:
                if entered_at is None:
                    entered_at = timestamp
                if timestamp - entered_at >= 220 or last_mark is not None:
                    last_mark, last_seen = mark, timestamp
            else:
                entered_at = None
                if timestamp - last_seen > 150:
                    last_mark = None

            if last_mark is not None:
                annotate(frame, last_mark)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="识别双臂在头顶形成的大圆圈并画绿色标记。")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=0, help="摄像头编号，默认为 0。")
    inputs.add_argument("--image", type=Path, help="检测一张图片并保存标注结果。")
    parser.add_argument("--output", type=Path, help="图片输出路径，默认在原文件名后加 _marked。")
    parser.add_argument("--model", type=Path, default=MODEL, help="MediaPipe Pose Landmarker 模型路径。")
    args = parser.parse_args()
    if args.output is not None and args.image is None:
        parser.error("--output 需要和 --image 一起使用。")

    vision = mp.tasks.vision
    mode = vision.RunningMode.IMAGE if args.image else vision.RunningMode.VIDEO
    try:
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
            running_mode=mode,
        )
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            if args.image is None:
                run_camera(landmarker, args.camera)
            else:
                output = args.output or args.image.with_stem(f"{args.image.stem}_marked")
                run_image(landmarker, args.image, output)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"识别失败：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
