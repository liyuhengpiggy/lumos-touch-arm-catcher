"""摄像头采集模块：支持实时多线程抓帧、最新帧优先（防缓存堆积）、视频回放与跨平台打开。"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


@dataclass
class FramePacket:
    """带精确单调时钟时间戳的图像帧数据包。"""

    frame: np.ndarray
    timestamp: float
    frame_id: int
    capture_latency_ms: float


class CameraStream:
    """异步摄像头采集器，始终保留最新一帧，避免队列堆积引入视觉延迟。"""

    def __init__(
        self,
        source: Union[int, str, Path] = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        loop_video: bool = True,
    ):
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.loop_video = loop_video

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest: Optional[FramePacket] = None
        self._frame_id = 0
        self._is_file = False

        # FPS 统计
        self._fps_actual = 0.0
        self._last_error = ""

    @property
    def actual_fps(self) -> float:
        return self._fps_actual

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _open_capture(self) -> cv2.VideoCapture:
        src = self.source
        if isinstance(src, Path):
            src = str(src)

        if isinstance(src, str) and src.isdigit():
            src = int(src)

        if isinstance(src, str) and Path(src).is_file():
            self._is_file = True
            cap = cv2.VideoCapture(src)
            return cap

        self._is_file = False
        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        elif sys.platform == "win32":
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
        else:
            cap = cv2.VideoCapture(src)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self) -> bool:
        """启动后台采集线程。返回是否成功打开摄像头或视频文件。"""
        if self.is_running:
            return True
        self._cap = self._open_capture()
        if not self._cap.isOpened():
            self._last_error = f"无法打开视频源: {self.source}"
            self._cap.release()
            self._cap = None
            return False

        self._stop.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="camera_capture", daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        fps_cnt = 0
        fps_t0 = time.monotonic()
        video_fps = self._cap.get(cv2.CAP_PROP_FPS) if self._cap is not None else 0.0
        frame_interval = (1.0 / video_fps) if (self._is_file and video_fps > 1.0) else 0.0

        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._last_error = f"视频源连接断开: {self.source}"
                self._stop.wait(0.2)
                continue

            t_start = time.monotonic()
            ok, frame = self._cap.read()
            t_end = time.monotonic()

            if not ok or frame is None:
                if self._is_file and self.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self._last_error = "视频流结束或读帧失败"
                self._stop.wait(0.05)
                continue

            # 取采集窗口中点作为图像曝光近似时间戳，便于与机械臂位姿缓存插值对齐
            ts = 0.5 * (t_start + t_end)
            latency_ms = (t_end - t_start) * 1000.0

            self._frame_id += 1
            pkt = FramePacket(
                frame=frame,
                timestamp=ts,
                frame_id=self._frame_id,
                capture_latency_ms=latency_ms,
            )
            with self._cond:
                self._latest = pkt
                self._cond.notify_all()

            fps_cnt += 1
            if t_end - fps_t0 >= 0.5:
                self._fps_actual = fps_cnt / (t_end - fps_t0)
                fps_cnt = 0
                fps_t0 = t_end

            if frame_interval > 0.0:
                remain = frame_interval - (time.monotonic() - t_start)
                if remain > 0.0:
                    self._stop.wait(remain)

    def read_latest(self, last_frame_id: int = -1, timeout: float = 0.2) -> Optional[FramePacket]:
        """获取最新一帧（若尚无新帧则最多等待 timeout 秒）。"""
        with self._cond:
            self._cond.wait_for(
                lambda: self._stop.is_set()
                or (self._latest is not None and self._latest.frame_id != last_frame_id),
                timeout=timeout,
            )
            if self._latest is None or self._latest.frame_id == last_frame_id:
                return None
            return self._latest

    def stop(self) -> None:
        """停止采集线程并释放摄像头资源。"""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
