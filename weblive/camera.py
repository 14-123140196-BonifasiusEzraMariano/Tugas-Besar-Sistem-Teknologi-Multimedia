"""Pembaca kamera webcam berkecepatan tinggi bersama (shared ThreadedCamera)."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class SharedWebcam:
    """
    Pembaca frame webcam asinkron (daemon thread) dengan pelacakan frame_seq
    agar processing thread selalu mendapat frame terbaru tanpa duplikasi atau blocking I/O.
    """

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 30):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame: Optional[np.ndarray] = None
        self._seq: int = 0
        self._error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def start(self, camera_index: Optional[int] = None) -> bool:
        with self._lock:
            if camera_index is not None and camera_index != self.camera_index:
                self._stop_locked()
                self.camera_index = camera_index

            if self._running and self._cap is not None and self._cap.isOpened():
                return True

            self._error = None
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)

            if not cap.isOpened():
                cap.release()
                self._error = f"Webcam (indeks {self.camera_index}) tidak dapat dibuka. Pastikan kamera terhubung dan tidak dipakai aplikasi lain."
                return False

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ok, first_frame = cap.read()
            self._cap = cap
            self._running = True
            if ok and first_frame is not None:
                self._frame = first_frame
                self._seq += 1
                self._cond.notify_all()

            self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="SharedWebcamReader")
            self._thread.start()
            return True

    def _reader_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running or self._cap is None:
                    break
                cap = self._cap

            ok, frame = cap.read()
            if not ok or frame is None:
                with self._lock:
                    if not self._running:
                        break
                    self._error = "Gagal membaca frame dari webcam."
                    self._cond.notify_all()
                time.sleep(0.03)
                continue

            with self._lock:
                self._frame = frame
                self._seq += 1
                self._error = None
                self._cond.notify_all()

    def wait_next_frame(self, last_seq: int, timeout: float = 0.25) -> Tuple[int, Optional[np.ndarray], Optional[str]]:
        """Menunggu frame baru (seq > last_seq) dengan timeout ringan."""
        with self._cond:
            if self._seq <= last_seq and self._running:
                self._cond.wait(timeout=timeout)
            frame_copy = self._frame.copy() if self._frame is not None else None
            return self._seq, frame_copy, self._error

    def _stop_locked(self) -> None:
        self._running = False
        self._cond.notify_all()
        thread = self._thread
        cap = self._cap
        self._thread = None
        self._cap = None

        self._lock.release()
        try:
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
            if cap is not None:
                cap.release()
        finally:
            self._lock.acquire()

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

