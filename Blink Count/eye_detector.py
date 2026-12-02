"""Modul deteksi titik landmark mata menggunakan MediaPipe Face Landmarker."""

import os
import urllib.request
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# URL resmi model MediaPipe Face Landmarker (float16)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Indeks 6 titik landmark mata standar MediaPipe Face Landmarker:
# [sudut luar, kelopak atas-luar, kelopak atas-dalam,
#  sudut dalam, kelopak bawah-dalam, kelopak bawah-luar]
LEFT_EYE_INDICES: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)

Point2D = Tuple[int, int]


def ensure_face_landmarker_model(model_path: str) -> str:
    """Memastikan file model ``face_landmarker.task`` tersedia secara lokal.

    Jika file model belum ada di ``model_path``, fungsi akan mengunduhnya
    secara otomatis dari penyimpanan resmi MediaPipe.

    Args:
        model_path: Path tujuan penyimpanan file ``.task``.

    Returns:
        Path absolut atau relatif ke file model yang siap digunakan.
    """
    if os.path.exists(model_path):
        return model_path

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print(f"Mengunduh model Face Landmarker ke {model_path} ...")
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, model_path)
    print("Unduhan model selesai.")
    return model_path


class EyeDetector:
    """Detektor landmark mata kiri dan kanan berbasis MediaPipe Face Landmarker."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        """Inisialisasi MediaPipe Face Landmarker dalam mode VIDEO.

        Args:
            model_path: Path ke file ``face_landmarker.task``. Jika None,
                otomatis menggunakan ``models/face_landmarker.task`` di folder ini.
        """
        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, "models", "face_landmarker.task")

        ensure_face_landmarker_model(model_path)

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect_eyes(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
    ) -> Optional[Tuple[List[Point2D], List[Point2D]]]:
        """Mendeteksi koordinat piksel 6 titik mata kiri dan kanan pada frame.

        Args:
            frame: Citra frame BGR OpenCV berukuran (H, W, 3).
            timestamp_ms: Timestamp frame dalam milidetik (harus meningkat).

        Returns:
            Tuple ``(left_eye_points, right_eye_points)`` dalam koordinat piksel
            ``(x, y)``, atau ``None`` jika wajah tidak terdeteksi.
        """
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None

        face_landmarks = result.face_landmarks[0]

        # Konversi koordinat ternormalisasi [0..1] ke piksel (x, y)
        left_eye = [
            (int(face_landmarks[idx].x * width), int(face_landmarks[idx].y * height))
            for idx in LEFT_EYE_INDICES
        ]
        right_eye = [
            (int(face_landmarks[idx].x * width), int(face_landmarks[idx].y * height))
            for idx in RIGHT_EYE_INDICES
        ]
        return left_eye, right_eye

    @staticmethod
    def draw_eyes(
        frame: np.ndarray,
        left_eye: List[Point2D],
        right_eye: List[Point2D],
    ) -> np.ndarray:
        """Menggambar titik dan kontur landmark mata pada frame.

        Args:
            frame: Citra frame BGR OpenCV.
            left_eye: Daftar 6 koordinat piksel mata kiri.
            right_eye: Daftar 6 koordinat piksel mata kanan.

        Returns:
            Frame yang sudah digambari titik dan garis kontur kedua mata.
        """
        for eye_points in (left_eye, right_eye):
            pts = np.array(eye_points, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=1)
            for x, y in eye_points:
                cv2.circle(frame, (x, y), radius=2, color=(0, 255, 255), thickness=-1)
        return frame

    def close(self) -> None:
        """Menutup resource MediaPipe Face Landmarker."""
        self._landmarker.close()

