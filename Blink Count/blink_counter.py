"""Modul penghitung kedipan mata berdasarkan jarak antar kelopak mata (EAR)."""

import time
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def compute_eyelid_metrics(
    eye_points: Sequence[Sequence[float]],
) -> Tuple[float, float]:
    """Menghitung jarak vertikal kelopak mata dan Eye Aspect Ratio (EAR).

    Menggunakan 6 titik landmark mata berurutan ``[p1, p2, p3, p4, p5, p6]``:
    - ``p1, p4``: sudut luar dan sudut dalam mata (lebar horizontal mata).
    - ``p2, p6`` dan ``p3, p5``: pasangan titik kelopak mata atas dan bawah.

    Rumus jarak kelopak mata rata-rata (piksel):
        ``eyelid_dist = (||p2 - p6|| + ||p3 - p5||) / 2``

    Rumus EAR (ternormalisasi terhadap lebar mata agar tahan perubahan jarak wajah):
        ``EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)``

    Args:
        eye_points: Urutan 6 koordinat ``(x, y)`` titik landmark satu mata.

    Returns:
        Tuple ``(ear, eyelid_distance_px)``:
            - ``ear``: Nilai rasio bukaan mata (turun mendekati 0 saat berkedip).
            - ``eyelid_distance_px``: Rata-rata jarak vertikal antar kelopak (piksel).
    """
    if len(eye_points) != 6:
        raise ValueError(f"Dibutuhkan tepat 6 titik mata, diterima {len(eye_points)}.")

    pts = np.asarray(eye_points, dtype=np.float64)
    p1, p2, p3, p4, p5, p6 = pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]

    # Jarak vertikal antar kelopak mata atas dan bawah pada dua sisi
    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    avg_eyelid_dist = (vertical_1 + vertical_2) / 2.0

    # Lebar horizontal mata untuk normalisasi skala
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal <= 1e-6:
        return 0.0, avg_eyelid_dist

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear), float(avg_eyelid_dist)


class BlinkCounter:
    """Penghitung kedipan mata dengan parameter batas jarak kelopak & cooldown.

    Satu kedipan valid dihitung saat jarak kelopak mata (EAR) turun di bawah
    ``ear_threshold`` minimal ``min_closed_frames`` frame berturut-turut, lalu
    kembali terbuka melewati jeda ``cooldown_seconds``.
    """

    def __init__(
        self,
        ear_threshold: float = 0.21,
        min_closed_frames: int = 1,
        cooldown_seconds: float = 0.20,
    ) -> None:
        """Inisialisasi parameter deteksi kedipan mata.

        Args:
            ear_threshold: Ambang batas EAR jarak kelopak mata. Di bawah nilai
                ini mata dianggap tertutup.
            min_closed_frames: Jumlah frame tertutup berturut-turut minimum
                sebelum dianggap kedipan.
            cooldown_seconds: Jeda minimum (detik) antar kedipan agar satu
                kedipan tidak terhitung ganda.
        """
        self.ear_threshold = ear_threshold
        self.min_closed_frames = min_closed_frames
        self.cooldown_seconds = cooldown_seconds

        self.blink_count: int = 0
        self.closed_frames: int = 0
        self.is_blinking: bool = False
        self.last_ear: float = 0.0
        self.last_eyelid_dist: float = 0.0
        self._last_blink_time: float = 0.0

    def update(
        self,
        left_eye: Sequence[Sequence[float]],
        right_eye: Sequence[Sequence[float]],
        timestamp: Optional[float] = None,
    ) -> Tuple[int, float, float, bool]:
        """Memperbarui hitungan kedipan berdasarkan jarak kelopak kedua mata.

        Args:
            left_eye: 6 titik koordinat ``(x, y)`` mata kiri.
            right_eye: 6 titik koordinat ``(x, y)`` mata kanan.
            timestamp: Waktu frame dalam detik. Jika None, memakai ``time.time()``.

        Returns:
            Tuple ``(blink_count, avg_ear, avg_eyelid_dist, just_blinked)``.
        """
        now = time.time() if timestamp is None else timestamp

        left_ear, left_dist = compute_eyelid_metrics(left_eye)
        right_ear, right_dist = compute_eyelid_metrics(right_eye)

        avg_ear = (left_ear + right_ear) / 2.0
        avg_dist = (left_dist + right_dist) / 2.0

        self.last_ear = avg_ear
        self.last_eyelid_dist = avg_dist
        just_blinked = False

        if avg_ear < self.ear_threshold:
            # Kelopak mata menutup: catat jumlah frame tertutup
            self.closed_frames += 1
            if self.closed_frames >= self.min_closed_frames:
                self.is_blinking = True
        else:
            # Kelopak mata kembali terbuka: hitung 1 kedipan jika lolos cooldown
            if self.is_blinking and (now - self._last_blink_time) >= self.cooldown_seconds:
                self.blink_count += 1
                self._last_blink_time = now
                just_blinked = True

            self.closed_frames = 0
            self.is_blinking = False

        return self.blink_count, avg_ear, avg_dist, just_blinked

    def reset(self) -> None:
        """Mengatur ulang hitungan kedipan dan state detektor ke nol."""
        self.blink_count = 0
        self.closed_frames = 0
        self.is_blinking = False
        self.last_ear = 0.0
        self.last_eyelid_dist = 0.0
        self._last_blink_time = 0.0

    def draw_hud(
        self,
        frame: np.ndarray,
        face_detected: bool = True,
    ) -> np.ndarray:
        """Menampilkan HUD jumlah kedipan dan jarak kelopak mata pada frame.

        Args:
            frame: Citra frame BGR OpenCV.
            face_detected: Status apakah wajah terdeteksi pada frame ini.

        Returns:
            Frame yang sudah dilengkapi tampilan HUD Blink Counter.
        """
        # Kotak background gelap semi-transparan di kiri atas agar teks mudah dibaca
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (275, 110), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(
            frame,
            f"Blinks: {self.blink_count}",
            (22, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )

        if face_detected:
            eye_state = "BLINK" if self.is_blinking else "OPEN"
            state_color = (0, 165, 255) if self.is_blinking else (0, 255, 0)
            info_text = f"EAR: {self.last_ear:.2f} | Gap: {self.last_eyelid_dist:.1f}px"
        else:
            eye_state = "NO FACE"
            state_color = (0, 0, 255)
            info_text = "EAR: -- | Gap: --"

        cv2.putText(
            frame,
            info_text,
            (22, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
        )
        cv2.putText(
            frame,
            f"State: {eye_state} (R=Reset)",
            (22, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            state_color,
            1,
        )
        return frame

