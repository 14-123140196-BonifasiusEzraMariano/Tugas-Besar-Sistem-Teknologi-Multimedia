"""Entry point standalone untuk deteksi mata, blink counter, dan tampilan FPS."""

import sys
import time
from collections import deque

# Cegah Python membuat folder __pycache__ saat menjalankan skrip ini
sys.dont_write_bytecode = True

import cv2
from blink_counter import BlinkCounter
from eye_detector import EyeDetector


def draw_fps(frame, fps: float) -> None:
    """Menampilkan angka FPS real-time di pojok kanan atas frame."""
    _, width = frame.shape[:2]
    color = (0, 255, 0) if fps >= 24.0 else ((0, 215, 255) if fps >= 15.0 else (0, 0, 255))

    box_w, box_h = 125, 38
    x1 = max(10, width - box_w - 10)
    y1 = 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x1 + box_w, y1 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (x1 + 10, y1 + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )


def resize_keep_aspect(frame, target_width: int = 640):
    """Mengubah ukuran lebar frame dengan menjaga rasio aspek asli."""
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame
    scale = target_width / float(width)
    return cv2.resize(frame, (target_width, int(height * scale)))


def main() -> None:
    """Membuka webcam dan menampilkan deteksi landmark mata secara real-time."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Kamera tidak dapat dibuka. Pastikan webcam terhubung.")

    # Minta resolusi 640x480 ke driver webcam agar pemrosesan tetap ringan
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    detector = EyeDetector()
    counter = BlinkCounter(ear_threshold=0.21, min_closed_frames=1, cooldown_seconds=0.20)
    frame_times = deque(maxlen=30)
    start_time = time.perf_counter()
    last_ts_ms = -1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Mirror horizontal agar tampilan webcam terasa natural
            frame = cv2.flip(frame, 1)
            frame = resize_keep_aspect(frame, target_width=640)

            # MediaPipe VIDEO mode mewajibkan timestamp_ms selalu bertambah
            timestamp_ms = int((time.perf_counter() - start_time) * 1000)
            if timestamp_ms <= last_ts_ms:
                timestamp_ms = last_ts_ms + 1
            last_ts_ms = timestamp_ms

            eyes = detector.detect_eyes(frame, timestamp_ms)
            if eyes is not None:
                left_eye, right_eye = eyes
                counter.update(left_eye, right_eye)

            counter.draw_hud(frame)

            now = time.perf_counter()
            frame_times.append(now)
            fps = (
                (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                if len(frame_times) >= 2 and (frame_times[-1] - frame_times[0]) > 1e-6
                else 0.0
            )
            draw_fps(frame, fps)

            cv2.imshow("WinkBeat - Blink Counter", frame)

            # Tekan 'r' untuk reset hitungan, 'q' atau ESC untuk keluar
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                counter.reset()
            elif key in (ord("q"), 27):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

