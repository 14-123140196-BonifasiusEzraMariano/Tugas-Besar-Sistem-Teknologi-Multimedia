"""Entry point standalone untuk menjalankan kamera dan deteksi mata (Tahap 1)."""

import time

import cv2
from eye_detector import EyeDetector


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

    detector = EyeDetector()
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
                EyeDetector.draw_eyes(frame, left_eye, right_eye)
                status_text = "Mata Terdeteksi"
                status_color = (0, 255, 0)
            else:
                status_text = "Wajah / Mata Tidak Terdeteksi"
                status_color = (0, 0, 255)

            cv2.putText(
                frame,
                status_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )

            cv2.imshow("WinkBeat - Tahap 1: Deteksi Mata", frame)

            # Tekan 'q' atau ESC untuk keluar
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

