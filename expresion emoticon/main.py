"""
Aplikasi Utama: Deteksi Wajah & Mood dengan Output Emoticon
(Murni Sistem Teknologi Multimedia — Tanpa Deep Learning)

Mode eksekusi:
  1. Webcam Live  : python main.py
  2. File Video   : python main.py --source video.mp4
  3. File Gambar  : python main.py --image foto.jpg --output hasil.jpg
  4. Demo Sintetis: python main.py --demo

Kontrol Keyboard (saat jendela aktif):
  [C] : Kalibrasi wajah NETRAL pengguna (20 frame) untuk akurasi personal
  [R] : Reset kalibrasi ke baseline antropometris standar
  [D] : Tampilkan / sembunyikan Panel Pipeline Inspector (YCrCb, Sobel, MouthMap)
  [E] : Ubah posisi emoticon (floating / corner / mask)
  [S] : Simpan tangkapan layar (screenshot) ke folder outputs/
  [Q] atau [ESC] : Keluar
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from src.emoticon_renderer import (
    MOOD_COLORS_BGR,
    MOOD_LABELS_ID,
    ensure_emoticon_assets,
    overlay_bgra,
)
from src.face_detector import ClassicalFaceDetector, FaceBox
from src.feature_extractor import ClassicalFeatureExtractor, FacialFeatures, FeatureDebugMaps
from src.mood_classifier import MOODS, MoodPrediction, RuleBasedMoodClassifier
from src.preprocessing import ImagePreprocessor
from src.synthetic_face import generate_synthetic_face

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets" / "emoticons"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def draw_corner_box(
    img: np.ndarray,
    box: FaceBox,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Menggambar kotak deteksi wajah bergaya sudut HUD multimedia."""
    x, y, w, h = box.as_tuple
    corner = max(14, min(w, h) // 5)

    # Kotak tipis transparan halus
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)

    # 4 sudut tegas
    t = thickness + 1
    cv2.line(img, (x, y), (x + corner, y), color, t, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + corner), color, t, cv2.LINE_AA)

    cv2.line(img, (x + w, y), (x + w - corner, y), color, t, cv2.LINE_AA)
    cv2.line(img, (x + w, y), (x + w, y + corner), color, t, cv2.LINE_AA)

    cv2.line(img, (x, y + h), (x + corner, y + h), color, t, cv2.LINE_AA)
    cv2.line(img, (x, y + h), (x, y + h - corner), color, t, cv2.LINE_AA)

    cv2.line(img, (x + w, y + h), (x + w - corner, y + h), color, t, cv2.LINE_AA)
    cv2.line(img, (x + w, y + h), (x + w, y + h - corner), color, t, cv2.LINE_AA)


def _darken_strip(img: np.ndarray, y1: int, y2: int, alpha_dark: float = 0.72) -> None:
    """Menggelapkan pita horizontal [y1:y2] secara in-place tanpa menyalin seluruh frame."""
    strip = img[y1:y2]
    inv = int((1.0 - alpha_dark) * 256)
    bias = int(22 * alpha_dark)
    strip[:] = ((strip.astype(np.uint16) * inv) >> 8).astype(np.uint8) + bias


def render_hud_and_emoticon(
    frame: np.ndarray,
    face: Optional[FaceBox],
    prediction: Optional[MoodPrediction],
    emoticons: Dict[str, np.ndarray],
    emoticon_mode: str,
    fps: float,
    calibrating: bool,
    calib_progress: float,
) -> np.ndarray:
    """Menggambar kotak wajah, overlay emoticon alpha-blending, dan status HUD (dioptimasi)."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Banner atas semi-transparan (hanya memproses 42 baris piksel, bukan full frame)
    _darken_strip(canvas, 0, min(42, h), alpha_dark=0.72)

    cv2.putText(
        canvas,
        "STM Mood Detector (Pure Image Processing - No Deep Learning)",
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS: {fps:4.1f}",
        (w - 95, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (120, 235, 160),
        1,
        cv2.LINE_AA,
    )

    if face is not None and prediction is not None:
        mood = prediction.mood
        color = MOOD_COLORS_BGR.get(mood, (200, 200, 200))
        label_id = MOOD_LABELS_ID.get(mood, mood.upper())

        draw_corner_box(canvas, face, color, thickness=2)

        # Label di atas kotak wajah: Mood + Nilai Kepercayaan Berbasis Jarak Kamera (tanpa % ekspresi)
        dist_pct = int(round(face.distance_confidence * 100))
        tag = f"{label_id} | Kepercayaan: {dist_pct}% ({face.distance_status})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
        tag_y = max(th + 50, face.y - 10)
        tag_x = max(6, min(face.x, w - tw - 22))
        cv2.rectangle(canvas, (tag_x, tag_y - th - 10), (tag_x + tw + 14, tag_y + 4), color, -1)
        cv2.putText(
            canvas,
            tag,
            (tag_x + 7, tag_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        # Bar progres halus saat jeda konfirmasi perpindahan mood (1-2 detik)
        if prediction.pending_mood is not None and prediction.transition_progress > 0.05:
            p_color = MOOD_COLORS_BGR.get(prediction.pending_mood, (220, 220, 220))
            bar_x1 = tag_x
            bar_x2 = tag_x + tw + 14
            bar_y1 = tag_y + 4
            bar_y2 = tag_y + 8
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 42, 48), -1)
            fill_w = int((bar_x2 - bar_x1) * prediction.transition_progress)
            if fill_w > 0:
                cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), p_color, -1)

        # Kompositing Alpha-Blending Emoticon (ukuran dikuantisasi kelipatan 8px agar cache hit tinggi)
        emo_bgra = emoticons[mood]
        if emoticon_mode == "floating":
            raw_size = max(68, min(128, int(face.w * 0.55)))
            emo_size = max(64, (raw_size // 8) * 8)
            ex = face.x + face.w + 12
            if ex + emo_size > w - 8:
                ex = max(8, face.x - emo_size - 12)
            ey = max(48, min(h - emo_size - 38, face.y))
            overlay_bgra(canvas, emo_bgra, ex, ey, emo_size, emo_size, opacity=0.96)
        elif emoticon_mode == "mask":
            raw_size = max(face.w, int(face.h * 0.90))
            emo_size = max(64, (raw_size // 8) * 8)
            ex = face.x + (face.w - emo_size) // 2
            ey = face.y + (face.h - emo_size) // 2
            overlay_bgra(canvas, emo_bgra, ex, ey, emo_size, emo_size, opacity=0.88)

        # Badge emoticon di sudut kanan bawah frame utama (ukuran tetap 84x84 -> selalu cache hit)
        badge_size = 84
        overlay_bgra(canvas, emo_bgra, w - badge_size - 14, h - badge_size - 40, badge_size, badge_size, opacity=0.95)
    else:
        cv2.putText(
            canvas,
            "Wajah tidak terdeteksi - posisikan wajah di depan kamera",
            (18, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (90, 180, 255),
            2,
            cv2.LINE_AA,
        )

    # Progress bar kalibrasi Netral [C]
    if calibrating:
        bar_w = int(w * 0.50)
        bx = (w - bar_w) // 2
        by = 54
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 26), (30, 30, 35), -1)
        cv2.rectangle(canvas, (bx, by), (bx + int(bar_w * calib_progress), by + 26), (70, 220, 120), -1)
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 26), (220, 220, 220), 1)
        cv2.putText(
            canvas,
            f"Kalibrasi NETRAL (wajah santai)... {int(calib_progress * 100)}%",
            (bx + 12, by + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Footer petunjuk tombol (hanya memproses 30 baris bawah)
    _darken_strip(canvas, max(0, h - 30), h, alpha_dark=0.78)
    calib_txt = "Calibrated" if (prediction and prediction.calibrated) else "Default"
    cv2.putText(
        canvas,
        f"[C] Calibrate({calib_txt})  [R] Reset  [D] Pipeline  [E] Mode:{emoticon_mode}  [S] Save  [Q] Quit",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (210, 215, 222),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_pipeline_inspector(
    target_height: int,
    skin_mask: np.ndarray,
    debug_maps: Optional[FeatureDebugMaps],
    features: Optional[FacialFeatures],
    prediction: Optional[MoodPrediction],
) -> np.ndarray:
    """
    Membangun panel samping 'Pipeline Inspector' untuk memvisualisasikan
    tahapan pengolahan citra digital secara real-time (sangat berguna untuk presentasi STM).
    """
    panel_w = 340
    panel = np.full((target_height, panel_w, 3), (24, 26, 32), dtype=np.uint8)

    cv2.putText(
        panel,
        "PIPELINE MULTIMEDIA (NON-DL)",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (110, 215, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(panel, (12, 36), (panel_w - 12, 36), (65, 70, 82), 1)

    thumb_w, thumb_h = 152, 114
    skin_bgr = cv2.cvtColor(cv2.resize(skin_mask, (thumb_w, thumb_h)), cv2.COLOR_GRAY2BGR)

    if debug_maps is not None:
        face_thumb = cv2.resize(debug_maps.face_roi_bgr, (thumb_w, thumb_h))
        sobel_thumb = cv2.resize(debug_maps.sobel_edge_bgr, (thumb_w, thumb_h))
        mouth_thumb = cv2.resize(debug_maps.mouth_map_bgr, (thumb_w, thumb_h))
    else:
        empty = np.full((thumb_h, thumb_w, 3), (38, 40, 48), dtype=np.uint8)
        face_thumb = sobel_thumb = mouth_thumb = empty

    tiles = [
        ("1. Skin Mask (YCrCb+HSV)", skin_bgr, 12, 46),
        ("2. Face ROI + Curve", face_thumb, 176, 46),
        ("3. Sobel Edge + Brows", sobel_thumb, 12, 182),
        ("4. MouthMap (RGB+YCrCb)", mouth_thumb, 176, 182),
    ]

    for title, img_tile, tx, ty in tiles:
        cv2.putText(panel, title, (tx, ty + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (205, 210, 220), 1, cv2.LINE_AA)
        y_img = ty + 16
        if y_img + thumb_h <= target_height:
            panel[y_img : y_img + thumb_h, tx : tx + thumb_w] = img_tile
            cv2.rectangle(panel, (tx, y_img), (tx + thumb_w, y_img + thumb_h), (75, 82, 96), 1)

    # Bagian Grafik Skor Mood
    y_cursor = 326
    if y_cursor + 120 <= target_height:
        cv2.putText(panel, "Skor Klasifikasi Mood (Fuzzy Rules):", (14, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
        y_cursor += 14
        scores = prediction.scores if prediction else {m: 0.0 for m in MOODS}
        for m in MOODS:
            val = float(scores.get(m, 0.0))
            lbl = MOOD_LABELS_ID[m]
            col = MOOD_COLORS_BGR[m]
            cv2.putText(panel, f"{lbl:<8}", (14, y_cursor + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 225, 230), 1, cv2.LINE_AA)
            bar_x = 96
            bar_max_w = 185
            cv2.rectangle(panel, (bar_x, y_cursor + 2), (bar_x + bar_max_w, y_cursor + 15), (45, 48, 56), -1)
            cv2.rectangle(panel, (bar_x, y_cursor + 2), (bar_x + int(bar_max_w * val), y_cursor + 15), col, -1)
            cv2.putText(panel, f"{val * 100:4.0f}%", (bar_x + bar_max_w + 6, y_cursor + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 215, 220), 1, cv2.LINE_AA)
            y_cursor += 20

    # Nilai fitur numerik singkat
    if features is not None and y_cursor + 38 <= target_height:
        y_cursor += 8
        cv2.line(panel, (12, y_cursor - 6), (panel_w - 12, y_cursor - 6), (65, 70, 82), 1)
        f_txt1 = f"Curve:{features.smile_curvature:+.2f}  Open:{features.mouth_openness:.2f}  W:{features.mouth_width_ratio:.2f}"
        f_txt2 = f"BrowGap:{features.brow_eye_gap:.2f}  Tilt:{features.brow_inner_drop:+.3f}  Fur:{features.glabella_furrow:.2f}"
        cv2.putText(panel, f_txt1, (14, y_cursor + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 230, 195), 1, cv2.LINE_AA)
        cv2.putText(panel, f_txt2, (14, y_cursor + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 215, 240), 1, cv2.LINE_AA)

    return panel


class MoodDetectionSystem:
    """Orkestrator seluruh pipeline Sistem Teknologi Multimedia (dioptimasi real-time)."""

    def __init__(self, inspector_stride: int = 3, mood_change_delay: float = 1.5):
        self.preprocessor = ImagePreprocessor()
        self.face_detector = ClassicalFaceDetector()
        self.feature_extractor = ClassicalFeatureExtractor()
        self.classifier = RuleBasedMoodClassifier(mood_change_delay=mood_change_delay)
        self.emoticons = ensure_emoticon_assets(ASSETS_DIR, size=256)

        # Panel Pipeline Inspector diperbarui setiap N frame pada mode video agar FPS tinggi
        self._inspector_stride = max(1, inspector_stride)
        self._frame_counter = 0
        self._no_face_frames = 0
        self._cached_panel: Optional[np.ndarray] = None
        self._combined_buf: Optional[np.ndarray] = None

    def process_frame(
        self,
        bgr: np.ndarray,
        use_temporal: bool = True,
        show_pipeline: bool = True,
        emoticon_mode: str = "floating",
        fps: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> tuple[np.ndarray, Optional[FaceBox], Optional[FacialFeatures], Optional[MoodPrediction]]:
        self._frame_counter += 1
        refresh_inspector = show_pipeline and (
            (not use_temporal)
            or (self._cached_panel is None)
            or (self._cached_panel.shape[0] != bgr.shape[0])
            or (self._frame_counter % self._inspector_stride == 0)
        )

        prep = self.preprocessor.process(bgr)
        face, skin_mask, _ = self.face_detector.detect(prep, use_temporal_smoothing=use_temporal)

        features: Optional[FacialFeatures] = None
        debug_maps: Optional[FeatureDebugMaps] = None
        prediction: Optional[MoodPrediction] = None

        if face is not None:
            self._no_face_frames = 0
            features, debug_maps = self.feature_extractor.extract(prep, face, build_debug=refresh_inspector)
            prediction = self.classifier.predict(
                features,
                use_temporal_smoothing=use_temporal,
                timestamp=timestamp,
            )
        elif use_temporal:
            self._no_face_frames += 1
            if self._no_face_frames == 15:
                self.classifier.reset_temporal()

        main_view = render_hud_and_emoticon(
            frame=bgr,
            face=face,
            prediction=prediction,
            emoticons=self.emoticons,
            emoticon_mode=emoticon_mode,
            fps=fps,
            calibrating=self.classifier.is_calibrating,
            calib_progress=self.classifier.calibration_progress,
        )

        if show_pipeline:
            if refresh_inspector:
                self._cached_panel = build_pipeline_inspector(
                    target_height=main_view.shape[0],
                    skin_mask=skin_mask,
                    debug_maps=debug_maps,
                    features=features,
                    prediction=prediction,
                )
            panel = self._cached_panel
            mh, mw = main_view.shape[:2]
            pw = panel.shape[1]
            if self._combined_buf is None or self._combined_buf.shape != (mh, mw + pw, 3):
                self._combined_buf = np.empty((mh, mw + pw, 3), dtype=np.uint8)
            self._combined_buf[:, :mw] = main_view
            self._combined_buf[:, mw:] = panel
            combined = self._combined_buf
        else:
            combined = main_view

        return combined, face, features, prediction


def run_image_mode(system: MoodDetectionSystem, image_path: str, output_path: Optional[str], no_gui: bool) -> int:
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Gagal membaca gambar: {image_path}")
        return 1

    # Resize jika gambar terlalu besar agar nyaman dilihat
    h, w = img.shape[:2]
    if w > 960:
        scale = 960.0 / w
        img = cv2.resize(img, (960, int(h * scale)), interpolation=cv2.INTER_AREA)

    result_img, face, features, pred = system.process_frame(
        img, use_temporal=False, show_pipeline=True, emoticon_mode="floating", fps=0.0
    )

    if pred is not None and face is not None:
        print(f"Wajah terdeteksi di {face.as_tuple} | Mood: {MOOD_LABELS_ID[pred.mood]} ({pred.confidence * 100:.1f}%)")
        print("Distribusi skor:", {k: round(v, 3) for k, v in pred.scores.items()})
    else:
        print("Wajah tidak terdeteksi pada gambar.")

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), result_img)
        print(f"Hasil disimpan ke: {out_p}")

    if not no_gui:
        cv2.imshow("STM Mood Detector", result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_demo_mode(system: MoodDetectionSystem) -> int:
    """Mode demo interaktif memakai wajah sintetis (berputar melalui 4 mood)."""
    print("[DEMO MODE] Menjalankan simulasi 4 ekspresi wajah sintetis. Tekan [Q] untuk keluar.")
    mood_cycle = ["neutral", "happy", "sad", "angry"]
    show_pipeline = True
    emo_modes = ["floating", "mask", "corner"]
    emo_idx = 0

    start_t = time.time()
    prev_t = start_t
    last_mood = None

    while True:
        now = time.time()
        dt = max(1e-4, now - prev_t)
        prev_t = now
        fps = 1.0 / dt

        cycle_idx = int((now - start_t) // 3.0) % len(mood_cycle)
        gt_mood = mood_cycle[cycle_idx]
        if gt_mood != last_mood:
            system.classifier.reset_temporal()
            last_mood = gt_mood

        frame = generate_synthetic_face(gt_mood, width=640, height=480)
        cv2.putText(
            frame,
            f"Simulasi Ekspresi: {MOOD_LABELS_ID[gt_mood]}",
            (14, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 240, 160),
            2,
            cv2.LINE_AA,
        )

        view, _, _, _ = system.process_frame(
            frame,
            use_temporal=True,
            show_pipeline=show_pipeline,
            emoticon_mode=emo_modes[emo_idx],
            fps=fps,
        )
        cv2.imshow("STM Mood Detector - Demo Mode", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("d"), ord("D")):
            show_pipeline = not show_pipeline
        elif key in (ord("e"), ord("E")):
            emo_idx = (emo_idx + 1) % len(emo_modes)
        elif key in (ord("s"), ord("S")):
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            fname = OUTPUTS_DIR / f"demo_{gt_mood}_{int(time.time())}.png"
            cv2.imwrite(str(fname), view)
            print(f"[SAVED] {fname}")

    cv2.destroyAllWindows()
    return 0


class ThreadedCamera:
    """Pembaca frame webcam asinkron (daemon thread) agar loop utama tidak terhambat I/O USB."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ok: bool = False
        self._stopped: bool = False
        self._thread = threading.Thread(target=self._reader, daemon=True)

        # Baca frame pertama secara sinkron agar siap pakai
        self._ok, self._frame = self.cap.read()
        self._thread.start()

    def _reader(self) -> None:
        while not self._stopped:
            ok, frame = self.cap.read()
            if not ok:
                with self._lock:
                    self._ok = False
                break
            with self._lock:
                self._ok = True
                self._frame = frame

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            return self._ok, self._frame

    def release(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def run_video_mode(
    system: MoodDetectionSystem,
    source: str | int,
    flip_mirror: bool,
    auto_calibrate: bool = True,
) -> int:
    """Mode kamera webcam atau file video real-time berkecepatan tinggi."""
    is_webcam = isinstance(source, int)
    if is_webcam:
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        # Aktifkan kompresi MJPG & 30 FPS agar webcam Windows tidak terkunci di 10-15 FPS YUY2
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Tidak dapat membuka kamera/video: {source}")
        print("Tips: Anda tetap bisa mencoba simulasi tanpa kamera dengan: python main.py --demo")
        return 1

    stream: ThreadedCamera | cv2.VideoCapture = ThreadedCamera(cap) if is_webcam else cap

    show_pipeline = True
    emo_modes = ["floating", "mask", "corner"]
    emo_idx = 0
    prev_t = time.time()
    fps_ema = 0.0

    if is_webcam and auto_calibrate:
        system.classifier.start_calibration()
        print(
            "[INFO] Kalibrasi otomatis wajah NETRAL dimulai (~1 detik, tatap kamera dengan ekspresi santai). "
            "Tekan [C] kapan saja untuk kalibrasi ulang, [Q] untuk keluar."
        )
    else:
        print("[INFO] Aplikasi berjalan! Tekan [C] saat wajah Netral untuk kalibrasi, [Q] untuk keluar.")
    try:
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                if not is_webcam:
                    print("[INFO] Video selesai.")
                else:
                    print("[WARN] Gagal membaca frame dari kamera.")
                break

            if flip_mirror and is_webcam:
                frame = cv2.flip(frame, 1)

            if frame.shape[1] != 640:
                scale = 640.0 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)

            now = time.time()
            inst_fps = 1.0 / max(1e-4, now - prev_t)
            prev_t = now
            fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

            view, _, _, _ = system.process_frame(
                frame,
                use_temporal=True,
                show_pipeline=show_pipeline,
                emoticon_mode=emo_modes[emo_idx],
                fps=fps_ema,
            )
            cv2.imshow("STM Mood Detector", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("c"), ord("C")):
                print("[INFO] Memulai kalibrasi wajah NETRAL...")
                system.classifier.start_calibration()
            elif key in (ord("r"), ord("R")):
                print("[INFO] Kalibrasi di-reset ke baseline default.")
                system.classifier.reset_calibration()
            elif key in (ord("d"), ord("D")):
                show_pipeline = not show_pipeline
            elif key in (ord("e"), ord("E")):
                emo_idx = (emo_idx + 1) % len(emo_modes)
            elif key in (ord("s"), ord("S")):
                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                fname = OUTPUTS_DIR / f"capture_{int(time.time())}.png"
                cv2.imwrite(str(fname), view)
                print(f"[SAVED] Screenshot tersimpan di {fname}")
    finally:
        stream.release()
        cv2.destroyAllWindows()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteksi Wajah & Mood + Output Emoticon (Murni Sistem Teknologi Multimedia - Tanpa Deep Learning)"
    )
    parser.add_argument("--source", default="0", help="Indeks kamera (0, 1, ...) atau path file video.")
    parser.add_argument("--image", default=None, help="Proses satu file gambar statis.")
    parser.add_argument("--output", default=None, help="Path penyimpanan hasil gambar (khusus mode --image).")
    parser.add_argument("--demo", action="store_true", help="Jalankan mode simulasi wajah sintetis (4 mood).")
    parser.add_argument("--no-mirror", action="store_true", help="Matikan flip horizontal pada webcam.")
    parser.add_argument("--no-auto-calib", action="store_true", help="Matikan kalibrasi netral otomatis saat buka webcam.")
    parser.add_argument("--no-gui", action="store_true", help="Jangan tampilkan jendela GUI (khusus mode --image).")
    parser.add_argument(
        "--mood-delay",
        type=float,
        default=1.5,
        help="Jeda konfirmasi perubahan emoticon mood dalam detik (default: 1.5 detik).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mood_delay = float(np.clip(args.mood_delay, 0.0, 5.0))
    system = MoodDetectionSystem(mood_change_delay=mood_delay)

    if args.demo:
        return run_demo_mode(system)
    if args.image:
        return run_image_mode(system, args.image, args.output, args.no_gui)

    src: str | int = int(args.source) if args.source.isdigit() else args.source
    return run_video_mode(
        system,
        src,
        flip_mirror=not args.no_mirror,
        auto_calibrate=not args.no_auto_calib,
    )


if __name__ == "__main__":
    sys.exit(main())
