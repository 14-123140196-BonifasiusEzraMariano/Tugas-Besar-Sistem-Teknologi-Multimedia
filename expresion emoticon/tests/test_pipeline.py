"""
Pengujian End-to-End Pipeline Deteksi Wajah (Anti-Tangan), Kepercayaan Jarak,
Deteksi Mulut RGB, Klasifikasi 4 Mood (Stabil & Anti-Acak), dan Alpha-Blending Emoticon.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import ASSETS_DIR, MoodDetectionSystem
from src.face_detector import compute_distance_confidence
from src.mood_classifier import MOODS
from src.synthetic_face import generate_synthetic_face


def _draw_skin_hand(frame: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> None:
    """Menggambar siluet telapak tangan + 5 jari berwarna kulit alami (tanpa mata/mulut)."""
    skin_bgr = (142, 174, 218)
    pw, ph = int(48 * scale), int(60 * scale)
    # Telapak tangan
    cv2.ellipse(frame, (cx, cy), (pw, ph), 0, 0, 360, skin_bgr, -1)
    # 4 jari ke atas + 1 ibu jari ke samping
    for dx, dy, fl in ((-34, -58, 52), (-12, -72, 62), (12, -68, 58), (34, -52, 46)):
        cv2.ellipse(
            frame,
            (cx + int(dx * scale), cy + int(dy * scale)),
            (int(10 * scale), int(fl * 0.5 * scale)),
            0,
            0,
            360,
            skin_bgr,
            -1,
        )
    cv2.ellipse(
        frame,
        (cx - int(55 * scale), cy + int(4 * scale)),
        (int(12 * scale), int(26 * scale)),
        -35,
        0,
        360,
        skin_bgr,
        -1,
    )


def test_emoticon_assets_generated():
    system = MoodDetectionSystem()
    assert len(system.emoticons) == 4
    assert "surprised" not in MOODS
    assert "surprised" not in system.emoticons
    for m in MOODS:
        p = ASSETS_DIR / f"{m}.png"
        assert p.exists(), f"Aset emoticon tidak ditemukan: {p}"
        assert system.emoticons[m].shape[2] == 4, f"Emoticon {m} harus memiliki kanal alpha (BGRA)"


def test_distance_confidence_curve():
    # Jarak terlalu jauh (~18% tinggi frame)
    c_far, s_far = compute_distance_confidence(86, 480)
    assert c_far < 0.50 and s_far == "Terlalu Jauh"

    # Jarak agak dekat optimal (~58% tinggi frame -> ~278px pada 480p, ~35-55 cm dari webcam)
    c_opt, s_opt = compute_distance_confidence(278, 480)
    assert c_opt >= 0.98 and s_opt == "Optimal"

    # Jarak terlalu dekat (~88% tinggi frame)
    c_close, s_close = compute_distance_confidence(422, 480)
    assert c_close < c_opt and s_close == "Terlalu Dekat"


def test_closeup_face_with_neck_detection():
    """Memastikan wajah AGAK DEKAT (dengan leher menyentuh tepi bawah) tetap terdeteksi & akurat."""
    system = MoodDetectionSystem()
    for scale in (1.22, 1.38):
        closeup = generate_synthetic_face("happy", width=640, height=480, face_scale=scale, add_neck=True)
        _, face, features, pred = system.process_frame(closeup, use_temporal=False, show_pipeline=False)
        assert face is not None, f"Wajah agak dekat (scale={scale}) dengan leher gagal dideteksi!"
        assert pred is not None and pred.mood == "happy", (
            f"Ekspresi wajah agak dekat salah: {pred.mood if pred else None}, face={face}"
        )
        assert face.distance_confidence >= 0.90, f"Kepercayaan jarak agak dekat harus tinggi (>=90%): {face}"
        print(
            f"[closeup scale={scale}] face={face.as_tuple} | dist_conf={face.distance_confidence*100:.1f}% ({face.distance_status}) | mood={pred.mood}"
        )


def test_hand_rejection_and_face_priority():
    system = MoodDetectionSystem()

    # 1a. Frame hanya berisi TANGAN TERBUKA (5 jari) berwarna kulit -> harus ditolak!
    hand_only = np.full((480, 640, 3), (65, 52, 42), dtype=np.uint8)
    _draw_skin_hand(hand_only, 320, 270, scale=1.25)
    _, face_hand, _, _ = system.process_frame(hand_only, use_temporal=False, show_pipeline=False)
    assert face_hand is None, f"Tangan terbuka seharusnya ditolak, tetapi terdeteksi sebagai wajah: {face_hand}"

    # 1b. Frame hanya berisi TELAPAK / KEPALAN TANGAN oval polos berwarna kulit -> harus ditolak!
    fist_only = np.full((480, 640, 3), (65, 52, 42), dtype=np.uint8)
    cv2.ellipse(fist_only, (320, 240), (90, 115), 0, 0, 360, (142, 174, 218), -1)
    _, face_fist, _, _ = system.process_frame(fist_only, use_temporal=False, show_pipeline=False)
    assert face_fist is None, f"Kepalan tangan polos seharusnya ditolak, tetapi terdeteksi: {face_fist}"

    # 2. Frame berisi WAJAH + TANGAN BESAR di sampingnya -> harus tetap memilih WAJAH!
    face_and_hand = generate_synthetic_face("happy", width=640, height=480)
    _draw_skin_hand(face_and_hand, 105, 290, scale=1.15)
    _, best_face, _, pred = system.process_frame(face_and_hand, use_temporal=False, show_pipeline=False)
    assert best_face is not None and pred is not None
    # Pusat wajah sintetis ada di x=320 (bukan tangan di x=105)
    best_cx = best_face.x + best_face.w * 0.5
    assert 240 <= best_cx <= 400, f"Detektor salah memilih tangan (cx={best_cx}) dibanding wajah (cx=320)"
    assert pred.mood == "happy"


def test_all_four_moods_end_to_end():
    system = MoodDetectionSystem()

    neutral_frame = generate_synthetic_face("neutral")
    system.classifier.start_calibration()
    for _ in range(system.classifier.calibration_frames):
        _, face, _, _ = system.process_frame(neutral_frame, use_temporal=False, show_pipeline=False)
        assert face is not None, "Wajah netral gagal dideteksi saat kalibrasi"
    assert system.classifier.is_calibrated

    for expected_mood in MOODS:
        frame = generate_synthetic_face(expected_mood)
        view, face, features, pred = system.process_frame(frame, use_temporal=False, show_pipeline=True)

        assert face is not None, f"Wajah gagal terdeteksi pada ekspresi: {expected_mood}"
        assert features is not None
        assert pred is not None
        assert face.distance_confidence >= 0.90
        assert view.shape[0] == frame.shape[0]
        assert view.shape[1] > frame.shape[1]

        print(
            f"[{expected_mood:<9}] -> pred={pred.mood:<9} | dist_conf={face.distance_confidence*100:4.1f}% ({face.distance_status}) | "
            f"curve={features.smile_curvature:+.3f} width={features.mouth_width_ratio:.3f} "
            f"open={features.mouth_openness:.3f} gap={features.brow_eye_gap:.3f} "
            f"tilt={features.brow_inner_drop:+.3f} fur={features.glabella_furrow:.2f}"
        )
        assert pred.mood == expected_mood, (
            f"Mood tidak cocok untuk '{expected_mood}': prediksi='{pred.mood}', scores={pred.scores}"
        )


def test_uncalibrated_default_baseline():
    """Memastikan sistem juga bekerja baik tanpa kalibrasi (default baseline)."""
    system = MoodDetectionSystem()
    for expected_mood in MOODS:
        frame = generate_synthetic_face(expected_mood)
        _, face, features, pred = system.process_frame(frame, use_temporal=False, show_pipeline=False)
        assert face is not None and pred is not None
        assert pred.mood == expected_mood, (
            f"[Default baseline] '{expected_mood}' terprediksi '{pred.mood}', scores={pred.scores}"
        )


def test_mood_change_delay_and_anti_flicker():
    """Memastikan jeda perubahan emoticon 1.5 detik bekerja tanpa kedipan (anti-flicker)."""
    system = MoodDetectionSystem(mood_change_delay=1.5)
    f_neutral = generate_synthetic_face("neutral")
    f_happy = generate_synthetic_face("happy")
    f_sad = generate_synthetic_face("sad")

    # Frame awal t=0.0 langsung menampilkan neutral
    _, _, _, pred = system.process_frame(f_neutral, use_temporal=True, show_pipeline=False, timestamp=0.0)
    assert pred is not None and pred.mood == "neutral"

    # Berubah ke happy selama 1.2 detik (< 1.5s) -> emoticon HARUS tetap bertahan di neutral
    t = 0.0
    for _ in range(12):  # 12 * 0.1s = 1.2s
        t += 0.1
        _, _, _, pred = system.process_frame(f_happy, use_temporal=True, show_pipeline=False, timestamp=t)
        assert pred is not None
        assert pred.mood == "neutral", f"Emoticon berubah terlalu cepat di t={t:.2f}s -> {pred.mood}"

    assert pred.pending_mood == "happy" and pred.transition_progress > 0.3

    # Lanjutkan menahan ekspresi happy melewati 1.5s total dwell -> emoticon berpindah ke happy
    for _ in range(12):  # +1.2s -> t=2.4s
        t += 0.1
        _, _, _, pred = system.process_frame(f_happy, use_temporal=True, show_pipeline=False, timestamp=t)
    assert pred is not None and pred.mood == "happy", f"Emoticon gagal berpindah ke happy setelah jeda: {pred}"

    # Gangguan noise singkat (0.4s sad lalu kembali happy) -> emoticon tidak boleh berkedip
    for _ in range(4):
        t += 0.1
        _, _, _, pred = system.process_frame(f_sad, use_temporal=True, show_pipeline=False, timestamp=t)
        assert pred is not None and pred.mood == "happy", f"Emoticon berkedip pada noise singkat di t={t:.2f}s"

    # Pergantian ekspresi cepat antar beberapa mood (<1.5s masing-masing) -> emoticon tetap stabil di happy
    f_angry = generate_synthetic_face("angry")
    for burst_frame in (f_angry, f_neutral, f_sad, f_angry):
        for _ in range(5):  # 0.5 detik per mood (< 1.5s)
            t += 0.1
            _, _, _, pred = system.process_frame(burst_frame, use_temporal=True, show_pipeline=False, timestamp=t)
            assert pred is not None and pred.mood == "happy", (
                f"Emoticon berubah terlalu cepat pada pergantian <1.5s: {pred.mood} di t={t:.2f}s"
            )


def test_face_and_mouth_robustness():
    """Menguji ketahanan deteksi wajah & mulut pada cahaya redup/terang, kepala miring, blob menyatu & tembok krem."""
    # 1. Cahaya redup (0.55x)
    sys_dim = MoodDetectionSystem()
    dim_happy = np.clip(generate_synthetic_face("happy").astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    _, f1, ft1, p1 = sys_dim.process_frame(dim_happy, use_temporal=False, show_pipeline=False)
    assert f1 is not None and p1 is not None and p1.mood == "happy", f"Gagal di cahaya redup: {f1}, {p1}"

    # 2. Cahaya terang (1.15x + 12)
    sys_bright = MoodDetectionSystem()
    bright_sad = np.clip(generate_synthetic_face("sad").astype(np.float32) * 1.15 + 12.0, 0, 255).astype(np.uint8)
    _, f2, ft2, p2 = sys_bright.process_frame(bright_sad, use_temporal=False, show_pipeline=False)
    assert f2 is not None and p2 is not None and p2.mood == "sad", f"Gagal di cahaya terang: {f2}, {p2}"

    # 3. Kepala miring +10 derajat
    sys_tilt = MoodDetectionSystem()
    base_happy = generate_synthetic_face("happy")
    rot_m = cv2.getRotationMatrix2D((320, 240), 10.0, 1.0)
    tilted_happy = cv2.warpAffine(base_happy, rot_m, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    _, f3, ft3, p3 = sys_tilt.process_frame(tilted_happy, use_temporal=False, show_pipeline=False)
    assert f3 is not None and p3 is not None and p3.mood == "happy", f"Gagal pada kepala miring: {f3}, {p3}"

    # 4. Wajah menyatu dengan tangan di samping pipi (merged horizontal skin blob)
    sys_merged = MoodDetectionSystem()
    merged = generate_synthetic_face("happy")
    cv2.ellipse(merged, (450, 240), (55, 70), 0, 0, 360, (142, 174, 218), -1)
    _, f4, ft4, p4 = sys_merged.process_frame(merged, use_temporal=False, show_pipeline=False)
    assert f4 is not None and p4 is not None and p4.mood == "happy", f"Gagal memecah blob menyatu: {f4}, {p4}"

    # 5. Latar belakang tembok krem/beige (khas ruangan) + ekspresi marah (verifikasi alis menukik & furrow)
    sys_beige = MoodDetectionSystem()
    beige = generate_synthetic_face("angry")
    yy, xx = np.mgrid[0:480, 0:640]
    outside_face = ((xx - 320) / 125.0) ** 2 + ((yy - 220) / 165.0) ** 2 > 1.0
    beige[outside_face] = (175, 192, 205)
    _, f5, ft5, p5 = sys_beige.process_frame(beige, use_temporal=False, show_pipeline=False)
    assert f5 is not None and ft5 is not None and p5 is not None and p5.mood == "angry", (
        f"Gagal pada latar tembok krem: {f5}, {p5}"
    )
    assert ft5.brow_inner_drop > 0.025, f"Alis marah seharusnya menukik ke dalam (>0.025), didapat {ft5.brow_inner_drop:.3f}"


def test_very_closeup_face_detection_robustness():
    """
    Memastikan wajah SANGAT DEKAT tetap terdeteksi andal pada berbagai kondisi nyata webcam:
    - Skala sangat dekat (1.65x, 2.0x, 2.5x) dengan leher menyentuh tepi bawah
    - Poni/rambut tebal menutup dahi
    - Silau/overexposure layar laptop (cahaya dingin terang)
    - Pencahayaan samping kuat (side-lighting)
    - Leher + bahu menyatu (siluet jam pasir)
    - Bingkai kacamata tebal yang membelah mask kulit dahi & pipi
    - Transisi temporal dari jauh ke sangat dekat + silau layar (> max_missed_frames)
    - Tetap menolak tangan close-up di latar putih, kepalan tangan besar, & tembok krem kosong
    """
    # 1. Wajah sangat dekat berbagai skala
    for scale in (1.65, 2.0, 2.5):
        sys_vc = MoodDetectionSystem()
        frame = generate_synthetic_face("neutral", width=640, height=480, face_scale=scale, add_neck=True)
        _, face, _, pred = sys_vc.process_frame(frame, use_temporal=False, show_pipeline=False)
        assert face is not None and pred is not None, f"Wajah sangat dekat (scale={scale}) gagal dideteksi!"
        cx = face.x + face.w * 0.5
        assert 220 <= cx <= 420, f"Kotak wajah sangat dekat (scale={scale}) melenceng dari pusat: {face}"

    # 2. Wajah dekat dengan poni tebal menutup dahi
    sys_bangs = MoodDetectionSystem()
    bangs = generate_synthetic_face("neutral", width=640, height=480, face_scale=1.6, add_neck=True)
    cv2.rectangle(bangs, (100, 0), (540, 145), (30, 28, 26), -1)
    _, f_bangs, _, _ = sys_bangs.process_frame(bangs, use_temporal=False, show_pipeline=False)
    assert f_bangs is not None, "Wajah dekat berponi tebal gagal dideteksi!"

    # 3. Wajah dekat terkena silau/overexposure cahaya dingin layar laptop
    sys_glare = MoodDetectionSystem()
    glare = generate_synthetic_face("neutral", width=640, height=480, face_scale=1.8, add_neck=True).astype(np.float32)
    glare[:, :, 0] = glare[:, :, 0] * 1.35 + 45.0
    glare[:, :, 1] = glare[:, :, 1] * 1.25 + 35.0
    glare[:, :, 2] = glare[:, :, 2] * 1.15 + 30.0
    glare_u8 = np.clip(glare, 0, 255).astype(np.uint8)
    _, f_glare, _, _ = sys_glare.process_frame(glare_u8, use_temporal=False, show_pipeline=False)
    assert f_glare is not None and f_glare.h >= 280, f"Wajah dekat dengan silau layar gagal dideteksi: {f_glare}"

    # 4. Wajah dekat dengan pencahayaan samping kuat
    sys_side = MoodDetectionSystem()
    side = generate_synthetic_face("neutral", width=640, height=480, face_scale=1.7, add_neck=True).astype(np.float32)
    side_u8 = np.clip(side * np.linspace(1.25, 0.38, 640)[None, :, None], 0, 255).astype(np.uint8)
    _, f_side, _, _ = sys_side.process_frame(side_u8, use_temporal=False, show_pipeline=False)
    assert f_side is not None, "Wajah dekat dengan pencahayaan samping kuat gagal dideteksi!"

    # 5. Wajah dekat menyatu dengan leher & bahu (siluet jam pasir)
    sys_sh = MoodDetectionSystem()
    sh = generate_synthetic_face("happy", width=640, height=480, face_scale=1.6, add_neck=True)
    cv2.ellipse(sh, (320, 475), (260, 80), 0, 180, 360, (142, 174, 218), -1)
    _, f_sh, _, _ = sys_sh.process_frame(sh, use_temporal=False, show_pipeline=False)
    assert f_sh is not None, "Wajah dekat dengan bahu menyatu gagal dideteksi!"

    # 6. Wajah dekat dengan bingkai kacamata tebal membelah area dahi & pipi
    sys_gl = MoodDetectionSystem()
    glasses = generate_synthetic_face("neutral", width=640, height=480, face_scale=1.7, add_neck=True)
    cv2.rectangle(glasses, (110, 165), (530, 215), (30, 28, 30), -1)
    _, f_gl, _, _ = sys_gl.process_frame(glasses, use_temporal=False, show_pipeline=False)
    assert f_gl is not None and f_gl.w >= 240, f"Wajah dekat berkacamata tebal gagal dideteksi utuh: {f_gl}"

    # 7. Transisi temporal: menjauh (0.9x) lalu mendekat drastis (1.8x + silau layar) selama 12 frame (> max_missed_frames)
    sys_temp = MoodDetectionSystem()
    far = generate_synthetic_face("neutral", width=640, height=480, face_scale=0.9, add_neck=True)
    for _ in range(10):
        sys_temp.process_frame(far, use_temporal=True, show_pipeline=False)
    f_zoom = None
    for _ in range(12):
        _, f_zoom, _, _ = sys_temp.process_frame(glare_u8, use_temporal=True, show_pipeline=False)
    assert f_zoom is not None and f_zoom.w >= 300, (
        f"Tracking temporal gagal beradaptasi saat mendekat ke layar: {f_zoom}"
    )

    # 8. Anti-false-positive: tangan close-up di latar putih, kepalan tangan besar, & tembok krem + rak
    sys_neg = MoodDetectionSystem()
    hand_white = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    _draw_skin_hand(hand_white, 320, 290, scale=1.7)
    _, f_hw, _, _ = sys_neg.process_frame(hand_white, use_temporal=False, show_pipeline=False)
    assert f_hw is None, f"Tangan close-up di latar putih seharusnya ditolak: {f_hw}"

    fist_big = np.full((480, 640, 3), (75, 65, 55), dtype=np.uint8)
    cv2.ellipse(fist_big, (320, 240), (140, 180), 0, 0, 360, (142, 174, 218), -1)
    _, f_fb, _, _ = sys_neg.process_frame(fist_big, use_temporal=False, show_pipeline=False)
    assert f_fb is None, f"Kepalan tangan besar seharusnya ditolak: {f_fb}"

    wall = np.full((480, 640, 3), (175, 192, 205), dtype=np.uint8)
    cv2.rectangle(wall, (50, 80), (590, 105), (90, 75, 65), -1)
    cv2.rectangle(wall, (120, 260), (520, 285), (90, 75, 65), -1)
    _, f_wall, _, _ = sys_neg.process_frame(wall, use_temporal=False, show_pipeline=False)
    assert f_wall is None, f"Tembok krem kosong dengan rak seharusnya ditolak: {f_wall}"


def test_real_webcam_noise_and_neutral_stability():
    """
    Memastikan ekspresi NETRAL sangat stabil (tidak acak berubah ke sedih/marah/senang)
    meski ada noise sensor kamera, variasi kecerahan, dan lonjakan fitur 1-2 frame.
    """
    from src.feature_extractor import FacialFeatures
    from src.mood_classifier import RuleBasedMoodClassifier

    # 1. Uji wajah netral dengan sensor noise webcam & fluktuasi pencahayaan selama 30 frame
    rng = np.random.default_rng(42)
    system = MoodDetectionSystem(mood_change_delay=1.5)
    base_neutral = generate_synthetic_face("neutral")
    t = 0.0
    for i in range(30):
        noise = rng.normal(0.0, 9.0, base_neutral.shape)
        gain = 1.0 + float(rng.uniform(-0.08, 0.08))
        noisy = np.clip(base_neutral.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)
        _, face, _, pred = system.process_frame(noisy, use_temporal=True, show_pipeline=False, timestamp=t)
        t += 0.1
        assert face is not None and pred is not None
        assert pred.mood == "neutral", f"Wajah netral ber-noise melompat ke '{pred.mood}' di frame {i}: {pred}"

    # 2. Uji deadzone fitur & penolakan glitch 1-2 frame pada klasifier
    clf = RuleBasedMoodClassifier(mood_change_delay=1.5)
    b = clf.DEFAULT_BASELINE
    # Wajah netral dengan bibir tebal alami & jitter kecil -> HARUS 100% stabil di neutral
    thick_lip_neutral = FacialFeatures(
        smile_curvature=-0.03,
        mouth_width_ratio=0.36,
        mouth_openness=0.42,     # Dulu angka ini langsung memicu 'surprised'!
        mouth_height_ratio=0.13, # Dulu angka ini langsung memicu 'surprised'!
        teeth_ratio=0.02,
        brow_eye_gap=0.22,
        brow_inner_drop=0.008,   # Jitter 1.6px tidak boleh memicu 'angry'
        eye_openness=0.58,
        glabella_furrow=1.10,    # Noise cahaya glabella ringan tidak boleh memicu 'angry'
    )
    p0 = clf.predict(thick_lip_neutral, use_temporal_smoothing=False)
    assert p0.mood == "neutral", f"Wajah netral bibir tebal salah diprediksi '{p0.mood}': {p0.scores}"
    assert p0.scores["sad"] < 0.05, f"Skor sedih pada wajah netral harus ~0 (tanpa skor gratis): {p0.scores}"

    # 3. Uji median filter membuang lonjakan ekstrem 1 frame tanpa menggeser raw_mood
    clf_t = RuleBasedMoodClassifier(mood_change_delay=1.5)
    glitch_angry = FacialFeatures(
        smile_curvature=-0.25,
        mouth_width_ratio=0.34,
        mouth_openness=0.26,
        mouth_height_ratio=0.09,
        teeth_ratio=0.02,
        brow_eye_gap=0.13,
        brow_inner_drop=0.07,
        eye_openness=0.45,
        glabella_furrow=3.0,
    )
    t_s = 0.0
    for _ in range(5):
        clf_t.predict(thick_lip_neutral, use_temporal_smoothing=True, timestamp=t_s)
        t_s += 0.05
    # 1 frame glitch ekstrem di tengah-tengah stream netral
    p_glitch = clf_t.predict(glitch_angry, use_temporal_smoothing=True, timestamp=t_s)
    assert p_glitch.mood == "neutral" and p_glitch.raw_mood == "neutral", (
        f"Glitch 1 frame lolos filter median: {p_glitch}"
    )

    # 4. Uji senyum lebar/tertawa mulut terbuka tetap terdeteksi HAPPY (tidak lagi dihukum 'surprised')
    open_laugh = FacialFeatures(
        smile_curvature=0.18,
        mouth_width_ratio=0.44,
        mouth_openness=0.62,
        mouth_height_ratio=0.18,
        teeth_ratio=0.18,
        brow_eye_gap=0.21,
        brow_inner_drop=-0.005,
        eye_openness=0.48,
        glabella_furrow=0.85,
    )
    p_laugh = clf.predict(open_laugh, use_temporal_smoothing=False)
    assert p_laugh.mood == "happy", f"Tertawa/senyum mulut terbuka seharusnya 'happy', didapat: {p_laugh}"
