"""
Kacamata virtual nomor 6 — tanpa training, ML, atau deep learning.

Visual: kalibrasi 3 titik dan Lucas-Kanade optical flow.
Audio: deteksi tepukan berdasarkan energi, durasi, dan spektrum suara.
Aset: PNGimg #54351, https://pngimg.com/image/54351
Lisensi aset: https://creativecommons.org/licenses/by-nc/4.0/
"""

import argparse
from collections import deque
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic

import cv2
import numpy as np
import sounddevice as sd


# 1. Konfigurasi

ASSET = Path(__file__).with_name("glasses_PNG54351.png")
WINDOW = "Kacamata virtual"
SIZE = (780, 322)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DEFAULT_THRESHOLD = 0.035
AUDIO_BLOCKS_PER_SECOND = 100
AUDIO_HISTORY_SIZE = 40
AUDIO_EVENT_BLOCKS = 20
AUDIO_COOLDOWN = 0.30

# Semua koordinat aset mengacu pada gambar setelah tepi transparannya dipangkas.
LENS_CENTERS = np.float32([[194, 202], [584, 202]])
BRIDGE = np.float32([390, 157])
HINGES = np.float32([[15, 114], [763, 113]])
BENDS = np.float32([[84, 11], [631, 11]])
TIPS = np.float32([[159, 73], [568, 73]])

# Nilai warna menggunakan urutan BGR milik OpenCV.
COLORS = [
    ("Asli", None),
    ("Biru", (250, 147, 48)),
    ("Merah", (70, 67, 238)),
    ("Ungu", (230, 96, 178)),
]

CLICK_GUIDE = [
    "Klik sudut luar mata di KIRI layar",
    "Klik sudut luar mata di KANAN layar",
    "Klik UJUNG HIDUNG",
]

LK_OPTIONS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        25,
        0.01,
    ),
)


# 2. Pengolahan dan rendering aset kacamata

def load_glasses():
    """Membaca aset PNG dan menyiapkan empat bagian untuk setiap warna."""
    if not ASSET.is_file():
        raise SystemExit(
            f"Gambar belum ditemukan: {ASSET}\n"
            "Letakkan glasses_PNG54351.png di sebelah kacamata_6.py."
        )

    # imdecode juga mendukung lokasi folder Windows dengan karakter non-ASCII.
    image = cv2.imdecode(np.fromfile(ASSET, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise SystemExit("Gunakan gambar nomor 6 dalam format PNG transparan.")

    if image.shape[:2] != (600, 1440):
        raise SystemExit("Kode ini memakai PNG asli nomor 6 ukuran 1440 x 600.")

    alpha = image[:, :, 3]
    visible_y, visible_x = np.where(alpha > 35)

    if len(visible_x) == 0 or alpha.min() == 255:
        raise SystemExit("Transparansi gambar tidak sesuai. Gunakan PNG asli nomor 6.")

    cropped = image[
        visible_y.min():visible_y.max() + 1,
        visible_x.min():visible_x.max() + 1,
    ]
    photo = cv2.resize(cropped, SIZE, interpolation=cv2.INTER_AREA)

    x = np.arange(SIZE[0])[None, :]
    y = np.arange(SIZE[1])[:, None]

    # Batas antara gagang dan bingkai depan khusus foto nomor 6.
    upper_edge = np.interp(
        x[0],
        [0, 50, 140, 210, 275, 510, 574, 660, 735, 779],
        [109, 105, 105, 111, 119, 119, 110, 102, 101, 105],
    )

    arms = (y < upper_edge) & ((x < 200) | (x > 535))
    masks = [
        arms & (x < 390),
        arms & (x >= 390),
        ~arms & (x < 390),
        ~arms & (x >= 390),
    ]

    original = photo[:, :, :3]
    brightness = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    brightness = brightness.astype(np.float32)[:, :, None] / 255.0
    variants = []

    for _, color in COLORS:
        if color is None:
            bgr = original.astype(np.float32)
        else:
            bgr = np.clip(
                np.float32(color) * (0.50 + 0.65 * brightness)
                + 26 * brightness,
                0,
                255,
            )

        parts = []
        for mask in masks:
            part_alpha = np.where(mask, photo[:, :, 3], 0).astype(np.float32) / 255
            ys, xs = np.where(part_alpha > 0)
            if len(xs) == 0:
                raise SystemExit("Bentuk gambar tidak sesuai dengan aset nomor 6.")

            left, right = xs.min(), xs.max() + 1
            top, bottom = ys.min(), ys.max() + 1
            alpha_crop = part_alpha[top:bottom, left:right, None]

            # Premultiplied alpha mencegah tepi hitam saat gambar diputar.
            layer = np.concatenate(
                [bgr[top:bottom, left:right] * alpha_crop, alpha_crop], axis=2
            ).astype(np.float32)

            parts.append((layer, np.float32([left, top])))

        variants.append(parts)

    return variants


def blend_part(frame, part, matrix, opacity=1.0):
    """Gambar hanya area kamera yang ditempati bagian kacamata."""
    if opacity <= 0.005:
        return

    layer, origin = part
    height, width = layer.shape[:2]
    transform = matrix.copy()
    transform[:, 2] += transform[:, :2] @ origin

    corners = np.float32([
        [0, 0], [width, 0], [width, height], [0, height]
    ])
    corners = corners @ transform[:, :2].T + transform[:, 2]

    x0, y0 = np.maximum(np.floor(corners.min(axis=0)) - 1, 0).astype(int)
    x1, y1 = np.minimum(
        np.ceil(corners.max(axis=0)) + 1,
        [frame.shape[1], frame.shape[0]],
    ).astype(int)

    if x1 <= x0 or y1 <= y0:
        return

    transform[:, 2] -= [x0, y0]
    overlay = cv2.warpAffine(
        layer,
        transform,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    roi = frame[y0:y1, x0:x1]
    alpha = overlay[:, :, 3:4] * opacity
    roi[:] = np.clip(overlay[:, :, :3] * opacity + roi * (1 - alpha), 0, 255)


def eye_geometry(points):
    left, right, nose = points
    delta = right - left
    span = float(np.linalg.norm(delta))
    if span < 1:
        raise ValueError("Jarak mata terlalu kecil.")

    axis = delta / span
    down = np.float32([-axis[1], axis[0]])
    middle = (left + right) / 2
    nose_offset = float(np.dot(nose - middle, axis) / span)
    return span, axis, down, middle, nose_offset


def draw_glasses(frame, parts, points, neutral_offset):
    span, axis, down, middle, nose_offset = eye_geometry(points)

    # Selisih dari pose lurus mengurangi bias akibat klik yang sedikit meleset.
    turn = float(np.clip((nose_offset - neutral_offset) * 1.65, -1, 1))
    lens_span = span * 0.69
    bridge = middle + lens_span * (0.19 * turn * axis - 0.115 * down)
    front_maps = []

    for i, side in enumerate((-1, 1)):
        lens = middle + side * axis * lens_span / 2
        source = np.float32([
            LENS_CENTERS[i], BRIDGE, LENS_CENTERS[i] + [0, 100]
        ])
        target = np.float32([
            lens, bridge, lens + down * lens_span * 100 / 390
        ])
        front_map = cv2.getAffineTransform(source, target)
        front_maps.append(front_map)

        hinge = front_map[:, :2] @ HINGES[i] + front_map[:, 2]
        exposure = -side * turn

        # Sisi dekat memanjang ke arah pelipis. Sisi jauh memudar.
        near = float(np.clip(exposure / 0.45, 0, 1))
        far = float(np.clip(-exposure / 0.38, 0, 1))
        opacity = 1.0 - far

        length = span * (0.028 + 0.19 * near)
        end = hinge + side * axis * length - down * span * (0.016 + 0.022 * near)
        bend = hinge + 0.72 * (end - hinge) - down * span * (0.015 + 0.025 * near)

        arm_map = cv2.getAffineTransform(
            np.float32([HINGES[i], BENDS[i], TIPS[i]]),
            np.float32([hinge, bend, end]),
        )
        blend_part(frame, parts[i], arm_map, opacity)

    # Gambar bingkai terakhir supaya sambungan gagang berada di belakangnya.
    for i, front_map in enumerate(front_maps):
        blend_part(frame, parts[i + 2], front_map)


# 3. Kalibrasi dan pelacakan wajah

class FaceTracker:
    """Pelacakan lokal di sekitar tiga titik yang diklik pengguna."""

    def __init__(self):
        self.reset()

    def reset(self, message="Hadap lurus untuk kalibrasi"):
        self.clicks = []
        self.anchors = None
        self.clouds = []
        self.previous_gray: np.ndarray | None = None
        self.display_gray: np.ndarray | None = None
        self.neutral_offset = 0.0
        self.initial_span = 0.0
        self.message = message

    @staticmethod
    def features(gray, point, radius):
        h, w = gray.shape
        cx, cy = np.rint(point).astype(int)
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)

        if x1 - x0 < 6 or y1 - y0 < 6:
            return None

        patch = gray[y0:y1, x0:x1]
        corners = cv2.goodFeaturesToTrack(
            patch,
            maxCorners=18,
            qualityLevel=0.012,
            minDistance=3,
            blockSize=3,
        )
        if corners is None or len(corners) < 3:
            return None

        return corners.reshape(-1, 2) + np.float32([x0, y0])

    def on_click(self, event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or self.anchors is not None:
            return
        if self.display_gray is None:
            return

        self.clicks.append((x, y))
        if len(self.clicks) < 3:
            return

        points = np.float32(self.clicks)
        if points[1, 0] - points[0, 0] < 30:
            self.reset("Ulangi: klik mata kiri layar, lalu kanan layar")
            return

        span, _, down, middle, offset = eye_geometry(points)
        nose_height = np.dot(points[2] - middle, down) / span
        if not 0.08 < nose_height < 1.2:
            self.reset("Ulangi: titik ketiga harus di ujung hidung")
            return

        radius = int(np.clip(span * 0.12, 8, 18))
        clouds = [self.features(self.display_gray, p, radius) for p in points]
        if any(cloud is None for cloud in clouds):
            self.reset("Detail kurang jelas. Dekatkan wajah lalu klik ulang")
            return

        self.anchors = points
        self.clouds = clouds
        self.previous_gray = self.display_gray.copy()
        self.neutral_offset = offset
        self.initial_span = span
        self.message = "Aktif"

    def update(self, gray):
        if self.anchors is None:
            return

        counts = [len(cloud) for cloud in self.clouds]
        old = np.concatenate(self.clouds).astype(np.float32).reshape(-1, 1, 2)

        forward, ok1, err = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, old, None, **LK_OPTIONS
        )
        if forward is None:
            self.reset("Tracking hilang. Hadap lurus dan klik ulang")
            return

        backward, ok2, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.previous_gray, forward, None, **LK_OPTIONS
        )
        if backward is None:
            self.reset("Tracking hilang. Hadap lurus dan klik ulang")
            return

        old = old.reshape(-1, 2)
        new = forward.reshape(-1, 2)
        backward = backward.reshape(-1, 2)

        # Titik yang stabil seharusnya kembali dekat posisi awal saat dilacak balik.
        valid = (
            (ok1.ravel() == 1)
            & (ok2.ravel() == 1)
            & (err.ravel() < 30)
            & (np.linalg.norm(backward - old, axis=1) < 1.6)
            & np.isfinite(new).all(axis=1)
        )

        next_anchors = []
        next_clouds = []
        start = 0

        for anchor, count in zip(self.anchors, counts):
            end = start + count
            keep = valid[start:end]
            before = old[start:end][keep]
            after = new[start:end][keep]
            start = end

            if len(after) < 3:
                self.reset("Tracking hilang. Hadap lurus dan klik ulang")
                return

            motion = after - before
            median_motion = np.median(motion, axis=0)
            consistent = np.linalg.norm(motion - median_motion, axis=1) < 3.5

            if np.count_nonzero(consistent) < 3:
                self.reset("Titik bergeser. Hadap lurus dan klik ulang")
                return

            next_anchors.append(anchor + np.median(motion[consistent], axis=0))
            next_clouds.append(after[consistent])

        points = np.float32(next_anchors)
        span = np.linalg.norm(points[1] - points[0])
        h, w = gray.shape

        if (
            span < max(20, self.initial_span * 0.35)
            or span > self.initial_span * 3.2
            or np.any(points < 0)
            or np.any(points[:, 0] >= w)
            or np.any(points[:, 1] >= h)
        ):
            self.reset("Wajah keluar atau terlalu menyamping. Klik ulang")
            return

        # Isi kembali fitur lokal bila sebagian titik tekstur sudah hilang.
        radius = int(np.clip(span * 0.12, 8, 18))
        for i, cloud in enumerate(next_clouds):
            if len(cloud) < 7:
                replacement = self.features(gray, points[i], radius)
                if replacement is not None:
                    next_clouds[i] = replacement

        self.anchors = points
        self.clouds = next_clouds
        self.previous_gray = gray.copy()


# 4. Deteksi tepukan

class ClapDetector:
    """Deteksi tepukan dari kenaikan suara, bentuk bunyi, dan spektrum."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.rate = 48000
        self.events = SimpleQueue()

        # Tiap blok mikrofon berdurasi sekitar 10 ms.
        self.history = deque(maxlen=AUDIO_HISTORY_SIZE)
        self.blocks = []
        self.levels = []
        self.elapsed = 0.0
        self.last_event = -10.0

        # Nilai untuk ditampilkan di jendela kamera.
        self.meter = 0.0
        self.trigger = threshold
        self.background = 0.0
        self.last_result = "Menunggu bunyi"
        self.result_until = 0.0

    def classify(self):
        levels = np.asarray(self.levels)
        peak_index = int(np.argmax(levels))
        peak = float(levels[peak_index])

        # Tepukan biasanya mencapai puncak di awal.
        if peak_index > 6:
            return False, "Ditolak: puncak terlambat"

        # Bandingkan ekor bunyi dengan puncaknya.
        # Gunakan median supaya satu pantulan singkat masih ditoleransi.
        tail = float(np.median(levels[-5:]))
        if tail > max(self.background * 2.2, peak * 0.48):
            return False, "Ditolak: bunyi berlanjut"

        loud_blocks = np.count_nonzero(levels > peak * 0.50)
        if loud_blocks > 10:
            return False, "Ditolak: bunyi terlalu panjang"

        # Periksa spektrum di blok paling kuat.
        # Vokal cenderung lebih bernada; tepukan biasanya lebih menyebar.
        samples = self.blocks[peak_index]
        samples = samples - samples.mean()
        windowed = samples * np.hanning(len(samples))
        power = np.abs(np.fft.rfft(windowed)) ** 2
        freq = np.fft.rfftfreq(len(samples), d=1 / self.rate)

        band = (freq >= 250) & (freq <= min(7500, self.rate * 0.46))
        spectrum = power[band] + 1e-12
        flatness = float(np.exp(np.mean(np.log(spectrum))) / np.mean(spectrum))

        high_band = band & (freq >= 1500)
        high_fraction = float(power[high_band].sum() / spectrum.sum())

        # Tolak jika KEDUA indikator menunjukkan bunyi dominan bernada.
        # Ini memberi ruang untuk tepukan yang terdengar agak tumpul.
        if flatness < 0.10 and high_fraction < 0.18:
            return False, "Ditolak: mirip suara bernada"

        return True, "Tepukan diterima"

    def listen(self, block, frames, timing, status):
        duration = frames / self.rate
        self.elapsed += duration

        if status:
            self.blocks.clear()
            self.levels.clear()
            self.history.clear()
            self.last_result = "Audio terputus sesaat"
            self.result_until = self.elapsed + 1.0
            return

        samples = block[:, 0]
        rms = float(np.sqrt(np.mean(samples * samples)))

        # Tahan puncak sebentar supaya tepukan singkat terlihat di layar.
        self.meter = max(rms, self.meter * np.exp(-duration / 0.40))

        if not self.blocks:
            if len(self.history) < 12:
                self.history.append(rms)
                return

            # Perkirakan suara latar dari bagian yang relatif tenang.
            background = float(np.percentile(self.history, 30))
            self.trigger = max(self.threshold, background * 2.4)

            # Cari kenaikan mendadak dibanding sekitar 30 ms sebelumnya.
            recent = float(np.median(list(self.history)[-3:]))
            sudden = rms >= max(recent * 1.6, recent + 0.001)

            if (
                rms < self.trigger
                or not sudden
                or self.elapsed - self.last_event < AUDIO_COOLDOWN
            ):
                self.history.append(rms)
                return

            self.background = background

        self.blocks.append(samples.copy())
        self.levels.append(rms)

        # Tunggu sekitar 200 ms untuk membedakan tepukan dari ucapan panjang.
        if len(self.blocks) >= AUDIO_EVENT_BLOCKS:
            accepted, reason = self.classify()
            self.last_result = reason
            self.result_until = self.elapsed + 1.5

            if accepted:
                self.events.put(True)
                self.last_event = self.elapsed

            self.history.extend(self.levels)
            self.blocks.clear()
            self.levels.clear()


# 5. Tampilan informasi

def put_text(frame, text, x, y, color=(170, 255, 190)):
    for thickness, ink_color in ((3, (15, 15, 15)), (1, color)):
        cv2.putText(
            frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.50, ink_color, thickness, cv2.LINE_AA,
        )


def draw_calibration(frame, tracker):
    for i, pos in enumerate(tracker.clicks):
        cv2.circle(frame, pos, 4, (0, 255, 255), -1)
        put_text(frame, str(i + 1), pos[0] + 6, pos[1] - 6)

    height = frame.shape[0]
    put_text(frame, tracker.message, 10, height - 110, (100, 235, 255))
    put_text(
        frame, CLICK_GUIDE[len(tracker.clicks)],
        10, height - 88, (100, 235, 255),
    )


def draw_status(
    frame, detector, fps, tracking_status,
    mic_active, total_claps, seconds_since_clap,
):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)

    # Kiri atas: status tracking, mikrofon, dan jumlah tepukan.
    mic_text = "aktif" if mic_active else "nonaktif"
    clap_text = f"Mic: {mic_text}  |  Tepukan: {total_claps}"
    if seconds_since_clap < 0.65:
        clap_text += "  +1"

    put_text(frame, f"Tracking: {tracking_status}", 10, 22)
    put_text(frame, clap_text, 10, 44)

    # Kanan atas: FPS, rata kanan sesuai ukuran frame.
    fps_text = f"FPS: {fps:.1f}"
    fps_width = cv2.getTextSize(fps_text, font, 0.50, 1)[0][0]
    put_text(frame, fps_text, max(10, width - fps_width - 10), 22)

    # Kiri bawah: level input RMS dengan peak hold dan ambang deteksi.
    level = detector.meter if mic_active else 0.0
    put_text(
        frame, f"Suara: {level:.3f} | Ambang: {detector.trigger:.3f}",
        10, height - 51,
    )

    # Meter visual: skala relatif terhadap ambang, bukan desibel SPL.
    bar_x, bar_y = 10, height - 42
    bar_width = min(180, width - 20)
    bar_height = 10
    bar_max = max(detector.trigger * 3.0, 0.001)
    ratio = float(np.clip(level / bar_max, 0, 1))
    fill_width = int(bar_width * ratio)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height), (45, 45, 45), -1)
    if fill_width > 0:
        bar_color = (0, 220, 255) if level >= detector.trigger else (60, 220, 100)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + fill_width, bar_y + bar_height), bar_color, -1)
    threshold_x = bar_x + int(bar_width * detector.trigger / bar_max)
    cv2.line(frame, (threshold_x, bar_y),
             (threshold_x, bar_y + bar_height), white, 1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height), white, 1)

    if detector.elapsed < detector.result_until:
        put_text(frame, detector.last_result, 10, 66)

    # Tengah bawah: bantuan tombol, rata tengah otomatis.
    help_text = "R: Kalibrasi ulang | C: Ganti warna | Q/ESC: Keluar"
    help_width = cv2.getTextSize(help_text, font, 0.50, 1)[0][0]
    put_text(frame, help_text, max(10, (width - help_width) // 2), height - 10, white)


# 6. Program utama

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kamera", type=int, default=0)
    parser.add_argument("--ambang", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    variants = load_glasses()
    tracker = FaceTracker()
    detector = ClapDetector(args.ambang)
    camera = cv2.VideoCapture(args.kamera, cv2.CAP_DSHOW)

    mic = None
    mic_active = False
    selected = 0
    total_claps = 0
    last_clap = -10.0
    frame_times = deque(maxlen=21)

    # Saat kalibrasi, tampilkan satu frame beku supaya ketiga klik
    # selalu merujuk pada posisi wajah yang sama.
    calibration_frame = None

    try:
        if not camera.isOpened():
            raise SystemExit("Webcam gagal dibuka. Coba jalankan dengan --kamera 1.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        try:
            rate = int(sd.query_devices(kind="input")["default_samplerate"])
            detector.rate = rate
            mic = sd.InputStream(
                channels=1,
                dtype="float32",
                samplerate=rate,
                blocksize=max(1, rate // AUDIO_BLOCKS_PER_SECOND),
                callback=detector.listen,
            )
            mic.start()
            mic_active = True
        except (sd.PortAudioError, ValueError) as exc:
            print("Mikrofon belum aktif. Tombol C tetap bisa dipakai.", exc)

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, tracker.on_click)

        while True:
            ok, live = camera.read()
            if not ok:
                print("Gambar webcam tidak terbaca.")
                break

            live = cv2.flip(live, 1)
            gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)

            if tracker.anchors is not None:
                calibration_frame = None
                tracker.update(gray)

            if tracker.anchors is None:
                if not tracker.clicks or calibration_frame is None:
                    calibration_frame = live.copy()
                    tracker.display_gray = gray.copy()
                frame = calibration_frame.copy()
            else:
                frame = live.copy()

            while True:
                try:
                    detector.events.get_nowait()
                except Empty:
                    break
                total_claps += 1
                selected = (selected + 1) % len(COLORS)
                last_clap = monotonic()

            if tracker.anchors is not None:
                draw_glasses(
                    frame, variants[selected], tracker.anchors,
                    tracker.neutral_offset,
                )
                tracking_status = "aktif"
            else:
                tracking_status = "kalibrasi"
                draw_calibration(frame, tracker)

            now = monotonic()
            frame_times.append(now)
            fps = 0.0
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            draw_status(
                frame, detector, fps, tracking_status,
                mic_active, total_claps, now - last_clap,
            )

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 255

            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                tracker.reset()
                calibration_frame = None
            elif key in (ord("c"), ord("C")):
                selected = (selected + 1) % len(COLORS)

    finally:
        if mic is not None:
            mic.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
