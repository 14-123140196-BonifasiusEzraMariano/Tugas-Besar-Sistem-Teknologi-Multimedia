"""
Generator Wajah Sintetis untuk Demo Interaktif (--demo) dan Pengujian Otomatis.

Menghasilkan citra wajah sintetis bernuansa warna kulit alami (sesuai ruang warna
YCrCb & HSV manusia) dengan variasi ekspresi: neutral, happy, sad, angry.
"""

from __future__ import annotations

import cv2
import numpy as np


def generate_synthetic_face(
    mood: str = "neutral",
    width: int = 640,
    height: int = 480,
    face_scale: float = 1.0,
    add_neck: bool = False,
) -> np.ndarray:
    """Membangkitkan satu frame BGR berisi wajah sintetis untuk pengujian pipeline."""
    # Latar belakang ruangan bernuansa biru-abu (non-kulit)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / float(max(1, height - 1))
        frame[y, :, 0] = int(78 - 22 * t)  # B
        frame[y, :, 1] = int(62 - 18 * t)  # G
        frame[y, :, 2] = int(50 - 14 * t)  # R

    cx, cy = width // 2, int(height * 0.46)
    rx = int(width * 0.175 * face_scale)
    ry = int(height * 0.285 * face_scale)

    # Bahu/baju gelap
    cv2.ellipse(frame, (cx, cy + int(ry * 1.45)), (int(rx * 1.55), int(ry * 0.72)), 0, 180, 360, (55, 48, 42), -1)

    # Warna kulit alami dalam BGR (Cr ~ 153, Cb ~ 105, H ~ 11)
    skin_base = np.array([142, 174, 218], dtype=np.float32)

    # Opsional: leher berwarna kulit menyambung ke tepi bawah (simulasi posisi agak dekat ke webcam)
    if add_neck:
        neck_w = int(rx * 0.56)
        cv2.rectangle(frame, (cx - neck_w, cy + int(ry * 0.70)), (cx + neck_w, height), (128, 158, 198), -1)

    # Gambar oval wajah dengan sedikit gradien pencahayaan agar realistis
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    norm_d = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
    face_mask = norm_d <= 1.0
    shading = np.clip(1.06 - 0.16 * norm_d - 0.05 * ((xx - cx) / float(rx)), 0.80, 1.08)

    for c in range(3):
        channel = frame[:, :, c].astype(np.float32)
        channel[face_mask] = np.clip(skin_base[c] * shading[face_mask], 0, 255)
        frame[:, :, c] = channel.astype(np.uint8)

    # Rambut bagian atas
    cv2.ellipse(frame, (cx, cy - int(ry * 0.62)), (int(rx * 0.98), int(ry * 0.45)), 0, 185, 355, (38, 34, 32), -1)

    # Koordinat relatif dalam kotak wajah (x0..x0+2*rx, y0..y0+2*ry)
    x0, y0 = cx - rx, cy - ry
    fw, fh = 2 * rx, 2 * ry

    def pt(fx: float, fy: float) -> tuple[int, int]:
        return (int(x0 + fx * fw), int(y0 + fy * fh))

    # --- Hidung (bayangan halus) ---
    nose_pts = np.array([pt(0.50, 0.45), pt(0.45, 0.60), pt(0.55, 0.60)], dtype=np.int32)
    cv2.polylines(frame, [nose_pts], False, (118, 146, 188), 2, cv2.LINE_AA)

    # --- Mata & Alis sesuai mood ---
    brow_color = (34, 30, 30)
    eye_dark = (28, 25, 25)
    eye_white = (232, 232, 236)
    brow_thick = max(4, int(fw * 0.032))

    eye_y = 0.41
    left_eye_x, right_eye_x = 0.31, 0.69

    if mood == "angry":
        # Mata menyipit + alis menukik tajam ke dalam + kerutan glabella
        for ex in (left_eye_x, right_eye_x):
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.085), int(fh * 0.024)), 0, 0, 360, eye_white, -1, cv2.LINE_AA)
            cv2.circle(frame, pt(ex, eye_y), int(fw * 0.033), eye_dark, -1, cv2.LINE_AA)
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.085), int(fh * 0.024)), 0, 0, 360, eye_dark, 2, cv2.LINE_AA)
        # Alis menukik ke tengah (\ /) dan rendah mendekati mata
        cv2.line(frame, pt(0.17, 0.25), pt(0.45, 0.34), brow_color, int(brow_thick * 1.25), cv2.LINE_AA)
        cv2.line(frame, pt(0.55, 0.34), pt(0.83, 0.25), brow_color, int(brow_thick * 1.25), cv2.LINE_AA)
        # Kerutan vertikal antar-alis (glabella furrows -> tinggi di Sobel-X)
        for gx in (0.47, 0.50, 0.53):
            cv2.line(frame, pt(gx, 0.24), pt(gx, 0.35), (82, 95, 130), 2, cv2.LINE_AA)

    elif mood == "sad":
        # Mata sedikit sayu + alis bagian dalam terangkat (/ \)
        for ex in (left_eye_x, right_eye_x):
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.08), int(fh * 0.026)), 0, 0, 360, eye_white, -1, cv2.LINE_AA)
            cv2.circle(frame, pt(ex, eye_y), int(fw * 0.035), eye_dark, -1, cv2.LINE_AA)
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.08), int(fh * 0.026)), 0, 0, 360, eye_dark, 2, cv2.LINE_AA)
        # Alis miring sedih: ujung luar lebih rendah, ujung dalam lebih tinggi
        cv2.line(frame, pt(0.17, 0.31), pt(0.44, 0.23), brow_color, brow_thick, cv2.LINE_AA)
        cv2.line(frame, pt(0.56, 0.23), pt(0.83, 0.31), brow_color, brow_thick, cv2.LINE_AA)

    elif mood == "happy":
        # Mata agak menyipit bahagia + alis rileks sedikit terangkat
        for ex in (left_eye_x, right_eye_x):
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.082), int(fh * 0.024)), 0, 0, 360, eye_white, -1, cv2.LINE_AA)
            cv2.circle(frame, pt(ex, eye_y), int(fw * 0.034), eye_dark, -1, cv2.LINE_AA)
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.082), int(fh * 0.024)), 0, 0, 360, eye_dark, 2, cv2.LINE_AA)
        cv2.line(frame, pt(0.18, 0.26), pt(0.43, 0.25), brow_color, brow_thick, cv2.LINE_AA)
        cv2.line(frame, pt(0.57, 0.25), pt(0.82, 0.26), brow_color, brow_thick, cv2.LINE_AA)

    else:  # neutral
        for ex in (left_eye_x, right_eye_x):
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.082), int(fh * 0.030)), 0, 0, 360, eye_white, -1, cv2.LINE_AA)
            cv2.circle(frame, pt(ex, eye_y), int(fw * 0.036), eye_dark, -1, cv2.LINE_AA)
            cv2.ellipse(frame, pt(ex, eye_y), (int(fw * 0.082), int(fh * 0.030)), 0, 0, 360, eye_dark, 2, cv2.LINE_AA)
        cv2.line(frame, pt(0.18, 0.27), pt(0.43, 0.27), brow_color, brow_thick, cv2.LINE_AA)
        cv2.line(frame, pt(0.57, 0.27), pt(0.82, 0.27), brow_color, brow_thick, cv2.LINE_AA)

    # --- Mulut (warna bibir kemerahan alami + bentuk sesuai mood) ---
    lip_color = (92, 92, 185)     # BGR kemerahan bibir
    mouth_dark = (35, 30, 52)     # Rongga mulut gelap
    mouth_thick = max(6, int(fh * 0.028))

    if mood == "happy":
        # Senyum melengkung ke atas lebar + sedikit gigi terang
        pts_u = np.linspace(-1.0, 1.0, 31)
        xs = (0.50 + 0.23 * pts_u) * fw + x0
        ys = (0.77 - 0.075 * (pts_u ** 2)) * fh + y0  # Ujung lebih tinggi (y lebih kecil)
        curve = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(frame, [curve], False, lip_color, int(mouth_thick * 1.45), cv2.LINE_AA)
        # Garis gigi putih tipis di bagian tengah atas lengkungan
        inner_u = np.linspace(-0.72, 0.72, 21)
        ixs = (0.50 + 0.20 * inner_u) * fw + x0
        iys = (0.76 - 0.065 * (inner_u ** 2)) * fh + y0
        inner_curve = np.stack([ixs, iys], axis=1).astype(np.int32)
        cv2.polylines(frame, [inner_curve], False, (238, 238, 242), max(3, mouth_thick // 2), cv2.LINE_AA)

    elif mood == "sad":
        # Cemberut melengkung ke bawah (ujung lebih rendah dari tengah)
        pts_u = np.linspace(-1.0, 1.0, 31)
        xs = (0.50 + 0.16 * pts_u) * fw + x0
        ys = (0.72 + 0.068 * (pts_u ** 2)) * fh + y0  # Ujung lebih rendah (y lebih besar)
        curve = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(frame, [curve], False, lip_color, int(mouth_thick * 1.25), cv2.LINE_AA)
        cv2.polylines(frame, [curve], False, mouth_dark, max(2, mouth_thick // 3), cv2.LINE_AA)

    elif mood == "angry":
        # Mulut tegang cemberut ringan & rapat
        pts_u = np.linspace(-1.0, 1.0, 31)
        xs = (0.50 + 0.17 * pts_u) * fw + x0
        ys = (0.73 + 0.038 * (pts_u ** 2)) * fh + y0
        curve = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(frame, [curve], False, lip_color, int(mouth_thick * 1.15), cv2.LINE_AA)
        cv2.polylines(frame, [curve], False, mouth_dark, max(2, mouth_thick // 3), cv2.LINE_AA)

    else:  # neutral
        cv2.line(frame, pt(0.35, 0.75), pt(0.65, 0.75), lip_color, int(mouth_thick * 1.2), cv2.LINE_AA)
        cv2.line(frame, pt(0.36, 0.75), pt(0.64, 0.75), mouth_dark, max(2, mouth_thick // 3), cv2.LINE_AA)

    # Sedikit Gaussian blur agar tepi seperti kamera nyata
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame
