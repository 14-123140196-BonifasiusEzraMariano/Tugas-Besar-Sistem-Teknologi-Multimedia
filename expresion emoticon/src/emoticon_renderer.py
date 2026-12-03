"""
Modul Rendering & Alpha-Blending Emoticon (RGBA Compositing).

Teknik Sistem Teknologi Multimedia yang diterapkan:
- Sintesis grafis vektor raster supersampled (4x anti-aliasing) ke citra RGBA (32-bit).
- Penyimpanan & pembacaan aset PNG dengan kanal transparansi (Alpha Channel).
- Alpha Blending / Porter-Duff "over" compositing:
      I_out = alpha * I_fg + (1 - alpha) * I_bg
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

MOOD_LABELS_ID: Dict[str, str] = {
    "happy": "SENANG",
    "sad": "SEDIH",
    "angry": "MARAH",
    "neutral": "NETRAL",
}

MOOD_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "happy": (60, 210, 90),       # Hijau cerah
    "sad": (220, 145, 55),        # Biru lembut
    "angry": (60, 65, 235),       # Merah tegas
    "neutral": (190, 190, 190),   # Abu-abu netral
}


def _draw_radial_sphere(size: int, center_rgb: Tuple[int, int, int], edge_rgb: Tuple[int, int, int]) -> Image.Image:
    """Membuat bola dasar emoticon dengan shading gradien radial (3D-like) dalam format RGBA."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5
    radius = size * 0.45

    # Titik highlight sedikit di kiri-atas untuk efek pencahayaan multimedia
    hx, hy = size * 0.36, size * 0.34
    dist_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    dist_light = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)

    t = np.clip(dist_light / (radius * 1.45), 0.0, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        val = center_rgb[c] * (1.0 - t) + edge_rgb[c] * t
        rgba[..., c] = np.clip(val, 0, 255).astype(np.uint8)

    # Anti-aliased alpha circle edge
    edge_softness = max(2.0, size * 0.015)
    alpha = np.clip((radius - dist_center) / edge_softness + 0.5, 0.0, 1.0)
    rgba[..., 3] = (alpha * 255).astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def create_emoticon_image(mood: str, size: int = 256) -> Image.Image:
    """Menghasilkan citra RGBA emoticon berkualitas tinggi dengan 4x supersampling."""
    ss = size * 2  # Supersampling untuk garis halus (anti-aliasing)

    palettes = {
        "happy": ((255, 235, 105), (240, 175, 25)),
        "sad": ((175, 215, 255), (90, 145, 225)),
        "angry": ((255, 130, 100), (210, 45, 40)),
        "neutral": ((235, 225, 150), (195, 175, 95)),
    }
    c_in, c_out = palettes.get(mood, palettes["neutral"])
    img = _draw_radial_sphere(ss, c_in, c_out)
    draw = ImageDraw.Draw(img)

    # Outline lembut
    pad = int(ss * 0.05)
    outline_w = max(4, int(ss * 0.02))
    draw.ellipse([pad, pad, ss - pad, ss - pad], outline=(60, 45, 30, 180), width=outline_w)

    dark = (45, 30, 20, 255)
    white = (255, 255, 255, 255)
    stroke = max(6, int(ss * 0.032))

    if mood == "happy":
        # Mata melengkung ceria (^ ^)
        for ex in (0.34, 0.66):
            bbox = [
                int(ss * (ex - 0.09)),
                int(ss * 0.34),
                int(ss * (ex + 0.09)),
                int(ss * 0.50),
            ]
            draw.arc(bbox, start=190, end=350, fill=dark, width=stroke)
        # Pipi merona
        for cx_r in (0.24, 0.76):
            draw.ellipse(
                [int(ss * (cx_r - 0.07)), int(ss * 0.51), int(ss * (cx_r + 0.07)), int(ss * 0.60)],
                fill=(255, 120, 120, 125),
            )
        # Senyum lebar dengan gigi putih
        mouth_box = [int(ss * 0.27), int(ss * 0.44), int(ss * 0.73), int(ss * 0.80)]
        draw.chord(mouth_box, start=10, end=170, fill=(130, 35, 35, 255), outline=dark, width=stroke // 2)
        teeth_box = [int(ss * 0.31), int(ss * 0.57), int(ss * 0.69), int(ss * 0.67)]
        draw.chord(teeth_box, start=0, end=180, fill=white)

    elif mood == "sad":
        # Mata sedih + kilau
        for ex in (0.35, 0.65):
            draw.ellipse(
                [int(ss * (ex - 0.055)), int(ss * 0.39), int(ss * (ex + 0.055)), int(ss * 0.51)],
                fill=dark,
            )
            draw.ellipse(
                [int(ss * (ex - 0.025)), int(ss * 0.405), int(ss * (ex + 0.01)), int(ss * 0.44)],
                fill=white,
            )
        # Alis miring sedih
        draw.line([(int(ss * 0.24), int(ss * 0.36)), (int(ss * 0.40), int(ss * 0.30))], fill=dark, width=stroke)
        draw.line([(int(ss * 0.76), int(ss * 0.36)), (int(ss * 0.60), int(ss * 0.30))], fill=dark, width=stroke)
        # Tetes air mata
        tear = [
            (int(ss * 0.70), int(ss * 0.52)),
            (int(ss * 0.75), int(ss * 0.62)),
            (int(ss * 0.65), int(ss * 0.62)),
        ]
        draw.polygon(tear, fill=(70, 185, 255, 235))
        draw.ellipse([int(ss * 0.65), int(ss * 0.58), int(ss * 0.75), int(ss * 0.68)], fill=(70, 185, 255, 235))
        # Mulut cemberut (melengkung ke bawah)
        mouth_box = [int(ss * 0.32), int(ss * 0.64), int(ss * 0.68), int(ss * 0.86)]
        draw.arc(mouth_box, start=200, end=340, fill=dark, width=stroke)

    elif mood == "angry":
        # Alis menukik tajam ke tengah
        draw.line([(int(ss * 0.24), int(ss * 0.31)), (int(ss * 0.44), int(ss * 0.41))], fill=dark, width=int(stroke * 1.15))
        draw.line([(int(ss * 0.76), int(ss * 0.31)), (int(ss * 0.56), int(ss * 0.41))], fill=dark, width=int(stroke * 1.15))
        # Mata tajam
        for ex in (0.35, 0.65):
            draw.ellipse(
                [int(ss * (ex - 0.055)), int(ss * 0.42), int(ss * (ex + 0.055)), int(ss * 0.52)],
                fill=dark,
            )
            draw.ellipse(
                [int(ss * (ex - 0.018)), int(ss * 0.44), int(ss * (ex + 0.015)), int(ss * 0.47)],
                fill=(255, 220, 200, 255),
            )
        # Mulut cemberut tegas
        mouth_box = [int(ss * 0.31), int(ss * 0.63), int(ss * 0.69), int(ss * 0.85)]
        draw.arc(mouth_box, start=195, end=345, fill=dark, width=int(stroke * 1.1))

    else:  # neutral
        # Mata standar
        for ex in (0.35, 0.65):
            draw.ellipse(
                [int(ss * (ex - 0.055)), int(ss * 0.38), int(ss * (ex + 0.055)), int(ss * 0.50)],
                fill=dark,
            )
            draw.ellipse(
                [int(ss * (ex - 0.02)), int(ss * 0.395), int(ss * (ex + 0.01)), int(ss * 0.425)],
                fill=white,
            )
        # Alis datar
        draw.line([(int(ss * 0.26), int(ss * 0.31)), (int(ss * 0.43), int(ss * 0.31))], fill=dark, width=int(stroke * 0.85))
        draw.line([(int(ss * 0.57), int(ss * 0.31)), (int(ss * 0.74), int(ss * 0.31))], fill=dark, width=int(stroke * 0.85))
        # Mulut garis lurus
        draw.line([(int(ss * 0.34), int(ss * 0.68)), (int(ss * 0.66), int(ss * 0.68))], fill=dark, width=stroke)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def ensure_emoticon_assets(assets_dir: str | Path, size: int = 256) -> Dict[str, np.ndarray]:
    """
    Memastikan file PNG RGBA emoticon tersedia di assets_dir, lalu memuatnya
    sebagai array BGRA (uint8) untuk alpha-blending OpenCV.
    """
    assets_path = Path(assets_dir)
    assets_path.mkdir(parents=True, exist_ok=True)

    emoticons: Dict[str, np.ndarray] = {}
    for mood in MOOD_LABELS_ID.keys():
        file_path = assets_path / f"{mood}.png"
        if not file_path.exists():
            pil_img = create_emoticon_image(mood, size=size)
            pil_img.save(file_path, format="PNG")

        # Baca dengan IMREAD_UNCHANGED agar alpha channel tetap utuh (BGRA)
        bgra = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            pil_img = create_emoticon_image(mood, size=size)
            rgba = np.array(pil_img)
            bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        elif bgra.ndim == 3 and bgra.shape[2] == 3:
            alpha = np.full((bgra.shape[0], bgra.shape[1], 1), 255, dtype=np.uint8)
            bgra = np.concatenate([bgra, alpha], axis=2)
        emoticons[mood] = bgra

    return emoticons


# Cache berisi tuple (fg_premul_u8, inv_alpha_u16) agar kompositing per-frame hanya 1 perkalian + 1 penjumlahan
_BLEND_CACHE: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, np.ndarray]] = {}


def overlay_bgra(
    background: np.ndarray,
    overlay: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    opacity: float = 1.0,
) -> np.ndarray:
    """
    Melakukan kompositing Alpha Blending citra BGRA ke atas frame BGR:
        I_out = alpha * I_fg + (1 - alpha) * I_bg
    Menggunakan pre-multiplied foreground & cache resize agar sangat cepat (real-time).
    """
    if width <= 0 or height <= 0:
        return background

    bg_h, bg_w = background.shape[:2]
    op_q = int(np.clip(opacity, 0.0, 1.0) * 100)

    cache_key = (id(overlay), width, height, op_q)
    cached = _BLEND_CACHE.get(cache_key)
    if cached is None:
        if len(_BLEND_CACHE) > 96:
            _BLEND_CACHE.clear()
        resized = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_AREA)
        alpha_u16 = resized[:, :, 3:4].astype(np.uint16)
        if op_q < 100:
            alpha_u16 = (alpha_u16 * int(op_q * 2.56)) >> 8
        fg_premul = ((alpha_u16 * resized[:, :, :3].astype(np.uint16)) >> 8).astype(np.uint8)
        inv_alpha = (255 - alpha_u16).astype(np.uint16)
        cached = (fg_premul, inv_alpha)
        _BLEND_CACHE[cache_key] = cached

    fg_premul, inv_alpha = cached

    x1_bg = max(0, x)
    y1_bg = max(0, y)
    x2_bg = min(bg_w, x + width)
    y2_bg = min(bg_h, y + height)

    if x1_bg >= x2_bg or y1_bg >= y2_bg:
        return background

    x1_ov = x1_bg - x
    y1_ov = y1_bg - y
    x2_ov = x1_ov + (x2_bg - x1_bg)
    y2_ov = y1_ov + (y2_bg - y1_bg)

    bg_crop = background[y1_bg:y2_bg, x1_bg:x2_bg]
    bg_att = ((bg_crop.astype(np.uint16) * inv_alpha[y1_ov:y2_ov, x1_ov:x2_ov]) >> 8).astype(np.uint8)
    background[y1_bg:y2_bg, x1_bg:x2_bg] = bg_att + fg_premul[y1_ov:y2_ov, x1_ov:x2_ov]
    return background


if __name__ == "__main__":
    # Jalankan langsung untuk membangkitkan aset PNG emoticon
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "assets" / "emoticons"
    loaded = ensure_emoticon_assets(out_dir, size=256)
    print(f"Berhasil membangkitkan {len(loaded)} aset emoticon di: {out_dir}")
