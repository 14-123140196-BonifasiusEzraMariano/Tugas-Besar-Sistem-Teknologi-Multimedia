# Deteksi Wajah & Mood dengan Output Emoticon (Murni Sistem Teknologi Multimedia)

Proyek Tugas Besar mata kuliah **Sistem Teknologi Multimedia** untuk mendeteksi wajah, mengenali ekspresi/mood pengguna, dan menampilkan output **Emoticon** secara *real-time* **tanpa Deep Learning** (100% teknik pengolahan citra digital & grafika multimedia klasik).

## Arsitektur & Metode Sistem Teknologi Multimedia

1. **Pra-pemrosesan Citra (`src/preprocessing.py`)**
   - **Gaussian Spatial Filtering**: Mereduksi derau sensor kamera.
   - **Gray World White Balance**: Kompensasi *color cast* pencahayaan lampu ruangan.
   - **Konversi Ruang Warna**: BGR ke `YCrCb`, `HSV`, `CIELAB`, dan Luminansi `Y`.
   - **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Menormalkan kontras lokal pada area mata, alis, dan mulut.

2. **Deteksi Wajah Klasik (`src/face_detector.py`)**
   - **Segmentasi Warna Kulit Multi-Ruang Warna**: Fusi aturan kulit `YCrCb`, `HSV`, dominasi merah RGB (menolak tembok krem/abu), serta adaptasi krominansi kulit wajah terverifikasi.
   - **Operasi Morfologi**: *Opening*, *Closing*, serta *Contour Hole Filling* untuk menutup rongga mata/mulut.
   - **Proyeksi Integral Horizontal & Distance Transform**: Memisahkan kepala dari leher/bahu (proyeksi terhalus) dan memecah *blob* kulit yang menyatu dengan tangan/objek sekitar.
   - **Verifikasi Struktural**: Rasio aspek wajah, *solidity*, simetri bilateral kiri-kanan, kontras mata relatif cahaya, dan verifikasi bibir multi-cue (`RGB` + *Pseudo-Hue* + `Cr`).
   - **Velocity-Adaptive EMA Smoothing**: Mengunci kotak deteksi agar bebas mikro-jitter saat wajah diam namun tetap responsif saat bergerak.

3. **Ekstraksi Fitur Wajah (`src/feature_extractor.py`)**
   - **Normalisasi ROI Kanonik (`160 x 200`) & Affine Roll Alignment** untuk meluruskan kemiringan kepala ringan berbasis pasangan mata.
   - **Segmentasi Mulut Invarian Cahaya**: Berjangkar pada garis mata, memadukan *Normalized Pseudo-Hue* `(R-G)/(R+G)`, filter RGB bibir, *MouthMap* `YCrCb` (Hsu et al.), `CIELAB a*`, rongga gelap ber-taper tepi (menolak lubang hidung & bayangan dagu), serta *Teeth-Aware Lip Merging* agar senyum bergigi tidak terbelah.
   - **Regresi Parabola Kuadratik Terbobot ($y = au^2 + bu + c$)** pada kurva ganda (centroid mask bibir + garis celah bibir/*commissure*).
   - **Proyeksi Integral & Gradien Sobel (`Sobel-X` & `Sobel-Y`)** dengan jendela pencarian alis adaptif (anti-poni & anti-kelopak mata) untuk mengukur `brow_eye_gap`, `brow_inner_drop`, `eye_openness`, serta `glabella_furrow`.

4. **Klasifikasi Mood Berbasis Aturan Fuzzy (`src/mood_classifier.py`)**
   - Mengenali 4 kelas mood utama yang fokus & stabil: **Senang (`happy`)**, **Sedih (`sad`)**, **Marah (`angry`)**, dan **Netral (`neutral`)**.
   - Dilengkapi **Kalibrasi Otomatis Wajah Netral** saat webcam dibuka (dan tombol `[C]` kapan saja), **Rolling Median & EMA Fitur**, **Time-Normalized EMA Skor**, **Hysteresis Margin**, serta **Jeda Transisi Emoticon 1–2 Detik** (default `1.5` detik, dapat diatur lewat `--mood-delay`) untuk mencegah ekspresi acak/berkedip.

5. **Rendering & Alpha Blending Emoticon (`src/emoticon_renderer.py`)**
   - Sintesis aset emoticon PNG 32-bit (**RGBA**) dengan *supersampling anti-aliasing*.
   - **Alpha Compositing**: $I_{\text{out}} = \alpha I_{\text{fg}} + (1 - \alpha) I_{\text{bg}}$.

## Cara Menjalankan

```bash
# 1. Jalankan dengan Webcam (Real-Time, default jeda emoticon 1.5 detik)
python main.py

# 1b. Atur jeda perubahan emoticon (misal 2.0 detik)
python main.py --mood-delay 2.0

# 2. Jalankan Mode Demo Simulasi 4 Mood (tanpa perlu webcam)
python main.py --demo

# 3. Proses satu file gambar statis
python main.py --image path/ke/foto.jpg --output outputs/hasil.png

# 4. Proses file video
python main.py --source path/ke/video.mp4
```

## Kontrol Keyboard

| Tombol | Fungsi |
| :---: | :--- |
| `C` | Kalibrasi wajah **NETRAL** selama 20 frame (disarankan saat mulai demo webcam) |
| `R` | Reset kalibrasi ke baseline antropometris bawaan |
| `D` | Tampilkan / sembunyikan panel **Pipeline Inspector** (Skin Mask, ROI, Sobel, MouthMap) |
| `E` | Ganti mode tampilan emoticon (`floating` / `mask` / `corner`) |
| `S` | Simpan screenshot ke folder `outputs/` |
| `Q` / `ESC` | Keluar dari aplikasi |
