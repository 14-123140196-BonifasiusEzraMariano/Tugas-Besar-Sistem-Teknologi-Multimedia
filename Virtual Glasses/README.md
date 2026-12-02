# Kacamata Virtual - Versi 6

Aplikasi kacamata virtual berbasis Python, OpenCV, dan Lucas-Kanade optical flow. Pengguna mengkalibrasi posisi mata dan hidung dengan klik mouse, lalu aplikasi mengikuti gerakan wajah. Tepukan yang terdeteksi mengganti warna kacamata.

## Fitur

- Pelacakan wajah lokal tanpa model machine learning.
- Kalibrasi posisi dengan tiga klik: sudut luar mata kiri layar, sudut luar mata kanan layar, lalu ujung hidung.
- Pilihan warna kacamata.
- Deteksi tepukan dari level suara, pola durasi, dan spektrum audio.
- Indikator level mikrofon, ambang deteksi, dan FPS.

## Kebutuhan

- Windows dengan webcam dan mikrofon.
- Python 3.10 atau lebih baru, 64-bit.
- Paket Python: `opencv-python`, `numpy`, dan `sounddevice`.
- File aset `glasses_PNG54351.png` di folder yang sama dengan `kacamata_6.py`.

## Instalasi

Buka terminal di folder proyek, lalu buat virtual environment dan pasang dependensi:

```powershell
py -3.11 -m venv .venv-kacamata
.\.venv-kacamata\Scripts\python.exe -m pip install --upgrade pip
.\.venv-kacamata\Scripts\python.exe -m pip install opencv-python numpy sounddevice
```

Jika Python 3.11 tidak tersedia, ganti `py -3.11` dengan versi Python 64-bit yang terpasang dan didukung oleh paket tersebut.

## Menjalankan

Ambang default adalah `0.035`. Untuk mulai dengan ambang yang lebih sensitif:

```powershell
.\.venv-kacamata\Scripts\python.exe kacamata_6.py --ambang 0.02
```

Jalankan tanpa `--ambang` untuk memakai nilai default. Ambang yang lebih rendah lebih sensitif terhadap suara, tetapi dapat meningkatkan deteksi bunyi yang bukan tepukan.

Jika komputer memiliki beberapa kamera, pilih indeks kamera lain:

```powershell
.\.venv-kacamata\Scripts\python.exe kacamata_6.py --kamera 1 --ambang 0.02
```

Aplikasi menggunakan backend DirectShow untuk webcam di Windows.

## Kontrol

- Klik tiga titik kalibrasi sesuai petunjuk di jendela kamera.
- Tepuk sekali untuk mengganti warna.
- Tekan `C` untuk mengganti warna secara manual.
- Tekan `R` untuk mengulang kalibrasi.
- Tekan `Q` atau `Esc` untuk keluar.

## Pemecahan masalah

- **Webcam tidak terbaca:** tutup aplikasi lain yang memakai kamera, pastikan izin kamera Windows aktif, lalu coba indeks kamera `0` atau `1` dengan `--kamera`.
- **Mikrofon tidak aktif:** periksa izin mikrofon Windows dan perangkat input default. Aplikasi masih dapat mengganti warna dengan tombol `C`.
- **Gambar kacamata tidak ditemukan:** pastikan `glasses_PNG54351.png` berada di folder yang sama dengan skrip.
- **Tepukan tidak terdeteksi:** periksa indikator level dan ambang di jendela. Coba nilai `--ambang` yang lebih rendah; naikkan lagi jika bunyi lain sering terdeteksi.

## Aset

Gambar kacamata `glasses_PNG54351.png` berasal dari [PNGimg, gambar #54351](https://pngimg.com/image/54351) dan berlisensi [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
