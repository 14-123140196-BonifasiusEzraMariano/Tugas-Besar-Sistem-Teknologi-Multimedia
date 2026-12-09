# Sistem Teknologi Multimedia — Real-Time Facial Computer Vision

Aplikasi *computer vision* terintegrasi berbasis Python dan antarmuka web (`weblive`) yang menggabungkan tiga fitur pemrosesan citra wajah secara *real-time*: **Blink Counter** (penghitung kedipan mata), **Expression Emoticon** (klasifikasi ekspresi wajah/mood), dan **Virtual Glasses** (*virtual try-on* kacamata).

Anggota Kelompok :
1. Bonifasius Ezra Mariano (123140196)
2. Muharyan Syaifullah (123140045)
3. Muhammad Dzaky (123140039)

---

## Fitur Utama

1. **Blink Counter (`Blink Count/`)**
   * Mendeteksi titik koordinat wajah secara *real-time* menggunakan **MediaPipe Face Landmarker** (`face_landmarker.task`).
   * Menghitung jumlah kedipan mata berdasarkan kalkulasi rasio aspek mata (*Eye Aspect Ratio*).
2. **Expression Emoticon (`expresion emoticon/`)**
   * Menganalisis fitur geometri wajah untuk mengklasifikasikan suasana hati (*mood*) ke dalam 4 kategori: **Happy**, **Sad**, **Angry**, dan **Neutral**.
   * Menampilkan overlay aset emotikon yang sesuai dengan ekspresi pengguna secara langsung.
3. **Virtual Glasses (`Virtual Glasses/`)**
   * Melakukan pelacakan posisi mata dan kemiringan kepala secara *real-time*.
   * Menempelkan overlay kacamata virtual (`glasses_PNG54351.png`) secara proporsional mengikuti orientasi wajah.
4. **WebLive Dashboard (`weblive/`)**
   * Antarmuka web terpadu yang mengintegrasikan ketiga modul di atas melalui arsitektur *runner* modular (`blink_runner`, `mood_runner`, `glasses_runner`).

---