# WinkBeat — Web deployment (adaptive glasses)

URL deployment: belum tersedia (isi setelah Vercel berhasil diuji tanpa login).

Versi browser terpisah dari kode Python kelompok. Video dan audio diproses secara lokal. Model MediaPipe diambil dari aset kelompok; runtime Tasks Vision 0.10.21 dimuat dari CDN jsDelivr. Tidak ada upload video/audio otomatis.

## Menjalankan

1. Tutup tab lama dan hentikan server (Ctrl+C). Ekstrak patch ke root Tubes; ganti file dalam `web-deployment` saja.
2. Jalankan `powershell -ExecutionPolicy Bypass -File .\copy-winkbeat-assets.ps1` dari root Tubes jika aset belum ada.
3. Jalankan `python -m http.server 8080 --directory web-deployment`. Buka http://localhost:8080, hard reload (Ctrl+F5). Python hanya server file lokal; tidak ada pip install. Internet diperlukan untuk runtime MediaPipe.
4. Tekan Mulai kamera, lalu Aktifkan mikrofon dan izinkan akses. Tunggu model siap. Uji mode terpisah sebelum All-in-One.
5. Untuk merekam, tekan Mulai rekam, tunjukkan efek, lalu Stop rekam dan Unduh video bersuara. Periksa hasil video menggunakan pemutar video. Maksimum 3 menit per rekaman untuk membatasi penggunaan memori; format WebM atau MP4 tergantung browser.

## Fitur versi web

| Mode | Pemicu dan output |
|---|---|
| Blink Count | EAR turun lalu kembali naik: hitungan bertambah dan bingkai layar berkedip hijau |
| Virtual Glasses | Landmark kedua mata: bingkai adaptif mengikuti posisi, ukuran mata kiri/kanan, lebar wajah, dan rotasi kepala; pilihan PNG asli tersedia |
| Expression Emoticon | Blendshape senyum, cemberut, alis: label dan emoticon otomatis; kalibrasi opsional |
| Audio | Tepukan: warna kacamata berganti; level suara tampil saat mode kacamata aktif |
| All-in-One | Semua efek di atas pada satu kanvas |

Tombol C mengganti warna di mode kacamata. R mengatur ulang kedipan/tracking. E mengubah mode overlay emoticon. Pengaturan sensitivitas tepukan tersedia. Tidak ada suara mikrofon diputar balik ke speaker.

## Catatan implementasi (referensi teknis, bukan rancangan mandiri kelompok)

- Satu Face Landmarker dalam Web Worker menerima frame 320×240, satu frame in-flight, tidak ada antrean panjang. Canvas 640×480; kamera meminta 480×360 dan maksimal 30 FPS; render mengikuti frame kamera, target 30 FPS, inferensi dibatasi sekitar 15 FPS. Inferensi dijadwalkan terpisah, sehingga FPS tampilan berbeda dari FPS inferensi. Performa nyata bergantung perangkat.
- Virtual Glasses menggunakan landmark mata MediaPipe, bukan Lucas–Kanade dari versi Python. Model adaptif menggambar dua lensa terpisah dengan pusat pada mata, lebar berdasarkan masing-masing mata dan sisi wajah. Ini pendekatan 2D, bukan simulasi 3D. Tombol Model berganti ke PNG asli yang diposisikan dengan anchor lensa. Kamera dipotong tengah ke rasio 4:3 tanpa meregangkan wajah. Kontur mata dapat diaktifkan melalui checkbox (default tidak ditampilkan).
- Expression Emoticon menggunakan blendshape dan aturan sederhana, bukan pipeline klasik segmentasi/fitur pada versi Python. Klasifikasi ini merupakan indikator ekspresi, bukan pengukuran emosi tervalidasi.
- AudioWorklet membaca blok 512 sampel; deteksi transient menggunakan RMS, peak, ambang adaptif dan FFT, dengan validasi spectral flatness, durasi dan peluruhan, serta cooldown. Analyser fallback tersedia jika AudioWorklet gagal. Detektor dapat salah mengenali suara keras atau melewatkan tepukan; sesuaikan sensitivitas.
- VideoRecorder menggunakan canvas.captureStream dan clone track mikrofon. Tidak menyimpan atau mengunggah rekaman otomatis; pengguna memilih unduh. Sinkronisasi nyata harus diperiksa dari video hasil rekaman.
- Telemetri mengukur FPS render, FPS inferensi, dan perkiraan latensi dari timestamp frame yang dikirim ke worker sampai efek digambar. Ini bukan latensi penuh dari gerakan fisik sampai layar, karena tidak mencakup sensor kamera dan compositor layar. CSV berisi sampel per detik (maks. 3600 sampel). Uji latensi end-to-end terpisah, misalnya rekam gerakan dan monitor bersamaan dengan kamera eksternal lalu hitung selisih frame. Jangan mengganti hasil uji nyata dengan target.

## Deploy

Branch `web-deployment`, Root Directory `web-deployment`, Framework Other, tanpa build/install command khusus, Output Directory `.`. Pastikan aset sudah disalin dan terlacak Git. Repo tetap public sesuai ToR. Pengajuan judul awal menggunakan Python + Gradio; konfirmasi perubahan platform kepada dosen/kelompok sebelum final. Jangan merge ke main tanpa persetujuan kelompok.

## Evaluasi dan kelengkapan ToR (belum selesai)

- Uji semua fitur, izin kamera dan mikrofon di Incognito, rekaman bersuara dan sinkron. Uji cahaya normal/redup, jarak dekat/jauh, lebih dari satu orang. Model hanya melacak satu wajah.
- Jalankan `npm test` dalam folder web-deployment jika Node.js tersedia; tidak perlu instalasi dependensi. Pengujian sintetis tidak menggantikan pengujian perangkat nyata.
- Isi tabel FPS dan latensi dengan hasil perangkat nyata, catat mode dan kondisi pengujian. Target dosen >=15 FPS.
- README utama kelompok perlu URL di baris pertama, GIF, identitas dan pembagian tugas, tabel pemicu, cara menjalankan, logbook aktual, diagram dan alasan pipeline yang ditulis sendiri oleh kelompok, hasil uji, keterbatasan, sumber aset dan disclosure AI. Jangan mengarang riwayat kontribusi.
- Report PDF template IF ITERA maks. 8 halaman; video demo 2–4 menit termasuk contoh rekaman bersuara. Showcase 10 Desember 2026, final 17 Desember 2026 pukul 23.59 WIB.
- Kode web patch, debugging, dan usulan perubahan teknis dibantu AI. Kelompok harus menentukan dan menyetujui rancangan pipeline, memahami alasan per tahap, serta mendokumentasikan perubahan metode secara transparan.

## Sumber teknis

- MediaPipe Face Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- Canvas captureStream: https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/captureStream
- MediaRecorder: https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder
- Model `face_landmarker.task`, PNG kacamata dan emoticon PNG disalin dari folder proyek asli; catat sumber/lisensi asli aset di README utama setelah dikonfirmasi anggota pemilik.
