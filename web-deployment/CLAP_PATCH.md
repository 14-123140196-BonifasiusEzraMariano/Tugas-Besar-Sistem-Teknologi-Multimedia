# Perbaikan detektor tepukan
Patch untuk WinkBeat Showcase. Hanya mengganti `js/clap-core.js` dan tes terkait. Kacamata, ekspresi, recorder, UI, dan versi Python tidak diubah.

Detektor memakai RMS/peak, kenaikan mendadak, FFT dan spectral flatness, lalu memeriksa durasi dan peluruhan sebelum memicu efek. Ambang sensitivitas memengaruhi level suara, bukan syarat pola spektrum. Mulai dari 60%; uji tepuk, bicara, teriak, dan noise. Beri jeda sekitar satu detik antar tepuk. Tunggu sebentar setelah mikrofon aktif agar estimasi noise stabil. Konfirmasi menambah puluhan milidetik; ukur latensi nyata secara terpisah. Bunyi impulsif lain atau ucapan sangat singkat masih bisa memicu detektor; ini bukan klasifikasi sempurna.

Pengujian `npm test` (Node.js) menggunakan sinyal sintetis, bukan rekaman mikrofon sungguhan. Bantuan AI: implementasi perbaikan dan pengujian sintetis. Kelompok perlu meninjau pilihan parameter, menguji pada perangkat sendiri, dan mendokumentasikan hasil sebenarnya.
