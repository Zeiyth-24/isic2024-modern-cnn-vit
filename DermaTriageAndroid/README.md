# DermaTriage Android 0.5

Prototipe riset lokal, khusus ARM64. Jangan gunakan untuk diagnosis atau keputusan klinis. Aplikasi tidak meminta izin internet, tidak memiliki layanan jaringan, dan hanya meminta akses ke foto melalui pemilih berkas lokal. Skor sigmoid mentah belum dikalibrasi untuk populasi Indonesia. Layar sampel boleh ditangkap. Saat menerima foto dari galeri, aplikasi mengaktifkan FLAG_SECURE sampai Activity ditutup.

## Menjalankan kembali

Untuk membangun APK debug di macOS, gunakan Android Studio di /Applications, SDK Platform 29, Build Tools 36.0.0 dan [ONNX Runtime Android 1.20.0](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.20.0/onnxruntime-android-1.20.0.aar). Dari akar repositori, jalankan perintah berikut setelah mengunduh AAR.

```bash
cd DermaTriageAndroid
bash build-local.sh "$HOME/Downloads/onnxruntime-android-1.20.0.aar"
```

Skrip menyalin model dan metadata dari [web/models](../web/models) ke app/src/main/assets dan menghasilkan demo/DermaTriageTest.apk. Gunakan emulator ARM64 API 29. Kunci debug dibuat di build/debug.jks dan harus tetap lokal. Konfigurasi Gradle menargetkan SDK 36 dan belum diuji. Untuk Gradle, salin isic2024_vision.onnx dan model_meta.json ke app/src/main/assets terlebih dahulu.

## Alur penggunaan

- **Foto** menampilkan dua sampel saat aplikasi dibuka. Pilih satu atau dua JPG/PNG lokal untuk mengganti sampel. Gunakan foto yang terang, fokus, tidak buram, tanpa bayangan atau pantulan. Panduan foto ini tidak memeriksa kualitas foto secara otomatis. Gunakan foto berukuran minimal 224 piksel per sisi, maksimal 50 MP, rasio sisi maksimal 4 banding 1, tanpa transparansi. Posisikan lesi di tengah sebelum impor. Pratinjau menunjukkan bagian persegi di tengah yang diproses model.
- **Bandingkan** menampilkan dua foto. Zoom bersama dan geser kedua gambar, atau sentuh gambar untuk memperbesar satu foto. Tukar posisi untuk memindahkan foto bersama label dan catatannya. Zoom tidak mengubah skor. Ukuran fisik lesi tidak dapat disimpulkan dari skala tampilan.
- **Catatan kulit** muncul sebelum hasil pertama untuk foto baru. Pilih foto, isi sebagian atau semua ciri, atau pilih Lewati. Riwayat perubahan menerima satu catatan per tanggal untuk tiap foto. Ketuk entri untuk mengubah atau menghapusnya. Catatan hanya ada di memori selama sesi ini. Saat posisi foto ditukar, catatan tetap mengikuti fotonya. Penggantian foto menghapus catatan foto yang diganti. Jawaban hanya dirangkum untuk dokter dan tidak mengubah inferensi gambar. Jawaban dan ukuran pada screenshot simulasi bersifat fiktif.
- Referensi pertanyaan [AAD](https://www.aad.org/public/diseases/skin-cancer/abcdes-melanoma) dan [American Cancer Society](https://www.cancer.org/cancer/types/melanoma-skin-cancer/detection-diagnosis-staging/signs-and-symptoms.html). Formulir ini tidak menghasilkan skor klinis.
- **Hasil** di mode umum menyatakan bahwa diagnosis tidak dapat ditentukan dari foto jika informasi belum cukup atau hasil bertentangan dengan biopsi sampel. Pada foto lokal, jika skor mencapai ambang riset ISIC 0,0306396484375, aplikasi juga menandai adanya tanda yang perlu diperiksa dokter. Catatan dokter tidak menentukan prediksi. Hasil di bawah ambang tidak menyingkirkan kanker. Mode awam aktif saat aplikasi dibuka dan menyembunyikan seluruh angka model. Aktifkan Mode teknis di bawah hasil untuk membuka Detail skor riset. Dialog ini memperlihatkan skor mentah tanpa mengubahnya menjadi persentase risiko pasien. Pada foto lokal, sentuh ikon pensil untuk mengisi lokasi dan diagnosis dokter. Ketika foto diganti, catatannya juga diganti. Model biner tidak mengidentifikasi subtipe. Matikan Lihat hasil biopsi sampel pada sampel untuk menyimulasikan ketiadaan label. Data sesi tidak disimpan permanen. Pilih Akhiri sesi sebelum berpindah pasien.
- Sampel A dan B berasal dari kasus berbeda. Label referensi mengikuti metadata biopsi, bukan keluaran model. Foto sampel berasal dari Pacheco dkk., [PAD-UFES-20 v1](https://doi.org/10.17632/zr7vgbcyr2.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Salinan asli PAT_759_1433_973.png (NEV, punggung) dan PAT_255_388_77.png (BCC, lengan bawah) dibundel dalam APK sebagai sample_a.png dan sample_b.png. Tampilan dan input model memakai potongan tengah. Skor pada emulator 0,0815 dan 0,6393. Keduanya melewati ambang, termasuk nevus yang merupakan contoh positif palsu. Empat desimal hanya untuk meninjau keluaran numerik. Pada uji eksternal Mac, 729 dari 1.198 foto negatif melewati ambang dan 152 dari 1.068 foto positif terlewat.

## Verifikasi 30 Desember 2026

Emulator LowEnd_Android10_2GB, Android 10 API 29 ARM64, RAM 2.048 MB. Android Studio memperingatkan pustaka native belum kompatibel dengan halaman memori 16 KB. Belum ada uji perangkat fisik maupun validasi klinis Indonesia.

Model SHA-256 2411ed5f7ec150164d64320d1694d0ee62eb1ca6a3efce139c9bb5c67700df96. Saat aplikasi dibuka, pengujian sintetis membandingkan logit dengan acuan Mac −3,3842912 dengan toleransi 0,001. Pengecilan foto Android bertahap dapat berbeda dari Pillow pada validasi Mac. Logcat dengan filter package:id.dermatriage.research tag:DermaTriage hanya mencatat skor demo.

[Alur catatan versi 0.5](screenshots/v05-02-Catatan.png) diuji dengan sampel, termasuk melewati isian, tanggal, jawaban parsial, dan pertukaran foto.

[Beranda](screenshots/v05-01-Beranda.png) · [Riwayat](screenshots/v05-04-Riwayat.png) · [Ringkasan](screenshots/v05-08-Ringkasan.png) · [Semua tampilan](screenshots/)

Impor berkas dari galeri dan pengisian catatan dokter belum diuji menyeluruh.
