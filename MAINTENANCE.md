# MAINTENANCE PLAN

## 1. Model Monitoring & Drift

Model CNN perlu dipantau secara berkala untuk memastikan hasil prediksi tetap akurat ketika digunakan pada data gambar daun yang baru.

Langkah pemeliharaan:

1. Memantau hasil prediksi model CNN secara berkala.
2. Mengumpulkan gambar daun baru sebagai data evaluasi.
3. Memverifikasi label gambar baru sebelum digunakan untuk evaluasi.
4. Mengevaluasi performa model menggunakan metrik Accuracy, Precision, Recall, dan F1-Score.
5. Melakukan pelatihan ulang (_retraining_) apabila performa model mengalami penurunan atau ditemukan perubahan karakteristik data (_data drift_).

## 2. Database Backup & Recovery

Database menggunakan MongoDB Atlas untuk menyimpan riwayat deteksi dan data gambar.

Langkah pemeliharaan:

1. Melakukan backup database secara berkala.
2. Mengekspor collection `detection_history` dan `input_images` dalam format JSON (Default Extended JSON).
3. Menyimpan file backup pada folder `backups` di lokasi yang aman.
4. Memeriksa keberhasilan proses backup dan memastikan file dapat diakses.
5. Melakukan pemulihan (_recovery_) menggunakan file backup apabila terjadi kehilangan atau kerusakan data.

## 3. API Security & Monitoring

API menggunakan FastAPI untuk menghubungkan aplikasi dengan model CNN dan database MongoDB Atlas.

Langkah pemeliharaan:

1. Memvalidasi format dan ukuran file gambar yang diunggah pengguna.
2. Membatasi akses jaringan MongoDB Atlas hanya untuk IP yang diizinkan.
3. Menggunakan hak akses database sesuai kebutuhan (_least privilege_).
4. Menyimpan kredensial database pada file `.env` dan tidak membagikannya ke publik.
5. Memantau status API melalui endpoint `/health`.
6. Memeriksa log aktivitas API untuk mengetahui kesalahan dan waktu pemrosesan permintaan.

## 4. System Maintenance & Evaluation

Pemeliharaan sistem dilakukan untuk menjaga kestabilan dan kualitas aplikasi Cherry Leaf Disease Detection.

Langkah pemeliharaan:

1. Memeriksa fungsi halaman Home, Dashboard, Deteksi, dan Riwayat secara berkala.
2. Memastikan API dapat memproses gambar dan memberikan hasil prediksi dengan benar.
3. Memeriksa koneksi antara FastAPI dan MongoDB Atlas.
4. Mengevaluasi performa model CNN dan SVM menggunakan data pengujian yang telah disiapkan.
5. Memperbarui dependensi dan memperbaiki kesalahan sistem apabila ditemukan.
6. Mendokumentasikan setiap perubahan pada model, API, database, dan dashboard.

## 5. Maintenance Schedule

Pemeliharaan sistem dilakukan secara berkala dengan jadwal sebagai berikut:

| Aktivitas                                             | Frekuensi         |
| ----------------------------------------------------- | ----------------- |
| Memeriksa status API dan koneksi database             | Setiap penggunaan |
| Memeriksa log aktivitas API                           | Mingguan          |
| Melakukan backup database                             | Mingguan          |
| Mengevaluasi performa model                           | Bulanan           |
| Memeriksa perubahan karakteristik data (_data drift_) | Bulanan           |
| Memperbarui dependensi dan dokumentasi                | Sesuai kebutuhan  |

