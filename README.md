# CherryLeaf – Plant Health Monitoring

Sistem klasifikasi penyakit daun tanaman Cherry menggunakan metode **Convolutional Neural Network (CNN)** dan **Support Vector Machine (SVM)** berbasis pengolahan citra digital.

## Deskripsi Proyek

CherryLeaf merupakan aplikasi berbasis web yang membantu mengidentifikasi kondisi kesehatan daun tanaman Cherry melalui citra digital. Sistem mengklasifikasikan gambar daun ke dalam dua kategori:

- **Healthy:** Daun dalam kondisi sehat.
- **Powdery Mildew:** Daun terindikasi terinfeksi penyakit embun tepung.

Sistem dilengkapi dengan hasil prediksi, tingkat kepercayaan model, rekomendasi penanganan, riwayat deteksi, dan dashboard monitoring.

## Fitur Utama

- Klasifikasi citra daun menggunakan CNN.
- Perbandingan performa model CNN dan SVM.
- Preprocessing citra digital.
- Ekstraksi fitur RGB Histogram dan GLCM.
- Prediksi gambar melalui aplikasi web.
- Penyimpanan riwayat deteksi menggunakan MongoDB Atlas.
- REST API menggunakan FastAPI.
- Dashboard monitoring menggunakan Streamlit.
- Visualisasi distribusi hasil deteksi berdasarkan kondisi daun, lokasi, dan waktu.

## Teknologi yang Digunakan

| Teknologi          | Kegunaan                    |
| ------------------ | --------------------------- |
| Python             | Bahasa pemrograman          |
| TensorFlow / Keras | Pengembangan model CNN      |
| Scikit-learn       | Pengembangan model SVM      |
| OpenCV             | Pengolahan citra            |
| Scikit-image       | Ekstraksi fitur GLCM        |
| FastAPI            | REST API                    |
| MongoDB Atlas      | Database NoSQL              |
| Streamlit          | Dashboard dan antarmuka web |
| Plotly             | Visualisasi data            |

## Struktur Folder

```text
Cherry_Leaf_Disease/
├── api/
│   └── main.py
├── models/
│   ├── cnn_model.keras
│   ├── svm_model.pkl
│   └── svm_scaler.pkl
├── results/
├── src/
│   ├── check_dataset.py
│   ├── create_data_split.py
│   ├── dashboard.py
│   ├── database.py
│   ├── explore_dataset.py
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── test_database.py
│   ├── train_cnn.py
│   └── train_svm.py
├── backups/
├── uploads/
├── .env
├── .gitignore
├── MAINTENANCE.md
├── requirements.txt
└── start_cherryleaf.bat
```

## Dataset

Dataset yang digunakan berasal dari PlantVillage Dataset melalui Kaggle.

Sumber: https://www.kaggle.com/datasets/emmarex/plantdisease

Dataset terdiri dari dua kategori:

- Healthy: 854 gambar.
- Powdery Mildew: 1.052 gambar.
- Total: 1.906 gambar.

Lisensi dataset pada halaman Kaggle tidak dicantumkan secara jelas (_Unknown_). Penggunaan dan redistribusi dataset tetap mengikuti ketentuan pemilik sumber aslinya.

## Instalasi dan Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/dewithoutk/CherryLeaf-Plant-Health-Monitoring.git
cd CherryLeaf-Plant-Health-Monitoring
```

### 2. Membuat Virtual Environment

```bash
python -m venv venv
```

Aktifkan virtual environment:

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Instalasi Library

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi Environment

Buat file `.env` pada folder utama dan isi dengan URI MongoDB Atlas milik masing-masing pengguna:

```env
MONGODB_URI=your_mongodb_connection_string
```

Jangan membagikan file `.env` atau kredensial database ke repository publik.

### 5. Menjalankan Aplikasi

Jalankan FastAPI:

```bash
uvicorn api.main:app --reload
```

Jalankan Streamlit pada terminal terpisah:

```bash
streamlit run src/dashboard.py
```

Akses aplikasi melalui:

- Streamlit: http://localhost:8501
- FastAPI: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs

## Hasil Evaluasi Model

Pengujian dilakukan menggunakan 286 data testing.

| Metrik    |  CNN |    SVM |
| --------- | ---: | -----: |
| Accuracy  | 100% | 98,95% |
| Precision | 100% | 98,74% |
| Recall    | 100% | 99,37% |
| F1-Score  | 100% | 99,05% |

Hasil tersebut merupakan performa pada dataset pengujian yang digunakan dan bukan jaminan akurasi pada kondisi lapangan.

## Pemeliharaan Sistem

Dokumentasi pemeliharaan sistem tersedia pada file `MAINTENANCE.md`, yang mencakup pemantauan model, backup database, keamanan API, dan evaluasi sistem.

## Catatan

Proyek ini dikembangkan untuk keperluan akademik dan pembelajaran penerapan pengolahan citra digital, machine learning, deep learning, database NoSQL, REST API, dan dashboard interaktif.
