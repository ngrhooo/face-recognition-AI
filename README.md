# Face Expression Recognition AI

Deteksi dan klasifikasi ekspresi wajah menggunakan CNN (Convolutional Neural Network) yang dilatih pada dataset **FER2013**, dengan antarmuka web interaktif berbasis **Streamlit**.

## Fitur

- Klasifikasi 7 kelas ekspresi: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**
- Deteksi wajah otomatis dengan **OpenCV Haar Cascade** sebelum prediksi
- Prediksi dari **upload gambar** maupun **kamera langsung** (`st.camera_input`)
- Menampilkan probabilitas tiap kelas, grafik batang, serta rekomendasi/preview wajah
- Halaman evaluasi model: akurasi, classification report, confusion matrix, dan kurva training

## Struktur Proyek

```
face-recognition-AI/
├── app.py                      # Aplikasi Streamlit (UI + inferensi)
├── test_library.py             # Cek instalasi library
├── requirements.txt
├── .streamlit/
│   └── config.toml             # Tema aplikasi
├── src/
│   ├── preprocessing.py        # Konversi dataset gambar -> array .npz
│   ├── explore_dataset.py      # Eksplorasi distribusi dataset
│   ├── train_model.py          # Training CNN
│   └── evaluate_model.py       # Evaluasi & simpan report/plot
├── models/
│   ├── fer2013_cnn.keras       # Model utama
│   ├── best_cnn.keras          # Bobot terbaik saat training
│   ├── classification_report.csv
│   ├── accuracy.png
│   ├── loss.png
│   └── confusion_matrix.png
└── dataset/                    # Gambar train & test (npz tidak di-commit)
```

## Instalasi

```bash
git clone https://github.com/ngrhooo/face-recognition-AI.git
cd face-recognition-AI

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

## Dataset

Dataset **FER2013** berupa folder gambar berukuran 48x48 piksel:

```
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
├── test/
└── processed/
    └── fer2013_processed.npz   # hasil preprocessing (dibuat otomatis)
```

Gambar dataset `train/` dan `test/` sudah disertakan di repositori. File `dataset/processed/fer2013_processed.npz` tidak di-commit karena ukurannya >100 MB; file tersebut dibuat otomatis saat menjalankan `src/preprocessing.py`.

## Pipeline Training

```bash
# 1. Preprocessing dataset -> models/../dataset/processed/fer2013_processed.npz
python src/preprocessing.py

# 2. Training model CNN
python src/train_model.py

# 3. Evaluasi model (classification report + confusion matrix)
python src/evaluate_model.py
```

Arsitektur CNN: 3 blok Conv2D + BatchNormalization + MaxPooling, diikuti Dense layer dan Dropout, dengan augmentasi data serta `EarlyStopping` dan `ReduceLROnPlateau`.

## Hasil

Model mencapai **akurasi ±60,9%** pada data test FER2013 (7 kelas):

| Kelas    | Precision | Recall | F1-score |
|----------|-----------|--------|----------|
| Angry    | 0.53      | 0.51   | 0.52     |
| Disgust  | 0.43      | 0.63   | 0.51     |
| Fear     | 0.53      | 0.33   | 0.41     |
| Happy    | 0.82      | 0.80   | 0.81     |
| Neutral  | 0.54      | 0.63   | 0.58     |
| Sad      | 0.46      | 0.50   | 0.48     |
| Surprise | 0.70      | 0.79   | 0.75     |

## Lisensi

Proyek ini dibuat untuk keperluan pembelajaran.
