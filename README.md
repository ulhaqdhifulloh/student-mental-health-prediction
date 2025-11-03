# Analisis Kesehatan Mental Mahasiswa — Prediksi Risiko Depresi

## Deskripsi Proyek

Proyek ini mengembangkan aplikasi web berbasis machine learning untuk memprediksi risiko depresi pada mahasiswa menggunakan faktor demografis, akademik, dan psikologis. Dikembangkan sebagai bagian dari **Pelatihan Associate Data Scientist** (27–29 Oktober 2025).

**Pengembang:** Dhifulloh Dhiya Ulhaq

## Tujuan

- Mengidentifikasi mahasiswa yang berisiko depresi
- Mendukung intervensi dini berbasis data
- Menyediakan aplikasi web interaktif untuk prediksi real-time

## Teknologi

- Python 3.x
- Streamlit
- Scikit-learn
- Pandas, NumPy
- Joblib

## Struktur Proyek

```
README.md
app.py                         # Aplikasi Streamlit
best_classification_model_v2.joblib  # Model terlatih
requirements.txt               # Dependensi aplikasi
mental_health_classification_analysis.ipynb  # Notebook analisis
model_improvement_analysis.ipynb            # Notebook perbaikan model
project_documentation.pdf      # Dokumentasi proyek
```

## Cara Menjalankan

### 1) Instalasi dependensi
```bash
pip install -r requirements.txt
```

### 2) Jalankan aplikasi
```bash
streamlit run app.py
```

Aplikasi terbuka di browser pada `http://localhost:8501`.

## Fitur Aplikasi

- Input data: jenis kelamin, program studi, tahun studi, CGPA, status pernikahan, kecemasan, panic attack
- Output: status risiko (Berisiko/Tidak Berisiko) dan probabilitas
- Visualisasi progress bar dan ringkasan informasi model
- Penjelasan singkat dan catatan penggunaan (disclaimer)

## Model Machine Learning

- Algoritma: model klasifikasi (v2)
- Fitur utama: gender, cgpa, marital_status, anxiety, panic_attack, course_Other
- Normalisasi CGPA dilakukan di aplikasi menggunakan StandardScaler
- File model: `best_classification_model_v2.joblib` (di direktori yang sama dengan `app.py`)

## Dokumentasi dan Analisis

- `mental_health_classification_analysis.ipynb`
- `model_improvement_analysis.ipynb`
- `project_documentation.pdf`

## Disclaimer

Aplikasi ini memberikan prediksi berbasis model machine learning dan **bukan** diagnosis medis. Gunakan sebagai alat skrining awal dan konsultasikan hasilnya dengan profesional kesehatan mental.
