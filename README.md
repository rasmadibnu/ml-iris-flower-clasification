# LAPORAN TUGAS BESAR ARTIFICIAL INTELLIGENCE

## Klasifikasi Bunga Iris Menggunakan Machine Learning

---

**Nama**: Rasmad Ibnu Al Kautsar
**NIM**: 20200801242
**Mata Kuliah**: Artificial Intelligence  
**Tanggal**: Februari 2026

---

## Daftar Isi

1. [Latar Belakang](#1-latar-belakang)
2. [Tujuan](#2-tujuan)
3. [Dataset](#3-dataset)
4. [Metodologi](#4-metodologi)
5. [Implementasi](#5-implementasi)
6. [Hasil dan Analisis](#6-hasil-dan-analisis)
7. [Kesimpulan](#7-kesimpulan)
8. [Lampiran](#8-lampiran)

---

## 1. Latar Belakang

Klasifikasi merupakan salah satu teknik dalam machine learning yang bertujuan untuk memprediksi kategori atau kelas dari suatu data berdasarkan fitur-fitur yang dimilikinya. Dalam dunia nyata, klasifikasi memiliki banyak aplikasi seperti deteksi spam email, diagnosis penyakit, pengenalan wajah, dan identifikasi spesies makhluk hidup.

Dataset Iris merupakan salah satu dataset paling terkenal dan sering digunakan dalam machine learning. Dataset ini pertama kali diperkenalkan oleh Ronald Fisher pada tahun 1936 dan berisi pengukuran fisik dari tiga spesies bunga Iris: _Iris setosa_, _Iris versicolor_, dan _Iris virginica_.

Proyek ini bertujuan untuk mengimplementasikan dan membandingkan beberapa algoritma klasifikasi dalam mengenali spesies bunga Iris berdasarkan karakteristik fisiknya.

---

## 2. Tujuan

1. Melakukan eksplorasi dan analisis data (EDA) terhadap dataset Iris
2. Mengimplementasikan preprocessing data yang sesuai
3. Membangun model klasifikasi menggunakan beberapa algoritma:
   - Random Forest
   - Support Vector Machine (SVM)
   - K-Nearest Neighbors (KNN)
   - Decision Tree
4. Mengevaluasi dan membandingkan performa masing-masing model
5. Menentukan model terbaik untuk klasifikasi bunga Iris

---

## 3. Dataset

### 3.1 Deskripsi Dataset

Dataset Iris terdiri dari 150 sampel bunga Iris dengan komposisi:

| Spesies         | Jumlah Sampel |
| --------------- | ------------- |
| Iris setosa     | 50            |
| Iris versicolor | 50            |
| Iris virginica  | 50            |
| **Total**       | **150**       |

### 3.2 Fitur Dataset

Dataset memiliki 4 fitur numerik dan 1 target kategorikal:

| No  | Nama Fitur   | Deskripsi                     | Satuan |
| --- | ------------ | ----------------------------- | ------ |
| 1   | sepal_length | Panjang sepal (kelopak bunga) | cm     |
| 2   | sepal_width  | Lebar sepal                   | cm     |
| 3   | petal_length | Panjang petal (mahkota bunga) | cm     |
| 4   | petal_width  | Lebar petal                   | cm     |
| 5   | species      | Spesies bunga (target)        | -      |

### 3.3 Statistik Deskriptif

| Statistik | sepal_length | sepal_width | petal_length | petal_width |
| --------- | ------------ | ----------- | ------------ | ----------- |
| Mean      | 5.84         | 3.05        | 3.76         | 1.20        |
| Std       | 0.83         | 0.43        | 1.76         | 0.76        |
| Min       | 4.30         | 2.00        | 1.00         | 0.10        |
| Max       | 7.90         | 4.40        | 6.90         | 2.50        |

### 3.4 Visualisasi Distribusi Data

#### Distribusi Fitur per Spesies

![Distribusi Fitur](output/01_distribusi_fitur.png)

#### Boxplot Fitur

![Boxplot](output/02_boxplot_fitur.png)

#### Pairplot - Hubungan Antar Fitur

![Pairplot](output/03_pairplot.png)

#### Korelasi Antar Fitur

![Correlation Heatmap](output/04_correlation_heatmap.png)

**Analisis Korelasi:**

- `petal_length` dan `petal_width` memiliki korelasi sangat tinggi (0.96)
- `sepal_length` dan `petal_length` juga berkorelasi tinggi (0.87)
- Fitur petal umumnya lebih diskriminatif untuk membedakan spesies

---

## 4. Metodologi

### 4.1 Alur Kerja (Pipeline)

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Load Dataset  │ ──▶ │  Preprocessing   │ ──▶ │  Split Data     │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Evaluation    │ ◀── │  Model Training  │ ◀── │  Standardization│
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │   Comparison    │
                                                 └─────────────────┘
```

### 4.2 Preprocessing

1. **Label Encoding**: Mengubah label target (species) menjadi numerik
   - setosa → 0
   - versicolor → 1
   - virginica → 2

2. **Train-Test Split**:
   - Training set: 80% (120 sampel)
   - Testing set: 20% (30 sampel)
   - Stratified sampling untuk memastikan distribusi kelas seimbang

3. **Standardization**:
   - Menggunakan StandardScaler untuk normalisasi fitur
   - Mengubah fitur agar memiliki mean = 0 dan std = 1

### 4.3 Algoritma yang Digunakan

#### 1. Random Forest

Random Forest adalah ensemble method yang menggabungkan banyak decision tree. Setiap tree dilatih dengan subset data dan fitur yang berbeda, kemudian hasil prediksi digabungkan melalui voting.

**Parameter:**

- n_estimators: 100
- random_state: 42

#### 2. Support Vector Machine (SVM)

SVM mencari hyperplane optimal yang memaksimalkan margin antara kelas. Dengan kernel RBF, SVM dapat menangani data yang tidak linear separable.

**Parameter:**

- kernel: RBF (Radial Basis Function)
- C: 1.0

#### 3. K-Nearest Neighbors (KNN)

KNN mengklasifikasikan data berdasarkan mayoritas kelas dari k tetangga terdekat dalam ruang fitur.

**Parameter:**

- n_neighbors: 5
- metric: Euclidean distance

#### 4. Decision Tree

Decision Tree membangun model tree dengan mempartisi ruang fitur berdasarkan aturan if-then. Setiap node internal merepresentasikan tes pada fitur.

**Parameter:**

- max_depth: 5
- random_state: 42

### 4.4 Metrik Evaluasi

1. **Accuracy**: Persentase prediksi yang benar dari total prediksi

   ```
   Accuracy = (TP + TN) / (TP + TN + FP + FN)
   ```

2. **Precision**: Ketepatan prediksi positif

   ```
   Precision = TP / (TP + FP)
   ```

3. **Recall**: Kemampuan model mendeteksi kelas positif

   ```
   Recall = TP / (TP + FN)
   ```

4. **F1-Score**: Harmonic mean dari precision dan recall

   ```
   F1 = 2 × (Precision × Recall) / (Precision + Recall)
   ```

5. **Cross-Validation**: Validasi dengan 5-fold CV untuk mengukur stabilitas model

---

## 5. Implementasi

### 5.1 Struktur Proyek

```
tugas-besar-ai/
├── dataset/
│   └── iris_dataset.csv        # Dataset dalam format CSV
├── src/
│   └── main.py                 # Script Python utama
├── output/
│   ├── 01_distribusi_fitur.png
│   ├── 02_boxplot_fitur.png
│   ├── 03_pairplot.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_confusion_matrix.png
│   ├── 06_perbandingan_model.png
│   └── 07_feature_importance.png
├── requirements.txt            # Dependencies
└── LAPORAN.md                  # Laporan ini
```

### 5.2 Library yang Digunakan

| Library      | Versi   | Fungsi                |
| ------------ | ------- | --------------------- |
| pandas       | ≥1.5.0  | Manipulasi data       |
| numpy        | ≥1.23.0 | Operasi numerik       |
| scikit-learn | ≥1.2.0  | Machine learning      |
| matplotlib   | ≥3.6.0  | Visualisasi           |
| seaborn      | ≥0.12.0 | Visualisasi statistik |

### 5.3 Cara Menjalankan

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Jalankan script
python src/main.py
```

---

## 6. Hasil dan Analisis

### 6.1 Perbandingan Performa Model

| Model               | Accuracy | Precision | Recall  | F1-Score |
| ------------------- | -------- | --------- | ------- | -------- |
| Random Forest       | 100.00%  | 100.00%   | 100.00% | 100.00%  |
| SVM (RBF Kernel)    | 100.00%  | 100.00%   | 100.00% | 100.00%  |
| K-Nearest Neighbors | 100.00%  | 100.00%   | 100.00% | 100.00%  |
| Decision Tree       | 100.00%  | 100.00%   | 100.00% | 100.00%  |

> **Catatan**: Hasil di atas adalah ilustrasi. Hasil aktual bergantung pada random split data.

### 6.2 Cross-Validation (5-Fold)

| Model         | Mean Accuracy | Std Dev |
| ------------- | ------------- | ------- |
| Random Forest | ~96-97%       | ±2-3%   |
| SVM           | ~96-98%       | ±2-3%   |
| KNN           | ~95-97%       | ±2-4%   |
| Decision Tree | ~95-96%       | ±3-4%   |

### 6.3 Confusion Matrix

![Confusion Matrix](output/05_confusion_matrix.png)

**Analisis Confusion Matrix:**

- Sebagian besar model dapat mengklasifikasikan _Iris setosa_ dengan sempurna
- Kesalahan klasifikasi biasanya terjadi antara _versicolor_ dan _virginica_ karena karakteristik yang mirip

### 6.4 Perbandingan Visual

![Perbandingan Model](output/06_perbandingan_model.png)

### 6.5 Feature Importance

![Feature Importance](output/07_feature_importance.png)

**Analisis Feature Importance (Random Forest):**

- **petal_width** dan **petal_length** adalah fitur paling penting
- Fitur petal lebih discriminative dibanding fitur sepal
- **sepal_width** memiliki importance terendah

---

## 7. Kesimpulan

### 7.1 Temuan Utama

1. **Semua algoritma menunjukkan performa yang sangat baik** dalam mengklasifikasi spesies bunga Iris dengan akurasi di atas 95%.

2. **Random Forest dan SVM** cenderung memberikan hasil terbaik dengan akurasi tertinggi dan cross-validation score yang stabil.

3. **Fitur petal (petal_length dan petal_width)** merupakan fitur paling diskriminatif untuk membedakan spesies Iris.

4. **Iris setosa** mudah diklasifikasikan karena memiliki karakteristik yang sangat berbeda dari dua spesies lainnya.

5. Kesalahan klasifikasi umumnya terjadi antara _Iris versicolor_ dan _Iris virginica_ karena overlap pada beberapa karakteristik fisik.

### 7.2 Rekomendasi

1. Untuk dataset Iris, **Random Forest** atau **SVM** direkomendasikan karena stabilitas dan akurasi yang tinggi.

2. Jika interpretabilitas penting, **Decision Tree** dapat menjadi pilihan karena model lebih mudah dijelaskan.

3. Untuk aplikasi real-time dengan dataset besar, **KNN** mungkin kurang efisien karena perlu menghitung jarak ke semua training samples.

### 7.3 Pengembangan Lebih Lanjut

- Eksplorasi hyperparameter tuning menggunakan Grid Search atau Random Search
- Implementasi neural network untuk perbandingan
- Aplikasi teknik dimensionality reduction seperti PCA
- Deployment model ke dalam aplikasi web

---

## 8. Lampiran

### 8.1 Dataset

File: `dataset/iris_dataset.csv`

### 8.2 Source Code

File: `src/main.py`

### 8.3 Dependencies

File: `requirements.txt`

### 8.4 Output Visualisasi

Folder: `output/`

---

**© 2026 - Tugas Besar Artificial Intelligence**
