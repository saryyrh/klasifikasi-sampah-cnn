# Klasifikasi Citra Sampah Organik dan Anorganik Daur Ulang Menggunakan CNN

Proyek akhir mata kuliah **Pengenalan Pola** (Informatika — Universitas Jenderal Soedirman) yang mengimplementasikan arsitektur *Convolutional Neural Network* (CNN) untuk klasifikasi biner citra sampah ke dalam kelas **Organic (O)** dan **Recyclable (R)**.

## Ringkasan Hasil Eksperimen
* **Dataset:** [Waste Classification Data (Kaggle)](https://www.kaggle.com/datasets/techsash/waste-classification-data) — 25.077 citra RGB ($224 \times 224$ piksel)
* **Pembagian Data:** 20.307 Data Latih | 2.257 Data Validasi | 2.513 Data Uji
* **Arsitektur Model:** 3 Blok Konvolusi (`32`, `64`, `128` filter) + `MaxPooling2D`, `Dense(128)`, `Dropout(0.5)`, output `Sigmoid`
* **Test Accuracy:** **89,73%** (Macro F1-Score: **0,8937**)

## Struktur Repositori
* `preprocess.py` — Skrip otomatisasi pembersihan, konversi RGB, *resizing*, dan *stratified splitting* dataset.
* `Project_Akhir.ipynb` — Notebook Google Colab untuk akuisisi data dari Kaggle dan eksekusi pra-pemrosesan.
* `Training_CNN_Sampah.ipynb` — Notebook Google Colab untuk augmentasi data *on-the-fly*, pelatihan model CNN, visualisasi kurva, dan evaluasi *confusion matrix*.
* `requirements.txt` — Daftar dependensi pustaka Python yang diperlukan.

## Tautan Dataset Siap Pakai & Bobot Model Terbaik
Karena ukuran berkas melebihi batas unggahan GitHub, dataset hasil pra-pemrosesan (`data_siap.zip`) dan bobot model terbaik (`best_cnn_sampah.keras`) disimpan pada tautan berikut:
* **Google Drive (Dataset & Model):** `https://drive.google.com/drive/folders/1c25gNSXnsRe66dR_HU0EWmY1NJisfxI-?usp=sharing`

## Cara Menjalankan
1. Instal dependensi yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
