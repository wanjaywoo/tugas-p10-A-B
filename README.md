# Tugas Pertemuan 10 - Bagian B: Fraud Detection (Backpropagation)

- **Nama:** Rizwan Defriansyah
- **NIM:** 251552010002
- **Mata Kuliah:** MITI.302 Machine Learning TI-25

## Konfigurasi Parameter (Lembar Parameter Halaman 3)
| Parameter | Nilai |
|---|---|
| Hidden layer (neuron per layer) | `32-16-8` |
| Aktivasi hidden layer | `sigmoid` |
| Aktivasi output | `sigmoid` |
| Learning rate (eta) | `0.08` |
| Momentum (beta) | `0.8` |
| Inisialisasi bobot | Xavier/Glorot Uniform |
| Optimizer | SGD + Momentum (`v <- beta * v + g`, `theta <- theta - eta * v`) |
| Pembagian data (seed 42) | Stratified 70% latih (7.000), 15% validasi (1.500), 15% uji (1.500) |
| Penanganan data tidak seimbang | Weighted Binary Cross-Entropy (`pos_weight=18.1257`) |
| Uji Gradient Checking | Selisih relatif `4.073e-10` (**LULUS**, syarat `< 1e-5`) |

## Cara Menjalankan (Satu Perintah)
Pastikan file dataset `transaksi_fraud(1).csv` berada di folder yang sama (dataset tidak perlu di-commit ke GitHub).
```bash
pip install -r requirements.txt && python fraud_detection_bp.py
```

## Tabel Hasil Evaluasi (Data Uji: 1.500 Transaksi)
| Model | Epoch Berjalan | Threshold (Val F1) | Precision | Recall | F1-Score | PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dengan Momentum (beta=0.8)** | 16 | 0.94 | **0.6711** | **0.6538** | **0.6623** | 0.7018 | `[[1397, 25], [27, 51]]` |
| Tanpa Momentum (beta=0.0) | 19 | 0.95 | 0.6667 | 0.5641 | 0.6111 | 0.7046 | `[[1400, 22], [34, 44]]` |

## Grafik Hasil
### 1. Perbandingan Loss Latih & Validasi
![Perbandingan Loss](hasil/loss_perbandingan.png)

### 2. Confusion Matrix Data Uji (beta=0.8)
![Confusion Matrix](hasil/confusion_matrix.png)

### 3. Precision-Recall Curve Data Uji
![PR Curve](hasil/pr_curve.png)

## Analisis Hasil
### 1. Pengaruh Momentum (beta=0.8 vs beta=0.0)
Penambahan momentum (beta = 0.8) mempercepat konvergensi secara signifikan dibandingkan SGD tanpa momentum (beta = 0.0). Pada epoch ke-1, loss latih model dengan momentum sudah turun ke `0.62944`, sedangkan model tanpa momentum masih di `1.30027`. Early stopping pada model dengan momentum tercapai lebih cepat (epoch `16`) dibandingkan tanpa momentum (epoch `19`). Dari sisi performa klasifikasi pada data uji dengan ambang keputusan yang dipilih dari data validasi, model dengan momentum memperoleh **F1-Score lebih tinggi (`0.6623` vs `0.6111`)** dan **Recall lebih baik (`0.6538` vs `0.5641`)** meskipun PR-AUC keduanya relatif sebanding (`0.7018` vs `0.7046`).

### 2. Pengaruh Arsitektur (`32-16-8`) dan Aktivasi (`sigmoid`)
Arsitektur tiga hidden layer (`32-16-8`) memberikan kapasitas representasi non-linear yang cukup untuk memisahkan pola transaksi fraud dari transaksi normal. Penggunaan inisialisasi **Xavier/Glorot** menjaga varians sinyal di awal pelatihan sehingga turunan `sigmoid` tidak langsung jenuh (*saturate*). Namun, karena `sigmoid` memiliki turunan maksimum `0.25`, jaringan yang agak dalam (`3` hidden layer) tetap rentan mengalami peluruhan gradien apabila dilatih tanpa momentum atau learning rate yang memadai. Kombinasi `eta = 0.08` dan `beta = 0.8` berhasil menjaga pembaruan bobot tetap efektif hingga mencapai loss validasi terbaik.

### 3. Analisis Kesalahan Model (Contoh *False Negative*)
Pada data uji, terdapat `27` transaksi fraud yang diprediksi sebagai transaksi sah (*false negative*). Berikut 5 contoh transaksi *false negative* beserta probabilitas prediksi model:

| `transaction_id` | `amount_idr` | `hour` | `merchant_category` | `channel` | `distance_from_home_km` | `is_foreign` | `failed_pin_24h` | `pred_prob` |
|---|---:|---:|---|---|---:|---:|---:|---:|
| TX002141 | 432,100 | 1 | online_gaming | online | 2.2 | 0 | 0 | 0.7099 |
| TX006809 | 1,009,400 | 16 | fuel | online | 522.1 | 1 | 0 | 0.9233 |
| TX000581 | 343,000 | 14 | fuel | online | 5.1 | 0 | 0 | 0.8070 |
| TX006507 | 244,200 | 3 | electronics | pos | 9.1 | 0 | 0 | 0.3841 |
| TX003446 | 1,236,800 | 17 | travel | pos | 0.9 | 0 | 0 | 0.9335 |

Kesalahan *false negative* umumnya terjadi pada transaksi fraud yang karakteristiknya menyerupai transaksi normal (misalnya `is_foreign=0`, `failed_pin_24h=0`, atau jarak dari rumah yang relatif dekat/sedang) sehingga sinyal risikonya tidak cukup kuat untuk melewati threshold optimal dari data validasi (`0.94`).
