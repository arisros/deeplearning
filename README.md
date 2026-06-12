# UTS Deep Learning — Genap 2025/2026

**Nama:** Aris Kurniawan
**NIM:** 2311510438
**Universitas Budi Luhur**

Berisi penyelesaian 6 perintah UTS Deep Learning dalam satu notebook:
`uts_deep_learning.ipynb`.

## Daftar Perintah

| No | Perintah | Pendekatan |
|----|------|-----------|
| 1 | Forward & Backward Propagation — data batuan (Kelas I/II) | JST *from-scratch* (NumPy) |
| 2 | Forward & Backward Propagation — data ikan (3 jenis) | JST *from-scratch* (NumPy) + normalisasi |
| 3 | Operasi Array/Matriks (penjumlahan, perkalian, transpose) | NumPy |
| 4 | Regresi Linear — prediksi harga padi | scikit-learn |
| 5 | Neural Network (studi kasus no.2) | Keras / TensorFlow |
| 6 | *(arahan acuan — bukan program)* | semua materi dari *Deep Learning For Dummies* |

> **Catatan:** soal UTS terdiri dari 6 perintah. Perintah **1–5 adalah program** (dikerjakan di
> notebook); perintah **6 bukan program** — hanya arahan bahwa seluruh materi mengacu buku
> *Deep Learning For Dummies*.

> Perintah 1 menyertakan **validasi 1 iterasi manual** yang hasilnya cocok 100% dengan
> contoh perhitungan (`y=[0.721, 0.645]`, `E=0.322` → setelah backprop `E=0.238`).

## Cara Menjalankan

### Opsi A — Lokal (Jupyter)

Butuh **Python 3.11** (TensorFlow belum stabil di 3.13).

```bash
# 1. buat virtualenv & install dependency
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# 2. buka notebook
jupyter lab          # lalu buka uts_deep_learning.ipynb -> Run All
```

### Opsi B — Google Colab

1. Upload `uts_deep_learning.ipynb` ke [Google Colab](https://colab.research.google.com).
2. Menu **Runtime → Run all**. Semua library (NumPy, scikit-learn, TensorFlow) sudah tersedia
   di Colab, tidak perlu instalasi tambahan.

## Hasil Singkat

- Perintah 1 & 2: error JST menurun stabil, **akurasi 100%** pada data latih.
- Perintah 4: regresi linear **R² ≈ 0.99**, prediksi harga padi 2025–2027.
- Perintah 5: model Keras (`Dense 8 relu → Dense 3 softmax`) **akurasi 100%**.

## Dependensi

Lihat `requirements.txt` (numpy, pandas, scikit-learn, matplotlib, tensorflow, jupyterlab).
