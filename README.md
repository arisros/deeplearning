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
| 4 | Regresi Linear — prediksi harga beras (**data asli WFP/HDX**) | scikit-learn |
| 5 | Neural Network — MLP (studi kasus no.2) | **from-scratch** (NumPy, 2→6→3, sigmoid, gaya Bab 8) |
| 6 | *(arahan acuan — bukan program)* | semua materi dari *Deep Learning For Dummies* |

> **Catatan:** soal UTS terdiri dari 6 perintah. Perintah **1–5 adalah program** (dikerjakan di
> notebook); perintah **6 bukan program** — hanya arahan bahwa seluruh materi mengacu buku
> *Deep Learning For Dummies*.

> Perintah 1 menyertakan **validasi 1 iterasi manual** yang hasilnya cocok 100% dengan
> contoh perhitungan (`y=[0.721, 0.645]`, `E=0.322` → setelah backprop `E=0.238`).

## Cara Menjalankan

### Opsi A — Lokal (Jupyter)

Butuh **Python 3.10+** (tanpa TensorFlow — semua NN ditulis manual dengan NumPy).

```bash
# 1. buat virtualenv & install dependency
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# 2. buka notebook (jalankan dari folder proyek agar data/harga_beras.csv terbaca)
jupyter lab          # lalu buka uts_deep_learning.ipynb -> Run All
```

### Opsi B — Google Colab

1. Upload `uts_deep_learning.ipynb` ke [Google Colab](https://colab.research.google.com).
2. Menu **Runtime → Run all**. Library (NumPy, scikit-learn, pandas, matplotlib) sudah tersedia
   di Colab. Data harga beras otomatis dipakai dari salinan **tertanam** di notebook bila
   `data/harga_beras.csv` tidak ikut di-upload.

## Data

`data/harga_beras.csv` — **data harga beras asli**, rata-rata nasional harga eceran beras
kualitas medium per bulan (Jan 2022 – Jan 2026, Rp/kg). Diolah dari **WFP Food Prices** via
**Humanitarian Data Exchange (HDX)**:
<https://data.humdata.org/dataset/wfp-food-prices-for-indonesia>
(commodity *Rice, medium quality*; pricetype *Retail*; currency *IDR*; agregasi ratusan pasar).
Notebook membaca CSV ini; jika tidak ada (mis. Colab), otomatis pakai salinan tertanam.

## Hasil Singkat

- Perintah 1 & 2: error JST menurun stabil, **akurasi 100%** pada data latih.
- Perintah 4: regresi linear pada **data beras asli** → **rumus least-squares ditampilkan &
  dihitung manual** (`harga = 108.78·bulan + 11339.98`), dibuktikan **sama dengan sklearn**;
  **R² ≈ 0.94**, prediksi 6 bulan ke depan (s.d. Jul 2026).
- Perintah 5: **MLP from-scratch** (NumPy) `2 → 6 → 3`, **sigmoid kedua layer**, backprop manual
  2 lapis (gaya `feed_forward`/`backpropagation`/`update_weights`, α=0.05), **akurasi 100%** —
  tanpa TensorFlow/Keras (sesuai Chapter 7–8 yang membangun NN dari nol).

## Dependensi

Lihat `requirements.txt` (numpy, pandas, scikit-learn, matplotlib, jupyterlab). **Tanpa TensorFlow.**
