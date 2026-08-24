#!/usr/bin/env python3
"""Builder master notebook UTS Deep Learning.

Menyusun `uts_deep_learning.ipynb` (semua perintah 1-6) dari sumber sel di bawah.
Dipakai ulang saat revisi: ubah sumber di sini lalu jalankan
    .venv/bin/python scripts/build_notebook.py
kemudian eksekusi dengan ./scripts/run.sh

Catatan: file ini adalah ARTIFACT DEVELOPMENT (tidak ikut dikumpulkan).
"""
import nbformat as nbf
import pathlib

# Data harga beras asli (WFP/HDX) dibaca saat build & ditanam sebagai fallback di notebook.
CSV_BERAS_TEXT = (pathlib.Path(__file__).resolve().parent.parent / "data" / "harga_beras.csv").read_text().strip()

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ===================================================================== HEADER
md(r"""
# UTS Deep Learning — Genap 2025/2026

**Nama:** Aris Kurniawan &nbsp;&nbsp;|&nbsp;&nbsp; **NIM:** 2311510438
&nbsp;&nbsp;|&nbsp;&nbsp; **Universitas Budi Luhur**

Soal UTS terdiri dari **6 perintah**. Perintah **1–5 adalah program** yang dibuat di notebook
ini; perintah **6 bukan program** — melainkan **arahan acuan** (seluruh materi mengacu buku
*Deep Learning For Dummies*). Notebook dibuat agar bisa dijalankan **lokal** (Jupyter) maupun
di **Google Colab** (tinggal upload & Run All).

| No | Perintah | Pendekatan |
|----|------|-----------|
| 1 | Forward & Backward Propagation (data batuan) | Jaringan Syaraf Tiruan **from-scratch** (NumPy) |
| 2 | Forward & Backward Propagation (data ikan) | JST **from-scratch** (NumPy) + normalisasi |
| 3 | Operasi Array / Matriks | NumPy |
| 4 | Regresi Linear (prediksi harga beras, **data asli WFP**) | scikit-learn |
| 5 | Neural Network (MLP, studi kasus no.2) | **from-scratch** (NumPy, 2→6→3 sigmoid, gaya Bab 8) |
| 6 | *(arahan acuan — bukan program)* | semua materi dari *Deep Learning For Dummies* |

> **Konsep inti (perintah 1 & 2):** *"Hasil Backward Propagation dipakai kembali pada
> Forward Propagation"* — artinya bobot yang sudah diperbaiki oleh backprop
> (`w_baru = w_lama − η·∂E/∂w`) langsung dipakai untuk forward pass iterasi
> berikutnya. Pengulangan inilah yang disebut **proses training (epoch)**.
""")

code(r"""
# Import library umum & konfigurasi tampilan
import numpy as np
import matplotlib.pyplot as plt   # backend inline (Jupyter/Colab) -> plot tampil & tersimpan
import os

np.random.seed(42)             # supaya hasil random reproducible
os.makedirs("outputs", exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
print("NumPy", np.__version__, "siap.")
""")

# ============================================================ PERINTAH 1 - markdown
md(r"""
---
## Perintah 1 — Forward & Backward Propagation (Data Batuan)

Kita memprediksi sebuah batu berkarakteristik **panjang 1 cm, lebar 2 cm, berat 0.5 kg**:
termasuk **Batu Biasa (Kelas I)** atau **Batu Spesial (Kelas II)**.

**Arsitektur JST (sesuai contoh):** 1 layer, **3 input → 2 output**, aktivasi **sigmoid**,
loss **Mean Squared Error (MSE)**, optimasi **gradient descent** dengan learning rate
$\eta = 0.5$, dan label **one-hot encoding** (Kelas I → `[1,0]`, Kelas II → `[0,1]`).

**Rumus:**

- Forward: $z_j = \sum_i w_{ij}x_i + b_j$ , lalu $y_j = \sigma(z_j) = \dfrac{1}{1+e^{-z_j}}$
- Error: $E = \tfrac{1}{2}\sum_j (t_j - y_j)^2$
- Backward (chain rule): $\dfrac{\partial E}{\partial w_{ij}} = -(t_j - y_j)\cdot y_j(1-y_j)\cdot x_i$
- Update: $w_{ij}^{baru} = w_{ij}^{lama} - \eta\,\dfrac{\partial E}{\partial w_{ij}}$

| | Panjang | Lebar | Berat | Kelas |
|--|--|--|--|--|
| batu #1 | 1 | 2 | 0.5 | I |
| batu #2 | 1 | 1 | 1 | II |
| batu #3 | 1 | 1 | 0.75 | I |
| #4 | 2 | 2 | 3 | II |
""")

code(r'''
# ---- Fungsi dasar JST (dipakai juga di Perintah 2) ----
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def forward(X, W, b):
    """Forward propagation. X:(n,in) W:(in,out) b:(out,) -> y:(n,out)."""
    z = X @ W + b
    return sigmoid(z), z

def mse(T, Y):
    """E = 1/2 * sum( (t-y)^2 ) dirata-rata per sampel."""
    return 0.5 * np.sum((T - Y) ** 2, axis=1).mean()
''')

# ---- Perintah 1: replikasi manual 1 iterasi (validasi terhadap contoh) ----
md(r"""
### 1a. Replikasi perhitungan manual 1 iterasi (validasi rumus)

Memakai **bobot awal contoh** untuk 1 data *Batu Spesial* `X=[1, 2, 0.5]`, target `[0,1]`.
Hasilnya kita cocokkan dengan tutorial untuk membuktikan implementasi sudah benar.

> *Catatan:* pada tutorial tertulis $\partial E/\partial w_{11}=0.1587$, namun itu **salah ketik** —
> nilai yang benar **0.1450** (terbukti dari bobot akhir tutorial sendiri:
> $0.2 - 0.5(0.1450) = 0.1275$). Kode di bawah menghitung nilai presisi yang benar.
""")

code(r'''
# Bobot & bias awal PERSIS seperti contoh tutorial
W1 = np.array([[0.2, 0.3],
               [0.3, 0.1],
               [0.3, 0.2]])
b1 = np.array([0.0, 0.0])

x  = np.array([[1.0, 2.0, 0.5]])   # 1 sampel Batu Spesial
t  = np.array([[0.0, 1.0]])        # one-hot Kelas II

# --- Forward ---
y, z = forward(x, W1, b1)
E = mse(t, y)
print("z   =", z.ravel())
print("y   =", y.ravel(), "  (contoh: y1=0.721, y2=0.645)")
print("E   =", round(E, 4), "  (contoh: 0.322)")

# --- Backward (gradient descent, eta=0.5) ---
eta = 0.5
delta = -(t - y) * y * (1 - y)        # dE/dz  -> (1,2)
gradW = x.T @ delta                   # dE/dW  -> (3,2)
gradb = delta.sum(axis=0)             # dE/db  -> (2,)

print("\ndE/dw11 =", round(gradW[0, 0], 4), " (nilai benar 0.1450, bukan 0.1587)")

W1_new = W1 - eta * gradW
b1_new = b1 - eta * gradb
print("\nBobot setelah 1x backprop:\n", W1_new)
print("Bias  setelah 1x backprop:", b1_new)

# --- Forward lagi memakai bobot baru (inilah 'hasil backprop dipakai di forward') ---
y2, _ = forward(x, W1_new, b1_new)
E2 = mse(t, y2)
print("\nForward ulang -> y =", y2.ravel(), " (contoh: 0.6217, 0.7014)")
print("Error baru E =", round(E2, 4), " (contoh: 0.2378) -> MENURUN, backprop berhasil ✅")

# Validasi otomatis terhadap angka contoh
assert np.allclose(y.ravel(),  [0.7211, 0.6457], atol=1e-3)
assert np.allclose(E,          0.3228,           atol=1e-3)
assert np.allclose(E2,         0.2379,           atol=1e-3)
print("\n[OK] Semua angka cocok dengan contoh tutorial.")
''')

# ---- Perintah 1: training penuh ----
md(r"""
### 1b. Training pada seluruh dataset batuan

Sekarang kita latih JST pada **4 data** selama banyak epoch. Tiap epoch: forward → hitung
error → backward (update bobot) → ulangi. Error harus **menurun** dan akurasi naik.
""")

code(r'''
# Dataset batuan: [panjang, lebar, berat], label 0=Kelas I, 1=Kelas II
X_batu = np.array([[1, 2, 0.5],
                   [1, 1, 1.0],
                   [1, 1, 0.75],
                   [2, 2, 3.0]], dtype=float)
y_batu = np.array([0, 1, 0, 1])                 # I, II, I, II
T_batu = np.eye(2)[y_batu]                       # one-hot (4,2)

def train_jst(X, T, n_in, n_out, eta=0.5, epochs=3000, seed=42):
    """Latih JST 1-layer (sigmoid + MSE + gradient descent). Return W,b,riwayat error."""
    rng = np.random.default_rng(seed)
    W = rng.uniform(-0.5, 0.5, size=(n_in, n_out))
    b = np.zeros(n_out)
    hist = []
    for _ in range(epochs):
        Y, _ = forward(X, W, b)
        hist.append(mse(T, Y))
        delta = -(T - Y) * Y * (1 - Y)
        W -= eta * (X.T @ delta)
        b -= eta * delta.sum(axis=0)
    return W, b, hist

W_b, b_b, hist_b = train_jst(X_batu, T_batu, 3, 2, eta=0.5, epochs=3000)

Y_pred, _ = forward(X_batu, W_b, b_b)
pred = Y_pred.argmax(axis=1)
akurasi = (pred == y_batu).mean()
label = {0: "Kelas I", 1: "Kelas II"}

print("Error awal :", round(hist_b[0], 4))
print("Error akhir:", round(hist_b[-1], 4))
print("\nPrediksi akhir:")
for i in range(len(X_batu)):
    print(f"  batu#{i+1} {X_batu[i]} -> {label[pred[i]]:9s} "
          f"(target {label[y_batu[i]]})  prob={Y_pred[i]}")
print("\nAkurasi:", f"{akurasi*100:.0f}%")
''')

code(r'''
# Grafik penurunan error (disimpan untuk slide)
plt.figure(figsize=(7, 4))
plt.plot(hist_b, color="#2563eb")
plt.title("Perintah 1 — Penurunan Error JST (Data Batuan)")
plt.xlabel("Epoch"); plt.ylabel("Error (MSE)")
plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/soal1_error.png", dpi=120)
plt.show()
print("Tersimpan: outputs/soal1_error.png")
''')

# ============================================================ PERINTAH 2 - markdown
md(r"""
---
## Perintah 2 — Forward & Backward Propagation (Data Ikan)

Memprediksi **jenis ikan (1, 2, atau 3)** dari **panjang (cm)** dan **berat (kg)**.

**Arsitektur:** 1 layer, **2 input → 3 output**, sigmoid + MSE + gradient descent, one-hot 3 kelas.

> **Kenapa perlu normalisasi?** Panjang (~44–67) jauh lebih besar dari berat (~1.5–3.2).
> Tanpa penskalaan, nilai $z$ menjadi sangat besar sehingga sigmoid **jenuh** (gradien ≈ 0)
> dan model gagal belajar. Maka fitur **distandardisasi** (z-score) lebih dulu.

| | Panjang | Berat | Jenis |
|--|--|--|--|
| Ikan #1 | 67.5 | 3.2 | 1 |
| Ikan #2 | 44.2 | 1.5 | 2 |
| Ikan #3 | 65 | 3 | 1 |
| Ikan #4 | 57 | 2.5 | 3 |
""")

code(r'''
# Dataset ikan: [panjang, berat], label 0,1,2 (jenis 1,2,3)
X_ikan_raw = np.array([[67.5, 3.2],
                       [44.2, 1.5],
                       [65.0, 3.0],
                       [57.0, 2.5]], dtype=float)
y_ikan = np.array([0, 1, 0, 2])                  # jenis 1,2,1,3
T_ikan = np.eye(3)[y_ikan]                        # one-hot (4,3)

# Standardisasi fitur (z-score): (x - mean) / std
mu, sd = X_ikan_raw.mean(axis=0), X_ikan_raw.std(axis=0)
X_ikan = (X_ikan_raw - mu) / sd
print("Fitur setelah normalisasi:\n", X_ikan)

# Latih JST 2->3 memakai fungsi yang sama dari Perintah 1
W_i, b_i, hist_i = train_jst(X_ikan, T_ikan, 2, 3, eta=0.5, epochs=5000)

Y_i, _ = forward(X_ikan, W_i, b_i)
pred_i = Y_i.argmax(axis=1)
print("\nError awal :", round(hist_i[0], 4), "| Error akhir:", round(hist_i[-1], 4))
print("\nPrediksi akhir:")
for k in range(len(X_ikan_raw)):
    print(f"  Ikan#{k+1} {X_ikan_raw[k]} -> jenis {pred_i[k]+1} "
          f"(target jenis {y_ikan[k]+1})  prob={Y_i[k]}")
print("\nAkurasi:", f"{(pred_i == y_ikan).mean()*100:.0f}%")
''')

code(r'''
plt.figure(figsize=(7, 4))
plt.plot(hist_i, color="#16a34a")
plt.title("Perintah 2 — Penurunan Error JST (Data Ikan)")
plt.xlabel("Epoch"); plt.ylabel("Error (MSE)")
plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/soal2_error.png", dpi=120)
plt.show()
print("Tersimpan: outputs/soal2_error.png")
''')

# ============================================================ PERINTAH 3
md(r"""
---
## Perintah 3 — Operasi Array / Vektor (Matriks) dengan NumPy

Tiga operasi sesuai perintah (angka bebas berkreasi):
1. Penjumlahan **Matriks 2×2**
2. Perkalian **Matriks 2×3** dengan **Matriks 3×2**
3. **Transpose** Matriks 2×2 dikalikan dengan **Transpose** Matriks 2×3
""")

code(r'''
# 1) Penjumlahan dua matriks 2x2
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])
print("1) Penjumlahan Matriks 2x2")
print("A + B =\n", A + B)

# 2) Perkalian Matriks 2x3 @ 3x2  -> hasil 2x2
C = np.array([[1, 2, 3],
              [4, 5, 6]])         # 2x3
D = np.array([[7,  8],
              [9, 10],
              [11, 12]])          # 3x2
print("\n2) Perkalian Matriks 2x3 @ 3x2 ->", (C @ D).shape)
print("C @ D =\n", C @ D)
''')

md(r"""
**Perintah 3.3 — catatan dimensi.** Diminta `(2×2)ᵀ × (2×3)ᵀ`. Transpose membuat ukuran:
`Aᵀ` → **2×2**, `Cᵀ` → **3×2**. Perkalian `Aᵀ @ Cᵀ` = `(2×2)@(3×2)` **tidak valid**
(kolom 2 ≠ baris 3). Agar valid, urutan harus dibalik sesuai aturan
$(MN)^\mathsf{T} = N^\mathsf{T}M^\mathsf{T}$. Di bawah ditampilkan kedua transpose
lalu hasil perkalian yang **dimensinya cocok**.
""")

code(r'''
# 3) Transpose dan perkaliannya
At = A.T          # 2x2
Ct = C.T          # 3x2
print("Transpose A (2x2):\n", At)
print("Transpose C (3x2):\n", Ct)

# Aᵀ @ Cᵀ = (2x2)@(3x2) -> TIDAK valid. Urutan valid: Cᵀ @ Aᵀ = (3x2)@(2x2) -> 3x2
print("\nCᵀ @ Aᵀ ->", (Ct @ At).shape, "\n", Ct @ At)
# Bukti identitas (C @ A)ᵀ == Aᵀ @ Cᵀ ... cek dengan matriks 2x2 A & 2x3->gunakan pasangan valid:
print("\nVerifikasi (A @ C)ᵀ == Cᵀ @ Aᵀ :",
      np.array_equal((A @ C).T, C.T @ A.T))
''')

# ============================================================ PERINTAH 4
md(r"""
---
## Perintah 4 — Regresi Linear: Prediksi Harga Beras (scikit-learn)

Studi kasus *Chapter 6*. **Data asli (bukan karangan):** rata-rata nasional
**harga eceran beras kualitas medium per bulan**, **Januari 2022 – Januari 2026** (Rp/kg),
bersumber dari **WFP Food Prices** via **Humanitarian Data Exchange (HDX)** — hasil agregasi
ratusan pasar di Indonesia. Diterapkan **Regresi Linear** (library **Sklearn**) untuk
memodelkan tren dan memprediksi harga **beberapa bulan ke depan**.

**Formula Regresi Linear (Least Squares):** model garis lurus

$$\hat{y} = a\,x + b$$

dengan koefisien dihitung dari rumus *ordinary least squares*:

$$a = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}, \qquad b = \bar{y} - a\,\bar{x}$$

dan kualitas kecocokan diukur dengan koefisien determinasi:

$$R^2 = 1 - \frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y}_i)^2}$$

> Di bawah, perhitungan **dibreakdown langkah demi langkah tanpa library regresi**: hitung
> rata-rata → tabel tiap suku `(xᵢ−x̄)(yᵢ−ȳ)` & `(xᵢ−x̄)²` → jumlahkan → **substitusikan angka**
> ke rumus `a` & `b` → `R²` → prediksi. `sklearn.LinearRegression` hanya dipakai di akhir sebagai
> **verifikasi** (`assert` hasil manual == library), sesuai perintah soal. `x`=indeks bulan, `y`=harga.
>
> **Sumber CSV:** `data/harga_beras.csv` — diolah dari
> [WFP / HDX](https://data.humdata.org/dataset/wfp-food-prices-for-indonesia)
> (commodity *Rice, medium quality*, pricetype *Retail*, currency *IDR*).
""")

code(('''
import pandas as pd, io
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Data harga beras ASLI (WFP/HDX). Baca CSV lokal; jika file tidak ada (mis. di Google Colab
# tanpa meng-upload folder data/), otomatis pakai salinan tertanam agar notebook tetap jalan.
CSV_BERAS = """__CSV_BERAS__"""
try:
    beras = pd.read_csv("data/harga_beras.csv")
    sumber = "data/harga_beras.csv (lokal)"
except FileNotFoundError:
    beras = pd.read_csv(io.StringIO(CSV_BERAS))
    sumber = "data tertanam (fallback)"

beras["tanggal"] = pd.to_datetime(beras["tanggal"])
beras = beras.sort_values("tanggal").reset_index(drop=True)
beras["bulan_ke"] = np.arange(len(beras))      # fitur waktu numerik: 0,1,2,...
print("Sumber:", sumber, "| jumlah bulan:", len(beras))
print(beras[["tanggal", "harga_idr_per_kg"]].head(3).to_string(index=False))

x = beras["bulan_ke"].values.astype(float)   # fitur: indeks bulan 0,1,2,...
y = beras["harga_idr_per_kg"].values.astype(float)

# ===================================================================
# BREAKDOWN MANUAL (tanpa library regresi) — perlihatkan rumus bekerja
# ===================================================================
n = len(x)
x_mean, y_mean = x.mean(), y.mean()
dx, dy = x - x_mean, y - y_mean          # simpangan tiap titik dari rata-rata
prod, dx2 = dx * dy, dx ** 2

print(f"Jumlah data n      = {n}")
print(f"rata-rata x (bulan)= {x_mean:.2f}")
print(f"rata-rata y (harga)= {y_mean:,.2f}\\n")

# Tabel rincian tiap suku rumus (tampilkan 5 baris pertama)
rincian = pd.DataFrame({
    "x": x.astype(int), "y": y.astype(int),
    "x-mx": dx.round(1), "y-my": dy.round(0),
    "(x-mx)(y-my)": prod.round(0), "(x-mx)^2": dx2.round(1),
})
print("Rincian per bulan (5 baris pertama dari", n, "baris):")
print(rincian.head(5).to_string(index=False))
print(f"  ... (lanjut sampai bulan ke-{n-1})\\n")

# Jumlahkan kolom -> pembilang & penyebut rumus
S_prod, S_dx2 = prod.sum(), dx2.sum()
print(f"Sigma (x-mx)(y-my) = {S_prod:,.2f}   <- pembilang")
print(f"Sigma (x-mx)^2     = {S_dx2:,.2f}   <- penyebut\\n")

# Masukkan ANGKA ke rumus least squares
a = S_prod / S_dx2
b = y_mean - a * x_mean
print("Substitusi ke rumus:")
print(f"  a = Sigma(x-mx)(y-my) / Sigma(x-mx)^2 = {S_prod:,.2f} / {S_dx2:,.2f} = {a:.4f}")
print(f"  b = y_mean - a*x_mean = {y_mean:,.2f} - ({a:.4f})({x_mean:.2f}) = {b:.4f}\\n")
print(f">>> PERSAMAAN REGRESI:  harga = {a:.2f} * bulan + {b:.2f}\\n")

# R^2 dirinci
y_hat = a * x + b
ss_res, ss_tot = np.sum((y - y_hat) ** 2), np.sum((y - y_mean) ** 2)
r2_manual = 1 - ss_res / ss_tot
print(f"SS_res = Sigma(y-yhat)^2 = {ss_res:,.0f}")
print(f"SS_tot = Sigma(y-ymean)^2 = {ss_tot:,.0f}")
print(f"R^2 = 1 - SS_res/SS_tot = 1 - {ss_res:,.0f}/{ss_tot:,.0f} = {r2_manual:.4f}\\n")

# Prediksi: substitusi nilai bulan ke persamaan (lihat angkanya)
last = int(x[-1])
future_idx = np.arange(last + 1, last + 7)
future_date = pd.date_range(beras["tanggal"].iloc[-1], periods=7, freq="MS")[1:]
print("Prediksi 6 bulan ke depan (substitusi ke persamaan):")
for d, xi in zip(future_date, future_idx):
    print(f"  {d.strftime('%b %Y')} (x={xi}): harga = {a:.2f}*{xi} + {b:.2f} = Rp {a*xi+b:,.0f}/kg")

# ===================================================================
# VERIFIKASI dengan sklearn (soal: 'diterapkan dengan library Sklearn')
# ===================================================================
model = LinearRegression().fit(x.reshape(-1, 1), y)
assert np.allclose([a, b], [model.coef_[0], model.intercept_])
print(f"\\n[Verifikasi sklearn] coef_={model.coef_[0]:.4f}, intercept_={model.intercept_:.4f}, "
      f"R^2={r2_score(y, model.predict(x.reshape(-1,1))):.4f}  ->  COCOK dengan hitungan manual ✅")
''').replace("__CSV_BERAS__", CSV_BERAS_TEXT))

code(r'''
plt.figure(figsize=(8, 4))
plt.scatter(beras["tanggal"], y, s=20, color="#dc2626", label="Harga aktual (WFP)")
plt.plot(beras["tanggal"], a * x + b, color="#2563eb",
         label=f"Garis regresi: y = {a:.1f}x + {b:.0f}")
plt.scatter(future_date, a * future_idx + b,
            color="#16a34a", marker="*", s=180, label="Prediksi 6 bulan", zorder=5)
plt.title("Perintah 4 — Regresi Linear Harga Beras (data WFP, 2022–2026)")
plt.xlabel("Bulan"); plt.ylabel("Harga (Rp/kg)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/soal4_regresi.png", dpi=120)
plt.show()
print("Tersimpan: outputs/soal4_regresi.png")
''')

# ============================================================ PERINTAH 5
md(r"""
---
## Perintah 5 — Neural Network *from Scratch* (Chapter 7–8)

Mengikuti pendekatan **"Neural Network from scratch"** (Chapter 8 buku *Deep Learning For
Dummies*; notebook resmi penulis `DL4D_08_NN_From_Scratch.ipynb`): jaringan dilatih **manual
dengan NumPy**, tersusun atas fungsi `feed_forward` → `backpropagation` → `update_weights`,
**tanpa TensorFlow/Keras**.

Studi kasus **no.2 (jenis ikan)**. Karena ada **2 fitur** & **3 kelas** → arsitektur
**2 → 6 → 3**, dengan **sigmoid di kedua layer** (output = 3 neuron sigmoid + label *one-hot*,
prediksi diambil dari `argmax`). Beda dari Perintah 1 & 2 (perceptron 1 layer): adanya
**hidden layer** membuat model bisa menangkap pola **non-linear**.

**Rumus inti** (sama seperti Perintah 1/2, tetapi dirambatkan **2 lapis**):

- output : $e_2 = T - \hat{y}$ , $\;\delta_2 = e_2 \cdot \sigma'(\hat{y})$
- hidden : $\delta_1 = (\delta_2 \cdot W_2^{\mathsf T}) \cdot \sigma'(a_1)$
- update : $W \mathrel{+}= \alpha \cdot (\text{input}^{\mathsf T} \cdot \delta)$ , dengan $\alpha = 0.05$
""")

code(r'''
# Neural Network FROM SCRATCH (NumPy), gaya Bab 8 — tanpa TensorFlow/Keras.
def sigmoid_prime(s):                 # turunan sigmoid; s = sigmoid(z)
    return s * (1 - s)

def create_architecture(n_in, n_hidden, n_out, seed=42):
    np.random.seed(seed)
    # inisialisasi bobot ~ randn / sqrt(fan_in); tanpa bias (mengikuti referensi)
    W1 = np.random.randn(n_in, n_hidden)  / np.sqrt(n_in)
    W2 = np.random.randn(n_hidden, n_out) / np.sqrt(n_hidden)
    return [W1, W2]

def feed_forward(X, weights):
    a1 = sigmoid(X  @ weights[0])     # hidden layer
    a2 = sigmoid(a1 @ weights[1])     # output layer
    return a1, a2

def backpropagation(a1, a2, weights, T):
    e2 = T - a2                       # error output
    d2 = e2 * sigmoid_prime(a2)       # delta output
    e1 = d2 @ weights[1].T            # error hidden
    d1 = e1 * sigmoid_prime(a1)       # delta hidden
    return e2, d1, d2

def update_weights(X, a1, d1, d2, weights, alpha):
    weights[1] = weights[1] + alpha * (a1.T @ d2)
    weights[0] = weights[0] + alpha * (X.T  @ d1)
    return weights

# Data ikan ternormalisasi (dari Perintah 2) + target one-hot 3 kelas
T_oh = np.eye(3)[y_ikan]
weights = create_architecture(n_in=2, n_hidden=6, n_out=3, seed=42)

alpha, epochs, hist = 0.05, 30000, []
for j in range(epochs + 1):
    a1, a2 = feed_forward(X_ikan, weights)
    e2, d1, d2 = backpropagation(a1, a2, weights, T_oh)
    weights = update_weights(X_ikan, a1, d1, d2, weights, alpha)
    hist.append(np.mean(np.abs(e2)))             # rata-rata |error| utk grafik
    if j % 5000 == 0:
        print(f"Epoch {j:5d} -> rata-rata |error|: {hist[-1]:.4f}")

# Prediksi: ambil kelas dengan output sigmoid tertinggi (argmax)
_, out = feed_forward(X_ikan, weights)
pred = out.argmax(axis=1)
print("\nArsitektur: 2 -> 6 -> 3 (sigmoid kedua layer) | alpha =", alpha)
print("Prediksi akhir:")
for k in range(len(X_ikan_raw)):
    print(f"  Ikan#{k+1} {X_ikan_raw[k]} -> jenis {pred[k]+1} (target jenis {y_ikan[k]+1})")
print("Akurasi:", f"{(pred == y_ikan).mean()*100:.0f}%")
''')

code(r'''
plt.figure(figsize=(7, 4))
plt.plot(hist, color="#7c3aed")
plt.title("Perintah 5 — Rata-rata Error MLP from Scratch (Data Ikan)")
plt.xlabel("Epoch"); plt.ylabel("Rata-rata |error|")
plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/soal5_training.png", dpi=120)
plt.show()
print("Tersimpan: outputs/soal5_training.png")
''')

# ============================================================ PERINTAH 6
md(r"""
---
## Perintah 6 — Acuan *(arahan, bukan program)*

Perintah ke-6 berbunyi: *"Keseluruhan Chapter mengacu dari Buku Deep Learning For Dummies"* —
ini **bukan program** yang dikerjakan, melainkan **arahan** bahwa seluruh materi perintah 1–5
bersumber dari buku tersebut. Pemetaannya:

| Perintah | Konsep | Acuan |
|------|--------|-------|
| 1 & 2 | Forward & Backward Propagation, JST | Pertemuan 3, 5, 6 |
| 3 | Array/Vektor & operasi matriks | Dasar aljabar linear |
| 4 | Regresi Linear (Sklearn) | Chapter 6 |
| 5 | Neural Network *from scratch* (MLP, NumPy) | Chapter 7–8 |

**Referensi tambahan:**
- Contoh perhitungan backpropagation — structilmy.com
- *Deep Learning For Dummies* — kode penulis: `DL4D_08_NN_From_Scratch.ipynb`
  (github.com/lmassaron/dl4dummies) → NN dari nol, dasar Perintah 5
- e-Learning Budi Luhur (materi pertemuan 3, 5, 6)

---
*Selesai — Aris Kurniawan / 2311510438.*
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

with open("uts_deep_learning.ipynb", "w") as f:
    nbf.write(nb, f)

print(f"OK -> uts_deep_learning.ipynb ({len(cells)} sel)")
