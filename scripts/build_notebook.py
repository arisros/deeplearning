#!/usr/bin/env python3
"""Builder master notebook UTS Deep Learning.

Menyusun `uts_deep_learning.ipynb` (semua perintah 1-6) dari sumber sel di bawah.
Dipakai ulang saat revisi: ubah sumber di sini lalu jalankan
    .venv/bin/python scripts/build_notebook.py
kemudian eksekusi dengan ./scripts/run.sh

Catatan: file ini adalah ARTIFACT DEVELOPMENT (tidak ikut dikumpulkan).
"""
import nbformat as nbf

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
| 4 | Regresi Linear (prediksi harga padi) | scikit-learn |
| 5 | Neural Network (studi kasus no.2) | **Keras / TensorFlow** |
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
## Perintah 4 — Regresi Linear: Prediksi Harga Padi (scikit-learn)

Studi kasus *Chapter 6*: memprediksi **harga padi (gabah) per kg** tahun mendatang dari
data historis. Dataset dibuat bebas (kreasi sendiri), lalu diterapkan **Regresi Linear**
dengan library **Sklearn**.
""")

code(r'''
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Dataset kreasi: harga gabah (Rp/kg) tahun 2015-2024
tahun = np.array([2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024])
harga = np.array([4200, 4500, 4700, 5100, 5300, 5600, 6000, 6400, 6900, 7300])

X = tahun.reshape(-1, 1)          # sklearn butuh fitur 2D
model = LinearRegression().fit(X, harga)

print("Koefisien (kemiringan):", round(model.coef_[0], 2), "Rp/tahun")
print("Intercept             :", round(model.intercept_, 2))
print("R^2                   :", round(r2_score(harga, model.predict(X)), 4))

# Prediksi 3 tahun ke depan
masa_depan = np.array([[2025], [2026], [2027]])
for th, hg in zip(masa_depan.ravel(), model.predict(masa_depan)):
    print(f"Prediksi harga padi tahun {th}: Rp {hg:,.0f}/kg")
''')

code(r'''
plt.figure(figsize=(7, 4))
plt.scatter(tahun, harga, color="#dc2626", label="Data historis")
garis_x = np.arange(2015, 2028).reshape(-1, 1)
plt.plot(garis_x, model.predict(garis_x), color="#2563eb", label="Garis regresi")
plt.scatter(masa_depan.ravel(), model.predict(masa_depan),
            color="#16a34a", marker="*", s=200, label="Prediksi 2025-2027", zorder=5)
plt.title("Perintah 4 — Regresi Linear Harga Padi")
plt.xlabel("Tahun"); plt.ylabel("Harga (Rp/kg)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("outputs/soal4_regresi.png", dpi=120)
plt.show()
print("Tersimpan: outputs/soal4_regresi.png")
''')

# ============================================================ PERINTAH 5
md(r"""
---
## Perintah 5 — Neural Network dengan Keras / TensorFlow

Studi kasus **no.2 (klasifikasi jenis ikan)** dibangun ulang memakai framework **Keras**
(materi *Chapter 7–8*). Berbeda dengan Perintah 2 yang ditulis manual, di sini kita pakai
`Sequential` + layer `Dense`, dengan **hidden layer** dan aktivasi **softmax** di output.
""")

code(r'''
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42)

# Pakai data ikan yang sudah dinormalisasi dari Perintah 2
X_tf = X_ikan.astype("float32")
y_tf = y_ikan.astype("int32")        # label integer 0,1,2

model_nn = keras.Sequential([
    layers.Input(shape=(2,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax"),
])
model_nn.compile(optimizer=keras.optimizers.Adam(0.05),
                 loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])
model_nn.summary()

history = model_nn.fit(X_tf, y_tf, epochs=300, verbose=0)
loss, acc = model_nn.evaluate(X_tf, y_tf, verbose=0)
print(f"\nLoss akhir: {loss:.4f} | Akurasi: {acc*100:.0f}%")

prob = model_nn.predict(X_tf, verbose=0)
for k in range(len(X_ikan_raw)):
    print(f"  Ikan#{k+1} {X_ikan_raw[k]} -> jenis {prob[k].argmax()+1} "
          f"(target jenis {y_ikan[k]+1})")
''')

code(r'''
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["loss"], color="#7c3aed")
ax[0].set_title("Keras — Loss"); ax[0].set_xlabel("Epoch"); ax[0].grid(alpha=.3)
ax[1].plot(history.history["accuracy"], color="#16a34a")
ax[1].set_title("Keras — Akurasi"); ax[1].set_xlabel("Epoch"); ax[1].grid(alpha=.3)
plt.suptitle("Perintah 5 — Training Neural Network (Keras)")
plt.tight_layout()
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
| 5 | Neural Network (Keras/TensorFlow) | Chapter 7–8 |

**Referensi tambahan:**
- Contoh perhitungan backpropagation — structilmy.com
- Pengenalan Deep Learning (TensorFlow/Keras) — Samuel Sena, Medium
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
