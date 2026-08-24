# Engineering Deep-Dive — UTS Deep Learning

> Versi untuk **senior software engineer**: asumsi kamu kuat di pemrograman, ingin
> ketelitian matematis + detail implementasi (bentuk tensor, derivasi gradien, vektorisasi,
> tradeoff desain, kompleksitas, reproducibility). Tanpa analogi. Dokumen belajar — **tidak
> ikut submission**.

## TL;DR arsitektur

Semua "JST" di Perintah 1 & 2 adalah **single-layer perceptron** (tanpa hidden layer):

```
ŷ = σ(XW + b)          # X:(N,Din)  W:(Din,Dout)  b:(Dout,)  ŷ:(N,Dout)
loss = ½·Σⱼ(t−ŷ)²       # MSE, dirata-rata antar sampel
optimizer = full-batch gradient descent, η konstan
```

Bukan "deep" — sengaja, supaya gradien bisa diturunkan tangan & dicocokkan dengan referensi.
Perintah 5 adalah MLP **from-scratch** (NumPy) dengan hidden layer — masih tanpa framework,
backprop diturunkan tangan (sesuai Chapter 8 buku: *NN from scratch*).

```mermaid
flowchart LR
    X["X (N,Din)"] --> Z["Z = XW+b<br/>(N,Dout)"]
    W["W (Din,Dout)"] --> Z
    b["b (Dout,)"] --> Z
    Z --> Y["ŷ = σ(Z)<br/>(N,Dout)"]
    Y --> L["E = ½Σ(t−ŷ)²"]
    T["t one-hot (N,Dout)"] --> L
    style L fill:#CDFB45,color:#000
```

---

## 1. Forward pass (bentuk matriks)

| Tensor | Shape | Keterangan |
|--------|-------|-----------|
| `X` | `(N, Din)` | N sampel, Din fitur |
| `W` | `(Din, Dout)` | bobot; `W[i,j]` = input i → output j |
| `b` | `(Dout,)` | bias, broadcast ke tiap baris |
| `Z` | `(N, Dout)` | pre-aktivasi `X@W + b` |
| `ŷ` | `(N, Dout)` | `σ(Z)`, elementwise |

```python
def forward(X, W, b):
    Z = X @ W + b          # broadcasting b:(Dout,) -> (N,Dout)
    return sigmoid(Z), Z
```

`σ(z)=1/(1+e^{-z})`. Saturasi di |z|≫0 → `σ'≈0` (penting, lihat §3 & §6).

---

## 2. Loss

MSE dengan faktor ½ (biar turunannya bersih):

$$E = \frac{1}{N}\sum_{n}\frac{1}{2}\sum_{j}(t_{nj}-\hat y_{nj})^2$$

> **Catatan desain:** MSE + sigmoid itu **bukan** pilihan teoretis ideal untuk klasifikasi —
> *softmax + cross-entropy* lebih baik karena gradiennya tak mengandung faktor `ŷ(1−ŷ)` yang
> bikin *vanishing gradient* saat unit jenuh. Tapi di tugas ini MSE+sigmoid dipakai **sengaja**
> di Perintah 1, 2, **dan 5** agar persis mengikuti pendekatan referensi (tutorial structilmy &
> kode `daniel.py`/Bab 8 yang semuanya pakai sigmoid + error `(T−ŷ)`).

---

## 3. Backprop — derivasi chain rule (vektorisasi penuh)

Kita mau `∂E/∂W` dan `∂E/∂b`. Telusuri `E ← ŷ ← Z ← (W,b)`.

**Step 1 — `∂E/∂ŷ`:**

$$\frac{\partial E}{\partial \hat y} = -(t-\hat y)$$

**Step 2 — `∂ŷ/∂Z`** (sigmoid, elementwise): `σ' = ŷ(1−ŷ)`.

**Step 3 — gabung jadi delta (`∂E/∂Z`):**

$$\delta = \frac{\partial E}{\partial Z} = -(t-\hat y)\odot \hat y\odot(1-\hat y)\quad\text{shape }(N,D_{out})$$

**Step 4 — kontraksi ke parameter** (di sinilah aljabar liniernya):

$$\frac{\partial E}{\partial W}=X^\top\delta\;\;(D_{in},D_{out}),\qquad
  \frac{\partial E}{\partial b}=\sum_{n}\delta_{n}\;\;(D_{out},)$$

```python
delta = -(T - Y) * Y * (1 - Y)   # (N,Dout)  Hadamard products
gradW = X.T @ delta              # (Din,Dout)
gradb = delta.sum(axis=0)        # (Dout,)
```

```mermaid
flowchart RL
    E["∂E/∂ŷ = −(t−ŷ)"] --> D["δ = ∂E/∂Z<br/>= ∂E/∂ŷ ⊙ ŷ(1−ŷ)"]
    D --> GW["∂E/∂W = Xᵀδ"]
    D --> GB["∂E/∂b = Σ δ"]
    style D fill:#7CF6C3,color:#000
    style GW fill:#CDFB45,color:#000
    style GB fill:#CDFB45,color:#000
```

Kenapa `Xᵀδ`? `Z = XW` ⇒ `∂Z_{nj}/∂W_{ij}=X_{ni}`. Jumlahkan kontribusi semua sampel:
`∂E/∂W_{ij}=Σ_n δ_{nj}X_{ni}=(Xᵀδ)_{ij}`. Bentuk matriks ini menghapus loop bersarang
(O(N·Din·Dout) jadi satu GEMM).

---

## 4. Update & training loop

Full-batch gradient descent:

$$\theta \leftarrow \theta - \eta\,\nabla_\theta E,\quad \eta=0.5$$

```python
for _ in range(epochs):
    Y, _ = forward(X, W, b)
    delta = -(T - Y) * Y * (1 - Y)
    W -= eta * (X.T @ delta)
    b -= eta * delta.sum(axis=0)
```

Catatan: gradien **tidak** dibagi N → efektif "sum" bukan "mean"; `η` menyerap skala itu.
Konsisten dengan referensi. Konvergensi pada dataset mainan (N=4) bukan masalah; tidak ada
regularisasi/early-stopping karena tujuannya demonstrasi mekanisme, bukan generalisasi.

```mermaid
flowchart TD
    Init["W~U(−.5,.5), b=0"] --> Fwd["forward"]
    Fwd --> Loss["E = MSE"]
    Loss --> Bwd["δ, gradW, gradb"]
    Bwd --> Upd["W,b −= η·grad"]
    Upd -->|"epochs"| Fwd
    Upd --> Out["argmax(ŷ) → kelas"]
    style Out fill:#CDFB45,color:#000
```

---

## 5. Numerical verification (kenapa hasil bisa dipercaya)

Perintah 1 menjalankan **satu iterasi dengan bobot persis referensi**, lalu `assert` terhadap
angka tutorial:

```python
assert np.allclose(y.ravel(), [0.7211, 0.6457], atol=1e-3)
assert np.allclose(E,  0.3228, atol=1e-3)
assert np.allclose(E2, 0.2379, atol=1e-3)   # setelah 1x update
```

Ini berfungsi sebagai **regression test** untuk implementasi gradien — kalau rumus salah,
`assert` gagal. Bonus temuan: tutorial mencantumkan `∂E/∂w₁₁ = 0.1587` (typo); nilai benar
`0.1450`, dikonfirmasi oleh bobot final tutorial sendiri (`0.2 − 0.5·0.1450 = 0.1275`).
Gradient check manual = praktik standar saat menulis backprop dari nol (alternatif:
finite-difference `(E(w+ε)−E(w−ε))/2ε`).

---

## 6. Feature scaling (Perintah 2) — conditioning

Data ikan: `panjang∈[44,67]`, `berat∈[1.5,3.2]`. Tanpa scaling, `z = Σwⱼxⱼ` didominasi
panjang → `|z|` besar → sigmoid jenuh → `σ'=ŷ(1−ŷ)≈0` → gradien hilang → training mandek.
Solusi: standardisasi z-score per fitur.

```python
mu, sd = X.mean(0), X.std(0)
X = (X - mu) / sd        # tiap fitur ~ N(0,1)
```

Efeknya: mengkondisikan permukaan loss (mengurangi *eccentricity*), gradient descent jadi
stabil & cepat. Ini isu numerik klasik, bukan sekadar "biar rapi".

---

## 7. Perintah 3 — aljabar linear sebagai backbone

JST = rangkaian operasi tensor. Perintah 3 mengisolasi primitifnya:

| Operasi | Shape | Catatan |
|---------|-------|---------|
| `A + B` | `(2,2)+(2,2)` | elementwise |
| `C @ D` | `(2,3)@(3,2)→(2,2)` | kontraksi: inner-dim harus sama |
| `Aᵀ`, `Cᵀ` | `(2,2)`, `(3,2)` | `(MN)ᵀ = NᵀMᵀ` |

Perintah meminta `(2×2)ᵀ × (2×3)ᵀ` → `(2×2)@(3×2)` **non-conformable**. Notebook menjelaskan
aturan dimensi + menunjukkan urutan valid `Cᵀ@Aᵀ` dan memverifikasi identitas
`(A@C)ᵀ == Cᵀ@Aᵀ` secara programatik. (Detail "kolom kiri == baris kanan" inilah yang
sama persis dipakai di `X@W`.)

---

## 8. Perintah 4 — OLS / Linear Regression

Regresi linear: cari `θ` yang meminimalkan `‖Xθ − y‖²`. Closed-form (normal equation):

$$\theta = (X^\top X)^{-1}X^\top y$$

Untuk **satu fitur** (kasus kita), bentuk tertutupnya = rumus least-squares yang **ditampilkan &
dihitung manual** di notebook, lalu di-`assert` sama dengan `sklearn`:

$$a = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}, \qquad b = \bar y - a\,\bar x$$

`sklearn.LinearRegression` sendiri menyelesaikan kasus umum via **SVD/lstsq** (lebih stabil dari
inversi eksplisit `(XᵀX)⁻¹Xᵀy`). Evaluasi pakai R²:

$$R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$$

**Data asli** (bukan sintetis): rata-rata nasional harga eceran beras *medium* per bulan
(Jan 2022–Jan 2026, 49 titik, Rp/kg) dari **WFP/HDX**, diolah ke `data/harga_beras.csv`.
Fitur = indeks bulan (0,1,2,…). Hasil notebook `R²≈0.94`, slope ≈ **+Rp 109/bulan**.
R² < 1 karena harga asli berfluktuasi (mis. lonjakan Jan 2026) — justru menunjukkan data nyata,
bukan garis sempurna. Prediksi 6 bulan ke depan = ekstrapolasi garis; sah untuk tugas, tapi
secara metodologis ekstrapolasi di luar rentang training selalu berisiko (asumsi linearitas berlanjut).

---

## 9. Perintah 5 — MLP *from Scratch* (tanpa framework)

Chapter 7–8 buku = membangun NN **dari nol dengan Python** (notebook penulis:
`DL4D_08_NN_From_Scratch.ipynb`; referensi disetujui dosen `daniel.py`) — **tidak ada**
TensorFlow/Keras. Mengikuti gaya itu: fungsi `feed_forward` → `backpropagation` →
`update_weights`, **sigmoid di kedua layer**, **tanpa bias**, init `randn/√fan_in`.
Perintah 5 = MLP `2 → 6 → 3` pada data ikan (no.2), `α=0.05`, ~30k epoch.

**Forward:** `a₁=σ(X·W₁); a₂=σ(a₁·W₂)` (output = 3 sigmoid, target one-hot, prediksi `argmax`).

**Backprop (gaya "error × turunan", 2 lapis):**

$$e_2 = T-\hat y,\;\; \delta_2 = e_2\odot\sigma'(\hat y),\;\;
  \delta_1 = (\delta_2 W_2^{\mathsf T})\odot\sigma'(a_1),\;\;
  W \mathrel{+}= \alpha\,(\text{input}^{\mathsf T}\delta)$$

```python
e2 = T - a2                 # error output
d2 = e2 * a2 * (1 - a2)     # delta output  (σ'(s)=s(1-s))
e1 = d2 @ W2.T
d1 = e1 * a1 * (1 - a1)     # delta hidden
W2 += alpha * (a1.T @ d2);  W1 += alpha * (X.T @ d1)
```

Beda dari Perintah 1/2: **dua** tahap `δ` (output → hidden) — inti backprop multi-layer.
Catatan: ini formulasi **sigmoid + MSE** (gaya buku/`daniel.py`) dengan tanda `+=` karena
`e₂=(T−ŷ)`; setara *gradient descent* atas `½(T−ŷ)²`. (Softmax+cross-entropy lebih ideal untuk
klasifikasi, tapi di sini kita **sengaja mengikuti pendekatan referensi**.) Hasil: akurasi 100%
pada data ikan, rata-rata |error| 0.42 → 0.026.

> Kenapa bukan TensorFlow/Keras? Karena materi acuan (Ch. 7–8) memang membangun NN *from
> scratch*; framework baru muncul di chapter setelahnya. Menghapus TF juga melepas
> ketergantungan Python 3.11 — notebook kini jalan di Python 3.10+ apa pun.

---

## 10. Engineering notes

- **Reproducibility:** `np.random.seed(42)` + `rng = default_rng(seed)` di tiap trainer.
  Hasil deterministik antar run (modulo nondeterminisme BLAS). **Tanpa TensorFlow** → tidak ada
  lagi sumber nondeterminisme GPU, dan dependensi jauh lebih ringan (jalan di Python 3.10+).
- **Vektorisasi:** zero Python-loop di hot path; semua gradien = GEMM/Hadamard NumPy.
  Loop hanya di sumbu epoch.
- **Kompleksitas:** forward+backward per epoch = `O(N·Din·Dout)` (perceptron) / `O(N·Din·H + N·H·Dout)`
  (MLP). Trivial di sini; pola sama men-scale ke batch besar via mini-batch.
- **Separation of concerns:** `sigmoid/forward/mse` reusable lintas Perintah 1, 2 & 5;
  `train_jst` (1 layer) dan `train_mlp` (2 layer) generik atas dimensi.
- **Data asli (Perintah 4):** `data/harga_beras.csv` dibaca dengan fallback tertanam → notebook
  tetap jalan di Colab tanpa upload folder data.
- **Reproducible build pipeline** (semua di `scripts/`):

```mermaid
flowchart LR
    A["build_notebook.py<br/>(rakit sel + embed CSV)"] --> B["uts_deep_learning.ipynb"]
    B --> C["run.sh<br/>(nbconvert --execute)"]
    C --> D["outputs/*.png + ipynb tereksekusi"]
    D --> E["build_zip.sh<br/>(submission 4 file)"]
    A2["build_docs.py"] --> F["docs/*.html"]
    style E fill:#CDFB45,color:#000
```

---

## 11. Known limitations (jujur)

- Dataset klasifikasi mainan (N=4): tidak ada train/test split → "akurasi 100%" = fit, bukan
  generalisasi. Wajar untuk tugas demonstrasi mekanisme.
- Perintah 1/2/5 sengaja pakai **sigmoid + MSE/error(T−ŷ)** (secara teori softmax+cross-entropy
  lebih ideal untuk klasifikasi) demi paritas dengan pendekatan referensi (structilmy & `daniel.py`).
- Regresi (Perintah 4): ekstrapolasi linear di luar rentang data berisiko; tak ada
  regularisasi/validation. Out of scope.

Itu keseluruhan engineering picture-nya.
