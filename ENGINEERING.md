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
Perintah 5 (Keras) adalah versi MLP "beneran" (punya hidden layer + autodiff).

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

> **Catatan desain:** MSE + sigmoid itu **bukan** pilihan ideal untuk klasifikasi — kombinasi
> *softmax + cross-entropy* lebih baik karena gradiennya tidak mengandung faktor `ŷ(1−ŷ)`
> yang bikin *vanishing gradient* saat unit jenuh. Di sini MSE dipakai **sengaja** agar persis
> mengikuti tutorial referensi (Perintah 1/2). Perintah 5 (Keras) memakai `sparse_categorical_crossentropy`
> yang lebih tepat.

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

`sklearn.LinearRegression` menyelesaikannya via **SVD/lstsq** (lebih stabil dari inversi
eksplisit, menangani ill-conditioning). Evaluasi pakai R²:

$$R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$$

Hasil notebook `R²≈0.99` (data sintetis nyaris linear). Prediksi 2025–2027 = ekstrapolasi
garis — sah untuk tugas, tapi secara metodologis ekstrapolasi di luar rentang training selalu
berisiko (asumsi linearitas berlanjut).

---

## 9. Perintah 5 — Keras: apa yang di-abstraksi

```python
model = Sequential([
    Dense(8, activation='relu'),     # hidden layer -> ini yang bikin "deep"/non-linear
    Dense(3, activation='softmax'),  # head klasifikasi 3 kelas
])
model.compile(optimizer=Adam(0.05),
              loss='sparse_categorical_crossentropy',  # label integer, bukan one-hot
              metrics=['accuracy'])
```

Pemetaan manual → framework:

| Manual (Perintah 1/2) | Keras (Perintah 5) |
|---|---|
| `forward()` tulis tangan | `model(X)` |
| derivasi `δ, gradW` tangan | **autodiff** (`tf.GradientTape`) |
| `W -= η·grad` | `optimizer.apply_gradients` (Adam: momentum + adaptive LR) |
| sigmoid + MSE | relu + softmax + cross-entropy |
| single layer | + hidden layer (8 unit) |

Yang Keras tambahkan & kenapa relevan: **autodiff** (tak perlu turunkan gradien manual),
**Adam** (lebih robust dari SGD polos), **softmax+CE** (gradien bersih), **hidden+ReLU**
(kapasitas non-linear). Esensi loop-nya identik dengan §4.

---

## 10. Engineering notes

- **Reproducibility:** `np.random.seed(42)`, `rng = default_rng(seed)` di trainer,
  `tf.random.set_seed(42)`. Hasil deterministik antar run (modulo nondeterminisme BLAS/GPU).
- **Vektorisasi:** zero Python-loop di hot path; semua gradien = GEMM/Hadamard NumPy.
  Loop hanya di sumbu epoch.
- **Kompleksitas:** forward+backward per epoch = `O(N·Din·Dout)`. Trivial di sini; pola
  sama men-scale ke batch besar via mini-batch.
- **Separation of concerns:** `sigmoid/forward/mse` reusable lintas Perintah 1 & 2; `train_jst`
  generik atas `(Din,Dout)`.
- **Reproducible build pipeline** (semua di `scripts/`):

```mermaid
flowchart LR
    A["build_notebook.py<br/>(rakit sel)"] --> B["uts_deep_learning.ipynb"]
    B --> C["run.sh<br/>(nbconvert --execute)"]
    C --> D["outputs/*.png + ipynb tereksekusi"]
    D --> E["build_zip.sh<br/>(submission 3 file)"]
    A2["build_docs.py"] --> F["docs/*.html"]
    style E fill:#CDFB45,color:#000
```

- **Cara extend ke MLP sungguhan dari kode manual:** tambah layer kedua → backprop jadi
  dua tahap delta: `δ_out = -(t-ŷ)⊙ŷ(1-ŷ)`, lalu `δ_hidden = (δ_out W_outᵀ)⊙ relu'(Z_hidden)`,
  `gradW_hidden = X_inᵀ δ_hidden`. Pola `δ` propagate-back identik, hanya bertingkat.

---

## 11. Known limitations (jujur)

- Dataset mainan (N=4): tidak ada train/test split → angka "akurasi 100%" = fit, bukan
  generalisasi. Wajar untuk tugas demonstrasi mekanisme.
- MSE untuk klasifikasi suboptimal (lihat §2) — dipertahankan demi paritas dengan referensi.
- Tidak ada regularisasi/early-stopping/validation. Out of scope.

Itu keseluruhan engineering picture-nya.
