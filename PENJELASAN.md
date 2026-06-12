# Penjelasan Lengkap UTS Deep Learning (dari Nol)

> Dokumen ini menjelaskan **semua** konsep di balik 6 perintah, dianggap kamu belum pernah
> belajar Deep Learning sama sekali. Banyak analogi sehari-hari + diagram. Cocok dibaca
> sambil menyiapkan demo. (Catatan: file ini **tidak** ikut dikumpulkan, hanya untuk belajar.)

## Daftar Isi
1. [Gambaran besar: apa itu Deep Learning?](#1-gambaran-besar)
2. [Analogi inti: murid yang belajar menebak](#2-analogi-inti)
3. [Bagian-bagian Jaringan Syaraf Tiruan (JST)](#3-bagian-bagian-jst)
4. [Forward Propagation (proses menebak)](#4-forward-propagation)
5. [Error (mengukur seberapa salah)](#5-error)
6. [Backward Propagation (proses memperbaiki diri)](#6-backward-propagation)
7. [Training / Epoch (mengulang sampai pintar)](#7-training--epoch)
8. [Istilah pendukung: sigmoid, one-hot, normalisasi](#8-istilah-pendukung)
9. [Penjelasan tiap perintah](#9-penjelasan-tiap-perintah)
10. [Ringkasan untuk demo](#10-ringkasan-untuk-demo)

---

## 1. Gambaran Besar

**Deep Learning** adalah cara membuat komputer **belajar dari contoh**, bukan diberi tahu
aturannya satu per satu.

Bayangkan kamu mau komputer bisa membedakan **Batu Biasa** vs **Batu Spesial**.
Cara lama (programming biasa): kamu tulis aturan `if berat > 2 kg then spesial`. Repot dan
sering salah. Cara Deep Learning: kamu kasih **banyak contoh batu + jawabannya**, lalu
komputer **menemukan sendiri** polanya.

```mermaid
flowchart LR
    A["Cara Lama:<br/>Manusia menulis ATURAN"] --> B["Komputer<br/>menjalankan aturan"]
    C["Deep Learning:<br/>Manusia memberi CONTOH + jawaban"] --> D["Komputer menemukan<br/>aturan SENDIRI"]
    style C fill:#CDFB45,color:#000
    style D fill:#CDFB45,color:#000
```

Alat utama yang dipakai disebut **Jaringan Syaraf Tiruan** (JST) / *Neural Network* —
terinspirasi cara kerja otak (jaringan sel-sel syaraf/neuron).

---

## 2. Analogi Inti

Sepanjang dokumen ini, pakai analogi ini: **JST = seorang murid yang sedang belajar menebak.**

| Istilah Deep Learning | Analogi murid |
|---|---|
| **Input** (fitur) | Petunjuk yang dilihat murid (panjang, lebar, berat batu) |
| **Bobot** (weight) | Seberapa **penting** tiap petunjuk menurut murid |
| **Forward propagation** | Murid **menebak** jawaban |
| **Error** | Seberapa **jauh** tebakan dari jawaban benar |
| **Backward propagation** | **Guru mengoreksi**, murid memperbaiki cara berpikirnya |
| **Learning rate** | Seberapa **drastis** murid mengubah pikirannya tiap dikoreksi |
| **Epoch** | Satu putaran **latihan** (lihat semua contoh sekali) |

```mermaid
flowchart TD
    A["Murid lihat petunjuk<br/>(input)"] --> B["Murid menebak<br/>(forward)"]
    B --> C{"Tebakan benar?"}
    C -->|"Masih salah"| D["Guru koreksi,<br/>murid perbaiki bobot<br/>(backward)"]
    D --> A
    C -->|"Sudah benar"| E["Selesai — murid pintar!"]
    style E fill:#CDFB45,color:#000
    style D fill:#7CF6C3,color:#000
```

Inti kalimat perintah *"hasil Backward Propagation dipakai kembali pada Forward Propagation"*
= **murid yang sudah dikoreksi, menebak lagi dengan pikiran yang sudah diperbaiki.** Diulang
terus sampai pintar.

---

## 3. Bagian-bagian JST

JST paling sederhana (yang kita pakai di perintah 1 & 2) punya **2 lapisan**: lapisan **input**
dan lapisan **output**. Tiap garis penghubung punya **bobot (w)**, tiap neuron output punya
**bias (b)**.

```mermaid
flowchart LR
    x1(("x1<br/>panjang")) -->|w11| y1(("y1<br/>Kelas I"))
    x2(("x2<br/>lebar")) -->|w21| y1
    x3(("x3<br/>berat")) -->|w31| y1
    x1 -->|w12| y2(("y2<br/>Kelas II"))
    x2 -->|w22| y2
    x3 -->|w32| y2
    style y1 fill:#CDFB45,color:#000
    style y2 fill:#CDFB45,color:#000
```

- **Neuron input (x):** menampung angka petunjuk. Contoh batu: x1=panjang, x2=lebar, x3=berat.
- **Bobot (w):** angka pengali tiap petunjuk. `w11` = bobot dari input-1 ke output-1.
  Bobot **besar** = petunjuk itu dianggap penting; **kecil/negatif** = kurang penting.
- **Bias (b):** angka tambahan, seperti "prasangka awal" murid sebelum melihat petunjuk.
- **Neuron output (y):** hasil tebakan. Di sini ada 2 (untuk 2 kelas).

> **Analogi bobot:** kalau kamu menebak harga rumah, "luas tanah" mungkin **bobotnya besar**,
> "warna pagar" **bobotnya kecil**. JST belajar sendiri bobot yang pas.

---

## 4. Forward Propagation

**Forward = arah maju**: dari petunjuk (input) → tebakan (output). Dua langkah:

**Langkah 1 — jumlahkan petunjuk × bobot (+ bias):**

$$z = (x_1 \times w_1) + (x_2 \times w_2) + (x_3 \times w_3) + b$$

> Analogi: murid memberi **skor** = menjumlahkan tiap petunjuk dikali tingkat kepentingannya.

**Langkah 2 — ubah skor jadi "tingkat keyakinan" 0–1 pakai fungsi sigmoid:**

$$y = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Sigmoid memeras angka berapa pun menjadi antara 0 dan 1 (lihat [bagian 8](#8-istilah-pendukung)).
`y` dekat 1 = "sangat yakin", dekat 0 = "tidak yakin".

```mermaid
flowchart LR
    A["petunjuk<br/>x1, x2, x3"] --> B["z = jumlah(x × w) + b<br/>(skor mentah)"]
    B --> C["y = sigmoid(z)<br/>(keyakinan 0–1)"]
    C --> D["Tebakan kelas"]
    style C fill:#CDFB45,color:#000
```

**Contoh nyata dari notebook (Perintah 1):** batu spesial `x=[1, 2, 0.5]`, dengan bobot awal:
- `z1 = 0.2·1 + 0.3·2 + 0.3·0.5 = 0.95` → `y1 = sigmoid(0.95) = 0.721`
- `z2 = 0.3·1 + 0.1·2 + 0.2·0.5 = 0.60` → `y2 = sigmoid(0.60) = 0.645`

Jadi tebakan awal: `[0.721, 0.645]`.

---

## 5. Error

Setelah menebak, kita ukur **seberapa salah** dengan membandingkan tebakan (`y`) vs jawaban
benar (`t`, target). Rumus yang dipakai: **Mean Squared Error (MSE)**:

$$E = \tfrac{1}{2}\sum (t - y)^2$$

Artinya: hitung selisih, kuadratkan (biar selalu positif & menghukum kesalahan besar lebih
keras), jumlahkan.

> **Analogi:** nilai ujian "seberapa meleset". Makin kecil E makin bagus. **Tujuan latihan
> adalah membuat E sekecil mungkin.**

Contoh Perintah 1: target batu spesial = `[0, 1]`, tebakan `[0.721, 0.645]`:

$$E = \tfrac{1}{2}\big((0-0.721)^2 + (1-0.645)^2\big) = 0.322$$

---

## 6. Backward Propagation

Inilah inti "belajar". Setelah tahu **seberapa salah** (E), kita **perbaiki tiap bobot**
supaya tebakan berikutnya lebih benar. Caranya disebut **Gradient Descent**.

**Ide kunci — turunan/gradien:** untuk tiap bobot kita tanya: *"kalau bobot ini dinaikkan
sedikit, error-nya naik atau turun?"* Jawabannya adalah **gradien** ($\partial E/\partial w$).
Lalu kita geser bobot ke arah yang **menurunkan** error:

$$w_{baru} = w_{lama} - \eta \times \frac{\partial E}{\partial w}$$

- $\eta$ (eta) = **learning rate**, di perintah ini 0.5. Seberapa besar langkah perbaikan.
- Tanda minus = "melawan arah naiknya error" = menuruni bukit menuju lembah (error minimum).

```mermaid
flowchart LR
    A["Error E (di puncak bukit)"] --> B["Hitung kemiringan<br/>tiap bobot (gradien)"]
    B --> C["Geser bobot menuruni bukit<br/>w_baru = w_lama − η·gradien"]
    C --> D["Error lebih kecil<br/>(lebih dekat ke lembah)"]
    style D fill:#CDFB45,color:#000
```

> **Analogi "menuruni bukit dalam kabut":** kamu di puncak bukit, mata tertutup, ingin ke
> lembah (error terendah). Kamu raba **kemiringan tanah** di kaki (gradien), lalu melangkah
> **menurun**. Besar langkah = learning rate. Ulangi sampai sampai dasar.

**Kenapa disebut "backward" (mundur)?** Untuk tahu pengaruh sebuah bobot di **awal** terhadap
error di **akhir**, kita menelusuri mundur lewat **aturan rantai (chain rule)**:

```mermaid
flowchart RL
    E["Error E"] --> Y["lewat y"]
    Y --> Z["lewat z"]
    Z --> W["sampai ke bobot w"]
    style E fill:#7CF6C3,color:#000
```

Hasil akhir rumusnya (sudah disederhanakan di notebook):

$$\frac{\partial E}{\partial w_{ij}} = -(t_j - y_j)\cdot y_j(1-y_j)\cdot x_i$$

**Contoh Perintah 1** (bobot `w11`): `−(0−0.721)·0.721·(1−0.721)·1 = 0.145`. Maka
`w11_baru = 0.2 − 0.5×0.145 = 0.1275`. Begitu untuk **semua** bobot & bias.

> Catatan kecil: tutorial menulis angka antara `0.1587` (salah ketik); yang benar `0.1450` —
> dan terbukti dari hasil akhir tutorial sendiri (`0.1275`). Notebook kita pakai yang benar.

---

## 7. Training / Epoch

Satu kali forward+backward hanya memperbaiki **sedikit**. Maka kita **ulang ribuan kali**.
Satu putaran melihat semua data = **1 epoch**.

```mermaid
flowchart TD
    Start["Bobot awal (acak)"] --> F["FORWARD: tebak semua data"]
    F --> Er["Hitung Error"]
    Er --> Ba["BACKWARD: perbaiki semua bobot"]
    Ba --> Cek{"Sudah cukup<br/>banyak epoch?"}
    Cek -->|"Belum"| F
    Cek -->|"Sudah"| Done["Model terlatih ✅"]
    style Done fill:#CDFB45,color:#000
    style F fill:#7CF6C3,color:#000
    style Ba fill:#7CF6C3,color:#000
```

Di Perintah 1 kita ulang **3000 epoch**. Hasilnya error turun `0.22 → 0.01` dan tebakan jadi
**100% benar**. Grafik error yang menurun (di slide) adalah bukti murid makin pintar.

> **Analogi:** seperti latihan perintah berulang-ulang. Sekali latihan tidak langsung jago;
> ribuan kali latihan + koreksi → jago.

---

## 8. Istilah Pendukung

### a. Fungsi Sigmoid
Mengubah angka apa pun menjadi 0–1 (kurva huruf S). Dipakai agar output bisa dibaca sebagai
**probabilitas/keyakinan**.

```mermaid
flowchart LR
    A["z = −∞ (sangat kecil)"] --> B["y ≈ 0"]
    C["z = 0"] --> D["y = 0.5"]
    E["z = +∞ (sangat besar)"] --> F["y ≈ 1"]
    style B fill:#222,color:#fff
    style F fill:#CDFB45,color:#000
```

### b. One-Hot Encoding
Cara menulis **kategori** sebagai angka. Komputer tidak mengerti "Kelas II", tapi mengerti
vektor angka. Tiap kelas = satu posisi yang bernilai 1, sisanya 0.

| Jawaban | One-hot |
|---|---|
| Kelas I | `[1, 0]` |
| Kelas II | `[0, 1]` |
| Ikan jenis 1 / 2 / 3 | `[1,0,0]` / `[0,1,0]` / `[0,0,1]` |

> **Analogi:** lembar jawaban pilihan ganda — hanya **satu** bulatan yang dihitamkan.

### c. Normalisasi (penting di Perintah 2)
Menyamakan **skala** fitur. Di data ikan, panjang ~60 sedangkan berat ~3. Tanpa disamakan,
panjang akan "mendominasi" dan membuat sigmoid jenuh (macet belajar). Kita ubah jadi skala
seimbang dulu (z-score).

```mermaid
flowchart LR
    A["Panjang: 44–67<br/>Berat: 1.5–3.2<br/>(timpang)"] --> B["Normalisasi<br/>(z-score)"]
    B --> C["Keduanya ~ −1.5 s/d 1.5<br/>(seimbang, adil)"]
    style C fill:#CDFB45,color:#000
```

> **Analogi:** membandingkan tinggi (cm) dan berat (kg) itu tidak adil kalau satuannya beda
> jauh. Disetarakan dulu agar JST menimbang keduanya secara adil.

---

## 9. Penjelasan Tiap Perintah

```mermaid
mindmap
  root((UTS Deep Learning))
    Perintah 1 Backprop Batuan
      JST manual 3 ke 2
    Perintah 2 Backprop Ikan
      JST manual 2 ke 3 plus normalisasi
    Perintah 3 Matriks
      NumPy jumlah kali transpose
    Perintah 4 Regresi Linear
      scikit-learn harga padi
    Perintah 5 Neural Network
      Keras TensorFlow
    Perintah 6 Acuan buku
```

### Perintah 1 — Forward/Backprop Data Batuan
Membedakan **Batu Biasa (Kelas I)** vs **Batu Spesial (Kelas II)** dari panjang, lebar, berat.
JST **3 input → 2 output**, ditulis manual (NumPy). Kita buktikan dulu 1 langkah hitungan cocok
dengan contoh, lalu latih 3000 epoch → akurasi 100%. **Ini jantung dari konsep bab 4–7 di atas.**

### Perintah 2 — Forward/Backprop Data Ikan
Sama persis konsepnya, tapi **2 input (panjang, berat) → 3 output (jenis 1,2,3)**. Tambahan
penting: **normalisasi** karena skala fitur timpang. Hasil: akurasi 100%.

```mermaid
flowchart LR
    p(("panjang")) --> j1(("jenis 1"))
    b(("berat")) --> j1
    p --> j2(("jenis 2"))
    b --> j2
    p --> j3(("jenis 3"))
    b --> j3
    style j1 fill:#CDFB45,color:#000
    style j2 fill:#CDFB45,color:#000
    style j3 fill:#CDFB45,color:#000
```

### Perintah 3 — Operasi Matriks
JST sebenarnya **penuh perkalian matriks** (semua bobot disusun sebagai matriks). Perintah ini
melatih dasarnya pakai NumPy:
- **Penjumlahan** 2×2: elemen ketemu elemen.
- **Perkalian** 2×3 · 3×2: baris ketemu kolom (syarat: kolom kiri = baris kanan).
- **Transpose**: membalik baris↔kolom. Aturan penting: $(MN)^\mathsf{T} = N^\mathsf{T}M^\mathsf{T}$.

```mermaid
flowchart LR
    A["A: 2×3"] --> M{"Perkalian valid?<br/>kolom A (3) = baris B (3) ✅"}
    B["B: 3×2"] --> M
    M --> R["Hasil: 2×2"]
    style R fill:#CDFB45,color:#000
```

> **Analogi transpose:** memutar tabel 90° — yang tadinya baris jadi kolom.

### Perintah 4 — Regresi Linear (Prediksi Harga Padi)
Bukan klasifikasi (memilih kelas), tapi **prediksi angka** (harga). Kita cari **garis lurus
terbaik** yang melewati titik-titik data harga padi tiap tahun, lalu pakai garis itu untuk
menebak harga tahun depan. Pakai library **scikit-learn** (`LinearRegression`).

```mermaid
flowchart LR
    A["Data: tahun → harga<br/>(titik-titik)"] --> B["Cari garis lurus terbaik<br/>y = a·tahun + b"]
    B --> C["Pakai garis untuk<br/>prediksi 2025–2027"]
    style C fill:#CDFB45,color:#000
```

**R² = 0.99** artinya garis sangat pas dengan data (1.0 = sempurna).

> **Analogi:** menggambar satu garis lurus menembus kerumunan titik agar "sedekat mungkin"
> ke semuanya, lalu memperpanjang garis itu untuk meramal masa depan.

### Perintah 5 — Neural Network dengan Keras
Perintah 1 & 2 kita tulis **manual** supaya paham mesinnya. Di dunia nyata, orang pakai
**framework** seperti **Keras/TensorFlow** yang sudah menyediakan forward+backward otomatis.
Perintah ini membangun ulang kasus ikan (perintah 2) hanya dengan beberapa baris:

```python
Sequential([
    Dense(8, activation='relu'),    # lapisan tersembunyi 8 neuron
    Dense(3, activation='softmax')  # 3 output (3 jenis ikan)
])
```

```mermaid
flowchart LR
    A["Manual (Perintah 1,2)<br/>tulis sendiri tiap rumus"] --> B["Paham cara kerja"]
    C["Keras (Perintah 5)<br/>panggil fungsi siap pakai"] --> D["Cepat & praktis"]
    style B fill:#7CF6C3,color:#000
    style D fill:#CDFB45,color:#000
```

Tambahan istilah:
- **Hidden layer**: lapisan di tengah → membuat JST bisa belajar pola lebih rumit ("deep").
- **ReLU**: fungsi aktivasi modern (jika negatif jadi 0, jika positif tetap) — lebih cepat dari sigmoid.
- **Softmax**: seperti sigmoid tapi untuk banyak kelas; total keyakinan semua kelas = 1 (100%).

### Perintah 6 — Acuan (bukan program)
Perintah 6 **bukan program** — hanya arahan: *"Keseluruhan Chapter mengacu dari Buku Deep
Learning For Dummies"*. Pemetaan perintah 1–5 ke materi: pertemuan 3/5/6 (JST), Chapter 6
(regresi), Chapter 7–8 (neural network).

---

## 10. Ringkasan untuk Demo

Kalau diminta menjelaskan saat demo, cukup kalimat ini:

> "JST itu seperti **murid yang belajar menebak**. Ia **menebak** (forward), diukur
> **seberapa salah** (error), lalu **guru mengoreksi** dan ia memperbaiki **bobot**-nya
> (backward). Diulang ribuan kali (epoch) sampai tebakannya benar. Perintah 1 & 2 saya tulis
> **manual** agar terlihat mesinnya; Perintah 5 pakai **Keras** versi praktisnya. Perintah 3 dasar
> **matriks** yang jadi tulang punggung JST, dan Perintah 4 **regresi linear** untuk memprediksi
> angka (harga padi)."

```mermaid
flowchart LR
    A["Petunjuk<br/>(input)"] --> B["Tebak<br/>(forward)"]
    B --> C["Salah berapa?<br/>(error)"]
    C --> D["Perbaiki bobot<br/>(backward)"]
    D -->|"ulang ribuan kali"| B
    D --> E["Pintar ✅<br/>akurasi 100%"]
    style E fill:#CDFB45,color:#000
    style B fill:#7CF6C3,color:#000
    style D fill:#7CF6C3,color:#000
```

Selamat — sekarang kamu paham seluruh isi UTS ini. 🎓
