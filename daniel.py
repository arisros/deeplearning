# ==========================================
# JAWABAN SOAL NOMOR 5 - chapter 8
# ==========================================

import numpy as np

# ==========================================
# 1. INPUT DATA (KASUS 1 - BATUAN)
# ==========================================
# Input data: [panjang, lebar, berat]
X = np.array([
    [1.0, 2.0, 0.5],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 0.75],
    [2.0, 2.0, 3.0]
])

# Target kelas: 0 untuk Kelas I, 1 untuk Kelas II
y = np.array([0, 1, 0, 1])

# ==========================================
# 2. FUNGSI INTI NEURAL NETWORK (Sesuai Bab 8)
# ==========================================

# Inisialisasi bobot (menggunakan standard normal distribution dan rescaling)
def init(inp, out):
    return np.random.randn(inp, out) / np.sqrt(inp)

# Pembuatan arsitektur layer dan pengumpulan bobot matriksnya
def create_architecture(input_layer, hidden_layer, output_layer, random_seed=0):
    np.random.seed(random_seed)
    layers = (input_layer, hidden_layer, output_layer)
    arch = list(zip(layers[:-1], layers[1:]))
    weights = [init(inp, out) for inp, out in arch]
    return weights

# Fungsi aktivasi Sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Turunan (derivative) dari Sigmoid untuk backpropagation
def sigmoid_prime(s):
    return s * (1 - s)

# Proses maju (Feed Forward)
def feed_forward(X, weights):
    a = X.copy()
    out = list()
    for W in weights:
        z = np.dot(a, W)
        a = sigmoid(z)
        out.append(a)
    return out

# Proses evaluasi akurasi
def accuracy(true_label, predicted):
    correct_preds = np.ravel(predicted) == true_label
    return np.sum(correct_preds) / len(true_label)

# Proses propagasi balik (Backpropagation)
def backpropagation(l1, l2, weights, y):
    l2_error = y.reshape(-1, 1) - l2
    l2_delta = l2_error * sigmoid_prime(l2)
    l1_error = l2_delta.dot(weights[1].T)
    l1_delta = l1_error * sigmoid_prime(l1)
    return l2_error, l1_delta, l2_delta

# Pembaruan bobot dengan metode gradient descent
def update_weights(X, l1, l1_delta, l2_delta, weights, alpha=1.0):
    weights[1] = weights[1] + (alpha * l1.T.dot(l2_delta))
    weights[0] = weights[0] + (alpha * X.T.dot(l1_delta))
    return weights

# Fungsi untuk memprediksi data
def predict(X, weights):
    _, l2 = feed_forward(X, weights)
    preds = np.ravel((l2 > 0.5).astype(int))
    return preds

# ==========================================
# 3. PROSES TRAINING & UJI
# ==========================================

# Membangun arsitektur: 3 input (fitur), 3 neuron hidden layer, 1 output layer
weights = create_architecture(X.shape[1], 3, 1, random_seed=42)

print("Memulai proses training (30.000 epochs) secara manual...")

# Looping pembelajaran (Epochs)
# Alpha (learning rate) disetel pada 0.05 sesuai contoh Bab 8
alpha_learning_rate = 0.05
epochs = 30000

for j in range(epochs + 1):
    # Tahap Feed Forward
    l1, l2 = feed_forward(X, weights)
    
    # Tahap Backpropagation (koreksi error)
    l2_error, l1_delta, l2_delta = backpropagation(l1, l2, weights, y)
    
    # Pembaruan bobot berdasarkan error yang didapat
    weights = update_weights(X, l1, l1_delta, l2_delta, weights, alpha=alpha_learning_rate)

    # Cetak perkembangan error rata-rata sesekali (setiap 5.000 epoch)
    if (j % 5000) == 0:
        rata_rata_error = np.mean(np.abs(l2_error))
        print(f"Epoch {j:5} -> Rata-rata Eror: {rata_rata_error:.4f}")

# ==========================================
# 4. HASIL PREDIKSI AKHIR
# ==========================================
print("\n--- Hasil Prediksi Akhir ---")
prediksi_akhir = predict(X, weights)

for idx in range(len(X)):
    status_pred = "Kelas II" if prediksi_akhir[idx] == 1 else "Kelas I"
    status_asli = "Kelas II" if y[idx] == 1 else "Kelas I"
    print(f"Data {idx+1}: Fitur {X[idx]} -> Prediksi: {status_pred} | Target: {status_asli}")

print(f"\nAkurasi Model: {accuracy(y, prediksi_akhir) * 100}%")
