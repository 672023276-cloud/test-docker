import torch
import torch.nn as nn

# 1. Cek versi PyTorch dan ketersediaan perangkat (CPU/GPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch versi: {torch.__version__}")
print(f"Berjalan menggunakan perangkat: {device.upper()}\n")

# 2. Siapkan data latih sederhana (pola y = 2x + 1)
X_train = torch.tensor([[1.0], [2.0], [3.0], [4.0]], device=device)
y_train = torch.tensor([[3.0], [5.0], [7.0], [9.0]], device=device)

# 3. Definisikan model Linear sederhana (1 input -> 1 output)
model = nn.Linear(in_features=1, out_features=1).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 4. Proses pelatihan (Training loop)
print("Memulai pelatihan model...")
for epoch in range(500):
    # Forward pass
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)

    # Backward pass & optimasi
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f"Pelatihan selesai! Loss akhir: {loss.item():.6f}\n")

# 5. Uji prediksi untuk angka baru (misal x = 10 -> harapan hasil ~21)
with torch.no_grad():
    x_test = torch.tensor([[10.0]], device=device)
    hasil = model(x_test)
    print(f"Prediksi untuk x = 10 adalah: {hasil.item():.2f}")