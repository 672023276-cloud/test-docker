# Menggunakan image resmi Python 3.13 versi ringan
FROM python:3.13-slim

# Menentukan folder kerja di dalam container
WORKDIR /app

# Menyalin dan menginstal requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Menginstal PyTorch versi CPU (ringan dan cocok untuk semua laptop)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Menyalin seluruh kode proyek ke dalam container
COPY . .

# Perintah utama yang dijalankan saat container aktif
CMD ["python", "main.py"]