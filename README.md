# README - Image Enhancement and Evaluation System

## Deskripsi Proyek

Proyek ini adalah sistem untuk meningkatkan kualitas gambar yang terdegradasi (blur, pencahayaan rendah, dan bayangan) menggunakan teknik pengolahan citra digital. Sistem ini mengevaluasi kualitas gambar sebelum dan sesudah pemrosesan menggunakan metrik PSNR (Peak Signal-to-Noise Ratio) dan SSIM (Structural Similarity Index).

---

## Struktur Direktori

```
PyCharmMiscProject/
├── dataset/
│   ├── Synthetic/
│   │   ├── Blur/
│   │   │   └── Blur_level_2/          # Gambar dengan blur level 2
│   │   ├── Low illumination/
│   │   │   └── Low_Level_2/           # Gambar pencahayaan rendah level 2
│   │   └── Shadow/
│   │       └── Shadow_level_2/        # Gambar dengan bayangan level 2
│   ├── gt/                            # Ground Truth (gambar referensi asli)
│   └── output/                        # Hasil pemrosesan gambar
├── process.py                         # File utama untuk pemrosesan
└── README.md                          # Dokumentasi ini
```

---

## Dependencies

Pastikan library berikut sudah terinstall:

```bash
pip install opencv-python numpy pandas scikit-image rich matplotlib
```

**Library yang digunakan:**

- `cv2` (OpenCV): Pengolahan citra
- `numpy`: Operasi array dan matriks
- `pandas`: Manipulasi data tabular
- `scikit-image`: Metrik evaluasi (PSNR, SSIM)
- `rich`: Progress bar yang cantik
- `matplotlib`: Visualisasi grafik

---

## Penjelasan Kode Lengkap

### 1. Import Library

```python
import cv2
import numpy as np
import os
import glob
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import re
from rich.progress import Progress
import random
import matplotlib.pyplot as plt
import time
```

**Penjelasan:**

- `cv2`: Library OpenCV untuk pemrosesan gambar
- `numpy`: Untuk operasi matematika pada array
- `os` & `glob`: Navigasi file dan direktori
- `pandas`: Membuat dan menyimpan data dalam format CSV
- `psnr` & `ssim`: Metrik untuk evaluasi kualitas gambar
- `re`: Regular expression untuk ekstraksi nomor dari nama file
- `Progress`: Menampilkan progress bar saat pemrosesan
- `random`: Untuk mengacak urutan file
- `matplotlib.pyplot`: Membuat visualisasi grafik
- `time`: Mengukur waktu pemrosesan

---

### 2. Konfigurasi Direktori dan Target Sampling

```python
input_dirs = {
    "Blur": "dataset/Synthetic/Blur/Blur_level_2",
    "Low_illumination": "dataset/Synthetic/Low illumination/Low_Level_2",
    "Shadow": "dataset/Synthetic/Shadow/Shadow_level_2",
}

gt_dir = "dataset/gt"
output_dir = "dataset/output/"
os.makedirs(output_dir, exist_ok=True)

sample_target = {
    "Blur": 300,
    "Low_illumination": 300,
    "Shadow": 300,
}
```

**Penjelasan:**

- `input_dirs`: Dictionary yang menyimpan path ke direktori untuk setiap kategori degradasi
- `gt_dir`: Direktori ground truth (gambar asli/referensi)
- `output_dir`: Direktori untuk menyimpan hasil pemrosesan
- `os.makedirs()`: Membuat direktori output jika belum ada
- `sample_target`: Target jumlah sampel untuk setiap kategori (masing-masing 300 gambar)

---

### 3. Pengumpulan dan Pengacakan File

```python
categorized_files = {}
for category, d in input_dirs.items():
    files = sorted(glob.glob(os.path.join(d, "*.jpg")))
    random.shuffle(files)
    categorized_files[category] = files

final_samples = []
results = []
```

**Penjelasan:**

- Loop melalui setiap kategori (Blur, Low_illumination, Shadow)
- `glob.glob()`: Mengambil semua file .jpg dari direktori
- `sorted()`: Mengurutkan file berdasarkan nama
- `random.shuffle()`: Mengacak urutan file untuk menghindari bias
- `categorized_files`: Dictionary yang menyimpan daftar file per kategori
- `final_samples`: List untuk menyimpan sampel yang dipilih
- `results`: List untuk menyimpan hasil evaluasi

---

### 4. Fungsi Visualisasi - Plot Bar Metrics

```python
def plot_bar_metrics(df):
    summary = df.groupby("Kategori")[["PSNR Sebelum", "PSNR Sesudah", "SSIM Sebelum", "SSIM Sesudah"]].mean()

    categories = summary.index.tolist()
    x = np.arange(len(categories))
    width = 0.35
```

**Penjelasan:**

- Fungsi untuk membuat grafik batang (bar chart) metrik evaluasi
- `groupby("Kategori")`: Mengelompokkan data berdasarkan kategori
- `.mean()`: Menghitung rata-rata untuk setiap metrik
- `x` dan `width`: Pengaturan posisi dan lebar bar

#### 4.1 Grafik PSNR

```python
    plt.figure(figsize=(10, 5))
    psnr_before = summary["PSNR Sebelum"].values
    psnr_after = summary["PSNR Sesudah"].values

    plt.bar(x - width/2, psnr_before, width, label="PSNR Sebelum")
    plt.bar(x + width/2, psnr_after, width, label="PSNR Sesudah")

    plt.xticks(x, categories)
    plt.ylabel("PSNR")
    plt.title("Rata-rata PSNR per Kategori")
    plt.legend()
    plt.tight_layout()
    plt.show()
```

**Penjelasan:**

- Membuat grafik batang untuk membandingkan PSNR sebelum dan sesudah pemrosesan
- Bar PSNR Sebelum diposisikan sedikit ke kiri, PSNR Sesudah ke kanan
- `plt.xticks()`: Mengatur label sumbu X dengan nama kategori
- `plt.legend()`: Menampilkan legenda

#### 4.2 Grafik SSIM

```python
    plt.figure(figsize=(10, 5))
    ssim_before = summary["SSIM Sebelum"].values
    ssim_after = summary["SSIM Sesudah"].values

    plt.bar(x - width/2, ssim_before, width, label="SSIM Sebelum")
    plt.bar(x + width/2, ssim_after, width, label="SSIM Sesudah")

    plt.xticks(x, categories)
    plt.ylabel("SSIM")
    plt.title("Rata-rata SSIM per Kategori")
    plt.legend()
    plt.tight_layout()
    plt.show()
```

**Penjelasan:**

- Sama seperti grafik PSNR, tetapi untuk metrik SSIM
- SSIM mengukur kesamaan struktural antara gambar (nilai 0-1, semakin tinggi semakin baik)

#### 4.3 Grafik Delta PSNR

```python
    delta_psnr = psnr_after - psnr_before
    plt.figure(figsize=(8,4))
    bars = plt.bar(x, delta_psnr, width*0.6)
    plt.axhline(0, color='black', linewidth=0.6)
    plt.xticks(x, categories)
    plt.ylabel("ΔPSNR (Sesudah - Sebelum)")
    plt.title("Perubahan PSNR rata-rata per Kategori")
    for idx, v in enumerate(delta_psnr):
        plt.text(idx, v + (0.01 * np.sign(v) * max(abs(delta_psnr))), f"{v:.3f}", ha='center', va='bottom' if v>=0 else 'top')
    plt.tight_layout()
    plt.show()
```

**Penjelasan:**

- Menghitung selisih PSNR (sesudah - sebelum) untuk melihat peningkatan
- `plt.axhline(0)`: Garis horizontal di y=0 sebagai referensi
- Loop `for` menambahkan label nilai di atas/bawah setiap bar
- Nilai positif menunjukkan peningkatan kualitas

---

### 5. Fungsi Visualisasi - Plot Distribution

```python
def plot_distribution(df):
    categories = df["Kategori"].unique()

    plt.figure(figsize=(12, 6))
    data_psnr_before = [df[df["Kategori"] == cat]["PSNR Sebelum"] for cat in categories]
    data_psnr_after  = [df[df["Kategori"] == cat]["PSNR Sesudah"] for cat in categories]
```

**Penjelasan:**

- Fungsi untuk membuat boxplot distribusi metrik
- `unique()`: Mendapatkan list kategori unik
- List comprehension untuk mengumpulkan data PSNR per kategori

#### 5.1 Boxplot PSNR

```python
    plt.subplot(1, 2, 1)
    plt.boxplot(data_psnr_before, labels=categories)
    plt.title("Distribusi PSNR Sebelum per Kategori")
    plt.ylabel("PSNR")

    plt.subplot(1, 2, 2)
    plt.boxplot(data_psnr_after, labels=categories)
    plt.title("Distribusi PSNR Sesudah per Kategori")

    plt.tight_layout()
    plt.show()
```

**Penjelasan:**

- `subplot(1, 2, 1)`: Membuat 2 grafik dalam 1 baris, ini grafik pertama
- Boxplot menunjukkan median, kuartil, dan outlier data
- Berguna untuk melihat variasi dan konsistensi hasil

#### 5.2 Boxplot SSIM

```python
    plt.figure(figsize=(12, 6))
    data_ssim_before = [df[df["Kategori"] == cat]["SSIM Sebelum"] for cat in categories]
    data_ssim_after  = [df[df["Kategori"] == cat]["SSIM Sesudah"] for cat in categories]

    plt.subplot(1, 2, 1)
    plt.boxplot(data_ssim_before, labels=categories)
    plt.title("Distribusi SSIM Sebelum per Kategori")
    plt.ylabel("SSIM")

    plt.subplot(1, 2, 2)
    plt.boxplot(data_ssim_after, labels=categories)
    plt.title("Distribusi SSIM Sesudah per Kategori")

    plt.tight_layout()
    plt.show()
```

**Penjelasan:**

- Boxplot yang sama tetapi untuk metrik SSIM
- Membantu melihat konsistensi peningkatan kualitas gambar

---

### 6. Sampling Data

```python
for category, files in categorized_files.items():
    target = sample_target[category]

    if len(files) < target:
        print(f"WARNING: Kategori {category} hanya memiliki {len(files)} file, kurang dari target {target}.")
        chosen = files  # ambil semua
    else:
        chosen = files[:target]

    final_samples.extend(chosen)

random.shuffle(final_samples)
input_files = final_samples
print(f"Total gambar terpilih: {len(input_files)}")
```

**Penjelasan:**

- Loop untuk memilih sampel dari setiap kategori
- Jika file kurang dari target (300), ambil semua file yang ada
- Jika cukup, ambil 300 file pertama (sudah diacak sebelumnya)
- `extend()`: Menambahkan semua file terpilih ke `final_samples`
- `random.shuffle()`: Mengacak urutan final untuk pemrosesan
- Total yang diharapkan: 900 gambar (300 × 3 kategori)

---

### 7. Fungsi Helper

#### 7.1 Extract Category

```python
def extract_category(filename):
    if filename.startswith("Blur_level_2"):
        return "Blur"
    elif filename.startswith("Low_illumination_level_2"):
        return "Low_illumination"
    elif filename.startswith("Shadow_level_2"):
        return "Shadow"
    return "Unknown"
```

**Penjelasan:**

- Menentukan kategori berdasarkan prefix nama file
- Diperlukan karena file dari berbagai kategori sudah diacak
- Return "Unknown" jika tidak cocok dengan pattern

#### 7.2 Extract Number

```python
def extract_number(filename):
    match = re.search(r"\((\d+)\)", filename)
    return int(match.group(1)) if match else -1
```

**Penjelasan:**

- Mengekstrak nomor dari nama file menggunakan regex
- Pattern `\((\d+)\)` mencari angka dalam kurung, contoh: `(123)`
- Nomor ini digunakan untuk mencocokkan dengan ground truth
- Return -1 jika tidak ditemukan angka

---

### 8. Fungsi Unsharp Masking (Tidak Digunakan)

```python
def unsharp_with_laplacian_mask(img, amount=1.5, lap_ksize=3, edge_threshold=10):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    detail = cv2.subtract(img, blur)
    lap = cv2.Laplacian(img, cv2.CV_16S, ksize=lap_ksize)
    lap_abs = cv2.convertScaleAbs(lap)
    _, mask = cv2.threshold(lap_abs, edge_threshold, 255, cv2.THRESH_BINARY)
    mask = mask.astype(np.float32) / 255.0
    sharpened = img.astype(np.float32) + (amount * detail.astype(np.float32) * mask)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened
```

**Penjelasan:**

- Fungsi alternatif untuk sharpening gambar menggunakan Laplacian mask
- **Catatan**: Fungsi ini didefinisikan tetapi tidak digunakan dalam pipeline utama
- Parameter:
  - `amount`: Intensitas sharpening
  - `lap_ksize`: Ukuran kernel Laplacian
  - `edge_threshold`: Threshold untuk deteksi tepi

---

### 9. Main Processing Loop

```python
with Progress() as progress:
    task = progress.add_task("[Image Improvement] Processing....", total=len(input_files))

    for in_path in input_files:
        start_time = time.time()
```

**Penjelasan:**

- `with Progress()`: Context manager untuk progress bar
- `add_task()`: Membuat task dengan total item sesuai jumlah file
- `start_time`: Mencatat waktu mulai untuk setiap gambar

#### 9.1 Load Images

```python
        name = os.path.basename(in_path)
        num = extract_number(name)
        gt_name = f"Ground_Truth ({num}).jpg"
        gt_path = os.path.join(gt_dir, gt_name)

        if not os.path.exists(gt_path):
            print(f"Ground truth tidak ditemukan untuk {name}")
            continue

        img_input = cv2.imread(in_path, cv2.IMREAD_GRAYSCALE)
        img_gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

        if img_gt.shape != img_input.shape:
            img_gt = cv2.resize(img_gt, (img_input.shape[1], img_input.shape[0]))

        height, width = img_input.shape
        image_size = f"{width}x{height}"
```

**Penjelasan:**

- `basename()`: Mendapatkan nama file tanpa path
- `extract_number()`: Mendapatkan nomor untuk mencari ground truth
- `cv2.IMREAD_GRAYSCALE`: Membaca gambar dalam mode grayscale (hitam-putih)
- `cv2.resize()`: Mengubah ukuran ground truth jika berbeda dengan input
- Menyimpan dimensi gambar untuk metadata

#### 9.2 Step 1: Denoising

```python
        img_denoised = cv2.fastNlMeansDenoising(img_input, None, h=10, templateWindowSize=7, searchWindowSize=21)
```

**Penjelasan:**

- **Non-Local Means Denoising**: Mengurangi noise pada gambar
- Parameter:
  - `h=10`: Filter strength (semakin tinggi, semakin banyak noise yang dihilangkan, tapi detail berkurang)
  - `templateWindowSize=7`: Ukuran patch untuk perbandingan pixel
  - `searchWindowSize=21`: Area pencarian pixel yang mirip
- Teknik ini mempertahankan detail lebih baik daripada Gaussian blur

#### 9.3 Step 2: CLAHE (Contrast Enhancement)

```python
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_clahe = clahe.apply(img_denoised)
```

**Penjelasan:**

- **CLAHE** (Contrast Limited Adaptive Histogram Equalization): Meningkatkan kontras
- Parameter:
  - `clipLimit=2.0`: Membatasi amplifikasi kontras untuk menghindari noise
  - `tileGridSize=(8,8)`: Membagi gambar jadi grid 8×8, setiap tile diproses terpisah
- Bagus untuk gambar dengan pencahayaan tidak merata
- Mengatasi masalah Low illumination dan Shadow

#### 9.4 Step 3: Sharpening dengan Edge Detection

```python
        edges = cv2.Canny(img_input, 50, 150)
        lap = cv2.Laplacian(img_clahe, cv2.CV_64F)
        sharp = img_clahe - 0.25 * lap
        img_sharp = np.where(edges > 5, sharp, img_clahe)
        img_sharp = cv2.convertScaleAbs(img_sharp)
```

**Penjelasan:**

- `cv2.Canny()`: Deteksi tepi menggunakan algoritma Canny
  - Threshold 50 (low) dan 150 (high)
- `cv2.Laplacian()`: Operator untuk deteksi tepi dan detail
- `sharp = img_clahe - 0.25 * lap`: Unsharp masking untuk sharpening
  - Mengurangi 25% dari Laplacian untuk meningkatkan ketajaman
- `np.where()`: Hanya aplikasikan sharpening di area yang terdeteksi sebagai edge
  - Jika `edges > 5`, gunakan `sharp`
  - Jika tidak, gunakan `img_clahe` (tanpa sharpening)
- `convertScaleAbs()`: Konversi ke uint8 dan ambil nilai absolut
- **Hasil**: Gambar yang lebih tajam terutama di area tepi/detail

#### 9.5 Save Processed Image

```python
        cv2.imwrite(os.path.join(output_dir, name), img_sharp)
```

**Penjelasan:**

- Menyimpan hasil pemrosesan ke direktori output
- Nama file sama dengan input untuk kemudahan tracking

---

### 10. Evaluation Metrics

#### 10.1 PSNR dan SSIM Sebelum Pemrosesan

```python
        psnr_before = psnr(img_gt, img_input, data_range=255)
        ssim_before = ssim(img_gt, img_input, data_range=255)
```

**Penjelasan:**

- **PSNR** (Peak Signal-to-Noise Ratio):
  - Mengukur rasio antara nilai maksimum pixel dengan noise
  - Satuan: dB (decibels)
  - Semakin tinggi (>30 dB), semakin baik kualitas
  - Formula: `10 * log10(MAX²/MSE)`
- **SSIM** (Structural Similarity Index):
  - Mengukur kesamaan struktur antara dua gambar
  - Nilai: 0 (tidak mirip) sampai 1 (identik)
  - Lebih sesuai dengan persepsi manusia dibanding PSNR
- `data_range=255`: Range pixel untuk gambar 8-bit grayscale

#### 10.2 PSNR dan SSIM Sesudah Pemrosesan

```python
        psnr_after = psnr(img_gt, img_sharp, data_range=255)
        ssim_after = ssim(img_gt, img_sharp, data_range=255)
```

**Penjelasan:**

- Menghitung metrik yang sama untuk gambar hasil pemrosesan
- Membandingkan dengan ground truth untuk evaluasi efektivitas

#### 10.3 Statistical Features

```python
        mean_before = float(np.mean(img_input))
        std_before = float(np.std(img_input))
        mean_after = float(np.mean(img_sharp))
        std_after = float(np.std(img_sharp))
```

**Penjelasan:**

- `np.mean()`: Rata-rata intensitas pixel (brightness)
- `np.std()`: Standar deviasi (variasi intensitas/kontras)
- Statistik ini membantu memahami perubahan karakteristik gambar
- Mean lebih tinggi = gambar lebih terang
- Std lebih tinggi = kontras lebih baik

#### 10.4 Processing Time

```python
        processing_time = time.time() - start_time
```

**Penjelasan:**

- Menghitung waktu pemrosesan untuk setiap gambar
- Penting untuk evaluasi efisiensi algoritma

---

### 11. Save Results

```python
        category = extract_category(name)

        results.append({
            "Nama File": name,
            "Kategori": category,
            "Nomor": num,
            "Ukuran Gambar": image_size,
            "PSNR Sebelum": psnr_before,
            "SSIM Sebelum": ssim_before,
            "PSNR Sesudah": psnr_after,
            "SSIM Sesudah": ssim_after,
            "ΔPSNR": psnr_after - psnr_before,
            "ΔSSIM": ssim_after - ssim_before,
            "Mean Pixel Sebelum": mean_before,
            "Std Pixel Sebelum": std_before,
            "Mean Pixel Sesudah": mean_after,
            "Std Pixel Sesudah": std_after,
            "Waktu Proses (detik)": processing_time
        })

        progress.update(task, advance=1)
```

**Penjelasan:**

- Membuat dictionary dengan semua informasi hasil pemrosesan
- `ΔPSNR` dan `ΔSSIM`: Delta (perubahan) dari sebelum ke sesudah
- `progress.update()`: Memajukan progress bar 1 step
- Semua data disimpan dalam list `results` untuk analisis lebih lanjut

---

### 12. Statistical Analysis and Export

#### 12.1 Create DataFrame

```python
df = pd.DataFrame(results)
summary = df.groupby("Kategori").mean(numeric_only=True)
```

**Penjelasan:**

- Konversi list results menjadi DataFrame pandas
- `groupby("Kategori")`: Mengelompokkan data berdasarkan kategori
- `.mean(numeric_only=True)`: Menghitung rata-rata untuk semua kolom numerik

#### 12.2 Time Statistics

```python
time_stats = df.groupby("Kategori")["Waktu Proses (detik)"].agg(
    Total_Time="sum",
    Average_Time="mean",
    Max_Time="max",
    Min_Time="min"
)
time_stats.to_csv("statistik_waktu_per_kategori.csv")
print("\n=== STATISTIK WAKTU PER KATEGORI ===")
print(time_stats.round(4))
```

**Penjelasan:**

- `agg()`: Agregasi dengan multiple fungsi
  - `Total_Time`: Total waktu pemrosesan per kategori
  - `Average_Time`: Rata-rata waktu per gambar
  - `Max_Time`: Waktu terlama
  - `Min_Time`: Waktu tercepat
- Export ke CSV untuk analisis lebih lanjut
- `.round(4)`: Membulatkan ke 4 desimal

#### 12.3 Total Processing Time

```python
total_processing_time = df["Waktu Proses (detik)"].sum()
print(f"\nTOTAL WAKTU PEMROSESAN: {total_processing_time:.4f} detik")
```

**Penjelasan:**

- Menghitung total waktu untuk semua gambar
- Berguna untuk estimasi waktu jika dijalankan pada dataset lebih besar

#### 12.4 Export Results

```python
df.to_csv("hasil_evaluasi_dataset.csv", index=False)
summary.to_csv("ringkasan_statistik.csv")
```

**Penjelasan:**

- `hasil_evaluasi_dataset.csv`: Hasil detail untuk setiap gambar
- `ringkasan_statistik.csv`: Statistik agregat per kategori
- `index=False`: Tidak menyimpan index sebagai kolom

#### 12.5 Print Results

```python
print("\n=== HASIL PER GAMBAR ===")
print(df.round(4))

print("\n=== STATISTIK KESELURUHAN ===")
print(summary.round(4))
```

**Penjelasan:**

- Menampilkan hasil di console untuk review cepat
- DataFrame sudah dibulatkan untuk readability

#### 12.6 Generate Visualizations

```python
plot_bar_metrics(df)
```

**Penjelasan:**

- Memanggil fungsi untuk membuat semua grafik bar
- Grafik akan ditampilkan secara interaktif

---

## Alur Proses (Workflow)

### Diagram Alur:

```
1. SETUP
   ├── Load konfigurasi direktori
   ├── Buat direktori output
   └── Set target sampling

2. SAMPLING
   ├── Scan file dari 3 kategori
   ├── Shuffle file secara acak
   ├── Ambil 300 sampel per kategori
   └── Shuffle final samples

3. PROCESSING LOOP (untuk setiap gambar)
   │
   ├── Load Input & Ground Truth
   │
   ├── PIPELINE PEMROSESAN:
   │   ├── Step 1: Denoising (fastNlMeansDenoising)
   │   ├── Step 2: Contrast Enhancement (CLAHE)
   │   └── Step 3: Sharpening (Laplacian + Edge Detection)
   │
   ├── EVALUASI:
   │   ├── Hitung PSNR & SSIM (before/after)
   │   ├── Hitung statistik pixel (mean/std)
   │   └── Ukur waktu pemrosesan
   │
   └── Simpan hasil & metadata

4. ANALYSIS & EXPORT
   ├── Buat DataFrame dari results
   ├── Hitung statistik per kategori
   ├── Export ke CSV
   └── Generate visualisasi grafik

5. OUTPUT
   ├── Gambar hasil: dataset/output/
   ├── hasil_evaluasi_dataset.csv
   ├── ringkasan_statistik.csv
   ├── statistik_waktu_per_kategori.csv
   └── Grafik visualisasi (displayed)
```

---

## Pipeline Pemrosesan Gambar

### Teknik yang Digunakan:

#### 1. **Non-Local Means Denoising**

- **Tujuan**: Mengurangi noise tanpa menghilangkan detail
- **Cara kerja**: Mencari pixel yang mirip di seluruh gambar, bukan hanya tetangga lokal
- **Best for**: Blur, Low illumination (yang sering noise)

#### 2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**

- **Tujuan**: Meningkatkan kontras dan brightness
- **Cara kerja**: Histogram equalization pada tile-tile kecil, dengan pembatasan amplifikasi
- **Best for**: Low illumination, Shadow (masalah kontras)

#### 3. **Adaptive Sharpening dengan Edge Detection**

- **Tujuan**: Meningkatkan ketajaman detail
- **Cara kerja**:
  - Deteksi edge dengan Canny
  - Aplikasikan Laplacian sharpening hanya di area edge
  - Area non-edge tetap smooth (menghindari amplifikasi noise)
- **Best for**: Blur, semua kategori yang perlu detail lebih jelas

---

## Metrik Evaluasi

### PSNR (Peak Signal-to-Noise Ratio)

- **Satuan**: dB (decibels)
- **Range**: Biasanya 20-50 dB
- **Interpretasi**:
  - < 20 dB: Kualitas buruk
  - 20-30 dB: Kualitas cukup
  - 30-40 dB: Kualitas baik
  - > 40 dB: Kualitas sangat baik
- **Kelebihan**: Mudah dihitung, standar industri
- **Kekurangan**: Tidak selalu sesuai persepsi manusia

### SSIM (Structural Similarity Index)

- **Range**: 0 (tidak mirip) - 1 (identik)
- **Interpretasi**:
  - < 0.5: Kualitas buruk
  - 0.5-0.8: Kualitas cukup
  - 0.8-0.95: Kualitas baik
  - > 0.95: Kualitas sangat baik
- **Kelebihan**: Lebih sesuai persepsi visual manusia
- **Kekurangan**: Lebih kompleks untuk dihitung

---

## Cara Menjalankan

### Persiapan:

1. **Pastikan struktur direktori sesuai:**

   ```
   dataset/
   ├── Synthetic/Blur/Blur_level_2/*.jpg
   ├── Synthetic/Low illumination/Low_Level_2/*.jpg
   ├── Synthetic/Shadow/Shadow_level_2/*.jpg
   └── gt/Ground_Truth (*).jpg
   ```

2. **Install dependencies:**
   ```bash
   pip install opencv-python numpy pandas scikit-image rich matplotlib
   ```

### Eksekusi:

```bash
python process.py
```

### Output yang Dihasilkan:

1. **File CSV:**

   - `hasil_evaluasi_dataset.csv`: Data lengkap per gambar
   - `ringkasan_statistik.csv`: Statistik rata-rata per kategori
   - `statistik_waktu_per_kategori.csv`: Analisis waktu pemrosesan

2. **Gambar Hasil:**

   - `dataset/output/*.jpg`: Gambar yang sudah diproses

3. **Visualisasi:**
   - Grafik bar PSNR sebelum vs sesudah
   - Grafik bar SSIM sebelum vs sesudah
   - Grafik delta PSNR (perubahan)
   - Boxplot distribusi PSNR
   - Boxplot distribusi SSIM

---

## Interpretasi Hasil

### Yang Diharapkan:

1. **PSNR Sesudah > PSNR Sebelum**: Menunjukkan peningkatan kualitas
2. **SSIM Sesudah > SSIM Sebelum**: Struktur gambar lebih mirip dengan ground truth
3. **ΔPSNR positif**: Semakin besar, semakin efektif algoritma
4. **Mean Pixel Sesudah**:
   - Untuk Low illumination: diharapkan lebih tinggi (lebih terang)
   - Untuk Shadow: diharapkan lebih merata
5. **Std Pixel Sesudah**:
   - Untuk Low illumination: diharapkan lebih tinggi (kontras lebih baik)

---

## Optimisasi dan Pengembangan

### Kemungkinan Perbaikan:

1. **Parameter Tuning:**

   - Sesuaikan parameter CLAHE, denoising untuk setiap kategori
   - Gunakan parameter berbeda untuk Blur, Low illumination, dan Shadow

2. **Machine Learning:**

   - Gunakan deep learning (CNN) untuk enhancement
   - Training model khusus per kategori

3. **Multi-Scale Processing:**

   - Proses gambar pada multiple resolusi
   - Kombinasikan hasil untuk detail lebih baik

4. **Advanced Metrics:**

   - Tambahkan LPIPS (Learned Perceptual Image Patch Similarity)
   - Gunakan VIF (Visual Information Fidelity)

5. **Parallel Processing:**
   - Gunakan multiprocessing untuk mempercepat
   - GPU acceleration dengan CUDA

---

## Troubleshooting

### Error Umum:

1. **"Ground truth tidak ditemukan"**

   - Pastikan nama file ground truth sesuai format: `Ground_Truth (X).jpg`
   - Cek nomor dalam kurung cocok dengan file input

2. **Memory Error:**

   - Kurangi jumlah sampel per kategori
   - Proses batch lebih kecil

3. **Grafik tidak muncul:**

   - Pastikan matplotlib backend sudah dikonfigurasi
   - Jika di server, gunakan `plt.savefig()` instead of `plt.show()`

4. **PSNR/SSIM negatif atau infinity:**
   - Cek dimensi gambar input dan ground truth
   - Pastikan data_range parameter sesuai

---

## Credits

**Author**: [Your Name]  
**Date**: 7 Desember 2025  
**Purpose**: Image Enhancement and Quality Evaluation System  
**Libraries**: OpenCV, NumPy, Pandas, Scikit-Image, Matplotlib, Rich

---

## License

[Specify your license here]

---

## Contact

For questions or issues, please contact: [your-email@example.com]
