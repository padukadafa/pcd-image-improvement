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

categorized_files = {}
for category, d in input_dirs.items():
    files = sorted(glob.glob(os.path.join(d, "*.jpg")) )
    random.shuffle(files)
    categorized_files[category] = files

final_samples = []
results = []


def plot_bar_metrics(df):
    summary = df.groupby("Kategori")[["PSNR Sebelum", "PSNR Sesudah", "SSIM Sebelum", "SSIM Sesudah"]].mean()

    categories = summary.index.tolist()
    x = np.arange(len(categories))
    width = 0.35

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
def plot_distribution(df):
    categories = df["Kategori"].unique()

    plt.figure(figsize=(12, 6))
    data_psnr_before = [df[df["Kategori"] == cat]["PSNR Sebelum"] for cat in categories]
    data_psnr_after  = [df[df["Kategori"] == cat]["PSNR Sesudah"] for cat in categories]

    plt.subplot(1, 2, 1)
    plt.boxplot(data_psnr_before, labels=categories)
    plt.title("Distribusi PSNR Sebelum per Kategori")
    plt.ylabel("PSNR")

    plt.subplot(1, 2, 2)
    plt.boxplot(data_psnr_after, labels=categories)
    plt.title("Distribusi PSNR Sesudah per Kategori")

    plt.tight_layout()
    plt.show()

    # ----- SSIM -----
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

def extract_category(filename):
    if filename.startswith("Blur_level_2"):
        return "Blur"
    elif filename.startswith("Low_illumination_level_2"):
        return "Low_illumination"
    elif filename.startswith("Shadow_level_2"):
        return "Shadow"
    return "Unknown"

def extract_number(filename):
    match = re.search(r"\((\d+)\)", filename)
    return int(match.group(1)) if match else -1
def unsharp_with_laplacian_mask(img, amount=1.5, lap_ksize=3, edge_threshold=10):
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    detail = cv2.subtract(img, blur)

    lap = cv2.Laplacian(img, cv2.CV_16S, ksize=lap_ksize)
    lap_abs = cv2.convertScaleAbs(lap)

    _, mask = cv2.threshold(lap_abs, edge_threshold, 255, cv2.THRESH_BINARY)
    mask = mask.astype(np.float32) / 255.0  # normalize to 0–1

    sharpened = img.astype(np.float32) + (amount * detail.astype(np.float32) * mask)

    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened

with Progress() as progress:
    task = progress.add_task("[Image Improvement] Processing....", total=len(input_files))

    for in_path in input_files:
        start_time = time.time()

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

        img_denoised = cv2.fastNlMeansDenoising(img_input, None, h=10, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_clahe = clahe.apply(img_denoised)

        edges = cv2.Canny(img_input, 50, 150)
        lap = cv2.Laplacian(img_clahe, cv2.CV_64F)
        sharp = img_clahe - 0.25 * lap
        img_sharp = np.where(edges > 5, sharp, img_clahe)
        img_sharp = cv2.convertScaleAbs(img_sharp)

        cv2.imwrite(os.path.join(output_dir, name), img_sharp)

        psnr_before = psnr(img_gt, img_input, data_range=255)
        ssim_before = ssim(img_gt, img_input, data_range=255)

        psnr_after = psnr(img_gt, img_sharp, data_range=255)
        ssim_after = ssim(img_gt, img_sharp, data_range=255)

        mean_before = float(np.mean(img_input))
        std_before = float(np.std(img_input))
        mean_after = float(np.mean(img_sharp))
        std_after = float(np.std(img_sharp))

        processing_time = time.time() - start_time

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
df = pd.DataFrame(results)
summary = df.groupby("Kategori").mean(numeric_only=True)
time_stats = df.groupby("Kategori")["Waktu Proses (detik)"].agg(
    Total_Time="sum",
    Average_Time="mean",
    Max_Time="max",
    Min_Time="min"
)
time_stats.to_csv("statistik_waktu_per_kategori.csv")
print("\n=== STATISTIK WAKTU PER KATEGORI ===")
print(time_stats.round(4))
total_processing_time = df["Waktu Proses (detik)"].sum()
print(f"\nTOTAL WAKTU PEMROSESAN: {total_processing_time:.4f} detik")

df.to_csv("hasil_evaluasi_dataset.csv", index=False)
summary.to_csv("ringkasan_statistik.csv")
print("\n=== HASIL PER GAMBAR ===")
print(df.round(4))

print("\n=== STATISTIK KESELURUHAN ===")
print(summary.round(4))
plot_bar_metrics(df)
