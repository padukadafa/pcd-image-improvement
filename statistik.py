import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1️⃣ Baca CSV
df = pd.read_csv("hasil_evaluasi_dataset.csv")


# 2️⃣ Fungsi untuk plot bar chart
def plot_bar_metrics_from_csv(df):
    categories = df["Kategori"].unique()

    # Hitung rata-rata per kategori
    summary = df.groupby("Kategori")[["PSNR Sebelum", "PSNR Sesudah", "SSIM Sebelum", "SSIM Sesudah"]].mean()

    x = np.arange(len(categories))  # posisi kategori di sumbu X
    width = 0.2  # lebar bar

    # Plot PSNR
    plt.figure(figsize=(10, 5))
    plt.bar(x - width, summary["PSNR Sebelum"], width, label="PSNR Sebelum", color='skyblue')
    plt.bar(x, summary["PSNR Sesudah"], width, label="PSNR Sesudah", color='orange')
    plt.xticks(x, categories)
    plt.ylabel("PSNR")
    plt.title("Rata-rata PSNR per Kategori")
    plt.legend()
    plt.show()

    # Plot SSIM
    plt.figure(figsize=(10, 5))
    plt.bar(x - width, summary["SSIM Sebelum"], width, label="SSIM Sebelum", color='skyblue')
    plt.bar(x, summary["SSIM Sesudah"], width, label="SSIM Sesudah", color='orange')
    plt.xticks(x, categories)
    plt.ylabel("SSIM")
    plt.title("Rata-rata SSIM per Kategori")
    plt.legend()
    plt.show()


# 3️⃣ Panggil fungsi
plot_bar_metrics_from_csv(df)
