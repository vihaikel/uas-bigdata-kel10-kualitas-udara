import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--report-dir", default="reports")   # default: folder reports di root proyek
args = ap.parse_args()

report_dir = args.report_dir
os.makedirs(report_dir, exist_ok=True)

# Membaca hasil analisis Spark
harian = pd.read_csv(f"{report_dir}/analisis_harian.csv")
bulanan = pd.read_csv(f"{report_dir}/analisis_bulanan.csv")
korelasi = pd.read_csv(f"{report_dir}/analisis_korelasi.csv")

# ==========================================
# GRAFIK 1: RATA-RATA PM2.5 BERDASARKAN JAM
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    harian["jam"],
    harian["rata_pm25"],
    marker="o"
)

plt.title("Rata-rata PM2.5 Berdasarkan Jam")
plt.xlabel("Jam")
plt.ylabel("Rata-rata PM2.5")
plt.xticks(range(24))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(f"{report_dir}/grafik_pola_harian.png", dpi=300)
plt.close()


# ==========================================
# GRAFIK 2: PERSENTASE KELAS BERDASARKAN JAM
# ==========================================

kolom_kelas = [
    "kelas_0_persen",
    "kelas_1_persen",
    "kelas_2_persen",
    "kelas_3_persen"
]

plt.figure(figsize=(12, 6))

harian.plot(
    x="jam",
    y=kolom_kelas,
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Persentase Kelas Kualitas Udara Berdasarkan Jam")
plt.xlabel("Jam")
plt.ylabel("Persentase (%)")
plt.legend(
    ["Kelas 0", "Kelas 1", "Kelas 2", "Kelas 3"],
    title="Kelas AQI"
)
plt.tight_layout()

plt.savefig(f"{report_dir}/grafik_kelas_harian.png", dpi=300)
plt.close()


# ==========================================
# GRAFIK 3: RATA-RATA PM2.5 BERDASARKAN BULAN
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(
    bulanan["bulan"],
    bulanan["rata_pm25"]
)

plt.title("Rata-rata PM2.5 Berdasarkan Bulan")
plt.xlabel("Bulan")
plt.ylabel("Rata-rata PM2.5")
plt.xticks(range(1, 13))
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(f"{report_dir}/grafik_pola_bulanan.png", dpi=300)
plt.close()


# ==========================================
# GRAFIK 4: KORELASI ANTAR SENSOR
# ==========================================

plt.figure(figsize=(10, 6))

label_pasangan = (
    korelasi["sensor_1"] + " vs " + korelasi["sensor_2"]
)

plt.barh(
    label_pasangan,
    korelasi["korelasi_pearson"]
)

plt.title("Korelasi Pearson Antarvariabel Sensor")
plt.xlabel("Koefisien Korelasi")
plt.ylabel("Pasangan Variabel")
plt.axvline(0, linewidth=0.8)
plt.xlim(-1, 1)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(f"{report_dir}/grafik_korelasi_sensor.png", dpi=300)
plt.close()

print("Semua grafik berhasil dibuat!")

