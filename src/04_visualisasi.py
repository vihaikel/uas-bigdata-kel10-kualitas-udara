"""Visualisasi hasil analisis Spark (03_analisis.py).

Dijalankan dari root proyek:  python src/04_visualisasi.py
Di dalam container Spark   :  python src/04_visualisasi.py --report-dir /reports
"""
import os
import argparse

import matplotlib
matplotlib.use("Agg")  # simpan ke file saja, tanpa jendela
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--report-dir", default="/reports")
args = ap.parse_args()

report_dir = args.report_dir
os.makedirs(report_dir, exist_ok=True)

# Nama kelas (sesuaikan dengan definisi label di 02_preprocess_spark.py)
NAMA_KELAS = [
    "Good (0-50)",
    "Moderate (51-100)",
    "Unhealthy for Sensitive (101-150)",
    "Unhealthy (>150)",
]


def baca(nama):
    return pd.read_csv(os.path.join(report_dir, nama))


def simpan(nama):
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, nama), dpi=300)
    plt.close()
    print(f"Tersimpan: {os.path.join(report_dir, nama)}")


harian = baca("analisis_harian.csv")
bulanan = baca("analisis_bulanan.csv")
korelasi = baca("analisis_korelasi.csv")

# ==========================================
# GRAFIK 1: RATA-RATA PM2.5 BERDASARKAN JAM
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(harian["jam"], harian["rata_pm25"], marker="o")
plt.title("Rata-rata PM2.5 Berdasarkan Jam")
plt.xlabel("Jam")
plt.ylabel("Rata-rata PM2.5 (µg/m³)")
plt.xticks(range(24))
plt.grid(True, alpha=0.3)
simpan("grafik_pola_harian.png")

# ==========================================
# GRAFIK 2: PERSENTASE KELAS BERDASARKAN JAM
# ==========================================
kolom_kelas = [f"kelas_{i}_persen" for i in range(4)]
fig, ax = plt.subplots(figsize=(12, 6))
harian.plot(x="jam", y=kolom_kelas, kind="bar", stacked=True, ax=ax)
ax.set_title("Persentase Kelas Kualitas Udara Berdasarkan Jam")
ax.set_xlabel("Jam")
ax.set_ylabel("Persentase (%)")
ax.legend(NAMA_KELAS, title="Kelas AQI", loc="upper left",
          bbox_to_anchor=(1.01, 1))
simpan("grafik_kelas_harian.png")

# ==========================================
# GRAFIK 3: RATA-RATA PM2.5 BERDASARKAN BULAN
# ==========================================
plt.figure(figsize=(10, 5))
plt.bar(bulanan["bulan"], bulanan["rata_pm25"])
plt.title("Rata-rata PM2.5 Berdasarkan Bulan")
plt.xlabel("Bulan")
plt.ylabel("Rata-rata PM2.5 (µg/m³)")
plt.xticks(range(1, 13))
plt.grid(axis="y", alpha=0.3)
simpan("grafik_pola_bulanan.png")

# ==========================================
# GRAFIK 4: KORELASI FITUR TERHADAP TARGET
# ==========================================
k = korelasi.copy().sort_values("korelasi_pearson")
posisi = range(len(k))
tinggi = 0.38
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh([p - tinggi / 2 for p in posisi], k["korelasi_pearson"], height=tinggi,
        label="Pearson vs AQI US")
if "korelasi_spearman_label" in k.columns:
    ax.barh([p + tinggi / 2 for p in posisi], k["korelasi_spearman_label"],
            height=tinggi, label="Spearman vs label 4 kelas")
etiket = [
    f"{f} (bukan fitur)" if "referensi" in str(p) else f
    for f, p in zip(k["sensor_1"], k.get("peran", ["fitur"] * len(k)))
]
ax.set_yticks(list(posisi))
ax.set_yticklabels(etiket)
ax.set_title("Korelasi Fitur Model terhadap Target (AQI US / Label)")
ax.set_xlabel("Koefisien Korelasi")
ax.axvline(0, linewidth=0.8, color="black")
ax.set_xlim(-1, 1)
ax.grid(axis="x", alpha=0.3)
ax.legend(loc="lower right")
simpan("grafik_korelasi_sensor.png")

print("Semua grafik berhasil dibuat!")