"""Analisis data kualitas udara Benowo dengan Spark.

Analisis 1 : pola harian berdasarkan jam            (DataFrame API)
Analisis 2 : pola bulanan                           (DataFrame API)
Analisis 3 : korelasi fitur model terhadap target   (DataFrame API + MLlib Correlation)
"""
import os
import csv
import math

from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation

# 1. Membuat SparkSession
spark = (
    SparkSession.builder
    .appName("AnalisisKualitasUdaraBenowo")
    .config("spark.sql.session.timeZone", "Asia/Jakarta")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# 2. Membaca data bersih dari HDFS
input_path = "hdfs://namenode:8020/kualitas-udara/clean/benowo_clean"
output_dir = "/reports"

df = spark.read.parquet(input_path)

# Hanya data dengan fitur sensor lengkap
data = df.filter(F.col("fitur_lengkap") == 1)

os.makedirs(output_dir, exist_ok=True)


def save_csv(dataframe, filename):
    """Simpan hasil Spark DataFrame (kecil) menjadi CSV."""
    rows = dataframe.collect()
    if not rows:
        print(f"Tidak ada data untuk {filename}")
        return
    path = os.path.join(output_dir, filename)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].asDict().keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.asDict())
    print(f"Berhasil menyimpan: {path}")


# ==================================================
# ANALISIS 1: POLA HARIAN BERDASARKAN JAM (DataFrame API)
# ==================================================
print("\n=== ANALISIS 1: POLA HARIAN ===")

harian = (
    data.groupBy("jam")
    .agg(
        F.round(F.avg("pm25"), 2).alias("rata_pm25"),
        F.count("*").alias("jumlah_data"),
        *[
            F.round(
                F.sum(F.when(F.col("label_4kelas") == i, 1).otherwise(0))
                / F.count("*") * 100, 2
            ).alias(f"kelas_{i}_persen")
            for i in range(4)
        ]
    )
    .orderBy("jam")
)
harian.show(24, truncate=False)
save_csv(harian, "analisis_harian.csv")


# ==================================================
# ANALISIS 2: POLA BULANAN (DataFrame API)
# ==================================================
print("\n=== ANALISIS 2: POLA BULANAN ===")

bulanan = (
    data.groupBy("bulan")
    .agg(
        F.round(F.avg("pm25"), 2).alias("rata_pm25"),
        F.round(F.avg("co2"), 2).alias("rata_co2"),
        F.round(F.avg("temp_c"), 2).alias("rata_suhu"),
        F.round(F.avg("humidity"), 2).alias("rata_kelembapan"),
        F.count("*").alias("jumlah_data")
    )
    .orderBy("bulan")
)
bulanan.show(12, truncate=False)
save_csv(bulanan, "analisis_bulanan.csv")


# ==================================================
# ANALISIS 3: KORELASI FITUR MODEL TERHADAP TARGET (DataFrame API)
# ==================================================
print("\n=== ANALISIS 3: KORELASI FITUR vs TARGET ===")

d = (data
     .withColumn("jam_sin", F.sin(2 * math.pi * F.col("jam") / 24))
     .withColumn("jam_cos", F.cos(2 * math.pi * F.col("jam") / 24))
     .withColumn("bulan_sin", F.sin(2 * math.pi * F.col("bulan") / 12))
     .withColumn("bulan_cos", F.cos(2 * math.pi * F.col("bulan") / 12))
     .withColumn("hari_minggu", F.dayofweek("timestamp")))

fitur = ["co2", "temp_c", "humidity", "jam_sin", "jam_cos",
         "bulan_sin", "bulan_cos", "hari_minggu"]
referensi = ["pm25"]  # BUKAN fitur: bukti kebocoran label
kolom = fitur + referensi + ["aqi_us", "label_4kelas"]

vec = (VectorAssembler(inputCols=kolom, outputCol="v", handleInvalid="skip")
       .transform(d).select("v"))
pear = Correlation.corr(vec, "v", "pearson").head()[0].toArray()
spear = Correlation.corr(vec, "v", "spearman").head()[0].toArray()
i_aqi, i_lab = kolom.index("aqi_us"), kolom.index("label_4kelas")

hasil_korelasi = []
for k, c in enumerate(fitur + referensi):
    hasil_korelasi.append({
        "sensor_1": c,
        "sensor_2": "aqi_us",
        "korelasi_pearson": round(float(pear[k][i_aqi]), 4),
        "korelasi_spearman_label": round(float(spear[k][i_lab]), 4),
        "peran": "fitur" if c in fitur else "referensi (bukan fitur)",
    })

path_korelasi = os.path.join(output_dir, "analisis_korelasi.csv")
with open(path_korelasi, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(hasil_korelasi[0].keys()))
    writer.writeheader()
    writer.writerows(hasil_korelasi)
for h in hasil_korelasi:
    print(h)

print("\nSemua analisis selesai.")
spark.stop()