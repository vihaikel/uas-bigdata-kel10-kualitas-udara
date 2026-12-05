

import os
import csv

from pyspark.sql import SparkSession, functions as F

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

# Fungsi untuk menyimpan hasil Spark DataFrame menjadi CSV
def save_csv(dataframe, filename):
    rows = dataframe.collect()

    if not rows:
        print(f"Tidak ada data untuk {filename}")
        return

    path = os.path.join(output_dir, filename)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].asDict().keys()
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row.asDict())

    print(f"Berhasil menyimpan: {path}")


# ==================================================
# ANALISIS 1: POLA HARIAN BERDASARKAN JAM
# ==================================================

print("\n=== ANALISIS POLA HARIAN ===")

harian = (
    data.groupBy("jam")
    .agg(
        F.round(F.avg("pm25"), 2).alias("rata_pm25"),
        F.count("*").alias("jumlah_data"),

        *[
            F.round(
                F.sum(
                    F.when(F.col("label_4kelas") == i, 1).otherwise(0)
                ) / F.count("*") * 100,
                2
            ).alias(f"kelas_{i}_persen")
            for i in range(4)
        ]
    )
    .orderBy("jam")
)

harian.show(24, truncate=False)
save_csv(harian, "analisis_harian.csv")


# ==================================================
# ANALISIS 2: POLA BULANAN
# ==================================================

print("\n=== ANALISIS POLA BULANAN ===")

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
# ANALISIS 3: KORELASI ANTAR SENSOR
# ==================================================

print("\n=== ANALISIS KORELASI SENSOR ===")

kolom_sensor = ["pm25", "co2", "temp_c", "humidity"]

pasangan = [
    ("pm25", "co2"),
    ("pm25", "temp_c"),
    ("pm25", "humidity"),
    ("co2", "temp_c"),
    ("co2", "humidity"),
    ("temp_c", "humidity")
]

hasil_korelasi = []

for kolom_x, kolom_y in pasangan:
    nilai = data.stat.corr(kolom_x, kolom_y, method="pearson")

    hasil_korelasi.append({
        "sensor_1": kolom_x,
        "sensor_2": kolom_y,
        "korelasi_pearson": round(nilai, 4)
    })

path_korelasi = os.path.join(output_dir, "analisis_korelasi.csv")

with open(path_korelasi, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["sensor_1", "sensor_2", "korelasi_pearson"]
    )
    writer.writeheader()
    writer.writerows(hasil_korelasi)

for hasil in hasil_korelasi:
    print(hasil)

print("\nSemua analisis selesai.")

spark.stop()
