
import csv

from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler

# ==================================================
# 1. MEMBUAT SPARK SESSION
# ==================================================

spark = (
    SparkSession.builder
    .appName("FeatureEngineeringBenowo")
    .config("spark.sql.session.timeZone", "Asia/Jakarta")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Lokasi data
input_path = "hdfs://namenode:8020/kualitas-udara/clean/benowo_clean"
output_path = "hdfs://namenode:8020/kualitas-udara/features/benowo_fitur"

# ==================================================
# 2. MEMBACA DATA BERSIH
# ==================================================

df = spark.read.parquet(input_path)

print("Jumlah data awal:", df.count())

# Hanya menggunakan data dengan fitur sensor lengkap
data = df.filter(F.col("fitur_lengkap") == 1)

# Memastikan kolom yang digunakan tidak memiliki nilai NULL
kolom_wajib = [
    "co2", "temp_c", "humidity",
    "jam", "bulan", "hari_minggu",
    "tahun", "label_4kelas", "timestamp"
]

for kolom in kolom_wajib:
    data = data.filter(F.col(kolom).isNotNull())

print("Jumlah data setelah filter:", data.count())

# ==================================================
# 3. FEATURE ENGINEERING WAKTU
# ==================================================

data = (
    data
    .withColumn(
        "jam_sin",
        F.sin(2 * F.lit(3.141592653589793) * F.col("jam") / 24)
    )
    .withColumn(
        "jam_cos",
        F.cos(2 * F.lit(3.141592653589793) * F.col("jam") / 24)
    )
)

print("\nContoh fitur waktu:")
data.select("jam", "jam_sin", "jam_cos").show(5, truncate=False)

# ==================================================
# 4. MENYUSUN TUJUH FITUR INPUT
# ==================================================

fitur_input = [
    "co2",
    "temp_c",
    "humidity",
    "jam_sin",
    "jam_cos",
    "bulan",
    "hari_minggu"
]

assembler = VectorAssembler(
    inputCols=fitur_input,
    outputCol="fitur"
)

data_assembled = assembler.transform(data)

# ==================================================
# 5. PEMBAGIAN DATA LATIH DAN DATA UJI
# ==================================================

train = data_assembled.filter(F.col("tahun") <= 2024)
test = data_assembled.filter(F.col("tahun") == 2025)

jumlah_train = train.count()
jumlah_test = test.count()

print("\n=== PEMBAGIAN DATA ===")
print("Jumlah data latih (2022-2024):", jumlah_train)
print("Jumlah data uji (2025):", jumlah_test)

if jumlah_train == 0 or jumlah_test == 0:
    raise ValueError("Data latih atau data uji kosong. Periksa kolom tahun.")

# ==================================================
# 6. STANDARD SCALER
# FIT HANYA MENGGUNAKAN DATA LATIH
# ==================================================

scaler = StandardScaler(
    inputCol="fitur",
    outputCol="fitur_scaled",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(train.select("fitur"))

# Model scaler yang sama diterapkan ke seluruh data
data_scaled = scaler_model.transform(data_assembled)

print("\nStandardScaler berhasil di-fit menggunakan data latih.")

# ==================================================
# 7. BASELINE AKURASI
# ==================================================

# Menentukan kelas mayoritas dari data latih
kelas_mayoritas = (
    train.groupBy("label_4kelas")
    .count()
    .orderBy(F.desc("count"))
    .first()
)

label_mayoritas = kelas_mayoritas["label_4kelas"]

# Mengukur akurasi jika semua data uji diprediksi sebagai kelas mayoritas
jumlah_prediksi_benar = (
    test.filter(F.col("label_4kelas") == label_mayoritas)
    .count()
)

baseline_accuracy = jumlah_prediksi_benar / jumlah_test

print("\n=== BASELINE ACCURACY ===")
print("Kelas mayoritas data latih:", label_mayoritas)
print("Jumlah prediksi benar:", jumlah_prediksi_benar)
print("Jumlah data uji:", jumlah_test)
print("Baseline accuracy:", round(baseline_accuracy * 100, 2), "%")

# ==================================================
# 8. DISTRIBUSI KELAS DATA LATIH DAN DATA UJI
# ==================================================

distribusi_train = (
    train.groupBy("label_4kelas")
    .count()
    .withColumn("dataset", F.lit("train"))
)

distribusi_test = (
    test.groupBy("label_4kelas")
    .count()
    .withColumn("dataset", F.lit("test"))
)

distribusi = distribusi_train.unionByName(distribusi_test)

total_per_dataset = (
    distribusi.groupBy("dataset")
    .agg(F.sum("count").alias("total"))
)

distribusi = (
    distribusi
    .join(total_per_dataset, on="dataset")
    .withColumn(
        "persentase",
        F.round(F.col("count") / F.col("total") * 100, 2)
    )
    .select("dataset", "label_4kelas", "count", "persentase")
    .orderBy("dataset", "label_4kelas")
)

print("\n=== DISTRIBUSI KELAS ===")
distribusi.show(20, truncate=False)

# Simpan distribusi kelas ke reports lokal
rows = distribusi.collect()

with open(
    "/reports/distribusi_kelas_train_test.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["dataset", "label_4kelas", "count", "persentase"]
    )
    writer.writeheader()

    for row in rows:
        writer.writerow(row.asDict())

# Simpan ringkasan baseline
with open(
    "/reports/baseline_accuracy.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Kelas mayoritas train: {label_mayoritas}\n")
    file.write(f"Jumlah data train: {jumlah_train}\n")
    file.write(f"Jumlah data test: {jumlah_test}\n")
    file.write(f"Prediksi benar: {jumlah_prediksi_benar}\n")
    file.write(f"Baseline accuracy: {baseline_accuracy * 100:.2f}%\n")

# ==================================================
# 9. MEMILIH KOLOM OUTPUT
# ==================================================

hasil = data_scaled.select(
    "timestamp",
    "tahun",
    "label_4kelas",
    "fitur",
    "fitur_scaled"
)

print("\n=== SKEMA OUTPUT ===")
hasil.printSchema()

print("Jumlah data output:", hasil.count())

# ==================================================
# 10. MENYIMPAN KE HDFS DALAM FORMAT PARQUET
# ==================================================

hasil.write.mode("overwrite").parquet(output_path)

print("\nFeature Engineering berhasil!")
print("Output HDFS:", output_path)

spark.stop()
