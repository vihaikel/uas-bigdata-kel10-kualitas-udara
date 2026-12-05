
from pyspark.sql import SparkSession, functions as F

# ==================================================
# 1. MEMBUAT SPARK SESSION
# ==================================================

spark = (
    SparkSession.builder
    .appName("CekDatasetBenowo")
    .config("spark.sql.session.timeZone", "Asia/Jakarta")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# ==================================================
# 2. MEMBACA DATA PARQUET DARI HDFS
# ==================================================

path = "hdfs://namenode:8020/kualitas-udara/clean/benowo_clean"

df = spark.read.parquet(path)

# ==================================================
# 3. MEMERIKSA STRUKTUR DATA
# ==================================================

print("\n========== STRUKTUR DATA ==========")
df.printSchema()

# ==================================================
# 4. MENGHITUNG JUMLAH DATA
# ==================================================

print("\n========== JUMLAH DATA ==========")
print("Total data:", df.count())

# ==================================================
# 5. MENAMPILKAN SAMPEL DATA
# ==================================================

print("\n========== 5 DATA PERTAMA ==========")

df.select(
    "timestamp",
    "pm25",
    "co2",
    "temp_c",
    "humidity",
    "tahun",
    "bulan",
    "jam",
    "hari_minggu",
    "fitur_lengkap"
).show(5, truncate=False)

# ==================================================
# 6. MEMERIKSA DISTRIBUSI TAHUN
# ==================================================

print("\n========== DISTRIBUSI TAHUN ==========")

df.groupBy("tahun") \
    .count() \
    .orderBy("tahun") \
    .show()

# ==================================================
# 7. MEMERIKSA KELENGKAPAN FITUR
# ==================================================

print("\n========== DISTRIBUSI FITUR LENGKAP ==========")

df.groupBy("fitur_lengkap") \
    .count() \
    .orderBy("fitur_lengkap") \
    .show()

# ==================================================
# 8. MEMERIKSA RENTANG TIMESTAMP
# ==================================================

print("\n========== RENTANG TIMESTAMP ==========")

df.agg(
    F.min("timestamp").alias("timestamp_awal"),
    F.max("timestamp").alias("timestamp_akhir")
).show(truncate=False)

# ==================================================
# 9. MEMBANDINGKAN KOMPONEN WAKTU
# ==================================================

print("\n========== VALIDASI KOMPONEN WAKTU ==========")

cek_waktu = df.select(
    "timestamp",
    "tahun",
    "bulan",
    "jam",
    F.year("timestamp").alias("tahun_timestamp"),
    F.month("timestamp").alias("bulan_timestamp"),
    F.hour("timestamp").alias("jam_timestamp")
)

cek_waktu.show(5, truncate=False)

# Menghitung jumlah ketidaksesuaian
tidak_sesuai = cek_waktu.filter(
    (F.col("tahun") != F.col("tahun_timestamp")) |
    (F.col("bulan") != F.col("bulan_timestamp")) |
    (F.col("jam") != F.col("jam_timestamp"))
).count()

print("Jumlah data dengan komponen waktu tidak sesuai:", tidak_sesuai)

# ==================================================
# 10. MENUTUP SPARK
# ==================================================

spark.stop()

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("CekDatasetBenowo") \
    .getOrCreate()

path = "hdfs://namenode:8020/kualitas-udara/clean/benowo_clean"

df = spark.read.parquet(path)

print("\n=== STRUKTUR DATA ===")
df.printSchema()

print("\n=== JUMLAH DATA ===")
print(df.count())

print("\n=== 5 DATA PERTAMA ===")
df.show(5, truncate=False)

print("\n=== DISTRIBUSI TAHUN ===")
df.groupBy("tahun").count().orderBy("tahun").show()

print("\n=== DISTRIBUSI FITUR LENGKAP ===")
df.groupBy("fitur_lengkap").count().show()

spark.stop()
