"""
TAHAP 2 - Pra-pemrosesan dengan Apache Spark (disesuaikan dengan repo kel10).

INPUT : /kualitas-udara/processed/airquality_benowo_clean.csv   (di HDFS)
OUTPUT: /kualitas-udara/clean/benowo_clean  (Parquet, di HDFS)  -> dipakai tahap analisis & model
        laporan_pembersihan.md              (lokal)             -> bahan Metode & Hasil di artikel

Jalankan di container Spark (satu baris):
  docker exec spark /opt/spark/bin/spark-submit /src/02_preprocess_spark.py

Uji lokal tanpa HDFS (opsional):
  python src/02_preprocess_spark.py --input data/processed/airquality_benowo_clean.csv \
        --output /tmp/benowo_clean --report /tmp/laporan.md
"""
import argparse
from pyspark.sql import SparkSession, functions as F, types as T

ap = argparse.ArgumentParser()
ap.add_argument("--input",  default="hdfs://namenode:8020/kualitas-udara/processed/airquality_benowo_merged.csv")
ap.add_argument("--output", default="hdfs://namenode:8020/kualitas-udara/clean/benowo_clean")
ap.add_argument("--report", default="/reports/laporan_pembersihan.md")
args = ap.parse_args()

# Batas kewajaran (keputusan tim -> jelaskan & benarkan di artikel).
# Kolom WAJIB di luar batas  -> baris dibuang.
# Kolom OPSIONAL di luar batas -> diubah NULL (baris tetap dipakai).
LIMITS = {"aqi_us": (0, 500), "pm25": (0, 1000), "pm10": (0, 1000), "pm1": (0, 1000),
          "co2": (300, 5000), "temp_c": (15, 45), "humidity": (0, 100)}

spark = (SparkSession.builder.appName("tahap2_preprocessing")
         .config("spark.sql.session.timeZone", "Asia/Jakarta").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ------------------------------------------------------------------ 1. BACA
schema = T.StructType([
    T.StructField("timestamp", T.TimestampType()),
    T.StructField("aqi_us",    T.DoubleType()),
    T.StructField("aqi_cn",    T.DoubleType()),
    T.StructField("pm25",      T.DoubleType()),
    T.StructField("pm10",      T.DoubleType()),
    T.StructField("pm1",       T.DoubleType()),
    T.StructField("co2",       T.DoubleType()),
    T.StructField("temp_c",    T.DoubleType()),
    T.StructField("temp_f",    T.DoubleType()),
    T.StructField("humidity",  T.DoubleType()),
])
df = spark.read.csv(args.input, header=True, schema=schema)
print("== Skema =="); df.printSchema()
n_awal = df.count()
print("Jumlah baris awal:", n_awal)

# ------------------------------------------------------- 2. NILAI KOSONG
kosong = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
print("Nilai kosong per kolom:", kosong)

# ---------------------------------------------------------- 3. DUPLIKAT
df = df.drop("temp_f")                      # temp_f = temp_c dalam Fahrenheit
df = df.dropDuplicates(["timestamp"])
n_dedup = df.count()

# ------------------------------------- 4. DATA TIDAK VALID (kolom wajib)
n_null_wajib = df.filter(F.col("timestamp").isNull() | F.col("aqi_us").isNull()
                         | F.col("pm25").isNull() | F.col("pm10").isNull()).count()
df = df.filter(F.col("timestamp").isNotNull()
               & F.col("aqi_us").between(*LIMITS["aqi_us"])
               & F.col("pm25").between(*LIMITS["pm25"])
               & F.col("pm10").between(*LIMITS["pm10"]))
n_valid = df.count()

# -------- 5. NILAI TIDAK WAJAR di kolom opsional -> NULL (baris dipertahankan)
diset_null = {}
for c in ["pm1", "co2", "temp_c", "humidity"]:
    lo, hi = LIMITS[c]
    luar = F.col(c).isNotNull() & ~F.col(c).between(lo, hi)
    diset_null[c] = df.filter(luar).count()
    df = df.withColumn(c, F.when(luar, F.lit(None)).otherwise(F.col(c)))

# --------------------------------------------- 6. LABEL & FITUR WAKTU
df = (df
  .withColumn("aqi_us", F.col("aqi_us").cast("int"))
  .withColumn("aqi_cn", F.col("aqi_cn").cast("int"))
  .withColumn("kategori_aqi",                                   # kategori US AQI (EPA)
      F.when(F.col("aqi_us") <= 50,  "Good")
       .when(F.col("aqi_us") <= 100, "Moderate")
       .when(F.col("aqi_us") <= 150, "Unhealthy_Sensitive")
       .when(F.col("aqi_us") <= 200, "Unhealthy")
       .when(F.col("aqi_us") <= 300, "Very_Unhealthy")
       .otherwise("Hazardous"))
  .withColumn("label_4kelas",                                   # kelas sangat jarang digabung ke 3
      F.when(F.col("aqi_us") <= 50, 0).when(F.col("aqi_us") <= 100, 1)
       .when(F.col("aqi_us") <= 150, 2).otherwise(3))
  .withColumn("label_biner", (F.col("aqi_us") > 100).cast("int"))   # 0=Good/Moderate, 1=tidak sehat
  .withColumn("tahun", F.year("timestamp"))
  .withColumn("bulan", F.month("timestamp"))
  .withColumn("jam", F.hour("timestamp"))
  .withColumn("hari_minggu", F.dayofweek("timestamp"))          # 1=Minggu ... 7=Sabtu
  .withColumn("fitur_lengkap",
      (F.col("pm1").isNotNull() & F.col("co2").isNotNull()
       & F.col("temp_c").isNotNull() & F.col("humidity").isNotNull()).cast("int"))
  .orderBy("timestamp"))
df.cache()
n_akhir = df.count()

# --------------------------------------------------------------- 7. SIMPAN
df.coalesce(1).write.mode("overwrite").parquet(args.output)    # data kecil -> 1 file
print("Data bersih disimpan ke:", args.output)

# ---------------------------------------------------------------- 8. LAPORAN
def tabel(sdf, urut):
    rows = sdf.collect()
    head = "| " + " | ".join(urut) + " |\n|" + "---|" * len(urut) + "\n"
    return head + "\n".join("| " + " | ".join(str(r[k]) for k in urut) + " |" for r in rows)

def sebaran(kol, desc=False):
    s = df.groupBy(kol).count().withColumn("persen", F.round(F.col("count") / n_akhir * 100, 2))
    return s.orderBy(F.desc("count")) if desc else s.orderBy(kol)

per_tahun = df.groupBy("tahun").agg(F.count("*").alias("baris")).orderBy("tahun")
rentang = df.agg(F.date_format(F.min("timestamp"), "yyyy-MM-dd HH:mm:ss").alias("a"),
                 F.date_format(F.max("timestamp"), "yyyy-MM-dd HH:mm:ss").alias("b")).first()
n_lengkap = df.filter("fitur_lengkap = 1").count()

lap = f"""# Laporan Pembersihan Data

Sumber: `{args.input}`
Keluaran: `{args.output}`

## Alur jumlah baris
| Tahap | Jumlah baris | Dibuang |
|---|---|---|
| Data dibaca dari HDFS | {n_awal:,} | - |
| Setelah buang duplikat | {n_dedup:,} | {n_awal-n_dedup:,} |
| Setelah buang data tidak valid (kolom wajib) | {n_valid:,} | {n_dedup-n_valid:,} |
| **Data bersih akhir** | **{n_akhir:,}** | |

Rentang waktu: {rentang['a']} sampai {rentang['b']}
Dari baris yang dibuang pada tahap data tidak valid, {n_null_wajib:,} baris memiliki nilai kosong (null) pada kolom wajib; sisanya di luar batas kewajaran.

## Nilai kosong pada data masukan
{kosong}

## Aturan data tidak valid
- Baris DIBUANG bila kolom wajib di luar batas: AQI US {LIMITS['aqi_us']}, PM2.5 {LIMITS['pm25']}, PM10 {LIMITS['pm10']}.
- Kolom opsional di luar batas DIUBAH menjadi NULL (baris tetap): {diset_null}
  (batas: PM1 {LIMITS['pm1']}, CO2 {LIMITS['co2']}, suhu {LIMITS['temp_c']}, kelembapan {LIMITS['humidity']})

## Sebaran kategori AQI US
{tabel(sebaran('kategori_aqi', True), ['kategori_aqi','count','persen'])}

## Sebaran label 4 kelas (0=Good, 1=Moderate, 2=Unhealthy_Sensitive, 3=Unhealthy ke atas)
{tabel(sebaran('label_4kelas'), ['label_4kelas','count','persen'])}

## Sebaran label biner (0=Good/Moderate, 1=tidak sehat)
{tabel(sebaran('label_biner'), ['label_biner','count','persen'])}

## Baris per tahun
{tabel(per_tahun, ['tahun','baris'])}

Baris dengan fitur sensor lengkap (PM1, CO2, suhu, kelembapan): {n_lengkap:,} dari {n_akhir:,}.

## Catatan untuk tahap berikutnya
- Jangan pakai `pm25`, `pm10`, `pm1`, `aqi_cn` sebagai fitur bila label dari `aqi_us` (kebocoran label).
- Bagi data latih/uji berdasarkan waktu (`timestamp`/`tahun`), bukan acak.
"""
import os
os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
with open(args.report, "w", encoding="utf-8") as f:
    f.write(lap)
print("Laporan:", args.report)
spark.stop()
