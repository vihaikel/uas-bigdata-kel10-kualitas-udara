"""SPARK <-> MONGODB LANGSUNG (MongoDB Spark Connector 10.x).

Spark membaca prediksi dari HDFS, MENULIS ke MongoDB, lalu MEMBACA KEMBALI dari MongoDB
dan menghitung akurasi per model dari data yang tersimpan di MongoDB.

Kompatibilitas (dokumentasi MongoDB Spark Connector): konektor 10.7.0 mendukung Spark 3.1-3.5
dan MongoDB 4.2+; artefak _2.12 untuk Scala 2.12 (sesuai apache/spark:3.5.6).

Jalankan (kontainer spark harus satu jaringan Compose dengan kontainer mongodb dan punya internet
untuk mengunduh paket pada run pertama):
  docker compose up -d mongodb
  docker exec spark /opt/spark/bin/spark-submit \
      --packages org.mongodb.spark:mongo-spark-connector_2.12:10.7.0 \
      --conf spark.jars.ivy=/tmp/.ivy2 \
      /src/11_spark_mongodb.py
"""
import argparse

from pyspark.sql import SparkSession, functions as F

ap = argparse.ArgumentParser()
ap.add_argument("--pred-dir", default="hdfs://namenode:8020/kualitas-udara/predictions")
ap.add_argument("--models", default="svm_ovr,random_forest", help="folder prediksi 4 kelas, pisahkan koma")
ap.add_argument("--uri", default="mongodb://mongodb:27017")
ap.add_argument("--db", default="kualitas_udara")
ap.add_argument("--koleksi", default="prediksi_spark")
args = ap.parse_args()

NAMA_KELAS = {0: "Good", 1: "Moderate", 2: "Unhealthy_Sensitive", 3: "Unhealthy"}
NAMA_MODEL = {
    "svm_ovr": "Linear SVC (OneVsRest)",
    "svm_ovr_bobot": "Linear SVC (OneVsRest, bobot kelas)",
    "logreg": "Logistic Regression",
    "logreg_bobot": "Logistic Regression (bobot kelas)",
    "decision_tree": "Decision Tree",
    "decision_tree_bobot": "Decision Tree (bobot kelas)",
    "random_forest": "Random Forest",
    "random_forest_bobot": "Random Forest (bobot kelas)",
}

spark = (SparkSession.builder.appName("SparkMongoDB")
         .config("spark.sql.session.timeZone", "Asia/Jakarta")
         .config("spark.mongodb.read.connection.uri", args.uri)
         .config("spark.mongodb.write.connection.uri", args.uri)
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

peta = F.create_map(*[x for k, v in NAMA_KELAS.items() for x in (F.lit(k), F.lit(v))])

# ---- 1. Baca prediksi dari HDFS dan susun dokumen ---------------------------------
bagian = []
for folder in [m.strip() for m in args.models.split(",") if m.strip()]:
    df = spark.read.parquet(f"{args.pred_dir}/{folder}")
    bagian.append(
        df.withColumn("label_int", F.col("label_4kelas").cast("int"))
          .withColumn("pred_int", F.col("prediction").cast("int"))
          .select(
              F.date_format("timestamp", "yyyyMMddHHmmss").alias("id_pengukuran"),
              F.date_format("timestamp", "yyyy-MM-dd HH:mm:ss").alias("timestamp"),
              peta[F.col("label_int")].alias("label_asli"),
              peta[F.col("pred_int")].alias("kategori_prediksi"),
              (F.col("label_int") == F.col("pred_int")).alias("benar"),
              F.lit(NAMA_MODEL.get(folder, folder)).alias("model"),
              F.lit("Spark MLlib").alias("sumber")))
dokumen = bagian[0]
for b in bagian[1:]:
    dokumen = dokumen.unionByName(b)
n = dokumen.count()
print(f"Dokumen yang akan disimpan: {n}")

# ---- 2. OPERASI SIMPAN: Spark -> MongoDB ------------------------------------------
(dokumen.write.format("mongodb")
    .mode("overwrite")                      # koleksi diganti, run ulang tidak menggandakan data
    .option("database", args.db)
    .option("collection", args.koleksi)
    .save())
print(f"Tersimpan ke MongoDB: {args.db}.{args.koleksi}")

# ---- 3. OPERASI BACA: MongoDB -> Spark --------------------------------------------
dari_mongo = (spark.read.format("mongodb")
              .option("database", args.db)
              .option("collection", args.koleksi)
              .load())
print("\nSkema dokumen yang dibaca dari MongoDB:")
dari_mongo.printSchema()
print(f"Jumlah dokumen terbaca: {dari_mongo.count()}")

print("\nContoh dokumen:")
dari_mongo.drop("_id").orderBy("timestamp").show(5, truncate=False)

print("5 prediksi yang SALAH:")
dari_mongo.filter(~F.col("benar")).drop("_id").orderBy("timestamp").show(5, truncate=False)

print("Akurasi per model (dihitung dari data di MongoDB):")
(dari_mongo.groupBy("model")
    .agg(F.count("*").alias("jumlah"),
         F.sum(F.col("benar").cast("int")).alias("benar"))
    .withColumn("akurasi", F.round(F.col("benar") / F.col("jumlah"), 4))
    .orderBy("model").show(truncate=False))

spark.stop()