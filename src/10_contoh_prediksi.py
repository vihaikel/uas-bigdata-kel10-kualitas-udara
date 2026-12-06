"""CONTOH & EKSPOR HASIL PREDIKSI (Spark).

Membaca hasil prediksi model dari HDFS (/kualitas-udara/predictions/<model>),
lalu:
  1. menampilkan contoh baris prediksi vs label asli (untuk screenshot artikel),
  2. menyimpan contoh ke reports/contoh_prediksi.csv,
  3. mengekspor seluruh prediksi sebagai dokumen JSON (satu per baris) ke
     reports/prediksi_mongodb.jsonl, yang dimuat ke MongoDB oleh 12_mongodb.py.

Jalankan:
  docker exec spark /opt/spark/bin/spark-submit /src/10_contoh_prediksi.py
"""
import os
import csv
import json
import argparse

from pyspark.sql import SparkSession, functions as F

ap = argparse.ArgumentParser()
ap.add_argument("--pred-dir", default="hdfs://namenode:8020/kualitas-udara/predictions")
ap.add_argument("--report-dir", default="/reports")
ap.add_argument("--models", default="svm_ovr,random_forest",
                help="folder prediksi di HDFS, pisahkan dengan koma (hanya model 4 kelas)")
ap.add_argument("--jumlah-contoh", type=int, default=10)
args = ap.parse_args()

NAMA_KELAS = {0: "Good", 1: "Moderate", 2: "Unhealthy_Sensitive", 3: "Unhealthy"}
NAMA_MODEL = {
    "svm_ovr": "Linear SVC (OneVsRest)",
    "svm_ovr_bobot": "Linear SVC (OneVsRest, bobot kelas)",
    "logistic_regression": "Logistic Regression",
    "logistic_regression_bobot": "Logistic Regression (bobot kelas)",
    "decision_tree": "Decision Tree",
    "decision_tree_bobot": "Decision Tree (bobot kelas)",
    "random_forest": "Random Forest",
    "random_forest_bobot": "Random Forest (bobot kelas)",
}

spark = (SparkSession.builder.appName("ContohPrediksi")
         .config("spark.sql.session.timeZone", "Asia/Jakarta").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

os.makedirs(args.report_dir, exist_ok=True)
peta = F.create_map(*[x for k, v in NAMA_KELAS.items() for x in (F.lit(k), F.lit(v))])

kolom_keluar = ["id_pengukuran", "timestamp", "label_asli", "kategori_prediksi", "benar", "model", "sumber"]
baris_contoh = []
path_jsonl = os.path.join(args.report_dir, "prediksi_mongodb.jsonl")
total_dokumen = 0

with open(path_jsonl, "w", encoding="utf-8") as fout:
    for folder in [m.strip() for m in args.models.split(",") if m.strip()]:
        nama_model = NAMA_MODEL.get(folder, folder)
        path = f"{args.pred_dir}/{folder}"
        print(f"\n================ {nama_model}  ({path}) ================")
        df = spark.read.parquet(path)
        df.printSchema()

        d = (df
             .withColumn("label_int", F.col("label_4kelas").cast("int"))
             .withColumn("pred_int", F.col("prediction").cast("int"))
             .withColumn("id_pengukuran", F.date_format("timestamp", "yyyyMMddHHmmss"))
             .withColumn("timestamp_str", F.date_format("timestamp", "yyyy-MM-dd HH:mm:ss"))
             .withColumn("label_asli", peta[F.col("label_int")])
             .withColumn("kategori_prediksi", peta[F.col("pred_int")])
             .withColumn("benar", F.col("label_int") == F.col("pred_int"))
             .withColumn("model", F.lit(nama_model))
             .withColumn("sumber", F.lit("Spark MLlib"))
             .select("id_pengukuran", F.col("timestamp_str").alias("timestamp"),
                     "label_asli", "kategori_prediksi", "benar", "model", "sumber")
             .cache())

        n = d.count()
        n_benar = d.filter("benar").count()
        print(f"Jumlah prediksi: {n} | benar: {n_benar} | akurasi: {n_benar / n:.4f}")

        print(f"\n-- {args.jumlah_contoh} baris pertama (urut waktu)")
        d.orderBy("timestamp").show(args.jumlah_contoh, truncate=False)
        print(f"-- {args.jumlah_contoh} contoh prediksi yang SALAH")
        d.filter(~F.col("benar")).orderBy("timestamp").show(args.jumlah_contoh, truncate=False)
        print("-- Sebaran kategori prediksi vs label asli")
        d.groupBy("label_asli", "kategori_prediksi").count().orderBy("label_asli", "kategori_prediksi").show(20, False)

        for r in d.orderBy("timestamp").limit(args.jumlah_contoh).collect():
            baris_contoh.append(r.asDict())

        # ekspor seluruh prediksi sebagai JSON lines (untuk MongoDB)
        for r in d.orderBy("timestamp").toLocalIterator():
            doc = {k: r[k] for k in kolom_keluar}
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            total_dokumen += 1
        d.unpersist()

path_csv = os.path.join(args.report_dir, "contoh_prediksi.csv")
with open(path_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=kolom_keluar)
    w.writeheader()
    w.writerows(baris_contoh)

print(f"\nTersimpan: {path_csv}")
print(f"Tersimpan: {path_jsonl} ({total_dokumen} dokumen)")
spark.stop()
