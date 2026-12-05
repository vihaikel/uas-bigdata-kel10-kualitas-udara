"""
MODEL PEMBANDING (tanpa SVM): Logistic Regression, Decision Tree, Random Forest.

INPUT : /kualitas-udara/features/benowo_fitur   (keluaran 05_feature_engineering.py)
          kolom: timestamp, tahun, label_4kelas, fitur, fitur_scaled
OUTPUT: /kualitas-udara/predictions/<nama_model>   Parquet: timestamp, label_4kelas, prediction  (data uji 2025)
        /kualitas-udara/models/<nama_model>        model tersimpan
        /reports/hasil_tuning_pembanding.csv       skor validasi tiap kombinasi parameter
        /reports/waktu_latih_pembanding.csv        waktu latih & prediksi (bahan eksperimen skala data)

Pembagian waktu (sama dengan tahap fitur dan SVM):
  - Tuning : latih 2022-2023, validasi 2024  (data uji 2025 TIDAK disentuh saat memilih parameter)
  - Final  : latih 2022-2024 dengan parameter terbaik, prediksi 2025
Pemilihan parameter memakai macro-F1 (rata-rata F1 4 kelas) agar kelas Good yang jarang (~3%) ikut dihitung.

Skrip ini sengaja TIDAK menghitung metrik pada data uji; evaluasi dilakukan bersama model SVM
oleh skrip evaluasi (satu skrip, satu rumus metrik untuk semua model).

Contoh (di container Spark):
  docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py
  docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py --models random_forest --fraksi 0.5
"""
import argparse, csv, itertools, os, time

from pyspark.sql import SparkSession, functions as F
from pyspark.ml.classification import (LogisticRegression, DecisionTreeClassifier,
                                       RandomForestClassifier)

ap = argparse.ArgumentParser()
ap.add_argument("--input", default="hdfs://namenode:8020/kualitas-udara/features/benowo_fitur")
ap.add_argument("--pred-dir", default="hdfs://namenode:8020/kualitas-udara/predictions")
ap.add_argument("--model-dir", default="hdfs://namenode:8020/kualitas-udara/models")
ap.add_argument("--report-dir", default="/reports")
ap.add_argument("--models", default="logreg,decision_tree,random_forest",
                help="pisahkan dengan koma: logreg,decision_tree,random_forest")
ap.add_argument("--bobot", default="keduanya", choices=["tidak", "ya", "keduanya"],
                help="bobot kelas (class weight): tidak | ya | keduanya")
ap.add_argument("--fraksi", type=float, default=1.0,
                help="proporsi data latih yang dipakai (untuk eksperimen skala data), mis. 0.25 / 0.5 / 1.0")
ap.add_argument("--tanpa-simpan-model", action="store_true")
args = ap.parse_args()

SEED = 42
KELAS = [0, 1, 2, 3]
GRID = {   # grid kecil: cukup untuk perbandingan, cepat dijalankan di container
    "logreg":        {"regParam": [0.0, 0.01, 0.1]},
    "decision_tree": {"maxDepth": [5, 8, 12]},
    "random_forest": {"maxDepth": [8, 12], "numTrees": [50, 100]},
}

spark = (SparkSession.builder.appName("model_pembanding")
         .config("spark.sql.session.timeZone", "Asia/Jakarta")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ------------------------------------------------------------------ DATA
data = (spark.read.parquet(args.input)
        .withColumn("label", F.col("label_4kelas").cast("double"))
        .cache())
n_total = data.count()
print("Baris fitur:", n_total)

latih_tuning = data.filter("tahun <= 2023")
validasi = data.filter("tahun = 2024")
latih_final = data.filter("tahun <= 2024")
uji = data.filter("tahun = 2025")

if args.fraksi < 1.0:      # eksperimen skala data: sampel data latih saja
    latih_tuning = latih_tuning.sample(False, args.fraksi, seed=SEED)
    latih_final = latih_final.sample(False, args.fraksi, seed=SEED)
latih_tuning, latih_final = latih_tuning.cache(), latih_final.cache()
print(f"Fraksi data latih: {args.fraksi} | tuning: {latih_tuning.count()} latih, "
      f"{validasi.count()} validasi | final: {latih_final.count()} latih, {uji.count()} uji")


def tambah_bobot(df):
    """Bobot kelas = N / (K * n_kelas): kelas jarang mendapat bobot lebih besar."""
    cnt = {int(r["label"]): r["count"] for r in df.groupBy("label").count().collect()}
    n, k = sum(cnt.values()), len(cnt)
    peta = F.create_map([F.lit(x) for c, v in cnt.items() for x in (float(c), n / (k * v))])
    return df.withColumn("bobot", peta[F.col("label")])


def macro_f1_acc(pred):
    """Macro-F1 dan akurasi dari DataFrame berisi label & prediction."""
    sel = {(int(r["label"]), int(r["prediction"])): r["count"]
           for r in pred.groupBy("label", "prediction").count().collect()}
    n = sum(sel.values())
    f1s = []
    for c in KELAS:
        tp = sel.get((c, c), 0)
        fp = sum(v for (l, p), v in sel.items() if p == c and l != c)
        fn = sum(v for (l, p), v in sel.items() if l == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    acc = sum(sel.get((c, c), 0) for c in KELAS) / n
    return sum(f1s) / len(f1s), acc


def buat_model(nama, params, pakai_bobot):
    kw = dict(labelCol="label", predictionCol="prediction")
    if pakai_bobot:
        kw["weightCol"] = "bobot"
    if nama == "logreg":
        return LogisticRegression(featuresCol="fitur_scaled", family="multinomial",
                                  maxIter=100, **params, **kw)
    if nama == "decision_tree":
        return DecisionTreeClassifier(featuresCol="fitur", seed=SEED, **params, **kw)
    if nama == "random_forest":
        return RandomForestClassifier(featuresCol="fitur", seed=SEED, **params, **kw)
    raise ValueError(nama)


def tulis_csv(path, baris, kolom):
    ada = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        if not ada:
            w.writeheader()
        w.writerows(baris)


varian_bobot = {"tidak": [False], "ya": [True], "keduanya": [False, True]}[args.bobot]
daftar_model = [m.strip() for m in args.models.split(",") if m.strip()]

baris_tuning, baris_waktu = [], []
for nama in daftar_model:
    for pakai_bobot in varian_bobot:
        label_var = nama + ("_bobot" if pakai_bobot else "")
        print(f"\n===== {label_var} =====")

        # ---------------------------------------------- 1. TUNING (latih 2022-2023 -> validasi 2024)
        lt = tambah_bobot(latih_tuning) if pakai_bobot else latih_tuning
        terbaik = None
        kunci = list(GRID[nama].keys())
        for nilai in itertools.product(*[GRID[nama][k] for k in kunci]):
            params = dict(zip(kunci, nilai))
            t0 = time.perf_counter()
            m = buat_model(nama, params, pakai_bobot).fit(lt)
            dt = time.perf_counter() - t0
            f1, acc = macro_f1_acc(m.transform(validasi))
            print(f"  {params}  macroF1_val={f1:.4f}  acc_val={acc:.4f}  ({dt:.1f}s)")
            baris_tuning.append(dict(model=label_var, fraksi=args.fraksi, params=str(params),
                                     macro_f1_validasi=round(f1, 4), akurasi_validasi=round(acc, 4),
                                     waktu_fit_detik=round(dt, 2)))
            if terbaik is None or f1 > terbaik[0]:
                terbaik = (f1, params)
        print("  -> parameter terbaik:", terbaik[1], f"(macroF1_val={terbaik[0]:.4f})")

        # ---------------------------------------------- 2. FINAL (latih 2022-2024 -> prediksi 2025)
        lf = tambah_bobot(latih_final) if pakai_bobot else latih_final
        t0 = time.perf_counter()
        model = buat_model(nama, terbaik[1], pakai_bobot).fit(lf)
        waktu_latih = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = model.transform(uji).select("timestamp", "label_4kelas", "prediction").cache()
        n_pred = pred.count()
        waktu_pred = time.perf_counter() - t0

        suffix = "" if args.fraksi >= 1.0 else f"_f{int(round(args.fraksi * 100))}"
        pred.write.mode("overwrite").parquet(f"{args.pred_dir}/{label_var}{suffix}")
        if not args.tanpa_simpan_model and args.fraksi >= 1.0:
            model.write().overwrite().save(f"{args.model_dir}/{label_var}")

        dist = {int(r["prediction"]): r["count"] for r in pred.groupBy("prediction").count().collect()}
        print(f"  latih {waktu_latih:.1f}s | prediksi {waktu_pred:.1f}s | {n_pred} baris uji")
        print("  sebaran PREDIKSI per kelas (cek kewajaran, bukan metrik):", dict(sorted(dist.items())))
        baris_waktu.append(dict(model=label_var, fraksi=args.fraksi, n_latih=latih_final.count(),
                                parameter=str(terbaik[1]), waktu_latih_detik=round(waktu_latih, 2),
                                waktu_prediksi_detik=round(waktu_pred, 2)))
        pred.unpersist()

tulis_csv(os.path.join(args.report_dir, "hasil_tuning_pembanding.csv"), baris_tuning,
          ["model", "fraksi", "params", "macro_f1_validasi", "akurasi_validasi", "waktu_fit_detik"])
tulis_csv(os.path.join(args.report_dir, "waktu_latih_pembanding.csv"), baris_waktu,
          ["model", "fraksi", "n_latih", "parameter", "waktu_latih_detik", "waktu_prediksi_detik"])
print("\nSelesai. Laporan ditulis ke", args.report_dir)
spark.stop()
