"""
PERAN 4 - MODEL SVM (Spark MLlib): OneVsRest(LinearSVC) untuk 4 kelas + SVM biner.

INPUT : /kualitas-udara/features/benowo_fitur   (keluaran 05_feature_engineering.py)
          kolom: timestamp, tahun, label_4kelas, fitur, fitur_scaled
OUTPUT: /kualitas-udara/models/svm_ovr              model utama (tanpa bobot kelas)
        /kualitas-udara/models/svm_ovr_bobot        varian dengan bobot kelas
        /kualitas-udara/models/svm_biner            SVM biner (opsional)
        /kualitas-udara/predictions/<nama_model>    Parquet: timestamp, label_4kelas, prediction (uji 2025)
                                                    (svm_biner: timestamp, label_biner, prediction)
        /reports/hasil_tuning_svm.csv               skor validasi tiap regParam
        /reports/recall_per_kelas_svm.csv           recall/precision/F1 per kelas (tanpa vs dengan bobot)
        /reports/waktu_latih_svm.csv                waktu latih & prediksi (bahan eksperimen skala data)

Pembagian waktu (sama dengan tahap fitur dan model pembanding):
  - Tuning : latih 2022-2023, validasi 2024. regParam in {0.001, 0.01, 0.1, 1.0}, maxIter=100.
             Dipilih berdasarkan macro-F1. TIDAK memakai CrossValidator acak (data deret waktu).
  - Final  : latih ulang 2022-2024 dengan regParam terbaik, prediksi 2025.
Data uji 2025 tidak dipakai untuk memilih parameter.

Contoh (di container Spark):
  docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py
  docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py --fraksi 0.5     # eksperimen skala data
"""
import argparse, csv, os, time

from pyspark.sql import SparkSession, functions as F
from pyspark.ml.classification import LinearSVC, OneVsRest

ap = argparse.ArgumentParser()
ap.add_argument("--input", default="hdfs://namenode:8020/kualitas-udara/features/benowo_fitur")
ap.add_argument("--pred-dir", default="hdfs://namenode:8020/kualitas-udara/predictions")
ap.add_argument("--model-dir", default="hdfs://namenode:8020/kualitas-udara/models")
ap.add_argument("--report-dir", default="/reports")
ap.add_argument("--bobot", default="keduanya", choices=["tidak", "ya", "keduanya"],
                help="svm_ovr tanpa bobot | dengan bobot kelas | keduanya (default)")
ap.add_argument("--tanpa-biner", action="store_true", help="lewati SVM biner (opsional)")
ap.add_argument("--fraksi", type=float, default=1.0,
                help="proporsi data latih yang dipakai (eksperimen skala data), mis. 0.25 / 0.5 / 1.0")
ap.add_argument("--tanpa-simpan-model", action="store_true")
args = ap.parse_args()

SEED = 42
MAX_ITER = 100
REG_GRID = [0.001, 0.01, 0.1, 1.0]
KELAS4 = [0, 1, 2, 3]
NAMA_KELAS = {0: "Good", 1: "Moderate", 2: "Unhealthy_Sensitive", 3: "Unhealthy+"}
# Kelas SVM biner BUKAN Good/Moderate: 0 = Good+Moderate (AQI <= 100), 1 = tidak sehat (AQI > 100)
NAMA_BINER = {0: "Good/Moderate (AQI<=100)", 1: "Tidak sehat (AQI>100)"}

spark = (SparkSession.builder.appName("svm_ovr")
         .config("spark.sql.session.timeZone", "Asia/Jakarta")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ------------------------------------------------------------------ DATA
# label_biner tidak ada di parquet fitur; diturunkan dari label_4kelas.
# Ini identik dengan definisi di 02_preprocess_spark.py: aqi_us > 100  <=>  label_4kelas >= 2.
data = (spark.read.parquet(args.input)
        .withColumn("label", F.col("label_4kelas").cast("double"))
        .withColumn("label_biner", (F.col("label_4kelas") >= 2).cast("double"))
        .cache())
print("Baris fitur:", data.count())

latih_tuning = data.filter("tahun >= 2022 AND tahun <= 2023")   # 2022-2023
validasi = data.filter("tahun = 2024")
latih_final = data.filter("tahun >= 2022 AND tahun <= 2024")    # 2022-2024
uji = data.filter("tahun = 2025")

if args.fraksi < 1.0:   # eksperimen skala data: sampel data latih saja
    latih_tuning = latih_tuning.sample(False, args.fraksi, seed=SEED)
    latih_final = latih_final.sample(False, args.fraksi, seed=SEED)
latih_tuning, latih_final = latih_tuning.cache(), latih_final.cache()
n_latih_final = latih_final.count()
print(f"Fraksi data latih: {args.fraksi} | tuning: {latih_tuning.count()} latih, {validasi.count()} validasi "
      f"| final: {n_latih_final} latih, {uji.count()} uji")
if n_latih_final == 0 or uji.count() == 0:
    raise ValueError("Data latih/uji kosong. Periksa kolom tahun.")


# ------------------------------------------------------------------ BANTUAN
def tambah_bobot(df):
    """Bobot kelas = N / (K * n_kelas): kelas jarang (Good ~3%) mendapat bobot lebih besar.
    Rumus sama dengan 07_model_pembanding.py."""
    cnt = {int(r["label"]): r["count"] for r in df.groupBy("label").count().collect()}
    n, k = sum(cnt.values()), len(cnt)
    peta = F.create_map([F.lit(x) for c, v in cnt.items() for x in (float(c), n / (k * v))])
    return df.withColumn("bobot", peta[F.col("label")])


def hitung_metrik(pred, label_col, kelas):
    """Confusion matrix -> recall/precision/F1 per kelas, macro-F1, akurasi."""
    sel = {(int(r[label_col]), int(r["prediction"])): r["count"]
           for r in pred.groupBy(label_col, "prediction").count().collect()}
    n = sum(sel.values())
    per_kelas, f1s = {}, []
    for c in kelas:
        tp = sel.get((c, c), 0)
        fp = sum(v for (l, p), v in sel.items() if p == c and l != c)
        fn = sum(v for (l, p), v in sel.items() if l == c and p != c)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_kelas[c] = dict(n=tp + fn, recall=rec, precision=prec, f1=f1)
        f1s.append(f1)
    acc = sum(sel.get((c, c), 0) for c in kelas) / n
    return dict(macro_f1=sum(f1s) / len(f1s), akurasi=acc, per_kelas=per_kelas)


def buat_ovr(reg, pakai_bobot):
    svc = LinearSVC(featuresCol="fitur_scaled", maxIter=MAX_ITER, regParam=reg)
    kw = dict(classifier=svc, featuresCol="fitur_scaled", labelCol="label", predictionCol="prediction")
    if pakai_bobot:
        kw["weightCol"] = "bobot"
    return OneVsRest(**kw)


def buat_biner(reg):
    return LinearSVC(featuresCol="fitur_scaled", labelCol="label_biner", predictionCol="prediction",
                     maxIter=MAX_ITER, regParam=reg)


def tulis_csv(path, baris, kolom):
    ada = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        if not ada:
            w.writeheader()
        w.writerows(baris)


baris_tuning, baris_waktu, baris_recall = [], [], []


def catat_recall(nama, split, kelas, m, nama_kelas):
    for c in kelas:
        d = m["per_kelas"][c]
        baris_recall.append(dict(model=nama, fraksi=args.fraksi, data=split, kelas=c,
                                 nama_kelas=nama_kelas.get(c, str(c)), n=d["n"],
                                 recall=round(d["recall"], 4), precision=round(d["precision"], 4),
                                 f1=round(d["f1"], 4)))


def jalankan(nama, builder, label_col, kelas, pakai_bobot=False, kolom_pred_label="label_4kelas",
             nama_kelas=NAMA_KELAS):
    print(f"\n===== {nama} =====")
    lt = tambah_bobot(latih_tuning) if pakai_bobot else latih_tuning

    # ---------------- 1. TUNING MANUAL (latih 2022-2023 -> validasi 2024), pilih macro-F1
    terbaik = None
    for reg in REG_GRID:
        t0 = time.perf_counter()
        m = builder(reg).fit(lt)
        dt = time.perf_counter() - t0
        met = hitung_metrik(m.transform(validasi), label_col, kelas)
        print(f"  regParam={reg:<6} macroF1_val={met['macro_f1']:.4f}  acc_val={met['akurasi']:.4f}  ({dt:.1f}s)")
        baris_tuning.append(dict(model=nama, fraksi=args.fraksi, regParam=reg, maxIter=MAX_ITER,
                                 macro_f1_validasi=round(met["macro_f1"], 4),
                                 akurasi_validasi=round(met["akurasi"], 4), waktu_fit_detik=round(dt, 2)))
        if terbaik is None or met["macro_f1"] > terbaik[0]:
            terbaik = (met["macro_f1"], reg, met)
    _, reg_terbaik, met_val = terbaik
    print(f"  -> regParam terbaik: {reg_terbaik} (macroF1_val={terbaik[0]:.4f})")
    catat_recall(nama, "validasi_2024", kelas, met_val, nama_kelas)   # model hasil tuning (latih 2022-2023)

    # ---------------- 2. FINAL (latih 2022-2024 -> prediksi 2025)
    lf = tambah_bobot(latih_final) if pakai_bobot else latih_final
    t0 = time.perf_counter()
    model = builder(reg_terbaik).fit(lf)
    waktu_latih = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.transform(uji).select("timestamp", kolom_pred_label, "prediction").cache()
    n_pred = pred.count()
    waktu_pred = time.perf_counter() - t0

    suffix = "" if args.fraksi >= 1.0 else f"_f{int(round(args.fraksi * 100))}"
    pred.write.mode("overwrite").parquet(f"{args.pred_dir}/{nama}{suffix}")
    if not args.tanpa_simpan_model and args.fraksi >= 1.0:
        model.write().overwrite().save(f"{args.model_dir}/{nama}")

    # recall per kelas pada uji 2025: hanya untuk pelaporan, TIDAK dipakai memilih parameter
    met_uji = hitung_metrik(pred.withColumn(label_col, F.col(kolom_pred_label).cast("double")), label_col, kelas)
    catat_recall(nama, "uji_2025", kelas, met_uji, nama_kelas)
    print(f"  latih {waktu_latih:.1f}s | prediksi {waktu_pred:.1f}s | {n_pred} baris uji")
    print(f"  uji 2025: macroF1={met_uji['macro_f1']:.4f}  acc={met_uji['akurasi']:.4f}")
    for c in kelas:
        d = met_uji["per_kelas"][c]
        print(f"    kelas {c} {nama_kelas.get(c, ''):<26} n={d['n']:<6} recall={d['recall']:.4f} "
              f"precision={d['precision']:.4f} f1={d['f1']:.4f}")
    dist = {int(r["prediction"]): r["count"] for r in pred.groupBy("prediction").count().collect()}
    print("  sebaran PREDIKSI per kelas:", dict(sorted(dist.items())))
    baris_waktu.append(dict(model=nama, fraksi=args.fraksi, n_latih=n_latih_final, regParam=reg_terbaik,
                            maxIter=MAX_ITER, waktu_latih_detik=round(waktu_latih, 2),
                            waktu_prediksi_detik=round(waktu_pred, 2)))
    pred.unpersist()


# ------------------------------------------------------------------ EKSEKUSI
varian = {"tidak": [False], "ya": [True], "keduanya": [False, True]}[args.bobot]
for pakai_bobot in varian:
    jalankan("svm_ovr" + ("_bobot" if pakai_bobot else ""),
             lambda reg, pb=pakai_bobot: buat_ovr(reg, pb),
             label_col="label_4kelas", kelas=KELAS4, pakai_bobot=pakai_bobot)

if not args.tanpa_biner:
    jalankan("svm_biner", buat_biner, label_col="label_biner", kelas=[0, 1], kolom_pred_label="label_biner",
             nama_kelas=NAMA_BINER)

# ------------------------------------------------------------------ LAPORAN
tulis_csv(os.path.join(args.report_dir, "hasil_tuning_svm.csv"), baris_tuning,
          ["model", "fraksi", "regParam", "maxIter", "macro_f1_validasi", "akurasi_validasi", "waktu_fit_detik"])
tulis_csv(os.path.join(args.report_dir, "waktu_latih_svm.csv"), baris_waktu,
          ["model", "fraksi", "n_latih", "regParam", "maxIter", "waktu_latih_detik", "waktu_prediksi_detik"])
tulis_csv(os.path.join(args.report_dir, "recall_per_kelas_svm.csv"), baris_recall,
          ["model", "fraksi", "data", "kelas", "nama_kelas", "n", "recall", "precision", "f1"])
print("\nSelesai. Laporan ditulis ke", args.report_dir)
spark.stop()