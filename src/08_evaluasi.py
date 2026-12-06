"""
PERAN 5 - EVALUASI SEMUA MODEL (satu skrip, satu rumus metrik untuk semua model).

INPUT : /kualitas-udara/predictions/<nama_model>      Parquet: timestamp, label_4kelas|label_biner, prediction
          (semua folder di sini dievaluasi otomatis: svm_ovr, svm_ovr_bobot, svm_biner,
           logreg, decision_tree, random_forest, varian *_bobot, dan eksperimen skala *_f25 / *_f50)
        /kualitas-udara/features/benowo_fitur         (hanya untuk mencari kelas mayoritas data latih = baseline)
OUTPUT: /reports/evaluasi_ringkasan.csv    accuracy, macro-P/R/F1, weighted-F1, baseline  (per model & fraksi)
        /reports/evaluasi_per_kelas.csv    precision, recall, F1 per kelas
        /reports/evaluasi_confusion.csv    confusion matrix (format panjang)

Tiga jenis tugas pada keluaran:
  4kelas            model 4 kelas, dievaluasi pada 4 kelas
  biner             model biner (svm_biner), label_biner
  biner_dari_4kelas model 4 kelas yang DIKOLAPSKAN ke biner (kelas 0-1 -> 0, kelas 2-3 -> 1)
                    agar bisa dibandingkan apel-ke-apel dengan svm_biner. Ini bukan model biner
                    yang dilatih khusus, jadi tulis keterangannya di artikel.

Data uji = 2025 (sudah ditentukan saat prediksi dibuat). Skrip ini hanya membaca prediksi,
tidak melatih apa pun, dan aman dijalankan berulang (CSV ditimpa).

Contoh (di container Spark):
  docker exec spark /opt/spark/bin/spark-submit /src/08_evaluasi.py
"""
import argparse, csv, os, re

from pyspark.sql import SparkSession, functions as F

ap = argparse.ArgumentParser()
ap.add_argument("--pred-dir", default="hdfs://namenode:8020/kualitas-udara/predictions")
ap.add_argument("--fitur", default="hdfs://namenode:8020/kualitas-udara/features/benowo_fitur")
ap.add_argument("--report-dir", default="/reports")
ap.add_argument("--models", default="",
                help="batasi ke folder tertentu (pisahkan koma). Kosong = semua folder di --pred-dir")
args = ap.parse_args()

NAMA_4 = {0: "Good", 1: "Moderate", 2: "Unhealthy_Sensitive", 3: "Unhealthy+"}
NAMA_B = {0: "Good/Moderate (AQI<=100)", 1: "Tidak sehat (AQI>100)"}

spark = (SparkSession.builder.appName("evaluasi")
         .config("spark.sql.session.timeZone", "Asia/Jakarta")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")


# ------------------------------------------------------------------ BANTUAN
def daftar_folder(base):
    """Daftar sub-folder (HDFS maupun lokal) lewat Hadoop FileSystem API."""
    p = spark._jvm.org.apache.hadoop.fs.Path(base)
    fs = p.getFileSystem(spark._jsc.hadoopConfiguration())
    return sorted(s.getPath().getName() for s in fs.listStatus(p)
                  if s.isDirectory() and not s.getPath().getName().startswith(("_", ".")))


def kelas_mayoritas_latih():
    """Kelas mayoritas data latih (<=2024) untuk baseline 'selalu tebak mayoritas'."""
    try:
        d = spark.read.parquet(args.fitur).filter("tahun <= 2024")
        k4 = d.groupBy("label_4kelas").count().orderBy(F.desc("count")).first()["label_4kelas"]
        n = d.count()
        pos = d.filter("label_4kelas >= 2").count()
        return int(k4), (1 if pos > n - pos else 0)
    except Exception as e:                     # fitur tidak terbaca -> pakai hasil laporan Peran 3
        print("PERINGATAN: kelas mayoritas latih tidak terbaca dari", args.fitur, "->", str(e)[:80])
        print("            memakai default: 4 kelas = 1 (Moderate), biner = 0")
        return 1, 0


def metrik(conf, kelas, mayoritas):
    """conf: {(label, prediksi): jumlah}. Mengembalikan ringkasan dan metrik per kelas."""
    n = sum(conf.values())
    per, ps, rs, fs = {}, [], [], []
    for c in kelas:
        tp = conf.get((c, c), 0)
        fp = sum(v for (l, p), v in conf.items() if p == c and l != c)
        fn = sum(v for (l, p), v in conf.items() if l == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0       # kelas tak pernah diprediksi -> precision 0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        per[c] = dict(support=tp + fn, diprediksi=tp + fp, precision=prec, recall=rec, f1=f1)
        ps.append(prec); rs.append(rec); fs.append(f1)
    acc = sum(conf.get((c, c), 0) for c in kelas) / n
    base = sum(v for (l, _), v in conf.items() if l == mayoritas) / n
    ring = dict(n_uji=n, akurasi=acc,
                macro_precision=sum(ps) / len(ps), macro_recall=sum(rs) / len(rs),
                macro_f1=sum(fs) / len(fs),
                weighted_f1=sum(per[c]["f1"] * per[c]["support"] for c in kelas) / n,
                baseline_mayoritas=base)
    return ring, per


def parse_nama(folder):
    """'logreg_bobot_f50' -> ('logreg_bobot', 0.5); 'svm_ovr' -> ('svm_ovr', 1.0)."""
    m = re.match(r"^(.*?)(?:_f(\d+))?$", folder)
    return m.group(1), (int(m.group(2)) / 100.0 if m.group(2) else 1.0)


# ------------------------------------------------------------------ EKSEKUSI
maj4, majb = kelas_mayoritas_latih()
print(f"Kelas mayoritas data latih: 4 kelas = {maj4}, biner = {majb}")

folders = daftar_folder(args.pred_dir)
if args.models:
    dipilih = [m.strip() for m in args.models.split(",") if m.strip()]
    folders = [f for f in folders if f in dipilih]
print("Folder prediksi yang dievaluasi:", folders)

ringkasan, per_kelas, confusion = [], [], []


def catat(model, fraksi, tipe, conf, kelas, nama_kelas, mayoritas):
    ring, per = metrik(conf, kelas, mayoritas)
    ringkasan.append(dict(model=model, fraksi=fraksi, tipe_tugas=tipe,
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ring.items()}))
    for c in kelas:
        d = per[c]
        per_kelas.append(dict(model=model, fraksi=fraksi, tipe_tugas=tipe, kelas=c, nama_kelas=nama_kelas[c],
                              support=d["support"], diprediksi=d["diprediksi"],
                              precision=round(d["precision"], 4), recall=round(d["recall"], 4),
                              f1=round(d["f1"], 4)))
        for p in kelas:
            confusion.append(dict(model=model, fraksi=fraksi, tipe_tugas=tipe, kelas_sebenarnya=c,
                                  kelas_prediksi=p, jumlah=conf.get((c, p), 0)))


for folder in folders:
    model, fraksi = parse_nama(folder)
    try:
        df = spark.read.parquet(f"{args.pred_dir}/{folder}")
    except Exception as e:
        print(f"  lewati {folder}: tidak terbaca ({str(e)[:60]})")
        continue
    if "label_4kelas" in df.columns:
        kolom_label, tipe = "label_4kelas", "4kelas"
    elif "label_biner" in df.columns:
        kolom_label, tipe = "label_biner", "biner"
    else:
        print(f"  lewati {folder}: tidak ada kolom label_4kelas/label_biner")
        continue

    conf = {(int(r["l"]), int(r["p"])): r["count"]
            for r in (df.filter(F.col(kolom_label).isNotNull() & F.col("prediction").isNotNull())
                        .select(F.col(kolom_label).alias("l"), F.col("prediction").cast("int").alias("p"))
                        .groupBy("l", "p").count().collect())}
    if tipe == "4kelas":
        catat(model, fraksi, "4kelas", conf, [0, 1, 2, 3], NAMA_4, maj4)
        conf_b = {}
        for (l, p), v in conf.items():                      # kolaps ke biner: kelas >=2 -> tidak sehat
            kunci = (int(l >= 2), int(p >= 2))
            conf_b[kunci] = conf_b.get(kunci, 0) + v
        catat(model, fraksi, "biner_dari_4kelas", conf_b, [0, 1], NAMA_B, majb)
    else:
        catat(model, fraksi, "biner", conf, [0, 1], NAMA_B, majb)
    print(f"  {folder:<26} {tipe:<7} fraksi={fraksi}  n={sum(conf.values())}")

# ------------------------------------------------------------------ SIMPAN
os.makedirs(args.report_dir, exist_ok=True)


def tulis(nama, baris):
    path = os.path.join(args.report_dir, nama)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
        w.writeheader()
        w.writerows(baris)
    print("  ditulis:", path)


if not ringkasan:
    raise SystemExit("Tidak ada prediksi yang bisa dievaluasi. Jalankan 06_svm_ovr.py dan 07_model_pembanding.py dulu.")
print("\nMenyimpan hasil:")
tulis("evaluasi_ringkasan.csv", ringkasan)
tulis("evaluasi_per_kelas.csv", per_kelas)
tulis("evaluasi_confusion.csv", confusion)

print("\n=== RINGKASAN (4 kelas, data penuh) ===")
print(f"{'model':<22}{'akurasi':>9}{'macroP':>9}{'macroR':>9}{'macroF1':>9}{'wF1':>9}")
for r in ringkasan:
    if r["tipe_tugas"] == "4kelas" and r["fraksi"] == 1.0:
        print(f"{r['model']:<22}{r['akurasi']:>9.4f}{r['macro_precision']:>9.4f}"
              f"{r['macro_recall']:>9.4f}{r['macro_f1']:>9.4f}{r['weighted_f1']:>9.4f}")
base4 = next((r["baseline_mayoritas"] for r in ringkasan if r["tipe_tugas"] == "4kelas"), None)
if base4 is not None:
    print(f"{'baseline mayoritas':<22}{base4:>9.4f}")
spark.stop()
