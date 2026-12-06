"""MONGODB: simpan dan baca kembali hasil prediksi (komponen opsional panduan).

Alur: HDFS (predictions) -> Spark (10_contoh_prediksi.py) -> prediksi_mongodb.jsonl
      -> MongoDB (skrip ini, via pymongo) -> dibaca kembali (find / aggregate).

Prasyarat (di komputer host):
  pip install pymongo
  docker compose up -d mongodb
Jalankan dari root proyek:
  python src/11_mongodb.py                 # simpan + baca
  python src/11_mongodb.py --mode simpan   # hanya simpan
  python src/11_mongodb.py --mode baca     # hanya baca
Output juga dicatat di reports/mongodb_bukti.txt (bukti untuk artikel).
"""
import os
import sys
import json
import argparse

from pymongo import MongoClient, ASCENDING
from pymongo.errors import ServerSelectionTimeoutError

ap = argparse.ArgumentParser()
ap.add_argument("--uri", default="mongodb://localhost:27017")
ap.add_argument("--db", default="kualitas_udara")
ap.add_argument("--koleksi", default="prediksi")
ap.add_argument("--report-dir", default="reports")
ap.add_argument("--mode", choices=["semua", "simpan", "baca"], default="semua")
args = ap.parse_args()

path_jsonl = os.path.join(args.report_dir, "prediksi_mongodb.jsonl")
path_log = os.path.join(args.report_dir, "mongodb_bukti.txt")
os.makedirs(args.report_dir, exist_ok=True)
log_file = open(path_log, "w", encoding="utf-8")


def cetak(teks=""):
    print(teks)
    log_file.write(str(teks) + "\n")


client = MongoClient(args.uri, serverSelectionTimeoutMS=5000)
try:
    client.admin.command("ping")
except ServerSelectionTimeoutError:
    sys.exit("Tidak dapat terhubung ke MongoDB. Jalankan: docker compose up -d mongodb")

koleksi = client[args.db][args.koleksi]
cetak(f"Terhubung ke MongoDB: {args.uri} | database: {args.db} | koleksi: {args.koleksi}")

# ---------------------------------------------------------------- OPERASI SIMPAN
if args.mode in ("semua", "simpan"):
    cetak("\n=== OPERASI SIMPAN (insert_many) ===")
    if not os.path.exists(path_jsonl):
        sys.exit(f"{path_jsonl} tidak ada. Jalankan dulu 10_contoh_prediksi.py di container Spark.")
    koleksi.delete_many({})                     # supaya skrip dapat diulang tanpa duplikat
    koleksi.create_index([("model", ASCENDING), ("id_pengukuran", ASCENDING)], unique=True)

    batch, total = [], 0
    with open(path_jsonl, encoding="utf-8") as f:
        for baris in f:
            batch.append(json.loads(baris))
            if len(batch) == 5000:
                koleksi.insert_many(batch)
                total += len(batch)
                batch = []
    if batch:
        koleksi.insert_many(batch)
        total += len(batch)
    cetak(f"Dokumen tersimpan: {total}")

# ---------------------------------------------------------------- OPERASI BACA
if args.mode in ("semua", "baca"):
    cetak("\n=== OPERASI BACA ===")
    cetak(f"Jumlah dokumen: {koleksi.count_documents({})}")

    cetak("\n-- find_one(): contoh satu dokumen hasil prediksi")
    cetak(json.dumps(koleksi.find_one({}, {"_id": 0}), ensure_ascii=False, indent=2))

    cetak("\n-- find(): 5 prediksi SALAH pertama (benar = false)")
    for doc in koleksi.find({"benar": False}, {"_id": 0}).sort("timestamp", 1).limit(5):
        cetak(json.dumps(doc, ensure_ascii=False))

    cetak("\n-- aggregate(): akurasi per model (dihitung dari data di MongoDB)")
    pipeline = [
        {"$group": {"_id": "$model", "jumlah": {"$sum": 1},
                    "benar": {"$sum": {"$cond": ["$benar", 1, 0]}}}},
        {"$project": {"_id": 0, "model": "$_id", "jumlah": 1, "benar": 1,
                      "akurasi": {"$round": [{"$divide": ["$benar", "$jumlah"]}, 4]}}},
        {"$sort": {"model": 1}},
    ]
    for doc in koleksi.aggregate(pipeline):
        cetak(json.dumps(doc, ensure_ascii=False))

    cetak("\n-- aggregate(): sebaran kategori prediksi per model")
    pipeline = [
        {"$group": {"_id": {"model": "$model", "kategori": "$kategori_prediksi"}, "jumlah": {"$sum": 1}}},
        {"$sort": {"_id.model": 1, "_id.kategori": 1}},
    ]
    for doc in koleksi.aggregate(pipeline):
        cetak(f"{doc['_id']['model']:<28} {doc['_id']['kategori']:<22} {doc['jumlah']}")

cetak(f"\nBukti tersimpan di {path_log}")
log_file.close()
client.close()
