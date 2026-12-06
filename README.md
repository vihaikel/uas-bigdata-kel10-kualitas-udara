# uas-bigdata-kel10-kualitas-udara

Analisis kualitas udara Benowo, Surabaya (2019–2025) dengan HDFS, Spark, dan MLlib.

## Struktur

```
config/*-site.xml          konfigurasi Hadoop (core, hdfs, mapred, yarn)
data/raw/                  dataset asli (xlsx)
data/processed/            CSV seragam hasil src/prepare_data.py
hdfs_scripts/              script kelola dataset di HDFS
src/                       script Python (persiapan data, Spark/MLlib)
docker-compose.yml         cluster Hadoop: namenode, datanode1-2, resourcemanager, nodemanager1-2
```

## Menjalankan

Prasyarat: Docker Desktop menyala, Python 3 + `pip install -r requirements.txt`.
Nama container sama dengan proyek praktikum `C:\bigdata\mapreduce`, jadi matikan dulu cluster itu (`docker compose down`).

```powershell
python src/prepare_data.py                 # 1. xlsx -> data/processed/*.csv
docker compose up -d                       # 2. nyalakan cluster
docker exec -u hadoop namenode bash /hdfs_scripts/hdfs_dataset.sh upload   # 3. upload ke HDFS
```

Dari Git Bash (bukan PowerShell), jalankan `export MSYS_NO_PATHCONV=1` dulu supaya path `/hdfs_scripts/...` tidak diubah jadi path Windows.

Web UI: HDFS http://localhost:9870 · YARN http://localhost:8088 · NodeManager http://localhost:8042, :8043

Perintah kelola dataset (`docker exec -u hadoop namenode bash /hdfs_scripts/hdfs_dataset.sh <perintah>`):

| Perintah | Fungsi |
|---|---|
| `upload` | salin `data/raw` dan `data/processed` ke `/kualitas-udara/` di HDFS |
| `ls` | daftar file dataset di HDFS |
| `head [N]` | tampilkan N baris pertama CSV |
| `download <path>` | ambil dari HDFS ke `data/download/` |
| `rm <path>` | hapus file/folder di `/kualitas-udara/` |
| `report` | status cluster dan datanode |

Path dataset di HDFS: `hdfs://namenode:8020/kualitas-udara/processed/airquality_benowo_clean.csv`

Matikan: `docker compose down` (data HDFS tetap tersimpan) · hapus total: `docker compose down -v`


## Tahap 2: Pra-pemrosesan dengan Apache Spark (Peran 2)

Service `spark` (`apache/spark:3.5.6`) sudah ditambahkan ke `docker-compose.yml` dan terhubung langsung ke HDFS (`hdfs://namenode:8020`) dengan user `hadoop`.

Menjalankan pembersihan data, pembuatan label klasifikasi, dan ekstraksi fitur waktu:

```powershell
docker exec spark /opt/spark/bin/spark-submit /src/02_preprocess_spark.py
```

## Tahap 4: Model SVM dengan Spark MLlib (Peran 4)

Script: `src/06_svm_ovr.py`. Membaca `/kualitas-udara/features/benowo_fitur` (keluaran `05_feature_engineering.py`), jadi jalankan tahap 2 dan 3 lebih dulu.

Prasyarat: container `spark` butuh `numpy` (hilang jika container dibuat ulang dengan `docker compose down` lalu `up`):

```powershell
docker exec spark bash -c "apt-get update && apt-get install -y python3-numpy"
```

Menjalankan (tidak perlu virtual environment; semua berjalan di dalam container):

```powershell
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py                  # penuh: tuning, bobot kelas, SVM biner
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py --fraksi 0.25    # eksperimen skala data
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py --fraksi 0.5
```

Opsi: `--bobot tidak|ya|keduanya`, `--tanpa-biner`, `--tanpa-simpan-model`. Jalankan tanpa `--fraksi` hanya sekali karena laporan CSV bersifat menambah baris.

Rancangan eksperimen:

- Tuning manual (bukan `CrossValidator` acak, karena data deret waktu): latih 2022-2023, validasi 2024, `regParam` 0.001 / 0.01 / 0.1 / 1.0, `maxIter=100`, dipilih berdasarkan macro-F1.
- Final: latih ulang pada 2022-2024 dengan `regParam` terbaik, prediksi data uji 2025.
- Tiga model: `svm_ovr` (OneVsRest + LinearSVC, 4 kelas), `svm_ovr_bobot` (dengan bobot kelas), `svm_biner` (LinearSVC, `label_biner`).

Output:

| Lokasi | Isi |
|---|---|
| `/kualitas-udara/models/{svm_ovr,svm_ovr_bobot,svm_biner}` | model tersimpan (hanya pada run penuh) |
| `/kualitas-udara/predictions/{svm_ovr,svm_ovr_bobot,svm_biner}` | Parquet: `timestamp`, label, `prediction` (data uji 2025) |
| `reports/hasil_tuning_svm.csv` | macro-F1 dan akurasi validasi tiap `regParam` |
| `reports/recall_per_kelas_svm.csv` | recall, precision, F1 per kelas (tanpa vs dengan bobot) |
| `reports/waktu_latih_svm.csv` | waktu latih dan prediksi per fraksi data |

Catatan untuk evaluasi (Peran 5): kolom label prediksi `svm_ovr` dan `svm_ovr_bobot` bernama `label_4kelas`, sedangkan `svm_biner` bernama `label_biner` (`label_biner = 1` jika `label_4kelas >= 2`, yaitu AQI di atas 100). Run dengan `--fraksi` menulis prediksi ke folder berakhiran `_f25`, `_f50`, dan tidak menyimpan model.
