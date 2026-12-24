# Klasifikasi Kualitas Udara Benowo, Surabaya dengan HDFS, Apache Spark, dan Spark MLlib

Proyek Akhir Mata Kuliah Big Data, S1 Informatika, Fakultas Teknik, Universitas Negeri Surabaya.
**Kelompok 10 · Topik 8: Kualitas Udara · Algoritma yang disarankan: Linear SVC**

Proyek ini membangun alur Big Data lengkap: data sensor kualitas udara disimpan di **HDFS**, dibersihkan dan dianalisis dengan **Apache Spark**, lalu dipakai untuk melatih model klasifikasi dengan **Spark MLlib** (Linear SVC sebagai model utama, dibandingkan dengan Logistic Regression, Decision Tree, dan Random Forest). Hasil prediksi dapat disimpan dan dibaca kembali melalui **MongoDB** (opsional).

```
Sumber Data → HDFS → Apache Spark → Spark MLlib → Evaluasi Hasil → (MongoDB) → Draf Artikel
```

## 1. Tujuan

Mengklasifikasikan kategori kualitas udara (berdasarkan ambang batas AQI US) dari pembacaan sensor dan informasi waktu, serta mengukur performa model dan waktu pemrosesannya pada skenario eksperimen yang berbeda.

Kategori AQI (label 4 kelas):

| Label | Kategori | Rentang AQI US |
|---|---|---|
| 0 | Good | 0–50 |
| 1 | Moderate | 51–100 |
| 2 | Unhealthy for Sensitive Groups | 101–150 |
| 3 | Unhealthy ke atas | > 150 |

Label biner tambahan (`label_biner`): 0 = Good/Moderate, 1 = tidak sehat (AQI > 100).

## 2. Dataset

| Item | Keterangan |
|---|---|
| Nama | AirQuality Benowo (sensor kualitas udara, Benowo, Surabaya) |
| File | `data/raw/AirQuality_Benowo_xv6vmsv.xlsx` (satu sheet per tahun) |
| Periode | 2022-01-01 sampai 2025-09-20 |
| Frekuensi | sekitar 15 menit |
| Ukuran | sekitar 106 ribu baris (angka pastinya ada di `reports/laporan_pembersihan.md`) |
| Atribut | `aqi_us`, `aqi_cn`, `pm25`, `pm10`, `pm1`, `co2`, `temp_c`, `temp_f`, `humidity` |
| Sumber / URL | **https://data.mendeley.com/datasets/v9ykfbnvwk** |
| Lisensi | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| Cara pengumpulan | **Diperoleh dari pengukuran menggunakan perangkat AirVisual Pro** |

Keterbatasan data: terdapat celah waktu (mis. Maret–Mei 2023 tidak ada data, 2023 hanya mencakup sekitar 178 hari, dan 2025 berhenti pada September). Rincian per tahun ada di `reports/analisis_ringkasan_tahun.csv` dan `reports/grafik_ringkasan_tahun.png`.

## 3. Teknologi

| Komponen | Versi / Keterangan |
|---|---|
| Hadoop (HDFS + YARN) | `apache/hadoop:3.4.3` (1 namenode, 2 datanode, 1 resourcemanager, 2 nodemanager) |
| Apache Spark + MLlib | `apache/spark:3.5.6` (mode local di container `spark`) |
| MongoDB (opsional) | `mongo:7` |
| Python di komputer host | 3.11 (pandas, openpyxl, matplotlib, numpy, pymongo) |
| Orkestrasi | Docker Compose |

## 4. Struktur Proyek

```
config/*-site.xml          konfigurasi Hadoop (core, hdfs, mapred, yarn)
data/raw/                  dataset asli (xlsx)
data/processed/            CSV hasil konversi src/prepare_data.py
data/clean/, data/hdfs/    salinan lokal keluaran Parquet (opsional, hanya untuk arsip)
hdfs_scripts/              skrip kelola dataset di HDFS
src/                       skrip Python (persiapan data, Spark, MLlib, visualisasi, MongoDB)
reports/                   keluaran analisis, evaluasi, grafik, dan bukti
docker-compose.yml         cluster Hadoop + Spark + MongoDB
```

### Skrip di `src/`

| Skrip | Dijalankan di | Fungsi | Keluaran utama |
|---|---|---|---|
| `prepare_data.py` | host | menggabungkan sheet xlsx menjadi satu CSV (Spark tidak membaca xlsx secara bawaan) | `data/processed/*.csv` |
| `02_preprocess_spark.py` | Spark | membaca dari HDFS, memeriksa skema/jumlah baris, menangani duplikat dan data tidak valid, membuat label dan fitur waktu | `/kualitas-udara/clean/benowo_clean`, `reports/laporan_pembersihan.md` |
| `03_analisis.py` | Spark | 3 analisis: pola jam, pola bulan, korelasi fitur terhadap target (DataFrame API)) | `reports/analisis_*.csv` |
| `04_visualisasi.py` | host | grafik dari hasil analisis | `reports/grafik_pola_*.png`, `grafik_korelasi_sensor.png`, `grafik_kelas_per_tahun.png`, `grafik_ringkasan_tahun.png` |
| `05_feature_engineering.py` | Spark | VectorAssembler + StandardScaler, pembagian data latih/uji | `/kualitas-udara/features/benowo_fitur`, `reports/distribusi_kelas_train_test.csv` |
| `06_svm_ovr.py` | Spark | OneVsRest(LinearSVC) 4 kelas (dengan/tanpa bobot kelas) dan SVM biner, tuning, prediksi | `/kualitas-udara/predictions/`, `/kualitas-udara/models/`, `reports/*_svm.csv` |
| `07_model_pembanding.py` | Spark | Logistic Regression, Decision Tree, Random Forest | `/kualitas-udara/predictions/`, `reports/*_pembanding.csv` |
| `08_evaluasi.py` | Spark | metrik semua model (accuracy, precision, recall, F1, confusion matrix, baseline) | `reports/evaluasi_*.csv`, `baseline_accuracy.txt` |
| `09_grafik_evaluasi.py` | host | grafik dan tabel evaluasi untuk artikel | `reports/grafik_*.png`, `evaluasi_tabel.md` |
| `10_contoh_prediksi.py` | Spark | menampilkan contoh prediksi, mengekspor prediksi sebagai dokumen JSON | `reports/contoh_prediksi.csv`, `prediksi_mongodb.jsonl` |
| `11_mongodb.py` | host | menyimpan dan membaca kembali prediksi di MongoDB (opsional) | `reports/mongodb_bukti.txt` |

## 5. Menjalankan

### 5.1 Prasyarat

- Docker Desktop menyala.
- Python 3 di komputer host, lalu pasang dependensi:
  ```powershell
  python -m pip install -r requirements.txt
  ```
- Nama container sama dengan proyek praktikum `C:\bigdata\mapreduce`, jadi matikan dulu cluster itu (`docker compose down`).
- Dari Git Bash (bukan PowerShell), jalankan `export MSYS_NO_PATHCONV=1` dulu supaya path `/hdfs_scripts/...` tidak diubah menjadi path Windows.

### 5.2 Persiapan data dan cluster

```powershell
python src/prepare_data.py                                                   # xlsx -> data/processed/*.csv
docker compose up -d                                                         # nyalakan cluster
docker exec -u hadoop namenode bash /hdfs_scripts/hdfs_dataset.sh upload     # upload dataset ke HDFS
docker exec spark bash -c "apt-get update && apt-get install -y python3-numpy"   # sekali per container Spark
```

`numpy` di container Spark dibutuhkan MLlib dan hilang jika container dibuat ulang.

Web UI: HDFS <http://localhost:9870> · YARN <http://localhost:8088> · Spark <http://localhost:4040> (saat job berjalan) · NodeManager <http://localhost:8042>, <http://localhost:8043>

### 5.3 Menjalankan pipeline (urutan wajib)

```powershell
# Pengolahan dan analisis
docker exec spark /opt/spark/bin/spark-submit /src/02_preprocess_spark.py
docker exec spark /opt/spark/bin/spark-submit /src/03_analisis.py
python src/04_visualisasi.py

# Fitur dan model
docker exec spark /opt/spark/bin/spark-submit /src/05_feature_engineering.py
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py
docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py

# Eksperimen skala data (data latih diperkecil)
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py --fraksi 0.25
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py --fraksi 0.5
docker exec spark /opt/spark/bin/spark-submit /src/06_svm_ovr.py #fraksi 1.0 (default)
docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py --fraksi 0.25
docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py --fraksi 0.5
docker exec spark /opt/spark/bin/spark-submit /src/07_model_pembanding.py #fraksi 1.0 (default)

# Evaluasi dan grafik
docker exec spark /opt/spark/bin/spark-submit /src/08_evaluasi.py
python src/09_grafik_evaluasi.py --report-dir reports
```

Catatan penting:

- Jalankan `06` dan `07` **tanpa** `--fraksi` hanya sekali. Laporan CSV tahap ini bersifat menambah baris (append). Sebelum mengulang dari awal, hapus: `reports/hasil_tuning_svm.csv`, `waktu_latih_svm.csv`, `recall_per_kelas_svm.csv`, `hasil_tuning_pembanding.csv`, `waktu_latih_pembanding.csv`.
- Jalankan `03` sebelum `04`, dan `08` sebelum `09`.
- Jika mengubah `02` atau fitur di `05`, jalankan ulang semua tahap sesudahnya (`05` → `06` → `07` → `08` → `09`) agar semua angka berasal dari satu run.

### 5.4 Contoh prediksi dan MongoDB (opsional)

```powershell
docker compose up -d mongodb
docker exec spark /opt/spark/bin/spark-submit /src/10_contoh_prediksi.py
python src/11_mongodb.py
```

Alur penyimpanan: HDFS (`predictions/`) → Spark (`10_contoh_prediksi.py`) → file JSON Lines → `pymongo` (`11_mongodb.py`) → MongoDB. Ini bukan konektor Spark–MongoDB langsung. `11_mongodb.py` melakukan operasi simpan (`insert_many`) dan operasi baca (`find_one`, `find`, `aggregate`). Contoh dokumen:

```json
{"id_pengukuran": "20250101001500", "timestamp": "2025-01-01 00:15:00",
 "label_asli": "Moderate", "kategori_prediksi": "Unhealthy_Sensitive",
 "benar": false, "model": "Linear SVC (OneVsRest)", "sumber": "Spark MLlib"}
```

### 5.5 Mengelola dataset di HDFS

Perintah: `docker exec -u hadoop namenode bash /hdfs_scripts/hdfs_dataset.sh <perintah>`

| Perintah | Fungsi |
|---|---|
| `upload` | salin `data/raw` dan `data/processed` ke `/kualitas-udara/` di HDFS |
| `ls` | daftar file dataset di HDFS |
| `head [N]` | tampilkan N baris pertama CSV |
| `download <path>` | ambil dari HDFS ke `data/download/` |
| `rm <path>` | hapus file/folder di `/kualitas-udara/` |
| `report` | status cluster dan datanode |

Struktur direktori HDFS:

```
/kualitas-udara/raw/           dataset mentah (xlsx)
/kualitas-udara/processed/     CSV hasil konversi
/kualitas-udara/clean/         Parquet hasil pembersihan Spark
/kualitas-udara/features/      Parquet fitur (siap MLlib)
/kualitas-udara/models/        model tersimpan
/kualitas-udara/predictions/   prediksi data uji 2025 per model
```

Bukti HDFS untuk artikel: `docker exec -u hadoop namenode /opt/hadoop/bin/hdfs dfs -ls -R -h /kualitas-udara`

Matikan: `docker compose down` (data HDFS tetap tersimpan) · hapus total: `docker compose down -v`

## 6. Rancangan Eksperimen

**Fitur (7):** `co2`, `temp_c`, `humidity`, `jam_sin`, `jam_cos`, `bulan`, `hari_minggu`, distandarisasi dengan `StandardScaler`.

**Mengapa PM2.5/PM10 tidak dipakai sebagai fitur:** label dihitung dari `aqi_us`, dan `aqi_us` sendiri adalah fungsi langsung dari PM2.5. Memasukkan PM2.5 sebagai fitur menyebabkan kebocoran label (model hanya menghafal rumus). Karena itu klasifikasi dilakukan dari sensor non-partikel dan waktu, dan hasilnya diharapkan lebih rendah. Bukti korelasinya ada di `reports/analisis_korelasi.csv`.

**Pembagian data (berbasis waktu, bukan acak):**

| Tahap | Data latih | Data evaluasi |
|---|---|---|
| Tuning parameter | 2022–2023 | validasi 2024 |
| Model final | 2022–2024 | uji 2025 |

Data uji 2025 tidak dipakai untuk memilih parameter. Pemilihan parameter memakai macro-F1 agar kelas Good yang jarang (sekitar 3%) ikut dihitung.

**Model:**

| Model | Folder prediksi | Keterangan |
|---|---|---|
| Linear SVC (OneVsRest) | `svm_ovr` | model utama (algoritma yang disarankan topik) |
| Linear SVC (OneVsRest, bobot kelas) | `svm_ovr_bobot` | menangani ketidakseimbangan kelas |
| Linear SVC biner | `svm_biner` | label biner (AQI > 100) |
| Logistic Regression | `logreg` | pembanding |
| Decision Tree | `decision_tree` | pembanding |
| Random Forest | `random_forest` | pembanding |

**Evaluasi:** accuracy, precision, recall, F1 (per kelas dan macro/weighted), confusion matrix, baseline kelas mayoritas, serta waktu latih dan prediksi pada fraksi data latih 25%, 50%, dan 100%.

## 7. Hasil

Hasil lengkap dihasilkan otomatis dan tidak ditulis ulang di sini agar selalu sesuai run terakhir:

| File | Isi |
|---|---|
| `reports/evaluasi_tabel.md` | tabel perbandingan model, per kelas, dan skala data (siap tempel ke artikel) |
| `reports/evaluasi_ringkasan.csv` | metrik semua model |
| `reports/baseline_accuracy.txt` | akurasi baseline kelas mayoritas |
| `reports/laporan_pembersihan.md` | alur jumlah baris dan aturan pembersihan |
| `reports/grafik_*.png` | grafik analisis dan evaluasi |

## 8. Keterbatasan

- Data sekitar 106 ribu baris (skala kecil untuk Spark), sehingga waktu latih didominasi overhead dan hampir tidak berubah terhadap ukuran data pada eksperimen fraksi.
- Cluster berjalan pada satu mesin (Docker), bukan klaster fisik.
- Terdapat celah waktu pada data (lihat bagian 2).
- Fitur sensor non-partikel memiliki daya prediksi terbatas; performa model sengaja dibandingkan dengan baseline kelas mayoritas.
- Model dengan pohon (Random Forest) membutuhkan memori besar; jika muncul `OutOfMemoryError`, jalankan dengan `--driver-memory 4g`.

## 9. Pemecahan Masalah

| Gejala | Solusi |
|---|---|
| `FileNotFoundError: '/reports/...'` saat menjalankan skrip di Windows | gunakan opsi `--report-dir reports`; hapus folder `C:\reports` jika terbentuk |
| `ModuleNotFoundError: pymongo` | `python -m pip install pymongo` |
| `OutOfMemoryError: Java heap space` | tambahkan `--driver-memory 4g` pada `spark-submit`; pastikan RAM WSL2 cukup |
| `numpy` tidak ditemukan di container Spark | jalankan ulang perintah `apt-get install python3-numpy` (bagian 5.2) |
| Tidak dapat terhubung ke MongoDB | `docker compose up -d mongodb`; jika gagal start di mesin virtual, ganti image menjadi `mongo:4.4` |
| Baris ganda di `reports/*.csv` | hapus CSV laporan yang bersifat append lalu jalankan ulang (bagian 5.3) |

## 10. Kontribusi Anggota

| Nama | NIM | Kontribusi |
|---|---|---|
| **Mohamad Hafiz Sabar** | **24051204071** | **Membangun Model Pembanding dan Melakukan Evaluasi Seluruh Model.** |
| **Yoan Fandi Effendi** | **24051204072** | **Mencari dan Mengelola Data, Pengunggahan Data ke HDFS, dan Dokumentasi Data.** |
| **Renjiro Albajili Mahdika** | **24051204077** | **Pemodelan dengan Spark MLlib, Tuning Parameter, dan Penanganan Ketimpangan Kelas.** |
| **Fawwaz Baghiz** | **24051204094** | **Preprocessing dan Data Cleaning dengan Apache Spark (ETL).** |
| **Muhammad Fahreza Yudistra** | **240512040103** | **Analisis dan Rekayasa Fitur, Visualisasi, Scalling, dan Train-Test Split Data** |

## 11. Referensi

- Dokumentasi Apache Hadoop: <https://hadoop.apache.org/docs/stable/>
- Dokumentasi Apache Spark dan MLlib: <https://spark.apache.org/docs/3.5.6/>
- U.S. EPA, *Technical Assistance Document for the Reporting of Daily Air Quality (AQI)*.
- Dataset: **https://data.mendeley.com/datasets/v9ykfbnvwk**
