# Laporan Pembersihan Data

Sumber: `hdfs://namenode:8020/kualitas-udara/processed/airquality_benowo_merged.csv`
Keluaran: `hdfs://namenode:8020/kualitas-udara/clean/benowo_clean`

## Alur jumlah baris
| Tahap | Jumlah baris | Dibuang |
|---|---|---|
| Data dibaca dari HDFS | 106,157 | - |
| Setelah buang duplikat | 106,126 | 31 |
| Setelah buang data tidak valid (kolom wajib) | 105,713 | 413 |
| **Data bersih akhir** | **105,713** | |

Rentang waktu: 2022-01-01 00:10:00 sampai 2025-09-20 07:43:00
Dari baris yang dibuang pada tahap data tidak valid, 0 baris memiliki nilai kosong (null) pada kolom wajib; sisanya di luar batas kewajaran.

## Nilai kosong pada data masukan
{'timestamp': 0, 'aqi_us': 0, 'aqi_cn': 0, 'pm25': 0, 'pm10': 0, 'pm1': 0, 'co2': 0, 'temp_c': 0, 'temp_f': 0, 'humidity': 0}

## Aturan data tidak valid
- Baris DIBUANG bila kolom wajib di luar batas: AQI US (0, 500), PM2.5 (0, 1000), PM10 (0, 1000).
- Kolom opsional di luar batas DIUBAH menjadi NULL (baris tetap): {'pm1': 0, 'co2': 23, 'temp_c': 5, 'humidity': 0}
  (batas: PM1 (0, 1000), CO2 (300, 5000), suhu (15, 45), kelembapan (0, 100))

## Sebaran kategori AQI US
| kategori_aqi | count | persen |
|---|---|---|
| Moderate | 51415 | 48.64 |
| Unhealthy | 25045 | 23.69 |
| Unhealthy_Sensitive | 24485 | 23.16 |
| Good | 3016 | 2.85 |
| Very_Unhealthy | 1703 | 1.61 |
| Hazardous | 49 | 0.05 |

## Sebaran label 4 kelas (0=Good, 1=Moderate, 2=Unhealthy_Sensitive, 3=Unhealthy ke atas)
| label_4kelas | count | persen |
|---|---|---|
| 0 | 3016 | 2.85 |
| 1 | 51415 | 48.64 |
| 2 | 24485 | 23.16 |
| 3 | 26797 | 25.35 |

## Sebaran label biner (0=Good/Moderate, 1=tidak sehat)
| label_biner | count | persen |
|---|---|---|
| 0 | 54431 | 51.49 |
| 1 | 51282 | 48.51 |

## Baris per tahun
| tahun | baris |
|---|---|
| 2022 | 34913 |
| 2023 | 16652 |
| 2024 | 32505 |
| 2025 | 21643 |

Baris dengan fitur sensor lengkap (PM1, CO2, suhu, kelembapan): 105,685 dari 105,713.

## Catatan untuk tahap berikutnya
- Jangan pakai `pm25`, `pm10`, `pm1`, `aqi_cn` sebagai fitur bila label dari `aqi_us` (kebocoran label).
- Bagi data latih/uji berdasarkan waktu (`timestamp`/`tahun`), bukan acak.
