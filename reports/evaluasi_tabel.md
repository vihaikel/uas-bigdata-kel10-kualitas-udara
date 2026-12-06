# Tabel Evaluasi (dibuat otomatis oleh 09_grafik_evaluasi.py)

Data uji: tahun 2025. Parameter dipilih memakai data validasi 2024, bukan data uji.
Macro = rata-rata sederhana antar kelas (kelas Good yang jarang ikut dihitung penuh); weighted = rata-rata berbobot jumlah data.
Precision kelas yang tidak pernah diprediksi dihitung 0.

## Tabel 1. Perbandingan model, 4 kelas (100% data latih)

| Model | Akurasi | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|
| Random Forest + bobot kelas | 0.4901 | 0.4079 | 0.4431 | **0.4039** | 0.5031 |
| Random Forest | 0.5952 | 0.5249 | 0.4148 | 0.3866 | 0.5457 |
| Decision Tree + bobot kelas | 0.4111 | 0.3941 | 0.4400 | 0.3577 | 0.4227 |
| Decision Tree | 0.5810 | 0.4037 | 0.3981 | 0.3544 | 0.5154 |
| Logistic Regression + bobot kelas | 0.3627 | 0.3785 | 0.4356 | 0.3282 | 0.3938 |
| Logistic Regression | 0.5667 | 0.3699 | 0.3680 | 0.3177 | 0.4779 |
| Linear SVM (OvR) | 0.5636 | 0.2732 | 0.3664 | 0.3121 | 0.4719 |
| Linear SVM (OvR) + bobot kelas | 0.2802 | 0.3331 | 0.4151 | 0.2194 | 0.2342 |
| *Baseline (selalu tebak kelas mayoritas)* | 0.4748 | - | - | - | - |

## Tabel 2a. Recall per kelas

| Model | Good | Moderate | Unhealthy_Sensitive | Unhealthy+ |
|---|---|---|---|---|
| Random Forest + bobot kelas | 0.2699 | 0.4737 | 0.3108 | 0.7182 |
| Random Forest | 0.0107 | 0.8063 | 0.1211 | 0.7211 |
| Decision Tree + bobot kelas | 0.4279 | 0.2901 | 0.3125 | 0.7297 |
| Decision Tree | 0.0031 | 0.8073 | 0.0551 | 0.7269 |
| Logistic Regression + bobot kelas | 0.6319 | 0.2922 | 0.2109 | 0.6074 |
| Logistic Regression | 0.0000 | 0.8749 | 0.0086 | 0.5887 |
| Linear SVM (OvR) | 0.0000 | 0.8681 | 0.0000 | 0.5974 |
| Linear SVM (OvR) + bobot kelas | 0.7209 | 0.0942 | 0.0425 | 0.8028 |

## Tabel 2b. F1 per kelas

| Model | Good | Moderate | Unhealthy_Sensitive | Unhealthy+ |
|---|---|---|---|---|
| Random Forest + bobot kelas | 0.1239 | 0.5649 | 0.3136 | 0.6131 |
| Random Forest | 0.0211 | 0.7255 | 0.1813 | 0.6184 |
| Decision Tree + bobot kelas | 0.1236 | 0.4123 | 0.3033 | 0.5916 |
| Decision Tree | 0.0060 | 0.7162 | 0.0926 | 0.6026 |
| Logistic Regression + bobot kelas | 0.1111 | 0.4013 | 0.2517 | 0.5489 |
| Logistic Regression | 0.0000 | 0.7048 | 0.0168 | 0.5492 |
| Linear SVM (OvR) | 0.0000 | 0.7021 | 0.0000 | 0.5465 |
| Linear SVM (OvR) + bobot kelas | 0.1068 | 0.1650 | 0.0708 | 0.5349 |

Jumlah data uji per kelas: Good = 652, Moderate = 10271, Unhealthy_Sensitive = 5226, Unhealthy+ = 5482

## Tabel 3. Perbandingan biner (AQI <= 100 vs > 100)

| Model | Jenis | Akurasi | Macro-F1 |
|---|---|---|---|
| Random Forest | 4 kelas, dikolapskan | 0.7382 | **0.7362** |
| Decision Tree | 4 kelas, dikolapskan | 0.7240 | 0.7212 |
| Random Forest + bobot kelas | 4 kelas, dikolapskan | 0.7072 | 0.7057 |
| Linear SVM biner | dilatih biner | 0.6899 | 0.6884 |
| Logistic Regression + bobot kelas | 4 kelas, dikolapskan | 0.6863 | 0.6859 |
| Linear SVM (OvR) + bobot kelas | 4 kelas, dikolapskan | 0.6825 | 0.6817 |
| Decision Tree + bobot kelas | 4 kelas, dikolapskan | 0.6837 | 0.6789 |
| Logistic Regression | 4 kelas, dikolapskan | 0.6797 | 0.6650 |
| Linear SVM (OvR) | 4 kelas, dikolapskan | 0.6773 | 0.6633 |
| *Baseline (selalu tebak kelas mayoritas)* | - | 0.5050 | - |

## Tabel 4. Eksperimen skala data (porsi data latih)

| Model | Data latih | Jumlah baris latih | Akurasi | Macro-F1 | Waktu latih (s) | Waktu prediksi (s) |
|---|---|---|---|---|---|---|
| Decision Tree | 25% | 21090 | 0.5760 | 0.3641 | 0.57 | 0.15 |
| Decision Tree | 50% | 42138 | 0.5518 | 0.3946 | 1.00 | 0.18 |
| Decision Tree | 100% | 84055 | 0.5810 | 0.3544 | 0.80 | 0.20 |
| Decision Tree + bobot kelas | 25% | 21090 | 0.4328 | 0.3603 | 0.88 | 0.16 |
| Decision Tree + bobot kelas | 50% | 42138 | 0.4239 | 0.3753 | 0.63 | 0.19 |
| Decision Tree + bobot kelas | 100% | 84055 | 0.4111 | 0.3577 | 0.72 | 0.13 |
| Logistic Regression | 25% | 21090 | 0.5653 | 0.3154 | 1.66 | 0.20 |
| Logistic Regression | 50% | 42138 | 0.5663 | 0.3177 | 2.00 | 0.22 |
| Logistic Regression | 100% | 84055 | 0.5667 | 0.3177 | 2.15 | 0.23 |
| Logistic Regression + bobot kelas | 25% | 21090 | 0.3538 | 0.3192 | 0.89 | 0.22 |
| Logistic Regression + bobot kelas | 50% | 42138 | 0.3569 | 0.3245 | 1.15 | 0.12 |
| Logistic Regression + bobot kelas | 100% | 84055 | 0.3627 | 0.3282 | 1.36 | 0.13 |
| Random Forest | 25% | 21090 | 0.5850 | 0.3806 | 11.03 | 1.00 |
| Random Forest | 50% | 42138 | 0.5916 | 0.3917 | 17.43 | 1.34 |
| Random Forest | 100% | 84055 | 0.5952 | 0.3866 | 27.77 | 1.51 |
| Random Forest + bobot kelas | 25% | 21090 | 0.5123 | 0.3953 | 11.80 | 1.09 |
| Random Forest + bobot kelas | 50% | 42138 | 0.5017 | 0.3988 | 36.81 | 2.65 |
| Random Forest + bobot kelas | 100% | 84055 | 0.4901 | 0.4039 | 23.33 | 1.54 |
| Linear SVM (OvR) | 25% | 21090 | 0.5622 | 0.3114 | 15.25 | 0.80 |
| Linear SVM (OvR) | 100% | 84055 | 0.5636 | 0.3121 | 16.80 | 1.01 |
| Linear SVM (OvR) + bobot kelas | 25% | 21090 | 0.2693 | 0.2078 | 12.84 | 0.66 |
| Linear SVM (OvR) + bobot kelas | 100% | 84055 | 0.2802 | 0.2194 | 16.62 | 0.90 |

Catatan: data uji selalu 2025 penuh; hanya data latih yang disampel. Waktu diukur pada satu mesin/cluster Docker, satu kali jalan, sehingga selisih kecil bisa berasal dari beban sistem.

### Keterangan skala data (otomatis dari angka di atas)

- Decision Tree: data latih 25% -> 100% (x4): waktu latih x1.40, macro-F1 berubah -0.0097.
- Decision Tree + bobot kelas: data latih 25% -> 100% (x4): waktu latih x0.82, macro-F1 berubah -0.0026.
- Logistic Regression: data latih 25% -> 100% (x4): waktu latih x1.30, macro-F1 berubah +0.0023.
- Logistic Regression + bobot kelas: data latih 25% -> 100% (x4): waktu latih x1.53, macro-F1 berubah +0.0090.
- Random Forest: data latih 25% -> 100% (x4): waktu latih x2.52, macro-F1 berubah +0.0060.
- Random Forest + bobot kelas: data latih 25% -> 100% (x4): waktu latih x1.98, macro-F1 berubah +0.0086.
- Linear SVM (OvR): data latih 25% -> 100% (x4): waktu latih x1.10, macro-F1 berubah +0.0007.
- Linear SVM (OvR) + bobot kelas: data latih 25% -> 100% (x4): waktu latih x1.29, macro-F1 berubah +0.0116.

Waktu latih naik jauh lebih lambat daripada ukuran data (kenaikan terbesar x2.52 untuk data x4). Pada data sekecil ini waktu didominasi overhead Spark (penjadwalan job dan iterasi), jadi hasil ini TIDAK menunjukkan penskalaan linear dan tidak boleh ditulis demikian.

Perubahan macro-F1 semua model kecil (maks 0.0116): menambah data latih tidak banyak membantu model dengan 7 fitur ini; keterbatasan ada pada fitur (CO2, suhu, kelembapan, waktu), bukan pada jumlah data.

Jangan membandingkan model dari selisih waktu beberapa detik pada satu kali jalan.

## Fakta otomatis dari data (periksa sebelum dipakai di artikel)

- Macro-F1 tertinggi: Random Forest + bobot kelas (0.4039).
- Akurasi tertinggi: Random Forest (0.5952); baseline 0.4748.
- Akurasi tidak melampaui baseline: Decision Tree + bobot kelas, Logistic Regression + bobot kelas, Linear SVM (OvR) + bobot kelas (periksa macro-F1/recall; model berbobot sengaja menukar akurasi dengan recall kelas jarang).
- Logistic Regression tidak pernah benar pada kelas: Good (recall 0).
- Linear SVM (OvR) tidak pernah benar pada kelas: Good, Unhealthy_Sensitive (recall 0).
