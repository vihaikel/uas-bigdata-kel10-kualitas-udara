# Tabel Evaluasi (dibuat otomatis oleh 09_grafik_evaluasi.py)

Data uji: tahun 2025. Parameter dipilih memakai data validasi 2024, bukan data uji.
Macro = rata-rata sederhana antar kelas (kelas Good yang jarang ikut dihitung penuh); weighted = rata-rata berbobot jumlah data.
Precision kelas yang tidak pernah diprediksi dihitung 0.

## Tabel 1. Perbandingan model, 4 kelas (100% data latih)

| Model | Akurasi | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|
| Random Forest + bobot kelas | 0.4882 | 0.4066 | 0.4408 | **0.4020** | 0.5013 |
| Random Forest | 0.5921 | 0.4613 | 0.4102 | 0.3811 | 0.5423 |
| Decision Tree + bobot kelas | 0.4032 | 0.4069 | 0.4476 | 0.3617 | 0.4211 |
| Decision Tree | 0.5817 | 0.4091 | 0.3988 | 0.3592 | 0.5202 |
| Logistic Regression + bobot kelas | 0.3626 | 0.3784 | 0.4356 | 0.3282 | 0.3937 |
| Logistic Regression | 0.5668 | 0.3700 | 0.3682 | 0.3178 | 0.4780 |
| Linear SVM (OvR) | 0.5636 | 0.2733 | 0.3664 | 0.3122 | 0.4719 |
| Linear SVM (OvR) + bobot kelas | 0.2845 | 0.3377 | 0.4171 | 0.2227 | 0.2407 |
| *Baseline (selalu tebak kelas mayoritas)* | 0.4748 | - | - | - | - |

## Tabel 2a. Recall per kelas

| Model | Good | Moderate | Unhealthy_Sensitive | Unhealthy+ |
|---|---|---|---|---|
| Random Forest + bobot kelas | 0.2638 | 0.4694 | 0.3090 | 0.7209 |
| Random Forest | 0.0046 | 0.8070 | 0.1188 | 0.7105 |
| Decision Tree + bobot kelas | 0.4693 | 0.2654 | 0.3814 | 0.6744 |
| Decision Tree | 0.0031 | 0.8078 | 0.0691 | 0.7154 |
| Logistic Regression + bobot kelas | 0.6319 | 0.2921 | 0.2109 | 0.6074 |
| Logistic Regression | 0.0000 | 0.8750 | 0.0086 | 0.5890 |
| Linear SVM (OvR) | 0.0000 | 0.8681 | 0.0000 | 0.5976 |
| Linear SVM (OvR) + bobot kelas | 0.7209 | 0.1046 | 0.0402 | 0.8028 |

## Tabel 2b. F1 per kelas

| Model | Good | Moderate | Unhealthy_Sensitive | Unhealthy+ |
|---|---|---|---|---|
| Random Forest + bobot kelas | 0.1209 | 0.5621 | 0.3106 | 0.6145 |
| Random Forest | 0.0091 | 0.7233 | 0.1772 | 0.6147 |
| Decision Tree + bobot kelas | 0.1225 | 0.3870 | 0.3345 | 0.6029 |
| Decision Tree | 0.0060 | 0.7169 | 0.1128 | 0.6011 |
| Logistic Regression + bobot kelas | 0.1112 | 0.4011 | 0.2516 | 0.5489 |
| Logistic Regression | 0.0000 | 0.7049 | 0.0168 | 0.5495 |
| Linear SVM (OvR) | 0.0000 | 0.7021 | 0.0000 | 0.5466 |
| Linear SVM (OvR) + bobot kelas | 0.1068 | 0.1790 | 0.0700 | 0.5349 |

Jumlah data uji per kelas: Good = 652, Moderate = 10271, Unhealthy_Sensitive = 5226, Unhealthy+ = 5482

## Tabel 3. Perbandingan biner (AQI <= 100 vs > 100)

| Model | Jenis | Akurasi | Macro-F1 |
|---|---|---|---|
| Random Forest | 4 kelas, dikolapskan | 0.7352 | **0.7331** |
| Decision Tree | 4 kelas, dikolapskan | 0.7244 | 0.7216 |
| Random Forest + bobot kelas | 4 kelas, dikolapskan | 0.7062 | 0.7045 |
| Linear SVM biner | dilatih biner | 0.6899 | 0.6884 |
| Logistic Regression + bobot kelas | 4 kelas, dikolapskan | 0.6862 | 0.6858 |
| Decision Tree + bobot kelas | 4 kelas, dikolapskan | 0.6867 | 0.6823 |
| Linear SVM (OvR) + bobot kelas | 4 kelas, dikolapskan | 0.6820 | 0.6815 |
| Logistic Regression | 4 kelas, dikolapskan | 0.6799 | 0.6652 |
| Linear SVM (OvR) | 4 kelas, dikolapskan | 0.6774 | 0.6633 |
| *Baseline (selalu tebak kelas mayoritas)* | - | 0.5050 | - |

## Tabel 4. Eksperimen skala data (porsi data latih)

| Model | Data latih | Jumlah baris latih | Akurasi | Macro-F1 | Waktu latih (s) | Waktu prediksi (s) |
|---|---|---|---|---|---|---|
| Decision Tree | 25% | 21089 | 0.5673 | 0.3847 | 0.60 | 0.16 |
| Decision Tree | 50% | 42137 | 0.5801 | 0.3950 | 0.62 | 0.15 |
| Decision Tree | 100% | 84054 | 0.5817 | 0.3592 | 0.95 | 0.27 |
| Decision Tree + bobot kelas | 25% | 21089 | 0.4335 | 0.3684 | 0.98 | 0.14 |
| Decision Tree + bobot kelas | 50% | 42137 | 0.4323 | 0.3619 | 1.01 | 0.13 |
| Decision Tree + bobot kelas | 100% | 84054 | 0.4032 | 0.3617 | 0.94 | 0.17 |
| Logistic Regression | 25% | 21089 | 0.5652 | 0.3174 | 1.76 | 0.20 |
| Logistic Regression | 50% | 42137 | 0.5660 | 0.3175 | 1.97 | 0.18 |
| Logistic Regression | 100% | 84054 | 0.5668 | 0.3178 | 2.14 | 0.20 |
| Logistic Regression + bobot kelas | 25% | 21089 | 0.3584 | 0.3225 | 1.08 | 0.16 |
| Logistic Regression + bobot kelas | 50% | 42137 | 0.3560 | 0.3231 | 1.08 | 0.12 |
| Logistic Regression + bobot kelas | 100% | 84054 | 0.3626 | 0.3282 | 1.68 | 0.19 |
| Random Forest | 25% | 21089 | 0.5832 | 0.3755 | 26.88 | 2.47 |
| Random Forest | 50% | 42137 | 0.5903 | 0.3844 | 40.77 | 2.62 |
| Random Forest | 100% | 84054 | 0.5921 | 0.3811 | 25.10 | 1.57 |
| Random Forest + bobot kelas | 25% | 21089 | 0.5141 | 0.3974 | 10.43 | 0.93 |
| Random Forest + bobot kelas | 50% | 42137 | 0.5024 | 0.4038 | 41.10 | 2.94 |
| Random Forest + bobot kelas | 100% | 84054 | 0.4882 | 0.4020 | 56.61 | 2.92 |
| Linear SVM (OvR) | 25% | 21089 | 0.5625 | 0.3114 | 13.42 | 0.88 |
| Linear SVM (OvR) | 50% | 42137 | 0.5635 | 0.3119 | 16.78 | 1.04 |
| Linear SVM (OvR) | 100% | 84054 | 0.5636 | 0.3122 | 16.16 | 1.01 |
| Linear SVM (OvR) + bobot kelas | 25% | 21089 | 0.2804 | 0.2218 | 14.01 | 0.84 |
| Linear SVM (OvR) + bobot kelas | 50% | 42137 | 0.2593 | 0.2147 | 18.44 | 0.79 |
| Linear SVM (OvR) + bobot kelas | 100% | 84054 | 0.2845 | 0.2227 | 13.79 | 0.81 |

Catatan: data uji selalu 2025 penuh; hanya data latih yang disampel. Waktu diukur pada satu mesin/cluster Docker, satu kali jalan, sehingga selisih kecil bisa berasal dari beban sistem.

### Keterangan skala data (otomatis dari angka di atas)

- Decision Tree: data latih 25% -> 100% (x4): waktu latih x1.58, macro-F1 berubah -0.0255.
- Decision Tree + bobot kelas: data latih 25% -> 100% (x4): waktu latih x0.96, macro-F1 berubah -0.0067.
- Logistic Regression: data latih 25% -> 100% (x4): waktu latih x1.22, macro-F1 berubah +0.0004.
- Logistic Regression + bobot kelas: data latih 25% -> 100% (x4): waktu latih x1.56, macro-F1 berubah +0.0057.
- Random Forest: data latih 25% -> 100% (x4): waktu latih x0.93, macro-F1 berubah +0.0056.
- Random Forest + bobot kelas: data latih 25% -> 100% (x4): waktu latih x5.43, macro-F1 berubah +0.0046.
- Linear SVM (OvR): data latih 25% -> 100% (x4): waktu latih x1.20, macro-F1 berubah +0.0008.
- Linear SVM (OvR) + bobot kelas: data latih 25% -> 100% (x4): waktu latih x0.98, macro-F1 berubah +0.0009.

Macro-F1 berubah hingga 0.0255 pada sebagian model dan tidak selalu naik seiring data; penyebabnya antara lain parameter dituning ulang di tiap fraksi dan kelas Good sangat kecil (~3%). Jangan menafsirkan selisih kecil sebagai tren.

Jangan membandingkan model dari selisih waktu beberapa detik pada satu kali jalan.

## Fakta otomatis dari data (periksa sebelum dipakai di artikel)

- Macro-F1 tertinggi: Random Forest + bobot kelas (0.4020).
- Akurasi tertinggi: Random Forest (0.5921); baseline 0.4748.
- Akurasi tidak melampaui baseline: Decision Tree + bobot kelas, Logistic Regression + bobot kelas, Linear SVM (OvR) + bobot kelas (periksa macro-F1/recall; model berbobot sengaja menukar akurasi dengan recall kelas jarang).
- Logistic Regression tidak pernah benar pada kelas: Good (recall 0).
- Linear SVM (OvR) tidak pernah benar pada kelas: Good, Unhealthy_Sensitive (recall 0).
