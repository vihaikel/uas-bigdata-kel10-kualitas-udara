"""
PERAN 5 - GRAFIK dan TABEL EVALUASI untuk artikel.

INPUT : /reports/evaluasi_ringkasan.csv, evaluasi_per_kelas.csv, evaluasi_confusion.csv   (dari 08_evaluasi.py)
        /reports/waktu_latih_svm.csv, waktu_latih_pembanding.csv                          (dari 06 dan 07)
        /reports/skala_replikasi.csv                                                      (dari 10_skala_replikasi.py, opsional)
OUTPUT: /reports/grafik_perbandingan_model.png   akurasi & macro-F1 semua model (4 kelas) + baseline
        /reports/grafik_recall_f1_per_kelas.png  recall dan F1 per kelas (siapa yang gagal di kelas mana)
        /reports/grafik_confusion_matrix.png     confusion matrix ternormalisasi per baris
        /reports/grafik_biner.png                perbandingan biner (svm_biner vs model 4 kelas yang dikolapskan)
        /reports/grafik_skala_data.png           macro-F1 dan waktu latih terhadap fraksi data latih
        /reports/grafik_skala_replikasi.png      waktu latih terhadap ukuran data yang DIPERBESAR (dari 10_skala_replikasi.py, opsional)
        /reports/evaluasi_tabel.md               tabel siap tempel ke bagian Hasil dan Pembahasan

Jalankan (di container, jika matplotlib tersedia) atau di komputer sendiri:
  python src/09_grafik_evaluasi.py --report-dir reports
"""
import argparse, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--report-dir", default="/reports")
args = ap.parse_args()
R = args.report_dir
DPI = 200

ring = pd.read_csv(os.path.join(R, "evaluasi_ringkasan.csv"))
kelas_df = pd.read_csv(os.path.join(R, "evaluasi_per_kelas.csv"))
conf = pd.read_csv(os.path.join(R, "evaluasi_confusion.csv"))

NAMA_KELAS_4 = ["Good", "Moderate", "Unhealthy_Sensitive", "Unhealthy+"]


def nama_tampil(m):
    dasar = {"svm_ovr": "Linear SVM (OvR)", "svm_biner": "Linear SVM biner", "logreg": "Logistic Regression",
             "decision_tree": "Decision Tree", "random_forest": "Random Forest"}
    bobot = m.endswith("_bobot")
    kunci = m[:-6] if bobot else m
    return dasar.get(kunci, kunci) + (" + bobot kelas" if bobot else "")


def waktu_data():
    """Gabungkan waktu latih SVM dan model pembanding; bila ada baris ganda ambil yang terakhir."""
    bagian = []
    for f in ["waktu_latih_svm.csv", "waktu_latih_pembanding.csv"]:
        p = os.path.join(R, f)
        if os.path.exists(p):
            bagian.append(pd.read_csv(p)[["model", "fraksi", "n_latih", "waktu_latih_detik", "waktu_prediksi_detik"]])
    if not bagian:
        return pd.DataFrame(columns=["model", "fraksi", "n_latih", "waktu_latih_detik", "waktu_prediksi_detik"])
    return pd.concat(bagian).drop_duplicates(["model", "fraksi"], keep="last")


# data utama: 4 kelas, 100% data latih
u4 = ring[(ring.tipe_tugas == "4kelas") & (ring.fraksi == 1.0)].sort_values("macro_f1", ascending=False).reset_index(drop=True)
baseline4 = u4.baseline_mayoritas.iloc[0] if len(u4) else np.nan

# ------------------------------------------------------------------ GRAFIK 1: perbandingan model
if len(u4):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(u4)); w = 0.38
    b1 = ax.bar(x - w / 2, u4.akurasi, w, label="Akurasi", color="tab:blue")
    b2 = ax.bar(x + w / 2, u4.macro_f1, w, label="Macro-F1", color="tab:orange")
    ax.axhline(baseline4, color="gray", linestyle="--", linewidth=1.2)
    ax.text(len(u4) - 0.5, baseline4 + 0.008, f"Baseline mayoritas ({baseline4:.2%})", ha="right", fontsize=9, color="gray")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([nama_tampil(m) for m in u4.model], rotation=25, ha="right")
    ax.set_ylim(0, max(u4.akurasi.max(), u4.macro_f1.max()) + 0.1)
    ax.set_title("Perbandingan model - 4 kelas AQI US (data uji 2025)")
    ax.set_ylabel("Nilai metrik")
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_perbandingan_model.png"), dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ GRAFIK 2: recall & F1 per kelas
pk = kelas_df[(kelas_df.tipe_tugas == "4kelas") & (kelas_df.fraksi == 1.0)]
if len(pk):
    urut = list(u4.model)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(urut) + 2.6))
    for ax, metrik, judul in zip(axes, ["recall", "f1"], ["Recall per kelas", "F1 per kelas"]):
        M = pk.pivot(index="model", columns="kelas", values=metrik).loc[urut]
        im = ax.imshow(M.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(NAMA_KELAS_4, rotation=20, ha="right")
        ax.set_yticks(range(len(urut))); ax.set_yticklabels([nama_tampil(m) for m in urut] if metrik == "recall" else [])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black", fontsize=9)
        ax.set_title(judul)
    fig.suptitle("Kinerja per kelas (data uji 2025)")
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_recall_f1_per_kelas.png"), dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ GRAFIK 3: confusion matrix
cm = conf[(conf.tipe_tugas == "4kelas") & (conf.fraksi == 1.0)]
if len(cm):
    model_cm = list(u4.model)
    kolom = 4 if len(model_cm) > 4 else len(model_cm)
    baris = int(np.ceil(len(model_cm) / kolom))
    fig, axes = plt.subplots(baris, kolom, figsize=(4.2 * kolom, 4.0 * baris), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), model_cm):
        ax.axis("on")
        M = cm[cm.model == m].pivot(index="kelas_sebenarnya", columns="kelas_prediksi", values="jumlah").reindex(index=range(4), columns=range(4)).fillna(0).values
        P = M / M.sum(axis=1, keepdims=True)
        ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{P[i, j]:.0%}", ha="center", va="center", color="white" if P[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(["G", "M", "US", "U+"]); ax.set_yticklabels(["G", "M", "US", "U+"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
        ax.set_title(nama_tampil(m), fontsize=10)
    fig.suptitle("Confusion matrix (persen per baris = recall)  G=Good  M=Moderate  US=Unhealthy_Sensitive  U+=Unhealthy+", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_confusion_matrix.png"), dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ GRAFIK 4: perbandingan biner
ub = ring[(ring.tipe_tugas.isin(["biner", "biner_dari_4kelas"])) & (ring.fraksi == 1.0)].sort_values("macro_f1", ascending=False).reset_index(drop=True)
if len(ub):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(ub)); w = 0.38
    b1 = ax.bar(x - w / 2, ub.akurasi, w, label="Akurasi", color="tab:blue")
    b2 = ax.bar(x + w / 2, ub.macro_f1, w, label="Macro-F1", color="tab:orange")
    bb = ub.baseline_mayoritas.iloc[0]
    ax.axhline(bb, color="gray", linestyle="--", linewidth=1.2)
    ax.text(len(ub) - 0.5, bb + 0.008, f"Baseline mayoritas ({bb:.2%})", ha="right", fontsize=9, color="gray")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([nama_tampil(m) + ("\n(dilatih biner)" if t == "biner" else "\n(4 kelas, dikolapskan)")
                        for m, t in zip(ub.model, ub.tipe_tugas)], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("Perbandingan biner: AQI <= 100 vs > 100 (data uji 2025)")
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_biner.png"), dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ GRAFIK 5: skala data
wk = waktu_data()
sk = ring[ring.tipe_tugas == "4kelas"].merge(wk, on=["model", "fraksi"], how="left")
banyak = sk.groupby("model").fraksi.nunique()
model_skala = list(banyak[banyak >= 2].index)
if model_skala:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for m in model_skala:
        d = sk[sk.model == m].sort_values("fraksi")
        axes[0].plot(d.fraksi * 100, d.macro_f1, marker="o", label=nama_tampil(m))
        axes[1].plot(d.fraksi * 100, d.waktu_latih_detik, marker="o", label=nama_tampil(m))
    axes[0].set_title("Macro-F1 (data uji 2025) vs porsi data latih"); axes[0].set_ylabel("Macro-F1")
    axes[1].set_title("Waktu latih model final vs porsi data latih"); axes[1].set_ylabel("Waktu latih (detik)")
    for ax in axes:
        ax.set_xlabel("Porsi data latih (%)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_skala_data.png"), dpi=DPI); plt.close(fig)
else:
    print("PERINGATAN: belum ada model dengan >=2 fraksi data; grafik skala data dilewati.")
    print("            Jalankan 06_svm_ovr.py dan 07_model_pembanding.py dengan --fraksi 0.25 dan 0.5, lalu 08_evaluasi.py.")


# ------------------------------------------------------------------ GRAFIK 6: skala dengan data direplikasi
rep_path = os.path.join(R, "skala_replikasi.csv")
rep = pd.read_csv(rep_path) if os.path.exists(rep_path) else None
if rep is not None and len(rep):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for m, d in rep.groupby("model"):
        d = d.sort_values("n_latih")
        ln, = ax.plot(d.n_latih, d.waktu_latih_detik, marker="o", label=nama_tampil(m))
        ax.plot(d.n_latih, d.waktu_latih_detik.iloc[0] * d.n_latih / d.n_latih.iloc[0],
                linestyle=":", color=ln.get_color(), alpha=0.6)      # pertumbuhan linear ideal
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Jumlah baris data latih (data direplikasi; skala log)")
    ax.set_ylabel("Waktu latih (detik; skala log)")
    ax.set_title("Waktu latih vs ukuran data (garis putus-putus = pertumbuhan linear ideal)", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(R, "grafik_skala_replikasi.png"), dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ TABEL MARKDOWN
def md(df, kolom, judul_kolom, tebal_maks=None):
    baris = ["| " + " | ".join(judul_kolom) + " |", "|" + "---|" * len(kolom)]
    mx = df[tebal_maks].max() if tebal_maks else None
    for _, r in df.iterrows():
        sel = []
        for k in kolom:
            v = r[k]
            if isinstance(v, (float, np.floating)):
                s = f"{v:.2f}" if k.startswith(("waktu", "rasio")) else f"{v:.4f}"
                if tebal_maks == k and v == mx:
                    s = f"**{s}**"
            else:
                s = str(v)
            sel.append(s)
        baris.append("| " + " | ".join(sel) + " |")
    return "\n".join(baris)


out = ["# Tabel Evaluasi (dibuat otomatis oleh 09_grafik_evaluasi.py)", "",
       "Data uji: tahun 2025. Parameter dipilih memakai data validasi 2024, bukan data uji.",
       "Macro = rata-rata sederhana antar kelas (kelas Good yang jarang ikut dihitung penuh); weighted = rata-rata berbobot jumlah data.",
       "Precision kelas yang tidak pernah diprediksi dihitung 0.", ""]

if len(u4):
    t1 = u4.copy(); t1["model"] = t1.model.map(nama_tampil)
    out += ["## Tabel 1. Perbandingan model, 4 kelas (100% data latih)", "",
            md(t1, ["model", "akurasi", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"],
               ["Model", "Akurasi", "Macro-Precision", "Macro-Recall", "Macro-F1", "Weighted-F1"], "macro_f1"),
            f"| *Baseline (selalu tebak kelas mayoritas)* | {baseline4:.4f} | - | - | - | - |", ""]

if len(pk):
    for metrik, judul in [("recall", "Recall"), ("f1", "F1")]:
        T = pk.pivot(index="model", columns="kelas", values=metrik).loc[list(u4.model)]
        T.columns = NAMA_KELAS_4
        T = T.reset_index(); T["model"] = T.model.map(nama_tampil)
        out += [f"## Tabel 2{'a' if metrik == 'recall' else 'b'}. {judul} per kelas", "",
                md(T, ["model"] + NAMA_KELAS_4, ["Model"] + NAMA_KELAS_4), ""]
    sup = pk[pk.model == pk.model.iloc[0]].sort_values("kelas")
    out += ["Jumlah data uji per kelas: " + ", ".join(f"{n} = {s}" for n, s in zip(NAMA_KELAS_4, sup.support)), ""]

if len(ub):
    t3 = ub.copy()
    t3["jenis"] = np.where(t3.tipe_tugas == "biner", "dilatih biner", "4 kelas, dikolapskan")
    t3["model"] = t3.model.map(nama_tampil)
    out += ["## Tabel 3. Perbandingan biner (AQI <= 100 vs > 100)", "",
            md(t3, ["model", "jenis", "akurasi", "macro_f1"], ["Model", "Jenis", "Akurasi", "Macro-F1"], "macro_f1"),
            f"| *Baseline (selalu tebak kelas mayoritas)* | - | {ub.baseline_mayoritas.iloc[0]:.4f} | - |", ""]

if model_skala:
    t4 = sk[sk.model.isin(model_skala)].sort_values(["model", "fraksi"]).copy()
    t4["model"] = t4.model.map(nama_tampil); t4["fraksi"] = (t4.fraksi * 100).astype(int).astype(str) + "%"
    out += ["## Tabel 4. Eksperimen skala data (porsi data latih)", "",
            md(t4, ["model", "fraksi", "n_latih", "akurasi", "macro_f1", "waktu_latih_detik", "waktu_prediksi_detik"],
               ["Model", "Data latih", "Jumlah baris latih", "Akurasi", "Macro-F1", "Waktu latih (s)", "Waktu prediksi (s)"]), "",
            "Catatan: data uji selalu 2025 penuh; hanya data latih yang disampel. Waktu diukur pada satu mesin/cluster Docker, "
            "satu kali jalan, sehingga selisih kecil bisa berasal dari beban sistem.", ""]
    # ---- keterangan otomatis: seberapa besar waktu dan macro-F1 benar-benar berubah
    catatan, rasio_waktu_maks, faktor_data, delta_maks = [], 0.0, 1.0, 0.0
    for m in model_skala:
        d = sk[sk.model == m].sort_values("fraksi")
        lo, hi = d.iloc[0], d.iloc[-1]
        fd = hi.fraksi / lo.fraksi
        rw = hi.waktu_latih_detik / lo.waktu_latih_detik if lo.waktu_latih_detik else float("nan")
        rasio_waktu_maks, faktor_data = max(rasio_waktu_maks, rw), max(faktor_data, fd)
        delta_maks = max(delta_maks, abs(hi.macro_f1 - lo.macro_f1))
        catatan.append(f"- {nama_tampil(m)}: data latih {int(round(lo.fraksi * 100))}% -> {int(round(hi.fraksi * 100))}% "
                       f"(x{fd:.0f}): waktu latih x{rw:.2f}, macro-F1 berubah {hi.macro_f1 - lo.macro_f1:+.4f}.")
    out += ["### Keterangan skala data (otomatis dari angka di atas)", ""] + catatan + [""]
    if rasio_waktu_maks < 0.75 * faktor_data:
        out += ["Waktu latih naik jauh lebih lambat daripada ukuran data (kenaikan terbesar x%.2f untuk data x%.0f). "
                "Pada data sekecil ini waktu didominasi overhead Spark (penjadwalan job dan iterasi), "
                "jadi hasil ini TIDAK menunjukkan penskalaan linear dan tidak boleh ditulis demikian." % (rasio_waktu_maks, faktor_data), ""]
    if delta_maks < 0.02:
        out += ["Perubahan macro-F1 semua model kecil (maks %.4f): menambah data latih tidak banyak membantu model dengan 7 fitur ini; "
                "keterbatasan ada pada fitur (CO2, suhu, kelembapan, waktu), bukan pada jumlah data." % delta_maks, ""]
    else:
        out += ["Macro-F1 berubah hingga %.4f pada sebagian model dan tidak selalu naik seiring data; penyebabnya antara lain parameter "
                "dituning ulang di tiap fraksi dan kelas Good sangat kecil (~3%%). Jangan menafsirkan selisih kecil sebagai tren." % delta_maks, ""]
    out += ["Jangan membandingkan model dari selisih waktu beberapa detik pada satu kali jalan.", ""]

if rep is not None and len(rep):
    t5 = rep.sort_values(["model", "faktor"]).copy()
    awal = t5.groupby("model").waktu_latih_detik.transform("first")
    awal_n = t5.groupby("model").n_latih.transform("first")
    t5["rasio_waktu"] = (t5.waktu_latih_detik / awal).round(2)
    t5["rasio_data"] = (t5.n_latih / awal_n).round(2)
    t5["model"] = t5.model.map(nama_tampil)
    t5["waktu_latih_detik"] = t5.waktu_latih_detik.astype(float)
    out += ["## Tabel 5. Skala waktu dengan data DIREPLIKASI (opsional; hanya waktu yang bermakna)", "",
            md(t5.rename(columns={"waktu_latih_detik": "waktu latih (s)"}),
               ["model", "faktor", "n_latih", "waktu latih (s)", "rasio_waktu", "rasio_data"],
               ["Model", "Faktor replikasi", "Jumlah baris latih", "Waktu latih (s)", "Rasio waktu vs x1", "Rasio data vs x1"]), "",
            f"Catatan: baris diduplikasi (data sintetis), sehingga metrik tidak dihitung. Parameter model tetap (tanpa tuning). "
            f"Mesin: {int(rep.core.iloc[0])} core, {int(rep.partisi.iloc[0])} partisi, {int(rep.ulang.iloc[0])}x ulang per titik "
            f"(nilai = median). Bandingkan 'Rasio waktu' dengan 'Rasio data': jika rasio waktu jauh lebih kecil, waktu "
            f"masih didominasi overhead; pertumbuhan linear baru terlihat pada data yang jauh lebih besar. "
            f"Satu kali jalan dapat berfluktuasi besar (uji saya: konfigurasi sama tercatat 49 s dan 24 s); gunakan --ulang 3.", ""]

# fakta otomatis (bahan, bukan kesimpulan)
fakta = []
if len(u4):
    t = u4.iloc[0]; fakta.append(f"Macro-F1 tertinggi: {nama_tampil(t.model)} ({t.macro_f1:.4f}).")
    t = u4.sort_values("akurasi", ascending=False).iloc[0]; fakta.append(f"Akurasi tertinggi: {nama_tampil(t.model)} ({t.akurasi:.4f}); baseline {baseline4:.4f}.")
    bawah = u4[u4.akurasi <= baseline4]
    if len(bawah):
        fakta.append("Akurasi tidak melampaui baseline: " + ", ".join(nama_tampil(m) for m in bawah.model)
                     + " (periksa macro-F1/recall; model berbobot sengaja menukar akurasi dengan recall kelas jarang).")
if len(pk):
    nol = pk[pk.recall == 0]
    for m, g in nol.groupby("model"):
        fakta.append(f"{nama_tampil(m)} tidak pernah benar pada kelas: " + ", ".join(NAMA_KELAS_4[int(k)] for k in g.kelas) + " (recall 0).")
out += ["## Fakta otomatis dari data (periksa sebelum dipakai di artikel)", ""] + [f"- {f}" for f in fakta] + [""]

with open(os.path.join(R, "evaluasi_tabel.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Selesai. Grafik dan evaluasi_tabel.md ditulis ke", R)
