import os, json, shutil, joblib, sklearn
import pandas as pd
from google.colab import files

os.makedirs("artefak", exist_ok=True)

# 1. Tiga model utama (protokol B, tanpa flag). Pipeline sudah memuat imputer dan scaler.
NAMA_BERKAS = {"Logistic Regression": "model_logistic_regression.joblib",
               "Decision Tree": "model_decision_tree.joblib",
               "Random Forest": "model_random_forest.joblib"}
for nama, info in hasil_grup_tanpa_flag.items():
    assert list(info["model"].feature_names_in_) == FITUR_TANPA_FLAG, f"Urutan fitur tidak cocok: {nama}"
    joblib.dump(info["model"], f"artefak/{NAMA_BERKAS[nama]}")

# 2. Hasil data uji dari M7
tabel_uji.to_csv("artefak/hasil_uji.csv", index=False)

# 3. Hasil data validasi untuk semua model final
baris_v = []
for kelompok, (hasil, fitur) in KELOMPOK.items():
    for nama, info in hasil.items():
        skor = metrik(valid[TARGET], info["model"].predict(valid[fitur]))
        baris_v.append({"kelompok": kelompok, "model": nama, "konfigurasi": str(info["params"]),
                        **{k: round(v, 3) for k, v in skor.items()}})
pd.DataFrame(baris_v).to_csv("artefak/hasil_validasi.csv", index=False)

# 4. Statistik fitur pada data latih (untuk peringatan di luar rentang)
(latih[FITUR_DENGAN_FLAG].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    .rename_axis("fitur").reset_index().to_csv("artefak/statistik_fitur.csv", index=False))

# 5. Diagnostik M3 (jika variabel diag masih ada)
if "diag" in globals():
    diag.to_csv("artefak/diagnostik_cv.csv", index=False)

# 6. Metadata
jumlah = {nama: {"baris": int(len(bag)), "kelas1": int(bag[TARGET].sum())}
          for nama, bag in [("latih", latih), ("validasi", valid), ("uji", uji)]}
meta = {
    "ambang_poverty_rate": round(float(latih["Poverty_Rate_t"].median()), 2),
    "kelompok_utama": "B tanpa flag",
    "fitur_tanpa_flag": FITUR_TANPA_FLAG,
    "fitur_dengan_flag": FITUR_DENGAN_FLAG,
    "tahun_split": {"latih": [2016, 2018], "validasi": [2019], "uji": [2020]},
    "jumlah": jumlah,
    "n_baris": int(len(df)),
    "n_daerah": int(df["Provinces Code"].nunique()),
    "periode_data": "2015-2020",
    "indikator_total": 28,          # dari Step 4 laporan
    "indikator_kosong": 10,         # dari Step 5 laporan
    "indikator_sumber_fitur": 13,   # 4 ketenagakerjaan + 8 PDRB konstan + 1 PDRB perdagangan
    "seed": SEED,
    "versi_sklearn": sklearn.__version__,
    "konfigurasi_utama": {n: i["params"] for n, i in hasil_grup_tanpa_flag.items()},
}
with open("artefak/metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2, default=str)

shutil.make_archive("artefak", "zip", "artefak")
print("Berkas dalam folder artefak:", sorted(os.listdir("artefak")))
print("Versi scikit-learn:", sklearn.__version__)
files.download("artefak.zip")
