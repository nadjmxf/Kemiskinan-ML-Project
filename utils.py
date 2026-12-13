"""Fungsi pendukung: memuat artefak hasil eksperimen, membentuk fitur, dan memvalidasi input."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).resolve().parent / "artefak"

NAMA_MODEL = ["Logistic Regression", "Decision Tree", "Random Forest"]
BERKAS_MODEL = {
    "Logistic Regression": "model_logistic_regression.joblib",
    "Decision Tree": "model_decision_tree.joblib",
    "Random Forest": "model_random_forest.joblib",
}
BERKAS_DATA = ["metadata.json", "hasil_uji.csv", "hasil_validasi.csv", "statistik_fitur.csv"]
BERKAS_OPSIONAL = ["diagnostik_cv.csv", "diagnostik_flag.csv"]

# Sektor PDRB berharga konstan yang menjadi fitur (urutan sama dengan saat training)
SEKTOR = {
    "ACC_FB": "Akomodasi dan makan minum",
    "BUSS": "Jasa perusahaan",
    "EDUS": "Jasa pendidikan",
    "ELEC_GAS": "Listrik dan gas",
    "FINS": "Jasa keuangan dan asuransi",
    "PADM_DEF": "Administrasi pemerintahan",
    "REST": "Real estat",
    "TRAN_STOR": "Transportasi dan pergudangan",
}
# Sektor yang memiliki nilai kosong pada data latih. Hanya sektor ini yang boleh dikosongkan.
SEKTOR_BOLEH_KOSONG = ["BUSS", "ELEC_GAS", "FINS", "PADM_DEF"]


def berkas_hilang() -> list[str]:
    wajib = BERKAS_DATA + list(BERKAS_MODEL.values())
    return [b for b in wajib if not (FOLDER / b).exists()]


@st.cache_data(show_spinner=False)
def muat_data() -> dict:
    meta = json.loads((FOLDER / "metadata.json").read_text(encoding="utf-8"))
    data = {
        "meta": meta,
        "uji": pd.read_csv(FOLDER / "hasil_uji.csv"),
        "valid": pd.read_csv(FOLDER / "hasil_validasi.csv"),
        "stat": pd.read_csv(FOLDER / "statistik_fitur.csv").set_index("fitur"),
    }
    for nama in BERKAS_OPSIONAL:
        jalur = FOLDER / nama
        data[nama] = pd.read_csv(jalur) if jalur.exists() else None
    return data


@st.cache_resource(show_spinner=False)
def muat_model() -> dict:
    """Memuat pipeline yang sudah dilatih. Aplikasi tidak melatih ulang model."""
    return {nama: joblib.load(FOLDER / berkas) for nama, berkas in BERKAS_MODEL.items()}


def fmt(x: float, desimal: int = 3) -> str:
    """Format angka dengan koma desimal."""
    return f"{x:.{desimal}f}".replace(".", ",")


def validasi_masukan(m: dict) -> list[str]:
    """Mengembalikan daftar pesan galat. Daftar kosong berarti masukan sah."""
    galat = []
    for kunci, nama in [("bekerja", "Penduduk bekerja"), ("penganggur", "Penganggur"),
                        ("setengah", "Setengah penganggur"), ("trd", "PDRB perdagangan")]:
        if m.get(kunci) is None:
            galat.append(f"{nama} belum diisi.")
    for kode, nama in SEKTOR.items():
        if m["sektor"].get(kode) is None and kode not in SEKTOR_BOLEH_KOSONG:
            galat.append(f"PDRB {nama.lower()} wajib diisi.")
    if galat:
        return galat
    if m["bekerja"] < 1:
        galat.append("Penduduk bekerja harus minimal 1 jiwa.")
    if m["penganggur"] < 0:
        galat.append("Penganggur tidak boleh negatif.")
    if m["setengah"] > m["bekerja"]:
        galat.append("Setengah penganggur tidak boleh melebihi penduduk bekerja.")
    if any(v is not None and v <= 0 for v in m["sektor"].values()):
        galat.append("Nilai PDRB sektor yang diisi harus lebih dari 0.")
    if m["trd"] <= 0:
        galat.append("PDRB perdagangan harus lebih dari 0.")
    return galat


def bentuk_fitur(m: dict, urutan: list[str]) -> pd.DataFrame:
    """Membentuk fitur tahun t-1 dengan rumus yang sama seperti Step 16 pada Data Preparation."""
    angkatan_kerja = m["bekerja"] + m["penganggur"]
    nilai = {k: (np.nan if v is None else float(v)) for k, v in m["sektor"].items()}
    ada = [v for v in nilai.values() if not np.isnan(v)]
    total = float(np.sum(ada)) if ada else np.nan

    f = {
        "rasio_penganggur_t1": m["penganggur"] / angkatan_kerja,
        "rasio_setengah_penganggur_t1": m["setengah"] / m["bekerja"],
        "log_angkatan_kerja_t1": np.log(angkatan_kerja),
    }
    for kode, v in nilai.items():
        f[f"log_{kode}_t1"] = np.log1p(v)
        f[f"pangsa_{kode}_t1"] = v / total
    f["log_TRD_berlaku_t1"] = np.log1p(float(m["trd"]))
    f["log_pdrb_per_pekerja_t1"] = np.log(total / m["bekerja"])
    f["Is_Kota"] = int(m["kota"])

    selisih = set(urutan) ^ set(f)
    if selisih:
        raise ValueError(f"Fitur aplikasi tidak cocok dengan fitur training: {sorted(selisih)}")
    return pd.DataFrame([f])[urutan]


def di_luar_rentang(fitur: pd.DataFrame, stat: pd.DataFrame) -> list[tuple[str, float, float, float]]:
    """Fitur turunan yang berada di luar rentang minimum-maksimum data latih."""
    hasil = []
    for nama in fitur.columns:
        v = fitur.iloc[0][nama]
        if nama in stat.index and not np.isnan(v):
            lo, hi = float(stat.loc[nama, "min"]), float(stat.loc[nama, "max"])
            if v < lo or v > hi:
                hasil.append((nama, float(v), lo, hi))
    return hasil


def model_terpilih(valid: pd.DataFrame, kelompok: str) -> str:
    """Model dengan F1 kelas 1 tertinggi pada data validasi, pada kelompok eksperimen utama."""
    sub = valid[valid["kelompok"] == kelompok]
    return str(sub.loc[sub["f1_k1"].idxmax(), "model"])
