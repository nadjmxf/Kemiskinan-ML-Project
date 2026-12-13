"""Halaman-halaman aplikasi: Home, Model Evaluation, Prediction, About Project."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (NAMA_MODEL, SEKTOR, SEKTOR_BOLEH_KOSONG, bentuk_fitur, di_luar_rentang,
                   fmt, model_terpilih, muat_model, validasi_masukan)

NAVY, BIRU, BIRU_MUDA = "#1D1D1F", "#005BB5", "#86B9F5"
PALET = [NAVY, BIRU, BIRU_MUDA, "#A1A1A6"]
METRIK = {"accuracy": "Accuracy", "precision_k1": "Precision kelas 1",
          "recall_k1": "Recall kelas 1", "f1_k1": "F1-score kelas 1 (metrik utama)"}

CSS = """
<style>
:root {--ink:#1d1d1f;--body:#38383d;--muted:#505057;--blue:#005bb5;--line:#e1e1e6;--canvas:#f5f5f7;}
html, body, [class*="css"] {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
.stApp {background:var(--canvas);color:var(--body);}
[data-testid="stHeader"] {background:rgba(245,245,247,.82);}
[data-testid="stMainBlockContainer"] {max-width:1320px;padding-top:3rem;padding-bottom:5rem;}
[data-testid="stToolbar"] {right:1rem;}
h1 {font-size:clamp(2rem,4vw,3.35rem)!important;letter-spacing:-.055em!important;
    line-height:1.08!important;font-weight:700!important;color:var(--ink)!important;margin-bottom:.6rem!important;}
h2 {font-size:1.55rem!important;letter-spacing:-.035em!important;color:var(--ink)!important;
    font-weight:650!important;margin-top:2rem!important;}
h3 {font-size:1.15rem!important;letter-spacing:-.02em!important;color:var(--ink)!important;font-weight:620!important;}
[data-testid="stCaptionContainer"] {opacity:1!important;color:var(--muted)!important;}
[data-testid="stCaptionContainer"] p, .stMarkdown p {color:var(--body)!important;}
[data-testid="stCaptionContainer"] p {color:var(--muted)!important;}
[data-testid="stAlert"] p {color:var(--body)!important;}
[data-testid="stAppViewContainer"] input::placeholder {color:#55555b;opacity:1;}
[data-testid="stSidebar"] {background:#fbfbfd;border-right:1px solid var(--line);}
[data-testid="stSidebar"] > div:first-child {padding:1.5rem 1rem;}
.sidebar-brand {display:flex;align-items:center;gap:.7rem;padding:.4rem .45rem 1.8rem;}
.brand-mark {display:grid;place-items:center;width:34px;height:34px;border-radius:11px;
    background:var(--ink);color:#fff;font-size:1.1rem;font-weight:700;}
.sidebar-brand strong {display:block;color:var(--ink);font-size:.82rem;letter-spacing:.045em;}
.sidebar-brand small {display:block;color:#505057;font-size:.74rem;letter-spacing:.05em;
    font-weight:700;margin-top:.18rem;}
.sidebar-section-label {display:block;color:var(--ink);font-size:.85rem;
    letter-spacing:.04em;font-weight:700;margin-top:.18rem;}
.sidebar-section-label {margin:0 0 .55rem .65rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {border-radius:9px;padding:.2rem .55rem;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#f0f0f2;}
[data-testid="stSidebar"] [role="radiogroup"] label p {font-size:.9rem;color:#343438;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#e8f2ff;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {color:var(--blue);font-weight:600;}
.kpi {background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.15rem 1.25rem;
      box-shadow:0 2px 8px rgba(0,0,0,.025);height:100%;transition:transform .18s ease,box-shadow .18s ease;}
.kpi:hover {transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.06);}
.kpi .label {font-size:.72rem;color:#505057;letter-spacing:.035em;}
.kpi .nilai {font-size:1.8rem;font-weight:650;letter-spacing:-.045em;color:var(--ink);line-height:1.3;}
.kpi .ket {font-size:.78rem;color:#505057;margin-top:.25rem;}
.badge {display:inline-block;background:#e8f2ff;color:var(--blue);border-radius:999px;
    padding:.25rem .65rem;font-size:.73rem;font-weight:600;white-space:nowrap;}
.hasil {border-radius:16px;padding:1.35rem 1.6rem;color:#fff;box-shadow:0 8px 24px rgba(0,0,0,.08);}
.hasil h3 {margin:0 0 .35rem;color:#fff!important;letter-spacing:-.025em;}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"] {
    border-radius:14px;overflow:hidden;}
[data-testid="stDataFrame"] {border:1px solid var(--line);background:#fff;}
[data-testid="stTab"] {color:var(--body)!important;opacity:1!important;font-weight:550;}
[data-testid="stTab"][aria-selected="true"] {color:var(--blue)!important;}
[data-testid="stTab"] p {color:inherit!important;opacity:1!important;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] [role="combobox"] {border-radius:10px;}
.stButton > button[kind="primary"] {border-radius:999px;background:var(--blue);border:0;
    padding:.55rem 1.5rem;font-weight:600;transition:background .15s ease,transform .15s ease;}
.stButton > button[kind="primary"]:hover {background:#004f9e;transform:translateY(-1px);}
[data-testid="stExpander"] {border:1px solid var(--line);border-radius:12px;background:#fff;}
hr {border-color:var(--line)!important;}
@media (max-width:760px) {
    [data-testid="stMainBlockContainer"] {padding:1.5rem 1rem 3rem;}
    .kpi {padding:.9rem;}
    .kpi .nilai {font-size:1.45rem;}
}
</style>
"""


def kpi(label: str, nilai: str, ket: str = "") -> str:
    return f'<div class="kpi"><div class="label">{label}</div><div class="nilai">{nilai}</div><div class="ket">{ket}</div></div>'


def baris_kpi(daftar: list[tuple[str, str, str]]) -> None:
    for kolom, (a, b, c) in zip(st.columns(len(daftar)), daftar):
        kolom.markdown(kpi(a, b, c), unsafe_allow_html=True)


def tabel(df: pd.DataFrame) -> None:
    st.dataframe(df, hide_index=True, width="stretch")


# ------------------------------------------------------------------ HOME
def halaman_home(d: dict) -> None:
    meta, uji, valid = d["meta"], d["uji"], d["valid"]
    utama = meta["kelompok_utama"]
    st.markdown('<div class="sidebar-section-label">INDIKATOR SOSIAL-EKONOMI · INDONESIA</div>', unsafe_allow_html=True)
    st.title("Klasifikasi Tingkat Kemiskinan Kabupaten/Kota di Indonesia")
    st.caption("Perbandingan Logistic Regression, Decision Tree, dan Random Forest berdasarkan indikator sosial-ekonomi INDO-DAPOER.")
    st.write("Proyek ini membangun model klasifikasi biner. Model memakai indikator ketenagakerjaan dan PDRB sektoral "
             "tahun sebelumnya (t−1) untuk memperkirakan apakah Poverty Rate suatu kabupaten/kota pada tahun berikutnya (t) "
             f"berada di atas ambang penelitian {fmt(meta['ambang_poverty_rate'], 2)}%.")

    baris_kpi([
        ("Observasi analisis", f"{meta['n_baris']:,}".replace(",", "."), "kabupaten/kota-tahun target"),
        ("Kabupaten/kota", f"{meta['n_daerah']}", "unit analisis"),
        ("Periode data", meta["periode_data"].replace("-", "–"), "tahun target 2016–2020"),
        ("Fitur model", f"{len(meta['fitur_tanpa_flag'])} / {len(meta['fitur_dengan_flag'])}", "tanpa / dengan flag"),
    ])
    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Ringkasan dataset")
        j = meta["jumlah"]
        tahun = meta["tahun_split"]
        ringkas = pd.DataFrame({
            "Split": ["Latih", "Validasi", "Uji"],
            "Tahun target": [", ".join(map(str, tahun[k])) for k in ("latih", "validasi", "uji")],
            "Baris": [j[k]["baris"] for k in ("latih", "validasi", "uji")],
            "Kelas 1": [j[k]["kelas1"] for k in ("latih", "validasi", "uji")],
        })
        ringkas["Kelas 1 (%)"] = (100 * ringkas["Kelas 1"] / ringkas["Baris"]).round(1)
        tabel(ringkas)
        st.caption(f"Dari {meta['indikator_total']} indikator pada berkas, {meta['indikator_kosong']} kosong seluruhnya. "
                   f"{meta['indikator_sumber_fitur']} indikator menjadi sumber fitur, dan Poverty Rate dipakai untuk label.")
    with c2:
        st.subheader("Algoritma yang dibandingkan")
        st.markdown("1. **Logistic Regression**: model baseline yang mudah ditafsirkan.\n"
                    "2. **Decision Tree**: aturan keputusan dan hubungan nonlinier.\n"
                    "3. **Random Forest**: kumpulan banyak pohon keputusan.")

    st.subheader("Model terpilih")
    pilihan = model_terpilih(valid, utama)
    nv = valid[(valid["kelompok"] == utama) & (valid["model"] == pilihan)].iloc[0]
    nu = uji[(uji["kelompok"] == utama) & (uji["model"] == pilihan)].iloc[0]
    base = uji[uji["kelompok"] == "Baseline"].iloc[0]
    st.info(f"**{pilihan}** memiliki F1-score kelas 1 tertinggi pada data validasi ({fmt(nv['f1_k1'])}) "
            f"di kelompok eksperimen utama ({utama}). Pemilihan ini tidak memakai data uji.")
    st.markdown("**Ringkasan metrik pada data uji 2020** <span class='badge'>F1 kelas 1 = metrik utama</span>", unsafe_allow_html=True)
    baris_kpi([
        ("F1-score kelas 1", fmt(nu["f1_k1"]), "metrik utama"),
        ("Recall kelas 1", fmt(nu["recall_k1"]), "daerah kelas 1 yang ditemukan"),
        ("Precision kelas 1", fmt(nu["precision_k1"]), "ketepatan tebakan kelas 1"),
        ("Accuracy", fmt(nu["accuracy"]), f"baseline: {fmt(base['accuracy'])}"),
    ])
    st.caption("Skor ini mengukur prediksi kelas daerah yang juga muncul pada data latih. Untuk daerah baru, "
               "kemampuan model lebih rendah (lihat halaman Model Evaluation dan About Project).")


# ------------------------------------------------------------------ EVALUATION
def _heatmap(tn: int, fp: int, fn: int, tp: int, judul: str):
    fig = px.imshow([[tn, fp], [fn, tp]], text_auto=True, color_continuous_scale="Blues",
                    x=["Tebak 0", "Tebak 1"], y=["Aktual 0", "Aktual 1"], title=judul)
    fig.update_layout(coloraxis_showscale=False, height=330, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def _narasi(uji: pd.DataFrame, kelompok: str) -> str:
    sub = uji[(uji["kelompok"] == kelompok)]
    base = uji[uji["kelompok"] == "Baseline"].iloc[0]
    terbaik = sub.loc[sub["f1_k1"].idxmax()]
    tulis = [f"Pada kelompok **{kelompok}**, model dengan F1-score kelas 1 tertinggi adalah **{terbaik['model']}** "
             f"(F1 {fmt(terbaik['f1_k1'])}, accuracy {fmt(terbaik['accuracy'])}). "
             f"Baseline kelas mayoritas hanya mencapai accuracy {fmt(base['accuracy'])} dan F1 kelas 1 sebesar {fmt(base['f1_k1'])}."]
    for _, r in sub.iterrows():
        total1 = int(r["FN"] + r["TP"])
        arah = "lebih banyak daripada" if r["FN"] > r["FP"] else "tidak lebih banyak daripada"
        tulis.append(f"- {r['model']}: recall kelas 1 {fmt(r['recall_k1'])}. Model melewatkan {int(r['FN'])} dari {total1} daerah kelas 1 "
                     f"(false negative {arah} false positive, yaitu {int(r['FP'])}).")
    return "\n".join(tulis)


def halaman_evaluasi(d: dict) -> None:
    meta, uji, valid = d["meta"], d["uji"], d["valid"]
    st.markdown('<div class="sidebar-section-label">HASIL PENELITIAN</div>', unsafe_allow_html=True)
    st.title("Model Evaluation")
    st.markdown("Evaluasi akhir pada data uji 2020. <span class='badge'>F1-score kelas 1 = metrik utama</span> "
                "Precision dan recall kelas 1 menjadi pendukung. Accuracy dan confusion matrix menjadi evaluasi tambahan.", unsafe_allow_html=True)

    kelompok_ada = [k for k in uji["kelompok"].unique() if k != "Baseline"]
    awal = kelompok_ada.index(meta["kelompok_utama"]) if meta["kelompok_utama"] in kelompok_ada else 0
    kelompok = st.selectbox("Kelompok eksperimen", kelompok_ada, index=awal,
                            help="Protokol A memilih konfigurasi pada validasi 2019. Protokol B memilih konfigurasi dengan validasi silang per daerah.")
    t1, t2, t3, t4 = st.tabs(["Tabel metrik", "Confusion matrix", "Perbandingan skenario", "Penjelasan"])

    with t1:
        kolom = ["model", "konfigurasi", "accuracy", "precision_k1", "recall_k1", "f1_k1", "macro_f1"]
        sub = pd.concat([uji[uji["kelompok"] == "Baseline"], uji[uji["kelompok"] == kelompok]])[kolom]
        sub = sub.rename(columns={"model": "Model", "konfigurasi": "Konfigurasi", "accuracy": "Accuracy",
                                  "precision_k1": "Precision kelas 1", "recall_k1": "Recall kelas 1",
                                  "f1_k1": "F1 kelas 1 (utama)", "macro_f1": "Macro-F1"})
        tabel(sub)
        pilih = st.selectbox("Metrik pada grafik", list(METRIK), index=3, format_func=METRIK.get)
        data = uji[uji["kelompok"] != "Baseline"]
        fig = px.bar(data, x="model", y=pilih, color="kelompok", barmode="group",
                     color_discrete_sequence=PALET, labels={"model": "Model", pilih: METRIK[pilih], "kelompok": "Kelompok"})
        base = uji[uji["kelompok"] == "Baseline"].iloc[0]
        if pilih == "accuracy":
            fig.add_hline(y=float(base["accuracy"]), line_dash="dot", annotation_text="Baseline")
        fig.update_layout(height=380, yaxis_range=[0, 1], margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        st.subheader("Validasi dan uji berdampingan")
        gab = valid[valid["kelompok"] == kelompok][["model", "f1_k1"]].merge(
            uji[uji["kelompok"] == kelompok][["model", "f1_k1"]], on="model", suffixes=(" validasi", " uji"))
        tabel(gab.rename(columns={"model": "Model", "f1_k1 validasi": "F1 kelas 1 (validasi 2019)", "f1_k1 uji": "F1 kelas 1 (uji 2020)"}))

    with t2:
        sub = uji[uji["kelompok"] == kelompok]
        for kolom_st, (_, r) in zip(st.columns(len(sub)), sub.iterrows()):
            with kolom_st:
                st.plotly_chart(_heatmap(int(r["TN"]), int(r["FP"]), int(r["FN"]), int(r["TP"]), r["model"]), width="stretch")
        st.markdown("**False positive (FP)** adalah daerah kelas 0 yang diprediksi kelas 1. "
                    "**False negative (FN)** adalah daerah kelas 1 yang diprediksi kelas 0. "
                    "Pada penargetan daerah, FN lebih merugikan karena daerah berkemiskinan relatif tinggi tidak terdeteksi.")

    with t3:
        protokol = st.radio("Protokol pemilihan konfigurasi", ["B", "A"], horizontal=True,
                            format_func=lambda x: "Protokol B (validasi silang per daerah)" if x == "B" else "Protokol A (validasi 2019)")
        a, b = f"{protokol} tanpa flag", f"{protokol} dengan flag"
        if a in uji["kelompok"].values and b in uji["kelompok"].values:
            kiri = uji[uji["kelompok"] == a].set_index("model")
            kanan = uji[uji["kelompok"] == b].set_index("model")
            banding = pd.DataFrame({
                "Model": kiri.index,
                "F1 tanpa flag": kiri["f1_k1"].values, "F1 dengan flag": kanan.loc[kiri.index, "f1_k1"].values,
                "Recall tanpa flag": kiri["recall_k1"].values, "Recall dengan flag": kanan.loc[kiri.index, "recall_k1"].values,
                "Accuracy tanpa flag": kiri["accuracy"].values, "Accuracy dengan flag": kanan.loc[kiri.index, "accuracy"].values,
            })
            banding["Selisih F1 (dengan − tanpa)"] = (banding["F1 dengan flag"] - banding["F1 tanpa flag"]).round(3)
            tabel(banding)
        st.write("`flag_sektor_kosong_t1` bernilai 1 bila ada nilai PDRB sektor yang kosong pada tahun t−1. "
                 "Kedua skenario memakai pembagian data, grid konfigurasi, dan metrik yang sama.")
        flag = d.get("diagnostik_flag.csv")
        if flag is not None:
            st.subheader("Ablasi flag dengan konfigurasi yang sama")
            tabel(flag)
            st.caption("Konfigurasi dikunci pada pilihan protokol B tanpa flag untuk kedua skenario. "
                       "Sumber: output Step 7 pada laporan praktikum.")
            st.write("Pada ablasi ini, flag tidak mengubah skor secara konsisten. Kepentingan flag pada Decision Tree dan Random Forest bernilai 0,0000, "
                     "dan flag hanya bernilai 1 pada 21 baris data latih dan 9 baris data validasi.")

    with t4:
        st.markdown(_narasi(uji, kelompok))
        a_k, b_k = "A tanpa flag", "B tanpa flag"
        if a_k in uji["kelompok"].values and b_k in uji["kelompok"].values:
            sel = pd.DataFrame({
                "Model": NAMA_MODEL,
                "F1 uji protokol A": [float(uji[(uji.kelompok == a_k) & (uji.model == m)]["f1_k1"].iloc[0]) for m in NAMA_MODEL],
                "F1 uji protokol B": [float(uji[(uji.kelompok == b_k) & (uji.model == m)]["f1_k1"].iloc[0]) for m in NAMA_MODEL],
            })
            sel["Selisih (A − B)"] = (sel["F1 uji protokol A"] - sel["F1 uji protokol B"]).round(3)
            st.markdown("**Protokol A dan protokol B (tanpa flag).** Selisih terbesar biasanya terjadi pada model pohon, "
                        "karena semua 514 daerah juga ada pada data latih. Model pohon dapat mengenali kembali daerah yang pernah dilihat.")
            tabel(sel)
        diag = d.get("diagnostik_cv.csv")
        if diag is not None:
            st.markdown("**Diagnostik penghafalan daerah** (validasi silang lima lipatan pada data latih, F1 kelas 1).")
            pivot = diag.pivot(index="model", columns="skema", values="f1_k1").reset_index()
            tabel(pivot)
        st.warning("Skor uji mengukur prediksi untuk daerah yang dikenal. Pada daerah yang belum pernah dilihat, kemampuan model lebih rendah. "
                   "Hasil ini juga menunjukkan asosiasi prediktif, bukan hubungan sebab-akibat.")


# ------------------------------------------------------------------ PREDICTION
def _angka(label: str, kunci: str, satuan: str, **kw):
    return st.number_input(f"{label} ({satuan})", value=None, min_value=0, key=kunci, **kw)


def halaman_prediksi(d: dict) -> None:
    meta, valid = d["meta"], d["valid"]
    urutan = meta["fitur_tanpa_flag"]
    st.markdown('<div class="sidebar-section-label">ALAT EKSPLORASI</div>', unsafe_allow_html=True)
    st.title("Prediction / Simulasi")
    st.write("Masukkan indikator tahun **t−1** dari satu kabupaten/kota. Model memperkirakan kelas untuk tahun **t**. "
             f"Kelas 1 berarti Poverty Rate diperkirakan di atas ambang {fmt(meta['ambang_poverty_rate'], 2)}%.")
    st.caption("Aplikasi menghitung fitur turunan (rasio, logaritma, pangsa sektor) dengan rumus yang sama seperti saat training. "
               "Skenario yang dipakai adalah protokol B tanpa flag.")

    pilihan_awal = model_terpilih(valid, meta["kelompok_utama"])
    model_dipakai = st.selectbox("Model", NAMA_MODEL, index=NAMA_MODEL.index(pilihan_awal),
                                 help="Ketiga model melampaui baseline. Model awal adalah model dengan F1 kelas 1 validasi tertinggi.")

    st.subheader("Ketenagakerjaan")
    c1, c2, c3 = st.columns(3)
    with c1:
        bekerja = _angka("Penduduk bekerja", "bekerja", "jiwa", step=100)
    with c2:
        penganggur = _angka("Penganggur", "penganggur", "jiwa", step=10)
    with c3:
        setengah = _angka("Setengah penganggur", "setengah", "jiwa", step=100)
    if bekerja is not None and penganggur is not None:
        st.caption(f"Angkatan kerja dihitung otomatis: {int(bekerja + penganggur):,} jiwa (bekerja + penganggur).".replace(",", "."))

    st.subheader("PDRB sektoral (juta rupiah)")
    st.caption("Sektor berharga konstan (tahun dasar 2010). Empat sektor boleh dikosongkan karena memang memiliki nilai kosong pada data latih.")
    sektor: dict[str, float | None] = {}
    kolom = st.columns(2)
    for i, (kode, nama) in enumerate(SEKTOR.items()):
        with kolom[i % 2]:
            kosong = False
            if kode in SEKTOR_BOLEH_KOSONG:
                kosong = st.checkbox(f"{nama}: data tidak tersedia", key=f"kosong_{kode}")
            nilai = st.number_input(f"{nama}", value=None, min_value=0.0, step=1000.0, key=f"s_{kode}", disabled=kosong)
            sektor[kode] = None if kosong else nilai
    trd = st.number_input("Perdagangan besar dan eceran, harga berlaku (juta rupiah)", value=None, min_value=0.0, step=10000.0, key="trd")

    st.subheader("Wilayah")
    status = st.radio("Status administratif", ["Kabupaten", "Kota"], horizontal=True)

    masukan = {"bekerja": bekerja, "penganggur": penganggur, "setengah": setengah,
               "sektor": sektor, "trd": trd, "kota": status == "Kota"}

    if st.button("Prediksi", type="primary"):
        galat = validasi_masukan(masukan)
        if galat:
            for g in galat:
                st.error(g)
            return
        fitur = bentuk_fitur(masukan, urutan)
        luar = di_luar_rentang(fitur, d["stat"])
        modelmap = muat_model()
        pipa = modelmap[model_dipakai]
        kelas = int(pipa.predict(fitur)[0])
        p1 = float(pipa.predict_proba(fitur)[0][list(pipa.classes_).index(1)])
        warna = "#B42318" if kelas == 1 else "#005BB5"
        teks = "Kerentanan relatif tinggi (kelas 1)" if kelas == 1 else "Kerentanan relatif rendah (kelas 0)"
        st.markdown(f'<div class="hasil" style="background:{warna}"><h3>{teks}</h3>'
                    f'<div>Model: {model_dipakai} | Probabilitas kelas 1: {fmt(100 * p1, 1)}%</div></div>', unsafe_allow_html=True)
        st.progress(min(max(p1, 0.0), 1.0), text=f"Probabilitas kelas 1: {fmt(100 * p1, 1)}%")
        if kelas == 1:
            st.write(f"Model memperkirakan Poverty Rate tahun berikutnya **di atas** ambang {fmt(meta['ambang_poverty_rate'], 2)}%.")
        else:
            st.write(f"Model memperkirakan Poverty Rate tahun berikutnya **sama dengan atau di bawah** ambang {fmt(meta['ambang_poverty_rate'], 2)}%.")
        st.caption("Probabilitas berasal dari model dan belum dikalibrasi. Nilainya tidak boleh dibaca sebagai peluang pasti.")
        if luar:
            st.warning("Sebagian fitur berada di luar rentang data latih, sehingga prediksi kurang andal: "
                       + ", ".join(f"{n} ({fmt(v)})" for n, v, _, _ in luar))
        semua = []
        for nama, m in modelmap.items():
            pr = float(m.predict_proba(fitur)[0][list(m.classes_).index(1)])
            semua.append({"Model": nama, "Kelas": int(m.predict(fitur)[0]), "Probabilitas kelas 1": round(pr, 3)})
        with st.expander("Hasil ketiga model"):
            tabel(pd.DataFrame(semua))
        with st.expander("Fitur turunan yang dikirim ke model"):
            tabel(fitur.T.reset_index().rename(columns={"index": "Fitur", 0: "Nilai"}))
        st.warning("Hasil ini adalah estimasi model, bukan klasifikasi resmi pemerintah. "
                   "Kelas dibentuk dari ambang operasional penelitian, dan model hanya menunjukkan asosiasi prediktif.")


# ------------------------------------------------------------------ ABOUT
def halaman_tentang(d: dict) -> None:
    meta = d["meta"]
    st.markdown('<div class="sidebar-section-label">METODOLOGI & SUMBER</div>', unsafe_allow_html=True)
    st.title("About Project")
    st.subheader("Latar belakang dan tujuan")
    st.write("Kondisi sosial-ekonomi antarkabupaten/kota di Indonesia berbeda jauh. Proyek ini menguji apakah indikator "
             "ketenagakerjaan dan PDRB sektoral cukup informatif untuk mengklasifikasikan kerentanan ekonomi relatif. "
             "Tujuannya membangun dan membandingkan tiga model, lalu mengukur kemampuannya pada data yang tidak dipakai untuk melatih atau memilih model.")
    st.subheader("Sumber data")
    st.write("Data berasal dari Indonesia Database for Policy and Economic Research (INDO-DAPOER), World Bank, "
             "dengan sumber asli Badan Pusat Statistik dan Kementerian Keuangan. Katalog mencantumkan lisensi CC BY 4.0. "
             "URL katalog: https://datacatalog.worldbank.org/search/dataset/0041056")
    st.subheader("Indikator yang menjadi sumber fitur")
    tabel(pd.DataFrame({
        "Kelompok": ["Ketenagakerjaan"] * 4 + ["PDRB sektoral"] * 9 + ["Label"],
        "Indikator": ["Penduduk bekerja", "Penganggur", "Setengah penganggur", "Angkatan kerja"]
                     + [f"PDRB {n.lower()}" for n in SEKTOR.values()] + ["PDRB perdagangan besar dan eceran", "Poverty Rate"],
        "Satuan": ["jiwa"] * 4 + ["juta rupiah (harga konstan 2010)"] * 8 + ["juta rupiah (harga berlaku)", "% penduduk"],
        "Peran": ["Fitur (rasio, log)"] * 4 + ["Fitur (log, pangsa)"] * 8 + ["Fitur (log)", "Dasar label (bukan fitur)"],
    }))
    st.subheader("Metode")
    st.write("Supervised learning untuk klasifikasi biner. Fitur tahun t−1 dipakai untuk memprediksi kelas tahun t. "
             "Data dibagi menurut tahun target: latih 2016 dan 2018, validasi 2019, uji 2020. Imputasi median dan penskalaan "
             "(khusus Logistic Regression) berada di dalam pipeline dan hanya belajar dari data latih. "
             "Konfigurasi dipilih dengan dua protokol: A (validasi 2019) dan B (validasi silang per daerah pada data latih). "
             "Data uji dipakai satu kali pada evaluasi akhir.")
    st.subheader("Pembentukan label dan ambang")
    st.write(f"`Vulnerability_Class` bernilai 1 bila Poverty Rate tahun target melebihi **{fmt(meta['ambang_poverty_rate'], 2)}%**, "
             "yaitu median Poverty Rate pada data latih. Kelas 0 untuk nilai yang sama dengan atau di bawah ambang. "
             "Ambang ini adalah definisi operasional penelitian, bukan kategori resmi pemerintah atau BPS. "
             "Ambang dihitung hanya dari data latih agar tahun validasi dan uji tidak memengaruhi definisi kelas.")
    st.subheader("Dua skenario fitur")
    st.write("Skenario tanpa flag memakai 22 fitur. Skenario dengan flag menambahkan `flag_sektor_kosong_t1` (23 fitur), "
             "yaitu penanda bahwa ada PDRB sektor yang kosong pada tahun t−1. Penanda memakai informasi tahun t−1 saja. "
             "Flag bernilai 1 pada 39 baris dataset analisis, dan semuanya berkelas 1. Hasil ablasi menunjukkan flag tidak berpengaruh berarti, "
             "sehingga kelompok utama untuk kesimpulan dan simulasi adalah protokol B tanpa flag.")
    st.subheader("Keterbatasan penelitian")
    st.markdown(
        f"- Periode data hanya {meta['periode_data'].replace('-', '–')} dengan empat tahun target.\n"
        f"- {meta['indikator_kosong']} dari {meta['indikator_total']} indikator kosong seluruhnya, termasuk PDRB pertanian, pertambangan, konstruksi, indikator fiskal, dan urbanisasi.\n"
        "- Semua 514 daerah muncul pada data latih dan data uji. Skor uji mengukur prediksi daerah yang dikenal, bukan daerah baru.\n"
        "- Poverty Rate berasal dari survei sampel, dan kesalahan model banyak berada dekat ambang.\n"
        "- Setiap model dilatih dengan satu nilai random_state, sehingga variasi acak dan signifikansi selisih antarmodel tidak diukur.\n"
        "- Pola ketenagakerjaan 2020 bergeser, sehingga hasil pada tahun uji belum tentu mewakili tahun lain.\n"
        "- Hasil menunjukkan asosiasi prediktif, bukan hubungan sebab-akibat.")
