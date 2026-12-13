"""Aplikasi Streamlit: klasifikasi tingkat kemiskinan kabupaten/kota (INDO-DAPOER)."""
import sklearn
import streamlit as st

import tampilan as t
import utils as u

st.set_page_config(page_title="Kemiskinan — INDO-DAPOER", page_icon="📊", layout="wide")
st.markdown(t.CSS, unsafe_allow_html=True)

hilang = u.berkas_hilang()
if hilang:
    st.error("Artefak hasil eksperimen belum lengkap. Jalankan sel ekspor di notebook Colab, "
             "lalu salin isi `artefak.zip` ke folder `artefak/`.")
    st.write("Berkas yang belum ditemukan:")
    st.code("\n".join(hilang))
    st.stop()

data = u.muat_data()
versi_training = data["meta"].get("versi_sklearn")
if versi_training and versi_training != sklearn.__version__:
    st.warning(f"Versi scikit-learn berbeda. Training memakai {versi_training}, sedangkan aplikasi memakai {sklearn.__version__}. "
               f"Pasang versi yang sama dengan `pip install scikit-learn=={versi_training}` agar model termuat dengan benar.")

HALAMAN = {
    "Home / Dashboard": t.halaman_home,
    "Model Evaluation": t.halaman_evaluasi,
    "Prediction / Simulasi": t.halaman_prediksi,
    "About Project": t.halaman_tentang,
}
st.sidebar.markdown(
    '<div class="sidebar-brand"><span class="brand-mark">I</span>'
    '<div><strong>INDO-DAPOER</strong><small>RISET KEMISKINAN</small></div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="sidebar-section-label">RUANG KERJA</div>', unsafe_allow_html=True)
label_halaman = {
    "Home / Dashboard": "Ringkasan",
    "Model Evaluation": "Evaluasi model",
    "Prediction / Simulasi": "Simulasi prediksi",
    "About Project": "Tentang proyek",
}
pilihan = st.sidebar.radio(
    "Halaman",
    list(HALAMAN),
    format_func=label_halaman.get,
    label_visibility="collapsed",
    key="navigasi_halaman",
)
st.sidebar.divider()
st.sidebar.caption("Data: INDO-DAPOER · World Bank")
HALAMAN[pilihan](data)
