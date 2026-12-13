# Klasifikasi Tingkat Kemiskinan Kabupaten/Kota (INDO-DAPOER)

Aplikasi Streamlit untuk menampilkan hasil eksperimen dan menjalankan simulasi prediksi.
Aplikasi tidak melatih ulang model. Aplikasi hanya memuat model dan hasil evaluasi dari folder `artefak/`.

## Struktur folder
```
poverty_app/
  app.py                    navigasi dan pemeriksaan artefak
  utils.py                  pemuatan artefak, pembentukan fitur, validasi input
  tampilan.py               empat halaman (Home, Model Evaluation, Prediction, About)
  requirements.txt
  export_artefak_colab.py   sel M9 untuk mengekspor artefak dari Colab
  artefak/
    metadata.json           ambang, daftar fitur, split, konfigurasi, versi scikit-learn
    hasil_uji.csv           metrik dan confusion matrix data uji (tabel M7)
    hasil_validasi.csv      metrik data validasi semua model final
    statistik_fitur.csv     statistik fitur data latih
    model_logistic_regression.joblib
    model_decision_tree.joblib
    model_random_forest.joblib
    diagnostik_cv.csv       opsional, tabel M3 (diag)
    diagnostik_flag.csv     opsional, disalin dari output M6 (Step 7 laporan)
```

## Langkah 1. Ekspor artefak dari Colab
1. Buka notebook yang sudah menjalankan sel audit sampai M8 (sesi yang sama).
2. Jalankan isi `export_artefak_colab.py` sebagai satu sel baru.
3. Browser mengunduh `artefak.zip`. Ekstrak isinya ke folder `artefak/` di proyek ini.
   Folder sudah memuat `diagnostik_flag.csv`. Berkas itu boleh ditimpa atau dibiarkan.

## Langkah 2. Jalankan secara lokal
Aktifkan virtual environment sesuai terminal yang digunakan, lalu instal semua dependensi:

Python 3.12 harus terpasang terlebih dahulu. Jika `python` belum dikenali di Windows, buka PowerShell dan pasang Python lewat winget:

```powershell
winget install --id Python.Python.3.12 --exact --source winget --accept-source-agreements --accept-package-agreements
```

Setelah instalasi selesai, tutup dan buka kembali VS Code agar PATH diperbarui. Untuk setup awal di terminal PowerShell VS Code, salin blok ini (jangan gunakan perintah `source`, karena itu khusus macOS/Linux):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS/Linux** (gunakan blok ini hanya pada macOS/Linux):
```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` sudah mengunci versi scikit-learn yang sesuai dengan `artefak/metadata.json`. Setelah instalasi selesai dan virtual environment aktif, jalankan aplikasi dengan:
```powershell
streamlit run app.py
```
Di VS Code, workspace mengaktifkan `.venv` secara otomatis pada terminal baru. Di PowerShell di luar VS Code, aktifkan `.venv` dengan `.\.venv\Scripts\Activate.ps1` sebelum menjalankan perintah aplikasi.
Jika berkas artefak belum lengkap, aplikasi menampilkan daftar berkas yang hilang dan berhenti.

## Menghubungkan model dan pipeline
Setiap `.joblib` adalah `Pipeline` scikit-learn lengkap (imputasi median, penskalaan khusus Logistic Regression, dan model).
Aplikasi menghitung fitur turunan dengan rumus yang sama seperti Step 16, lalu memanggil `predict` dan `predict_proba`
pada pipeline itu. Urutan fitur diambil dari `metadata.json` (`fitur_tanpa_flag`). Jika Anda mengganti model,
ekspor ulang artefak dari notebook yang sama agar urutan fitur dan versi scikit-learn tetap cocok.

## Deployment
- Streamlit Community Cloud: unggah folder ke repositori GitHub (termasuk `artefak/`), lalu pilih `app.py` sebagai berkas utama.
  Tulis versi scikit-learn yang tepat di `requirements.txt`.
- Server sendiri atau Docker: pasang dependensi dari `requirements.txt`, lalu jalankan `streamlit run app.py --server.port 8501`.
- Muat hanya berkas `.joblib` yang Anda buat sendiri. Berkas joblib dari sumber tidak dikenal dapat menjalankan kode berbahaya.
