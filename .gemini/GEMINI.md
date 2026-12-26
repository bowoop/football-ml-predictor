# Aturan Proyek `football-ml-predictor` (Hemat Token & Persistensi)

Aturan ini wajib dipatuhi oleh semua agent dan kontributor saat mengembangkan atau memverifikasi proyek ini.

## 1. Arsitektur Modular
- Selalu tulis dan perbarui logika ETL, feature engineering, training, dan evaluasi di dalam skrip modular pada direktori `src/`.
- Jangan menumpuk seluruh logika training atau pemrosesan data di dalam notebook Jupyter (`notebooks/colab_runner.ipynb` harus tetap tipis sebagai orchestration runner).

## 2. Hemat Token & Output Ringkas
- **Jangan pernah mencetak DataFrame penuh** ke stdout/log. Cukup tampilkan `.head(3)`, `.shape`, daftar kolom, atau ringkasan metrik numerik singkat.
- Saat membaca hasil eksperimen, baca ringkasan file `.json` di folder `metrics/` daripada mencetak log training per iterasi/epoch.

## 3. Eksekusi Training Berat
- **Jangan menjalankan training penuh atau scraping berat lewat loop chat agent** di mesin lokal.
- Eksekusi training penuh harus dilakukan melalui remote kernel Google Colab (`notebooks/colab_runner.ipynb`) atau perintah terminal (`!python -m src.<module>`).

## 4. Persistensi Artefak (Google Drive + Fallback Lokal)
- Semua dataset (`.parquet`), artefak model (`.joblib`), dan ringkasan metrik (`.json`) wajib disimpan di path Google Drive:
  - `/content/drive/MyDrive/football_ml/data/`
  - `/content/drive/MyDrive/football_ml/models/`
  - `/content/drive/MyDrive/football_ml/metrics/`
- Untuk pengujian cepat di lokal (saat Google Drive tidak ter-mount), sistem secara otomatis menggunakan fallback lokal di `./artifacts/{data,models,metrics}/`.

## 5. Mode Debug Lokal
- Gunakan mode debug dengan sampel kecil (`--sample`, ~5% data) saat memverifikasi kode, skema, dan alur pipeline di CPU lokal sebelum dijalankan penuh di Google Colab.
- Seluruh proses validasi dan evaluasi harus menggunakan **chronological split** (berbasis waktu/musim) dan **dilarang keras** menggunakan random `KFold` untuk mencegah data leakage.
