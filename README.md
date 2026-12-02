# 💧 Monitoring Akustik Aliran Air

**Pengenalan Suara Air Mengalir untuk Monitoring Akustik**: SOAL RPL 26.18, Matematika 3, D4 Teknik Elektronika

Metode minimal: **DWT + energi + Random Forest**. Luaran: **Dashboard Streamlit**.
Aplikasi nyata: *monitoring pemakaian air tanpa memotong pipa*. Sensor akustik ditempel di luar pipa,
lalu sistem mendeteksi ada atau tidaknya aliran dan mencatat durasi pemakaian.

---

## 1. Instalasi (sekali saja)

```bash
# (disarankan) buat virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Menjalankan dashboard

```bash
streamlit run app.py
```
Browser akan terbuka di `http://localhost:8501`. **Model sudah terlatih dan disertakan** (`models/model_aliran.joblib`),
jadi halaman Unggah, Preprocessing, Fitur, Prediksi, dan Histori langsung bisa dipakai tanpa dataset.

## 3. (Opsional) Melatih ulang dan menjalankan eksperimen

```bash
python scripts/download_esc50.py     # unduh ESC-50 (~600 MB) ke data/ESC-50
python scripts/run_experiments.py    # eksperimen A-C + latih model akhir (sekitar 5-10 menit)
python scripts/train_model.py --wavelet db4 --level 5   # latih satu konfigurasi saja
python tests/test_dasar.py           # uji unit sederhana
```
Pelatihan juga bisa dilakukan dari halaman **5 · Latih & Uji Model** di dashboard.

## 4. Alur sistem (sesuai lembar soal) dan halaman dashboard

| Tahap alur | Halaman | Modul |
|---|---|---|
| 1. Pilih/unggah audio | 1-2 · Unggah & Validasi | `src/audio_io.py` |
| 2. Validasi format & sampling | 1-2 · Unggah & Validasi | `src/audio_io.py` |
| 3. Preprocessing/segmentasi | 3 · Preprocessing & Segmentasi | `src/preprocessing.py` |
| 4. Ekstraksi fitur | 4 · Ekstraksi Fitur (DWT) | `src/features.py` |
| 5. Latih/uji model | 5 · Latih & Uji Model | `src/dataset.py`, `src/modeling.py` |
| 6. Prediksi | 6 · Prediksi & Indikator | `src/inference.py` |
| 7. Visualisasi & ekspor laporan | 6 · Prediksi & Indikator, 7 · Histori & Laporan | `src/plots.py`, `src/report.py`, `src/history.py` |

Fitur dashboard yang diminta lembar soal: unggah WAV ✔, waveform ✔, spektrum/spektrogram ✔, fitur ✔,
hasil prediksi ✔, confusion matrix ✔, histori pengujian ✔, **indikator aliran akustik** ✔.

## 5. Struktur folder

```
monitoring_aliran_air/
├── app.py                  # titik masuk Streamlit (navigasi halaman)
├── config.py               # semua parameter (fs, frame, wavelet, kelas, ambang, ...)
├── requirements.txt
├── halaman/                # 7 halaman dashboard
├── src/
│   ├── audio_io.py         # baca WAV, validasi, resampling
│   ├── preprocessing.py    # DC offset, framing, deteksi hening
│   ├── features.py         # DWT, energi pita, entropi, kurtosis, CV, ZCR, FFT, STFT
│   ├── dataset.py          # subset ESC-50 + rekaman sendiri -> tabel fitur
│   ├── modeling.py         # RF / DT / SVM, 5-fold CV, eksperimen, simpan model
│   ├── inference.py        # prediksi per frame, smoothing, kejadian aliran, indikator
│   ├── plots.py            # semua grafik
│   ├── report.py           # laporan PDF
│   ├── history.py          # histori pengujian (CSV)
│   └── ui.py               # komponen bersama dashboard
├── scripts/                # unduh dataset, latih, eksperimen
├── models/                 # model_aliran.joblib (+ .json ringkasan)
├── results/                # hasil eksperimen (CSV/PNG), histori, cache fitur
├── data/
│   ├── contoh_audio/       # WAV contoh untuk demo (dari ESC-50)
│   ├── rekaman_sendiri/    # taruh rekaman pipa Anda: aliran/*.wav, bukan/*.wav
│   └── ESC-50/             # (dibuat oleh download_esc50.py)
└── tests/test_dasar.py
```

## 6. Menambah rekaman sendiri (sangat disarankan)

Letakkan WAV di `data/rekaman_sendiri/aliran/` (keran dibuka) dan `data/rekaman_sendiri/bukan/`
(keran ditutup, suara rumah lain). Satu file = satu sesi rekaman (≥ 5 s). Hapus cache
`results/cache/` lalu latih ulang. Fold rekaman sendiri ditentukan otomatis dari nama file.

## 7. Hasil (5-fold CV, ESC-50 subset, Random Forest, coif3 level 6, set fitur lengkap)

| Metrik kelas ALIRAN | Nilai |
|---|---|
| F1 per frame | 0,757 ± 0,036 |
| F1 per frame + smoothing | 0,789 |
| F1 per klip (5 s) | 0,852 |

Detail lengkap ada di `results/` dan di halaman **Latih & Uji Model**.

## 8. Catatan validitas

Hasil merupakan **prototipe indikatif, bukan sertifikasi alat**. Sistem mengenali pola suara dan
tidak mengukur debit. Estimasi volume = durasi aliran × asumsi debit. Kelas ESC-50 direkam dengan
mikrofon di udara, sedangkan sensor pada pipa menangkap getaran struktur, sehingga untuk pemakaian
nyata model wajib dilatih ulang dengan rekaman sendiri.

Dataset: K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM MM 2015,
lisensi CC BY-NC 3.0.
