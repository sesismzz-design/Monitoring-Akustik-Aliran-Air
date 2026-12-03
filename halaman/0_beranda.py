"""Beranda: gambaran proyek, alur sistem, status data & model."""
import json

import streamlit as st

import config
from src import dataset, theme, ui

theme.hero("💧 Monitoring Akustik", "Aliran Air",
           "Pengenalan suara air mengalir dengan wavelet dan Random Forest. Sensor ditempel di luar pipa, "
           "sistem mendengar apakah air sedang mengalir dan berapa lama.",
           "SOAL RPL 26.18 · MATEMATIKA 3 · D4 TEKNIK ELEKTRONIKA",
           ["DWT coif3 · 6 level", "17 fitur", "Random Forest 200 pohon", "F1 per klip 0,85"])
ui.stepper([n for n, _ in ui.ALUR])

c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("Apa yang dilakukan sistem ini?")
    st.markdown(
        """
Sebuah sensor akustik (mikrofon MEMS atau piezo) **ditempel di luar pipa air** tanpa perlu
memotong pipa. Saat keran dibuka, air yang mengalir menimbulkan desis/getaran. Sistem ini:

1. menerima rekaman suara (WAV),
2. memotongnya menjadi frame 1 detik,
3. memecah tiap frame menjadi beberapa pita frekuensi dengan **Discrete Wavelet Transform (DWT)**,
4. menghitung **energi** tiap pita sebagai "sidik jari" suara,
5. memutuskan **ALIRAN / BUKAN ALIRAN** dengan **Random Forest**,
6. menggabungkan frame menjadi *kejadian aliran* → durasi pemakaian air.
""")
    st.subheader("Konsep Matematika 3 yang dipakai")
    st.markdown(
        """
| Konsep | Dipakai pada |
|---|---|
| Sampling / ADC, teorema Nyquist | validasi & resampling 16 kHz |
| DFT / FFT, STFT | spektrum, spektrogram, fitur pembanding (baseline) |
| **DWT** (filter bank Mallat) | dekomposisi pita frekuensi – fitur utama |
| Fitur statistik (energi, entropi, kurtosis, CV, ZCR) | vektor fitur |
| Klasifikasi (Random Forest, Decision Tree, SVM) | model & perbandingan |
| Evaluasi (confusion matrix, precision, recall, F1, 5-fold CV) | pengujian |
""")
with c2:
    st.subheader("Status")
    if dataset.esc50_available():
        st.success("Dataset ESC-50 ditemukan di `data/ESC-50`.")
    elif dataset.web_features_available():
        st.info("Versi web: audio ESC-50 tidak disertakan (~600 MB). Halaman Latih & Uji memakai tabel fitur "
                "tersimpan dari ekstraksi lokal, dan prediksi memakai model bawaan.")
    else:
        st.warning("Dataset ESC-50 belum ada. Prediksi tetap bisa memakai model bawaan. "
                   "Untuk melatih ulang jalankan `python scripts/download_esc50.py`.")
    n_own = len(dataset.own_recordings())
    st.caption(f"Rekaman sendiri: {n_own} file di `data/rekaman_sendiri/`")
    b = ui.get_bundle()
    if b:
        m = b.get("cv_mean", {})
        st.metric("F1 kelas ALIRAN (per frame, 5-fold CV)", f"{m.get('f1', float('nan')):.3f}")
        cA, cB = st.columns(2)
        cA.metric("F1 + smoothing", f"{m.get('f1_smoothing', float('nan')):.3f}")
        cB.metric("F1 per klip", f"{m.get('f1_klip', float('nan')):.3f}")
        st.caption(f"Model aktif: {b['model_name']}, fitur {b['method'].upper()} {b['wavelet']} "
                   f"level {b['level']} ({b.get('feature_set')}), dilatih {b.get('dibuat')}, "
                   f"{b.get('n_frame_latih')} frame dari {b.get('n_klip_latih')} klip.")
    else:
        st.error("Belum ada model terlatih.")

    st.subheader("Kelas (subset ESC-50)")
    st.markdown("**ALIRAN:** " + ", ".join(config.KELAS_ALIRAN))
    st.markdown("**BUKAN ALIRAN:** " + ", ".join(config.KELAS_BUKAN))

st.divider()
st.subheader("Cara memakai dashboard")
st.markdown(
    """
1. **Unggah & Validasi** – unggah WAV atau pilih contoh; sistem memeriksa format, kanal, sampling rate, durasi, clipping.
2. **Preprocessing & Segmentasi** – lihat hasil resampling, framing, dan frame hening yang dibuang.
3. **Ekstraksi Fitur** – lihat spektrum, spektrogram, koefisien DWT, dan energi tiap pita.
4. **Latih & Uji Model** – latih ulang dengan parameter pilihan, lihat confusion matrix & perbandingan model/parameter.
5. **Prediksi & Indikator** – hasil per frame, kejadian aliran, durasi pemakaian, indikator status.
6. **Histori & Laporan** – riwayat pengujian dan ekspor laporan PDF/CSV.
""")
st.info("**Catatan validitas.** Hasil merupakan *prototipe indikatif*, bukan sertifikasi alat. Sistem mengenali "
        "pola suara, tidak mengukur debit secara langsung. Kelas pada ESC-50 tidak persis sama dengan suara "
        "pipa; tambahkan rekaman sendiri di `data/rekaman_sendiri/` agar sesuai kondisi nyata.")

res_file = config.RESULTS_DIR / "ringkasan_eksperimen.json"
if res_file.exists():
    with st.expander("Ringkasan eksperimen terakhir (results/ringkasan_eksperimen.json)"):
        st.json(json.loads(res_file.read_text()))
