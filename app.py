"""
app.py - titik masuk dashboard Streamlit.

Jalankan:   streamlit run app.py

Halaman disusun mengikuti alur sistem pada lembar soal (SOAL RPL 26.18):
Pilih/unggah audio -> validasi format & sampling -> preprocessing/segmentasi ->
ekstraksi fitur -> latih/uji model -> prediksi -> visualisasi & ekspor laporan
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Monitoring Akustik Aliran Air", page_icon="💧", layout="wide")

from src import theme, ui  # noqa: E402

theme.apply()

pages = {
    "Beranda": [st.Page("halaman/0_beranda.py", title="Beranda", icon="🏠", default=True)],
    "Alur sistem": [
        st.Page("halaman/1_unggah_validasi.py", title="1-2 · Unggah & Validasi", icon="📥"),
        st.Page("halaman/2_preprocessing.py", title="3 · Preprocessing & Segmentasi", icon="✂️"),
        st.Page("halaman/3_fitur.py", title="4 · Ekstraksi Fitur (DWT)", icon="🌊"),
        st.Page("halaman/4_latih_uji.py", title="5 · Latih & Uji Model", icon="🧠"),
        st.Page("halaman/5_prediksi.py", title="6 · Prediksi & Indikator", icon="💧"),
        st.Page("halaman/6_histori_laporan.py", title="7 · Histori & Laporan", icon="📄"),
    ],
}
nav = st.navigation(pages)
status_box = st.sidebar.container()   # diisi SETELAH halaman berjalan agar status selalu terbaru
try:
    nav.run()
finally:
    ui.sidebar_status(status_box)
