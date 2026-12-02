"""
ui.py
=====
Komponen bersama untuk semua halaman Streamlit: status sesi, pemuatan model,
penampil grafik, dan penunjuk alur sistem (stepper).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

import config
from src import modeling

ALUR = [
    ("1", "Pilih / unggah audio"),
    ("2", "Validasi format & sampling"),
    ("3", "Preprocessing / segmentasi"),
    ("4", "Ekstraksi fitur"),
    ("5", "Latih / uji model"),
    ("6", "Prediksi"),
    ("7", "Visualisasi & ekspor laporan"),
]

WARNA_STATUS = {"hijau": "#16a34a", "biru": "#2563eb", "merah": "#dc2626"}


@st.cache_resource(show_spinner=False)
def _load_bundle_cached(mtime: float):
    return modeling.load_bundle()


def get_bundle():
    """Model aktif: dari sesi (hasil latih di dashboard) atau dari file models/."""
    if "bundle" in st.session_state:
        return st.session_state["bundle"]
    if config.DEFAULT_MODEL.exists():
        try:
            return _load_bundle_cached(config.DEFAULT_MODEL.stat().st_mtime)
        except Exception as e:  # mis. versi scikit-learn berbeda
            st.sidebar.error(f"Model bawaan gagal dimuat ({type(e).__name__}). Latih ulang model di "
                             "halaman Latih & Uji Model atau jalankan scripts/run_experiments.py.")
    return None


def get_audio():
    return st.session_state.get("audio")


def show(fig, **kw):
    st.pyplot(fig, clear_figure=True, **kw)
    plt.close(fig)


def stepper(aktif: list[str]):
    """Menampilkan alur 7 tahap; tahap pada `aktif` disorot."""
    html = ['<div style="display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 14px 0">']
    for no, nama in ALUR:
        on = no in aktif
        bg = "#2563eb" if on else "rgba(128,128,128,0.12)"
        fg = "white" if on else "inherit"
        html.append(f'<div style="background:{bg};color:{fg};padding:4px 10px;border-radius:14px;'
                    f'font-size:0.78rem;white-space:nowrap">{no}. {nama}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def require_audio() -> dict:
    a = get_audio()
    if a is None:
        st.info("Belum ada audio. Buka halaman **Unggah & Validasi** terlebih dahulu.")
        st.page_link("halaman/1_unggah_validasi.py", label="Ke halaman Unggah & Validasi", icon="📥")
        st.stop()
    if not a["valid"]:
        st.error("Audio terakhir tidak lolos validasi. Unggah audio lain.")
        st.stop()
    return a


def require_model() -> dict:
    b = get_bundle()
    if b is None:
        st.warning("Belum ada model. Latih model di halaman **Latih & Uji Model**, "
                   "atau jalankan `python scripts/run_experiments.py`.")
        st.page_link("halaman/4_latih_uji.py", label="Ke halaman Latih & Uji Model", icon="🧠")
        st.stop()
    return b


def sidebar_status(container=None):
    with (container if container is not None else st.sidebar):
        st.markdown("### Status sesi")
        a = get_audio()
        if a:
            st.success(f"Audio: **{a['info'].nama}**\n\n{a['info'].durasi:.1f} s · {a['info'].sr} Hz")
        else:
            st.caption("Audio: belum dipilih")
        b = get_bundle()
        if b:
            f1 = b.get("cv_mean", {}).get("f1")
            st.info(f"Model: **{b['model_name']}**\n\n{b['method'].upper()} {b['wavelet']} L{b['level']} "
                    f"({b.get('feature_set', 'dasar')})" + (f"\n\nF1 CV = {f1:.3f}" if f1 else ""))
        else:
            st.caption("Model: belum ada")
        st.caption("Prototipe indikatif – bukan alat ukur tersertifikasi.")


def status_card(ringkasan: dict):
    warna = WARNA_STATUS.get(ringkasan["warna"], "#2563eb")
    ikon = {"hijau": "✅", "biru": "💧", "merah": "🚨"}.get(ringkasan["warna"], "💧")
    st.markdown(
        f"""<div style="border-left:8px solid {warna};background:{warna}14;padding:14px 18px;
        border-radius:8px;margin-bottom:10px">
        <div style="font-size:0.8rem;opacity:0.75">INDIKATOR ALIRAN AKUSTIK</div>
        <div style="font-size:1.6rem;font-weight:700;color:{warna}">{ikon} {ringkasan['status']}</div>
        <div style="font-size:0.95rem">{ringkasan['pesan']}</div></div>""",
        unsafe_allow_html=True)
