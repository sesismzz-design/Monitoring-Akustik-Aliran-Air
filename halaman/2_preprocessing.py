"""Tahap 3: preprocessing & segmentasi (resampling, DC offset, framing, frame hening)."""
import numpy as np
import pandas as pd
import streamlit as st

import config
from src import audio_io, plots, preprocessing, ui

st.title("✂️ Preprocessing & Segmentasi")
ui.stepper(["3"])
a = ui.require_audio()
b = ui.get_bundle()

c1, c2, c3, c4 = st.columns(4)
frame_sec = c1.number_input("Panjang frame (s)", 0.25, 2.0, float(b["frame_sec"] if b else config.FRAME_SEC), 0.25,
                            help="Model bawaan dilatih dengan frame 1 s")
hop_sec = c2.number_input("Hop (s)", 0.125, 2.0, float(b["hop_sec"] if b else config.HOP_SEC), 0.125)
thr = c3.number_input("Ambang RMS hening", 0.0, 0.1, float(b["rms_threshold"] if b else config.RMS_SILENCE),
                      0.001, format="%.3f")
norm = c4.checkbox("Normalisasi puncak", False, help="Tidak dipakai saat prediksi; hanya untuk tampilan")

y16 = audio_io.to_target_sr(a["y"], a["sr"])
yp = preprocessing.preprocess(y16, normalize=norm)
frames, starts = preprocessing.frame_signal(yp, config.TARGET_SR, frame_sec, hop_sec)
rms = preprocessing.frame_rms(frames)
silent = rms < thr

st.subheader("Hasil resampling")
r1, r2, r3, r4 = st.columns(4)
r1.metric("fs asli", f"{a['sr']:,} Hz".replace(",", "."))
r2.metric("fs baru (Nyquist)", f"{config.TARGET_SR // 1000} kHz ({config.TARGET_SR // 2000} kHz)")
r3.metric("Jumlah sampel baru", f"{len(yp):,}".replace(",", "."), help=f"asli: {len(a['y']):,}".replace(",", "."))
r4.metric("DC offset dihapus", f"{np.mean(y16):+.5f}")

st.subheader("Segmentasi frame")
L, H = int(frame_sec * config.TARGET_SR), int(hop_sec * config.TARGET_SR)
s1, s2, s3, s4 = st.columns(4)
s1.metric("Sampel per frame (L)", f"{L:,}".replace(",", "."))
s2.metric("Hop (H)", f"{H:,}".replace(",", "."))
s3.metric("Jumlah frame", len(frames))
s4.metric("Frame hening (dibuang)", int(silent.sum()))
st.latex(r"n_{frame} = \left\lfloor \frac{N - L}{H} \right\rfloor + 1 \qquad "
         r"\mathrm{RMS} = \sqrt{\frac{1}{L}\sum_{n=0}^{L-1} x[n]^2}")
ui.show(plots.frames_overview(yp, config.TARGET_SR, starts, rms, silent, frame_sec, thr))

tabel = pd.DataFrame({"frame": np.arange(len(frames)), "t_mulai_s": starts.round(2),
                      "t_selesai_s": (starts + frame_sec).round(2), "RMS": rms.round(5),
                      "status": np.where(silent, "hening (dibuang)", "diproses")})
st.dataframe(tabel, hide_index=True, width="stretch", height=260)

with st.expander("Penjelasan"):
    st.markdown(
        """
- **Resampling** menyeragamkan sampling rate agar pita DWT selalu mewakili frekuensi yang sama.
- **Hapus DC offset**: $x[n] \\leftarrow x[n] - \\bar{x}$ – offset tegangan dari rangkaian mikrofon/ADC tidak membawa informasi.
- **Framing** dengan overlap 50 % membuat keputusan dapat diambil setiap 0,5 s (resolusi waktu indikator).
- **Frame hening** (RMS kecil) langsung dianggap *tidak ada aliran*. Saat pelatihan, frame hening dibuang agar
  model tidak belajar bahwa "hening = aliran" (banyak klip ESC-50 berisi jeda hening).
""")

if b and (frame_sec != b["frame_sec"] or hop_sec != b["hop_sec"] or thr != b["rms_threshold"]):
    st.warning("Parameter di atas berbeda dari model aktif. Prediksi tetap memakai parameter model "
               f"(frame {b['frame_sec']} s, hop {b['hop_sec']} s, RMS {b['rms_threshold']}).")
st.page_link("halaman/3_fitur.py", label="Lanjut ke Ekstraksi Fitur →", icon="🌊")
