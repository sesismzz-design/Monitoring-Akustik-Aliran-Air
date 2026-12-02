"""Tahap 4: ekstraksi fitur – spektrum, spektrogram, DWT, energi pita."""
import numpy as np
import pandas as pd
import streamlit as st

import config
from src import audio_io, features, plots, preprocessing, ui

st.title("🌊 Ekstraksi Fitur: DWT + Energi")
ui.stepper(["4"])
a = ui.require_audio()
b = ui.get_bundle()

y16 = preprocessing.preprocess(audio_io.to_target_sr(a["y"], a["sr"]))
sr = config.TARGET_SR

tab1, tab2, tab3 = st.tabs(["Spektrum & spektrogram (FFT/STFT)", "Dekomposisi DWT per frame",
                            "Tabel fitur semua frame"])

with tab1:
    ui.show(plots.spectrum(y16, sr))
    ui.show(plots.spectrogram(y16, sr))
    with st.expander("Rumus DFT/FFT & STFT"):
        st.latex(r"X[k] = \sum_{n=0}^{N-1} x[n]\,w[n]\,e^{-j2\pi kn/N},\qquad f_k = \frac{k f_s}{N}")
        st.latex(r"\mathrm{STFT}\{x\}(m,k) = \sum_{n} x[n]\,w[n-mR]\,e^{-j2\pi kn/N}")
        st.markdown("Spektrogram memakai jendela Hann 512 sampel (32 ms) dengan hop 128 sampel. "
                    "Warna terang = energi besar. Suara aliran air tampak sebagai energi yang menyebar "
                    "lebar di banyak frekuensi (mirip derau) dan berlangsung terus-menerus.")

with tab2:
    c1, c2, c3 = st.columns(3)
    wl = c1.selectbox("Wavelet", config.WAVELET_CHOICES,
                      index=config.WAVELET_CHOICES.index(b["wavelet"] if b else config.WAVELET))
    lv = c2.selectbox("Level", config.LEVEL_CHOICES,
                      index=config.LEVEL_CHOICES.index(b["level"] if b else config.DWT_LEVEL))
    frames, starts = preprocessing.frame_signal(y16, sr)
    rms = preprocessing.frame_rms(frames)
    idx = c3.slider("Frame ke-", 0, len(frames) - 1, int(np.argmax(rms)),
                    help="Default: frame dengan RMS terbesar")
    x = frames[idx]
    st.caption(f"Frame {idx}: {starts[idx]:.1f}–{starts[idx] + 1:.1f} s, RMS = {rms[idx]:.4f}")

    rng = features.band_ranges(sr, lv)
    names = features.band_names(lv)
    coeffs = features.dwt_coeffs(x, wl, lv)
    E = np.array([np.sum(c.astype(np.float64) ** 2) for c in coeffs])
    p = E / E.sum()
    st.dataframe(pd.DataFrame({"Pita": names, "Rentang (Hz)": [f"{lo:.0f} – {hi:.0f}" for lo, hi in rng],
                               "Jumlah koefisien": [len(c) for c in coeffs], "Energi E_j": E.round(4),
                               "Energi relatif p_j (%)": (p * 100).round(2)}),
                 hide_index=True, width="stretch")
    cA, cB = st.columns([3, 2])
    with cA:
        ui.show(plots.dwt_coeffs(x, sr, wl, lv))
    with cB:
        ui.show(plots.energy_bars(p, lv, sr, f"Energi relatif – frame {idx}"))
        v = features.dwt_features(x, wl, lv, "lengkap")
        nm = features.feature_names(lv, "lengkap")
        st.dataframe(pd.DataFrame({"fitur": nm, "nilai": np.round(v, 4)}), hide_index=True,
                     width="stretch", height=300)

    with st.expander("Rumus DWT dan fitur", expanded=False):
        st.markdown("**Satu level DWT (filter bank Mallat)** – $h$ = filter low-pass, $g$ = filter high-pass:")
        st.latex(r"A_{j+1}[k] = \sum_n h[n-2k]\,A_j[n] \qquad D_{j+1}[k] = \sum_n g[n-2k]\,A_j[n]")
        st.markdown("Pita frekuensi (dengan $f_s = 16$ kHz): $D_j \\in [f_s/2^{j+1},\\, f_s/2^j]$, "
                    "$A_L \\in [0,\\, f_s/2^{L+1}]$.")
        st.markdown("**Fitur:**")
        st.latex(r"E_j=\sum_k c_j[k]^2,\quad p_j=\frac{E_j}{\sum_i E_i},\quad H=-\sum_j p_j\ln p_j")
        st.latex(r"\kappa=\frac{\tfrac1N\sum (x-\bar x)^4}{\left(\tfrac1N\sum (x-\bar x)^2\right)^2}-3,\quad "
                 r"CV_j=\frac{\sigma(e_{j,1..8})}{\mu(e_{j,1..8})},\quad "
                 r"ZCR=\frac{1}{N-1}\sum_{n}\mathbb{1}[\operatorname{sgn}x[n]\ne\operatorname{sgn}x[n-1]]")

with tab3:
    if b is None:
        st.info("Belum ada model; tabel memakai pengaturan default.")
    method = b["method"] if b else "dwt"
    wl_m, lv_m = (b["wavelet"], b["level"]) if b else (config.WAVELET, config.DWT_LEVEL)
    fs_m = b.get("feature_set", "lengkap") if b else "lengkap"
    frames, starts = preprocessing.frame_signal(y16, sr)
    F = features.extract(frames, sr, method, wl_m, lv_m, fs_m)
    F.insert(0, "t_mulai_s", starts.round(2))
    F.insert(1, "hening", preprocessing.frame_rms(frames) < (b["rms_threshold"] if b else config.RMS_SILENCE))
    st.caption(f"Pengaturan model aktif: {method.upper()} {wl_m} level {lv_m}, set fitur '{fs_m}' "
               f"→ {len(features.feature_names(lv_m, fs_m))} fitur per frame.")
    st.dataframe(F.round(4), hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh tabel fitur (CSV)", F.to_csv(index=False).encode(),
                       f"fitur_{a['info'].nama}.csv", "text/csv")

st.page_link("halaman/4_latih_uji.py", label="Lanjut ke Latih & Uji Model →", icon="🧠")
