"""
plots.py
========
Semua grafik (matplotlib) dipakai bersama oleh dashboard dan laporan PDF.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import features

from matplotlib.colors import LinearSegmentedColormap

BIRU = "#0284C7"       # biru air
TOSCA = "#14B8A6"
ORANYE = "#F97316"     # aksen kontras (ambang, ALIRAN)
ABU = "#94A9B5"
HIJAU = "#0F9D8A"
PALET = ["#0284C7", "#14B8A6", "#0B3C5D", "#5EEAD4", "#38BDF8", "#0E7490", "#7DD3FC", "#115E59", "#F97316", "#64748B"]
CMAP_AIR = LinearSegmentedColormap.from_list("air", ["#F0FBFD", "#9ADCE6", "#14B8A6", "#0284C7", "#0B3C5D"])
CMAP_SPEK = LinearSegmentedColormap.from_list("spek_air", ["#031B2B", "#0B4F6C", "#0891B2", "#2DD4BF", "#E6FFFA"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.color": "#7FB7C6", "font.size": 9,
                     "axes.edgecolor": "#7FB7C6", "axes.labelcolor": "#0B2A3C", "text.color": "#0B2A3C",
                     "xtick.color": "#35687F", "ytick.color": "#35687F",
                     "axes.prop_cycle": plt.cycler(color=PALET)})


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return buf.getvalue()


def waveform(y, sr, title="Waveform", frames_info=None, frame_sec=config.FRAME_SEC):
    """Waveform. frames_info (opsional): DataFrame dengan t_mulai_s & kolom 'warna' untuk arsir."""
    fig, ax = plt.subplots(figsize=(10, 2.8))
    t = np.arange(len(y)) / sr
    step = max(1, len(y) // 60000)              # kurangi titik agar ringan
    ax.plot(t[::step], y[::step], color=BIRU, lw=0.5)
    if frames_info is not None:
        for r in frames_info.itertuples():
            ax.axvspan(r.t_mulai_s, r.t_mulai_s + frame_sec, color=r.warna, alpha=0.12, lw=0)
    ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Amplitudo"); ax.set_title(title)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    fig.tight_layout()
    return fig


def frames_overview(y, sr, starts, rms, silent, frame_sec, threshold):
    """Waveform + batas frame + RMS per frame (tahap segmentasi)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1.2]})
    t = np.arange(len(y)) / sr
    step = max(1, len(y) // 60000)
    a1.plot(t[::step], y[::step], color=BIRU, lw=0.5)
    for s, h in zip(starts, silent):
        if h:
            a1.axvspan(s, s + frame_sec, color=ABU, alpha=0.18, lw=0)
    for s in starts:
        a1.axvline(s, color="k", lw=0.3, alpha=0.3)
    a1.set_ylabel("Amplitudo"); a1.set_title("Segmentasi frame (abu-abu = frame hening dibuang)")
    centers = starts + frame_sec / 2
    a2.bar(centers, rms, width=frame_sec * 0.45, color=[ABU if h else BIRU for h in silent])
    a2.axhline(threshold, color=ORANYE, ls="--", lw=1, label=f"ambang RMS = {threshold}")
    a2.set_ylabel("RMS"); a2.set_xlabel("Waktu (s)"); a2.legend(loc="upper right")
    fig.tight_layout()
    return fig


def spectrum(y, sr):
    f, mag = features.spectrum(y, sr)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    step = max(1, len(f) // 20000)
    ax.plot(f[::step], mag[::step], color=BIRU, lw=0.6)
    for lo, hi in features.band_ranges(sr, config.DWT_LEVEL)[1:]:
        ax.axvline(lo, color=ORANYE, lw=0.6, ls=":")
    ax.set_xlabel("Frekuensi (Hz)"); ax.set_ylabel("Magnitudo (dB)")
    ax.set_title("Spektrum FFT (garis titik = batas pita DWT)")
    ax.set_xlim(0, sr / 2); ax.set_ylim(-100, 3)
    fig.tight_layout()
    return fig


def spectrogram(y, sr):
    f, t, S = features.spectrogram(y, sr)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    m = ax.pcolormesh(t, f, S, shading="auto", cmap=CMAP_SPEK, vmin=-80, vmax=0)
    ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Frekuensi (Hz)"); ax.set_title("Spektrogram (STFT)")
    ax.grid(False)
    fig.colorbar(m, ax=ax, label="dB")
    fig.tight_layout()
    return fig


def dwt_coeffs(x, sr, wavelet=config.WAVELET, level=config.DWT_LEVEL):
    coeffs = features.dwt_coeffs(x, wavelet, level)
    names = features.band_names(level)
    ranges = features.band_ranges(sr, level)
    fig, axes = plt.subplots(len(coeffs), 1, figsize=(10, 1.15 * len(coeffs) + 0.6))
    for ax, c, n, (lo, hi) in zip(axes, coeffs, names, ranges):
        ax.plot(c, color=BIRU if n.startswith("D") else ORANYE, lw=0.5)
        ax.set_ylabel(f"{n}\n{lo:.0f}-{hi:.0f} Hz", rotation=0, ha="right", va="center", fontsize=8)
        ax.set_xticks([]); ax.text(1.0, 0.85, f"{len(c)} koef.", transform=ax.transAxes,
                                   ha="right", fontsize=7, color="#555")
    axes[0].set_title(f"Koefisien DWT {wavelet}, level {level} (frame terpilih)")
    fig.tight_layout()
    return fig


def energy_bars(p, level=config.DWT_LEVEL, sr=config.TARGET_SR, title="Energi relatif per pita DWT"):
    names = features.band_names(level)
    ranges = features.band_ranges(sr, level)
    labels = [f"{n}\n{lo/1000:.2g}-{hi/1000:.2g} kHz" for n, (lo, hi) in zip(names, ranges)]
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.bar(labels, np.asarray(p) * 100, color=[ORANYE] + [BIRU] * level)
    for b, v in zip(bars, p):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{v*100:.1f}%",
                ha="center", fontsize=8)
    ax.set_ylabel("Energi relatif (%)"); ax.set_title(title)
    fig.tight_layout()
    return fig


def class_fingerprint(df_feat: pd.DataFrame, level=config.DWT_LEVEL):
    """Rata-rata energi relatif per kategori (sidik jari energi)."""
    cols = [f"E_{b}" for b in features.band_names(level)]
    g = df_feat.groupby("kategori")[cols].mean() * 100
    aliran = [c for c in g.index if c in config.KELAS_ALIRAN or c == "rekaman_aliran"]
    order = aliran + [c for c in g.index if c not in aliran]
    g = g.loc[order]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(cols)); w = 0.8 / len(g)
    cmap = lambda i: PALET[i % len(PALET)]
    for i, (k, row) in enumerate(g.iterrows()):
        ax.bar(x + i * w, row.values, w, label=k + (" (ALIRAN)" if k in aliran else ""),
               color=cmap(i), edgecolor="k" if k in aliran else "none", lw=0.8)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(features.band_names(level))
    ax.set_ylabel("Energi relatif rata-rata (%)"); ax.set_title("Sidik jari energi DWT per kelas")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def confusion(cm, title="Confusion matrix (gabungan 5 fold)"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap=CMAP_AIR); ax.grid(False)
    lab = [config.LABEL_NAMES[0], config.LABEL_NAMES[1]]
    ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_yticks([0, 1]); ax.set_yticklabels(lab)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label asli"); ax.set_title(title, fontsize=9)
    ket = [["Benar (TN)", "Alarm palsu (FP)"], ["Terlewat (FN)", "Benar (TP)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{ket[i][j]}", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def importance(series: pd.Series):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.barh(series.index, series.values, color=BIRU)
    ax.set_xlabel("Kepentingan (penurunan Gini rata-rata)"); ax.set_title("Feature importance")
    fig.tight_layout()
    return fig


def probability_timeline(res, threshold):
    starts, proba, ps, pred = res["starts"], res["proba"], res["p_smooth"], res["pred"]
    centers = starts + 0.5
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(centers, proba, "o-", color=ABU, ms=3, lw=0.8, label="probabilitas per frame")
    ax.plot(centers, ps, "-", color=BIRU, lw=2, label="setelah smoothing")
    ax.axhline(threshold, color=ORANYE, ls="--", lw=1, label=f"ambang = {threshold}")
    for e in res["events"]:
        ax.axvspan(e["mulai_s"], e["selesai_s"], color=BIRU, alpha=0.12, lw=0)
    ax.set_ylim(-0.03, 1.03); ax.set_xlabel("Waktu (s)"); ax.set_ylabel("P(ALIRAN)")
    ax.set_title("Probabilitas aliran terhadap waktu (arsir biru = kejadian aliran)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


def grid_heatmap(grid: pd.DataFrame):
    pv = grid.pivot(index="wavelet", columns="level", values="F1_mean")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    m = ax.imshow(pv.values, cmap=CMAP_AIR); ax.grid(False)
    ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns)
    ax.set_yticks(range(len(pv.index))); ax.set_yticklabels(pv.index)
    ax.set_xlabel("Level DWT"); ax.set_ylabel("Wavelet"); ax.set_title("F1 kelas ALIRAN (5-fold CV)")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            mid = (np.nanmin(pv.values) + np.nanmax(pv.values)) / 2
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v > mid else "#0B2A3C")
    fig.colorbar(m, ax=ax)
    fig.tight_layout()
    return fig


def usage_timeline(events, durasi_total: float):
    """Timeline pemakaian air: tiap kejadian aliran digambar sebagai balok pada sumbu waktu rekaman."""
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(10, 1.9))
    ax.barh(0, durasi_total, left=0, height=0.5, color="#E3F5F8", edgecolor="#BFE6EE", lw=0.8)
    for i, e in enumerate(events, 1):
        ax.barh(0, e["durasi_s"], left=e["mulai_s"], height=0.5, color=BIRU, edgecolor="white", lw=0.8)
        ax.text(e["mulai_s"] + e["durasi_s"] / 2, 0.42, f"{i}", ha="center", va="bottom", fontsize=8,
                color="#0B3C5D", fontweight="bold")
        if e["durasi_s"] >= durasi_total * 0.06:
            ax.text(e["mulai_s"] + e["durasi_s"] / 2, 0, f"{e['durasi_s']:.0f} s", ha="center", va="center",
                    fontsize=7, color="white")
    ax.set_xlim(0, max(durasi_total, 1)); ax.set_ylim(-0.5, 0.95); ax.set_yticks([])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v // 60):02d}:{int(v % 60):02d}"))
    ax.set_xlabel("Waktu dalam rekaman (menit:detik)"); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Timeline pemakaian air (balok biru = air mengalir)", fontsize=9)
    fig.tight_layout()
    return fig
