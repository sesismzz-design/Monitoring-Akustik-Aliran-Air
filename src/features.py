"""
features.py
===========
Tahap 4 alur sistem: **ekstraksi fitur**.

Fitur utama (metode minimal proyek): **DWT + energi**
    1. Dekomposisi DWT L level  -> koefisien [A_L, D_L, ..., D_1]
    2. Energi tiap pita         : E_j = sum_k c_j[k]^2
    3. Energi relatif           : p_j = E_j / sum_j E_j          (tak bergantung volume)
    4. Entropi wavelet          : H = - sum_j p_j ln p_j          (sebaran energi)
    5. Kurtosis frame           : k = E[(x-mu)^4] / sigma^4 - 3   (keimpulsifan)

Fitur tambahan (set "lengkap"), tetap berbasis DWT + energi:
    6. Variasi temporal energi tiap pita : koefisien pita j dibagi 8 sub-blok berurutan,
       energi tiap sub-blok e_{j,b}, lalu CV_j = std_b(e_{j,b}) / mean_b(e_{j,b}).
       Aliran air bersifat stasioner (CV kecil); ketukan/langkah/tetesan berfluktuasi (CV besar).
    7. Zero-crossing rate : ZCR = (1/2N) sum |sgn x[n] - sgn x[n-1]|

Fitur pembanding (baseline): **FFT + energi pita** pada pita frekuensi yang sama
dengan DWT, sehingga perbandingan DWT vs DFT/FFT adil.

Fungsi visual: spectrum() dan spectrogram() untuk dashboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy.signal import stft

import config

EPS = 1e-12


# --------------------------------------------------------------------------
# Utilitas pita
# --------------------------------------------------------------------------
def band_names(level: int = config.DWT_LEVEL) -> list[str]:
    """Nama pita sesuai urutan keluaran pywt.wavedec: [A_L, D_L, ..., D_1]."""
    return [f"A{level}"] + [f"D{j}" for j in range(level, 0, -1)]


def band_ranges(sr: int = config.TARGET_SR, level: int = config.DWT_LEVEL) -> list[tuple[float, float]]:
    """Rentang frekuensi (perkiraan) tiap pita DWT.

    D_j menempati [fs / 2^(j+1), fs / 2^j]; A_L menempati [0, fs / 2^(L+1)].
    """
    ranges = [(0.0, sr / 2 ** (level + 1))]
    for j in range(level, 0, -1):
        ranges.append((sr / 2 ** (j + 1), sr / 2 ** j))
    return ranges


FEATURE_SETS = ["dasar", "lengkap"]
N_SUBBLOK = 8


def feature_names(level: int = config.DWT_LEVEL, feature_set: str = "lengkap") -> list[str]:
    names = [f"E_{b}" for b in band_names(level)] + ["entropi", "kurtosis"]
    if feature_set == "lengkap":
        names += [f"CV_{b}" for b in band_names(level)] + ["zcr"]
    return names


def zcr(x: np.ndarray) -> float:
    """Zero-crossing rate: proporsi pergantian tanda antar sampel berurutan."""
    s = np.signbit(x)
    return float(np.mean(s[1:] != s[:-1]))


def _cv(e: np.ndarray) -> float:
    return float(e.std() / (e.mean() + EPS))


def kurtosis_excess(x: np.ndarray) -> float:
    """Kurtosis berlebih (Fisher): k = m4 / m2^2 - 3. Bernilai 0 untuk derau Gaussian,
    besar untuk sinyal impulsif (ketukan, tetesan). Frame konstan -> 0."""
    x = np.asarray(x, dtype=np.float64)
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    if m2 < 1e-14:
        return 0.0
    return float(np.mean(d ** 4) / m2 ** 2 - 3.0)


def _summary(E: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Energi -> [energi relatif..., entropi, kurtosis]."""
    p = E / (E.sum() + EPS)
    H = -np.sum(p * np.log(p + EPS))
    k = kurtosis_excess(x)
    return np.concatenate([p, [H, k]])


# --------------------------------------------------------------------------
# Fitur DWT (metode utama)
# --------------------------------------------------------------------------
def dwt_coeffs(x: np.ndarray, wavelet: str = config.WAVELET,
               level: int = config.DWT_LEVEL) -> list[np.ndarray]:
    """Koefisien DWT multilevel (algoritma Mallat / filter bank)."""
    return pywt.wavedec(x, wavelet, level=level)


def dwt_energy(x: np.ndarray, wavelet: str = config.WAVELET,
               level: int = config.DWT_LEVEL) -> np.ndarray:
    """Energi absolut tiap pita: E_j = sum c_j[k]^2."""
    return np.array([np.sum(np.square(c, dtype=np.float64)) for c in dwt_coeffs(x, wavelet, level)])


def dwt_features(x: np.ndarray, wavelet: str = config.WAVELET,
                 level: int = config.DWT_LEVEL, feature_set: str = "lengkap") -> np.ndarray:
    coeffs = dwt_coeffs(x, wavelet, level)
    E = np.array([np.sum(np.square(c, dtype=np.float64)) for c in coeffs])
    base = _summary(E, x)
    if feature_set == "dasar":
        return base
    cv = [_cv(np.array([b.sum() for b in np.array_split(np.square(c, dtype=np.float64), N_SUBBLOK)]))
          for c in coeffs]
    return np.concatenate([base, cv, [zcr(x)]])


# --------------------------------------------------------------------------
# Fitur FFT (baseline pembanding)
# --------------------------------------------------------------------------
def fft_band_energy(x: np.ndarray, sr: int = config.TARGET_SR,
                    level: int = config.DWT_LEVEL) -> np.ndarray:
    """Energi spektrum |X[k]|^2 pada pita oktaf yang sama dengan DWT.

    X[k] = sum_n x[n] w[n] e^{-j 2 pi k n / N}  (DFT, dihitung dengan FFT, w = jendela Hann)
    """
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    P = np.abs(X) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    E = []
    for lo, hi in band_ranges(sr, level):
        m = (f >= lo) & (f < hi) if hi < sr / 2 else (f >= lo)
        E.append(P[m].sum())
    return np.array(E)


def fft_features(x: np.ndarray, sr: int = config.TARGET_SR,
                 level: int = config.DWT_LEVEL, feature_set: str = "lengkap") -> np.ndarray:
    base = _summary(fft_band_energy(x, sr, level), x)
    if feature_set == "dasar":
        return base
    sub = np.array([fft_band_energy(b, sr, level) for b in np.array_split(x, N_SUBBLOK)])  # [blok, pita]
    cv = [_cv(sub[:, j]) for j in range(sub.shape[1])]
    return np.concatenate([base, cv, [zcr(x)]])


# --------------------------------------------------------------------------
# Ekstraksi untuk banyak frame
# --------------------------------------------------------------------------
def extract(frames: np.ndarray, sr: int = config.TARGET_SR, method: str = "dwt",
            wavelet: str = config.WAVELET, level: int = config.DWT_LEVEL,
            feature_set: str = "lengkap") -> pd.DataFrame:
    """Matriks fitur untuk semua frame. method: 'dwt' atau 'fft'; feature_set: 'dasar'/'lengkap'."""
    if method == "dwt":
        rows = [dwt_features(fr, wavelet, level, feature_set) for fr in frames]
    elif method == "fft":
        rows = [fft_features(fr, sr, level, feature_set) for fr in frames]
    else:
        raise ValueError("method harus 'dwt' atau 'fft'")
    return pd.DataFrame(np.array(rows), columns=feature_names(level, feature_set))


# --------------------------------------------------------------------------
# Visualisasi frekuensi
# --------------------------------------------------------------------------
def spectrum(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Spektrum magnitudo (dB) seluruh sinyal: FFT dengan jendela Hann."""
    w = np.hanning(len(y))
    X = np.fft.rfft(y * w)
    f = np.fft.rfftfreq(len(y), 1 / sr)
    mag_db = 20 * np.log10(np.abs(X) / (np.abs(X).max() + EPS) + EPS)
    return f, mag_db


def spectrogram(y: np.ndarray, sr: int, nperseg: int = 512, noverlap: int = 384):
    """STFT -> (frekuensi, waktu, magnitudo dB). Jendela Hann 32 ms pada 16 kHz."""
    f, t, Z = stft(y, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    S = np.abs(Z)
    S_db = 20 * np.log10(S / (S.max() + EPS) + EPS)
    return f, t, S_db
