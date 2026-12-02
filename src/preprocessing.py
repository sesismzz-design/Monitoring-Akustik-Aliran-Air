"""
preprocessing.py
================
Tahap 3 alur sistem: **preprocessing / segmentasi**.

1. Hapus DC offset           : x[n] <- x[n] - mean(x)
2. (Opsional) normalisasi    : x[n] <- x[n] / max|x|
3. Framing                   : sinyal dipotong menjadi frame 1 s dengan hop 0,5 s
4. Deteksi frame hening      : RMS = sqrt( (1/N) * sum x[n]^2 ) < ambang
"""
from __future__ import annotations

import numpy as np

import config


def preprocess(y: np.ndarray, normalize: bool = False) -> np.ndarray:
    """Hapus DC offset dan (opsional) normalisasi puncak."""
    y = y.astype(np.float32) - np.float32(np.mean(y))
    if normalize:
        peak = np.max(np.abs(y))
        if peak > 0:
            y = y / peak
    return y


def frame_signal(y: np.ndarray, sr: int,
                 frame_sec: float = config.FRAME_SEC,
                 hop_sec: float = config.HOP_SEC) -> tuple[np.ndarray, np.ndarray]:
    """Memotong sinyal menjadi frame berurutan.

    Jumlah frame = floor((N - L) / H) + 1, dengan L = panjang frame, H = hop (sampel).
    Hasil: (frames [n_frame, L], waktu_mulai [n_frame] dalam detik)
    """
    L = int(round(frame_sec * sr))
    H = int(round(hop_sec * sr))
    if len(y) < L:                                      # terlalu pendek -> padding nol
        y = np.pad(y, (0, L - len(y)))
    n = (len(y) - L) // H + 1
    idx = np.arange(L)[None, :] + H * np.arange(n)[:, None]
    frames = y[idx]
    starts = np.arange(n) * H / sr
    return frames, starts


def frame_rms(frames: np.ndarray) -> np.ndarray:
    """RMS tiap frame."""
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))


def silence_mask(frames: np.ndarray, threshold: float = config.RMS_SILENCE) -> np.ndarray:
    """True untuk frame yang dianggap hening (RMS < ambang)."""
    return frame_rms(frames) < threshold
