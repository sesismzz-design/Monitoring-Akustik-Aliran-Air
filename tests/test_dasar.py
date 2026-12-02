"""Uji sederhana:  python -m pytest tests/   (atau: python tests/test_dasar.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import config  # noqa: E402
from src import features, inference, preprocessing  # noqa: E402

SR = config.TARGET_SR


def test_framing_jumlah_frame():
    y = np.zeros(5 * SR)
    frames, starts = preprocessing.frame_signal(y, SR, 1.0, 0.5)
    assert frames.shape == (9, SR)            # floor((80000-16000)/8000)+1 = 9
    assert np.isclose(starts[-1], 4.0)


def test_energi_dwt_kekal():
    """Wavelet ortogonal (db4) menjaga energi: sum E_j ~ sum x^2 (teorema Parseval)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=SR)
    E = features.dwt_energy(x, "db4", 5)
    assert abs(E.sum() / np.sum(x ** 2) - 1) < 0.02


def test_nada_masuk_pita_yang_benar():
    """Sinus 3 kHz harus dominan di D2 (2-4 kHz) untuk fs 16 kHz."""
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 3000 * t)
    E = features.dwt_energy(x, "db4", 5)
    names = features.band_names(5)
    assert names[int(np.argmax(E))] == "D2"


def test_kurtosis_impuls_vs_derau():
    rng = np.random.default_rng(1)
    derau = rng.normal(size=SR)
    impuls = np.zeros(SR); impuls[::1600] = 1.0
    assert abs(features.kurtosis_excess(derau)) < 0.2
    assert features.kurtosis_excess(impuls) > 10


def test_kejadian_aliran():
    pred = np.array([0, 1, 1, 1, 1, 1, 0, 1, 0], bool)
    starts = np.arange(9) * 0.5
    ev = inference.find_events(pred, starts, 1.0, min_event=2.0)
    assert len(ev) == 1 and ev[0]["mulai_s"] == 0.5 and ev[0]["selesai_s"] == 3.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
