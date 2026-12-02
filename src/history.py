"""
history.py
==========
Histori pengujian: setiap kali sebuah rekaman dianalisis, ringkasannya disimpan
ke results/histori_pengujian.csv agar bisa ditampilkan & diekspor di dashboard.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

import config

KOLOM = ["waktu", "file", "durasi_rekaman_s", "status", "durasi_aliran_s", "persen_aliran",
         "jumlah_kejadian", "keyakinan_rata2", "estimasi_volume_l", "model", "wavelet", "level",
         "ambang", "smoothing", "label_asli"]


def load() -> pd.DataFrame:
    if config.HISTORY_FILE.exists():
        return pd.read_csv(config.HISTORY_FILE)
    return pd.DataFrame(columns=KOLOM)


def append(file: str, ringkasan: dict, bundle: dict, ambang: float, smoothing: int,
           label_asli: str = "") -> pd.DataFrame:
    row = {
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file": file,
        "durasi_rekaman_s": ringkasan["durasi_rekaman_s"],
        "status": ringkasan["status"],
        "durasi_aliran_s": ringkasan["durasi_aliran_s"],
        "persen_aliran": ringkasan["persen_aliran"],
        "jumlah_kejadian": ringkasan["jumlah_kejadian"],
        "keyakinan_rata2": ringkasan["keyakinan_rata2"],
        "estimasi_volume_l": ringkasan["estimasi_volume_l"],
        "model": bundle["model_name"],
        "wavelet": bundle["wavelet"],
        "level": bundle["level"],
        "ambang": ambang,
        "smoothing": smoothing,
        "label_asli": label_asli,
    }
    df = pd.concat([load(), pd.DataFrame([row])], ignore_index=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.HISTORY_FILE, index=False)
    return df


def clear():
    if config.HISTORY_FILE.exists():
        config.HISTORY_FILE.unlink()
