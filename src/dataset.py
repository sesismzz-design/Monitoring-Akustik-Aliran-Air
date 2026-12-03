"""
dataset.py
==========
Menyiapkan data latih/uji dari:
  1. Subset ESC-50 (kelas ALIRAN vs BUKAN ALIRAN, lihat config.py)
  2. Rekaman sendiri (opsional) di data/rekaman_sendiri/aliran/*.wav dan .../bukan/*.wav

Setiap klip dipotong menjadi frame, frame hening dibuang, lalu diekstrak fiturnya.
Label diwariskan dari klip ke semua frame-nya. Kolom 'fold' dipakai untuk validasi
silang sehingga frame dari klip yang sama tidak pernah tersebar ke latih & uji
(mencegah data leakage).
"""
from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src import audio_io, features, preprocessing


def esc50_available() -> bool:
    return config.ESC50_META.exists() and config.ESC50_AUDIO.exists()


def esc50_subset() -> pd.DataFrame:
    """Daftar klip ESC-50 yang dipakai beserta label biner."""
    meta = pd.read_csv(config.ESC50_META)
    sub = meta[meta["category"].isin(config.KELAS_ALIRAN + config.KELAS_BUKAN)].copy()
    sub["label"] = sub["category"].isin(config.KELAS_ALIRAN).astype(int)
    sub["path"] = sub["filename"].apply(lambda f: str(config.ESC50_AUDIO / f))
    sub["sumber"] = "ESC-50"
    return sub[["filename", "path", "category", "label", "fold", "sumber"]].reset_index(drop=True)


def own_recordings() -> pd.DataFrame:
    """Rekaman sendiri. Fold ditentukan dari hash nama file (stabil, 1..5)."""
    rows = []
    for label, sub in [(1, "aliran"), (0, "bukan")]:
        for p in sorted((config.OWN_REC_DIR / sub).glob("*.wav")):
            fold = zlib.crc32(p.stem.encode()) % 5 + 1
            rows.append({"filename": p.name, "path": str(p), "category": f"rekaman_{sub}",
                         "label": label, "fold": fold, "sumber": "Rekaman sendiri"})
    return pd.DataFrame(rows, columns=["filename", "path", "category", "label", "fold", "sumber"])


def all_items(include_own: bool = True) -> pd.DataFrame:
    parts = []
    if esc50_available():
        parts.append(esc50_subset())
    if include_own:
        own = own_recordings()
        if len(own):
            parts.append(own)
    if not parts:
        return pd.DataFrame(columns=["filename", "path", "category", "label", "fold", "sumber"])
    return pd.concat(parts, ignore_index=True)


@lru_cache(maxsize=None)
def load_resampled(path: str) -> np.ndarray:
    """Baca -> mono -> resample 16 kHz -> hapus DC. Hasil di-cache di memori."""
    y, info = audio_io.load_audio(path)
    y = audio_io.to_target_sr(y, info.sr)
    return preprocessing.preprocess(y)


def build_feature_table(items: pd.DataFrame, method: str = "dwt",
                        wavelet: str = config.WAVELET, level: int = config.DWT_LEVEL,
                        rms_threshold: float = config.RMS_SILENCE,
                        progress=None, feature_set: str = config.FEATURE_SET) -> pd.DataFrame:
    """Tabel fitur per frame untuk semua klip.

    progress: callback opsional progress(i, n) untuk progress bar dashboard.
    """
    tables = []
    n = len(items)
    for i, r in enumerate(items.itertuples(index=False)):
        y = load_resampled(r.path)
        frames, starts = preprocessing.frame_signal(y, config.TARGET_SR)
        keep = ~preprocessing.silence_mask(frames, rms_threshold)
        if keep.any():
            F = features.extract(frames[keep], config.TARGET_SR, method, wavelet, level, feature_set)
            F["label"] = r.label
            F["fold"] = r.fold
            F["file"] = r.filename
            F["kategori"] = r.category
            F["sumber"] = r.sumber
            F["t_mulai"] = starts[keep]
            tables.append(F)
        if progress:
            progress(i + 1, n)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def cached_feature_table(method="dwt", wavelet=config.WAVELET, level=config.DWT_LEVEL,
                         rms_threshold=config.RMS_SILENCE, include_own=True,
                         progress=None, refresh=False, feature_set=config.FEATURE_SET) -> pd.DataFrame:
    """Sama seperti build_feature_table, tetapi hasil disimpan ke results/cache/ (pickle)."""
    items = all_items(include_own)
    tag = f"{method}_{feature_set}_{wavelet}_L{level}_rms{rms_threshold}_n{len(items)}"
    cache_dir = config.RESULTS_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"fitur_{tag}.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    df = build_feature_table(items, method, wavelet, level, rms_threshold, progress, feature_set)
    df.to_pickle(path)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(("E_", "CV_")) or c in ("entropi", "kurtosis", "zcr")]


# ---------------------------------------------------------------------------
# Mode web: tabel fitur tersimpan (tanpa audio ESC-50)
# ---------------------------------------------------------------------------
WEB_DIR = config.DATA_DIR / "fitur_web"
WEB_FEATURES = WEB_DIR / "fitur_dwt_coif3_L6_lengkap.csv.gz"
WEB_ITEMS = WEB_DIR / "daftar_klip.csv"


def web_features_available() -> bool:
    return WEB_FEATURES.exists() and WEB_ITEMS.exists()


def web_item_list() -> pd.DataFrame:
    """Daftar klip (tanpa audio) untuk ringkasan data latih di versi web."""
    return pd.read_csv(WEB_ITEMS)


def web_feature_table(feature_set: str = "lengkap") -> pd.DataFrame:
    """Tabel fitur hasil ekstraksi lokal (DWT coif3 level 6). 'dasar' = tanpa CV energi pita dan ZCR."""
    df = pd.read_csv(WEB_FEATURES, float_precision="round_trip")
    if feature_set == "dasar":
        df = df.drop(columns=[c for c in df.columns if c.startswith("CV_") or c == "zcr"])
    return df


# ---------------------------------------------------------------------------
# Mode web: klip contoh ESC-50 (subset kecil yang ikut di repo)
# ---------------------------------------------------------------------------
WEB_CLIPS_DIR = config.DATA_DIR / "klip_web"
WEB_CLIPS_META = WEB_CLIPS_DIR / "meta.csv"
WEB_CLIPS_AUDIO = WEB_CLIPS_DIR / "audio"


def web_clips_available() -> bool:
    return WEB_CLIPS_META.exists() and WEB_CLIPS_AUDIO.exists()


def clip_library():
    """(tabel meta, folder audio, apakah_versi_web) untuk pilihan 'Klip dari dataset ESC-50'.
    Memakai ESC-50 penuh bila ada; bila tidak, subset kecil di data/klip_web; bila tidak ada keduanya, None."""
    if esc50_available():
        return pd.read_csv(config.ESC50_META), config.ESC50_AUDIO, False
    if web_clips_available():
        return pd.read_csv(WEB_CLIPS_META), WEB_CLIPS_AUDIO, True
    return None
