"""
modeling.py
===========
Tahap 5 alur sistem: **latih / uji model**.

- make_model()        : Random Forest (utama), Decision Tree & SVM (pembanding)
- cross_validate()    : validasi silang 5-fold berbasis fold ESC-50 (anti leakage)
- train_final()       : latih model akhir pada seluruh data, simpan sebagai bundle
- run_grid()          : eksperimen wavelet x level
- compare_models()    : eksperimen RF vs Decision Tree vs SVM
- compare_methods()   : eksperimen DWT vs FFT (baseline)
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src import dataset

MODEL_CHOICES = ["Random Forest", "Decision Tree", "SVM (RBF)"]


def make_model(name: str = "Random Forest", n_estimators: int = config.RF_N_ESTIMATORS,
               max_depth=config.RF_MAX_DEPTH):
    """Membuat model. class_weight='balanced' mengompensasi data tak seimbang."""
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                      class_weight="balanced", random_state=config.RANDOM_STATE,
                                      n_jobs=-1)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=max_depth, class_weight="balanced",
                                      random_state=config.RANDOM_STATE)
    if name == "SVM (RBF)":
        # SVM butuh fitur yang diskalakan (StandardScaler). Skor SVM diubah menjadi
        # "probabilitas" dengan fungsi sigmoid di predict_proba_pos().
        return make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", class_weight="balanced", random_state=config.RANDOM_STATE))
    raise ValueError(f"Model tidak dikenal: {name}")


def predict_proba_pos(model, X) -> np.ndarray:
    """Probabilitas kelas ALIRAN. Untuk model tanpa predict_proba (SVM), skor jarak ke
    hyperplane d diubah dengan sigmoid: p = 1 / (1 + e^(-d)), sehingga d = 0 -> p = 0,5."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def _metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def _smooth_per_file(df_te: pd.DataFrame, proba: np.ndarray, w: int) -> np.ndarray:
    """Rata-rata bergerak probabilitas di dalam tiap klip (urut waktu)."""
    from src.inference import moving_average
    out = np.empty_like(proba)
    tmp = df_te[["file", "t_mulai"]].copy()
    tmp["p"] = proba
    tmp["pos"] = np.arange(len(tmp))
    for _, g in tmp.sort_values(["file", "t_mulai"]).groupby("file", sort=False):
        out[g["pos"].values] = moving_average(g["p"].values, w)
    return out


def cross_validate(df: pd.DataFrame, model_name="Random Forest", n_estimators=config.RF_N_ESTIMATORS,
                   max_depth=config.RF_MAX_DEPTH, progress=None,
                   smooth_window: int = config.SMOOTH_WINDOW, threshold: float = config.PROB_THRESHOLD) -> dict:
    """Validasi silang per fold. Fold k menjadi data uji, sisanya data latih.

    Metrik precision/recall/F1 dihitung untuk kelas positif = ALIRAN (label 1).
    Selain per frame, dihitung juga:
      - per frame setelah smoothing temporal (rata-rata bergerak probabilitas)
      - per klip (rata-rata probabilitas semua frame dalam klip >= ambang)
    """
    cols = dataset.feature_columns(df)
    X, y = df[cols].values, df["label"].values
    folds = sorted(df["fold"].unique())
    per_fold, yt_all, yp_all, ys_all, clip_rows = [], [], [], [], []
    for i, k in enumerate(folds):
        te = df["fold"].values == k
        model = make_model(model_name, n_estimators, max_depth)
        model.fit(X[~te], y[~te])
        proba = predict_proba_pos(model, X[te])
        pred = (proba >= threshold).astype(int)
        df_te = df.loc[te]
        pred_s = (_smooth_per_file(df_te, proba, smooth_window) >= threshold).astype(int)
        m = _metrics(y[te], pred)
        m["f1_smoothing"] = f1_score(y[te], pred_s, zero_division=0)
        clip = pd.DataFrame({"file": df_te["file"].values, "y": y[te], "p": proba}).groupby("file").agg(
            y=("y", "first"), p=("p", "mean"))
        m["f1_klip"] = f1_score(clip["y"], (clip["p"] >= threshold).astype(int), zero_division=0)
        m["fold"] = int(k)
        m["n_uji"] = int(te.sum())
        per_fold.append(m)
        yt_all.append(y[te]); yp_all.append(pred); ys_all.append(pred_s)
        clip_rows.append(clip)
        if progress:
            progress(i + 1, len(folds))
    metr = ["accuracy", "precision", "recall", "f1", "f1_smoothing", "f1_klip"]
    per_fold = pd.DataFrame(per_fold)[["fold", "n_uji"] + metr]
    yt, yp, ys = np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(ys_all)
    clips = pd.concat(clip_rows)
    return {
        "per_fold": per_fold,
        "mean": per_fold[metr].mean().to_dict(),
        "std": per_fold[metr].std().to_dict(),
        "confusion": confusion_matrix(yt, yp, labels=[0, 1]),
        "confusion_smoothing": confusion_matrix(yt, ys, labels=[0, 1]),
        "confusion_klip": confusion_matrix(clips["y"], (clips["p"] >= threshold).astype(int), labels=[0, 1]),
        "baseline_selalu_bukan": float(np.mean(yt == 0)),
    }


def train_final(df: pd.DataFrame, model_name="Random Forest", n_estimators=config.RF_N_ESTIMATORS,
                max_depth=config.RF_MAX_DEPTH, method="dwt", wavelet=config.WAVELET,
                level=config.DWT_LEVEL, rms_threshold=config.RMS_SILENCE, cv_result=None,
                feature_set=config.FEATURE_SET) -> dict:
    """Melatih model pada seluruh data dan mengemasnya bersama parameter fitur."""
    cols = dataset.feature_columns(df)
    model = make_model(model_name, n_estimators, max_depth)
    t0 = time.time()
    model.fit(df[cols].values, df["label"].values)
    bundle = {
        "model": model,
        "model_name": model_name,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "feature_cols": cols,
        "method": method,
        "feature_set": feature_set,
        "wavelet": wavelet,
        "level": level,
        "rms_threshold": rms_threshold,
        "sr": config.TARGET_SR,
        "frame_sec": config.FRAME_SEC,
        "hop_sec": config.HOP_SEC,
        "n_frame_latih": int(len(df)),
        "n_klip_latih": int(df["file"].nunique()),
        "waktu_latih_s": round(time.time() - t0, 2),
        "dibuat": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "kelas_aliran": config.KELAS_ALIRAN,
        "kelas_bukan": config.KELAS_BUKAN,
    }
    if cv_result is not None:
        bundle["cv_mean"] = cv_result["mean"]
        bundle["cv_std"] = cv_result["std"]
        bundle["cv_confusion"] = cv_result["confusion"].tolist()
        bundle["cv_per_fold"] = cv_result["per_fold"].round(4).to_dict("records")
    return bundle


def feature_importance(bundle: dict) -> pd.Series | None:
    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=bundle["feature_cols"]).sort_values()
    return None


def save_bundle(bundle: dict, path=config.DEFAULT_MODEL):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    info = {k: v for k, v in bundle.items() if k != "model"}
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=str)


def load_bundle(path=config.DEFAULT_MODEL) -> dict | None:
    return joblib.load(path) if path.exists() else None


# --------------------------------------------------------------------------
# Eksperimen perbandingan (wajib rubrik)
# --------------------------------------------------------------------------
def run_grid(wavelets=config.WAVELET_CHOICES, levels=config.LEVEL_CHOICES,
             model_name="Random Forest", progress=None, feature_set=config.FEATURE_SET) -> pd.DataFrame:
    rows, total, i = [], len(wavelets) * len(levels), 0
    for w in wavelets:
        for L in levels:
            df = dataset.cached_feature_table("dwt", w, L, feature_set=feature_set)
            r = cross_validate(df, model_name)
            rows.append({"wavelet": w, "level": L, "n_fitur": len(dataset.feature_columns(df)),
                         "F1_mean": r["mean"]["f1"], "F1_std": r["std"]["f1"],
                         "F1_smoothing": r["mean"]["f1_smoothing"], "F1_klip": r["mean"]["f1_klip"],
                         "recall": r["mean"]["recall"], "precision": r["mean"]["precision"],
                         "accuracy": r["mean"]["accuracy"]})
            i += 1
            if progress:
                progress(i, total)
    return pd.DataFrame(rows)


def compare_models(df: pd.DataFrame, models=MODEL_CHOICES, progress=None) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(models):
        t0 = time.time()
        r = cross_validate(df, name)
        rows.append({"model": name, "F1_mean": r["mean"]["f1"], "F1_std": r["std"]["f1"],
                     "F1_smoothing": r["mean"]["f1_smoothing"], "F1_klip": r["mean"]["f1_klip"],
                     "recall": r["mean"]["recall"], "precision": r["mean"]["precision"],
                     "accuracy": r["mean"]["accuracy"], "waktu_s": round(time.time() - t0, 1)})
        if progress:
            progress(i + 1, len(models))
    return pd.DataFrame(rows)


def compare_methods(wavelet=config.WAVELET, level=config.DWT_LEVEL, model_name="Random Forest",
                    progress=None) -> pd.DataFrame:
    """Membandingkan metode fitur (DWT vs FFT) dan set fitur (dasar vs lengkap)."""
    rows = []
    combos = [("dwt", "dasar", f"DWT {wavelet} L{level} - dasar (energi relatif + entropi + kurtosis)"),
              ("dwt", "lengkap", f"DWT {wavelet} L{level} - lengkap (+ CV energi pita + ZCR)"),
              ("fft", "dasar", f"FFT {level + 1} pita - dasar"),
              ("fft", "lengkap", f"FFT {level + 1} pita - lengkap")]
    for i, (method, fs, label) in enumerate(combos):
        df = dataset.cached_feature_table(method, wavelet, level, feature_set=fs)
        r = cross_validate(df, model_name)
        rows.append({"metode_fitur": label, "F1_mean": r["mean"]["f1"], "F1_std": r["std"]["f1"],
                     "F1_smoothing": r["mean"]["f1_smoothing"], "F1_klip": r["mean"]["f1_klip"],
                     "recall": r["mean"]["recall"], "precision": r["mean"]["precision"],
                     "accuracy": r["mean"]["accuracy"]})
        if progress:
            progress(i + 1, len(combos))
    return pd.DataFrame(rows)
