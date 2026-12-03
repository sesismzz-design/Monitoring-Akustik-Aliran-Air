"""
inference.py
============
Tahap 6 alur sistem: **prediksi** + **indikator aliran akustik**.

Langkah:
 1. Resample ke 16 kHz, hapus DC, framing (1 s, hop 0,5 s)
 2. Frame hening -> langsung dianggap TIDAK ADA ALIRAN (probabilitas 0)
 3. Fitur DWT -> model -> probabilitas ALIRAN per frame
 4. Smoothing temporal: rata-rata bergerak probabilitas pada W frame
    p_halus[i] = (1/W) * sum_{j=i-W/2}^{i+W/2} p[j]
    (setara voting lunak antar frame bertetangga; aliran nyata berlangsung berdetik-detik)
 5. Ambang -> label per frame; frame ALIRAN berurutan digabung menjadi "kejadian aliran"
 6. Ringkasan: total durasi aliran, jumlah kejadian, status indikator, estimasi volume
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src import audio_io, features, preprocessing


def moving_average(p: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(p) < 2:
        return p.copy()
    k = np.ones(w) / w
    pad = w // 2
    pp = np.pad(p, (pad, w - 1 - pad), mode="edge")
    return np.convolve(pp, k, mode="valid")


def fmt_durasi(detik: float) -> str:
    """23.0 -> '23 detik'; 260 -> '4 menit 20 detik'; 120 -> '2 menit'."""
    m, s = divmod(int(round(detik)), 60)
    if m == 0:
        return f"{s} detik"
    return f"{m} menit" if s == 0 else f"{m} menit {s} detik"


def fmt_waktu(detik: float) -> str:
    """Posisi waktu dalam rekaman: 75.4 -> '01:15'."""
    m, s = divmod(int(detik), 60)
    return f"{m:02d}:{s:02d}"


def find_events(pred: np.ndarray, starts: np.ndarray, frame_sec: float,
                min_event: float = config.MIN_EVENT_SEC) -> list[dict]:
    """Gabungkan frame ALIRAN berurutan menjadi kejadian [mulai, selesai]."""
    events, i, n = [], 0, len(pred)
    while i < n:
        if pred[i]:
            j = i
            while j + 1 < n and pred[j + 1]:
                j += 1
            t0, t1 = float(starts[i]), float(starts[j] + frame_sec)
            if t1 - t0 >= min_event:
                events.append({"mulai_s": round(t0, 2), "selesai_s": round(t1, 2),
                               "durasi_s": round(t1 - t0, 2)})
            i = j + 1
        else:
            i += 1
    return events


def analyze(y: np.ndarray, sr: int, bundle: dict,
            threshold: float = config.PROB_THRESHOLD,
            smooth_window: int = config.SMOOTH_WINDOW,
            min_event: float = config.MIN_EVENT_SEC,
            debit_lpm: float = config.DEFAULT_DEBIT_LPM) -> dict:
    """Analisis lengkap satu rekaman. Mengembalikan dict berisi tabel per frame & ringkasan."""
    tsr = bundle.get("sr", config.TARGET_SR)
    y16 = preprocessing.preprocess(audio_io.to_target_sr(y, sr, tsr))
    frames, starts = preprocessing.frame_signal(y16, tsr, bundle["frame_sec"], bundle["hop_sec"])
    rms = preprocessing.frame_rms(frames)
    silent = rms < bundle["rms_threshold"]

    F = features.extract(frames, tsr, bundle["method"], bundle["wavelet"], bundle["level"],
                         bundle.get("feature_set", "dasar"))
    proba = np.zeros(len(frames))
    if (~silent).any():
        from src.modeling import predict_proba_pos
        proba[~silent] = predict_proba_pos(bundle["model"], F.loc[~silent, bundle["feature_cols"]].values)

    p_smooth = moving_average(proba, smooth_window)
    pred = p_smooth >= threshold
    events = find_events(pred, starts, bundle["frame_sec"], min_event)

    durasi_total = len(y16) / tsr
    durasi_aliran = float(sum(e["durasi_s"] for e in events))
    terpanjang = max((e["durasi_s"] for e in events), default=0.0)

    if not events:
        status, warna = "TIDAK ADA ALIRAN", "hijau"
        pesan = "Tidak terdeteksi suara aliran air yang berkelanjutan."
    elif terpanjang >= config.CONTINUOUS_ALERT_SEC:
        status, warna = "ALIRAN TERUS-MENERUS", "merah"
        pesan = (f"Aliran tanpa henti selama {terpanjang:.0f} s. Periksa kemungkinan keran "
                 "lupa ditutup atau kebocoran.")
    else:
        status, warna = "ALIRAN TERDETEKSI", "biru"
        pesan = f"Air mengalir {len(events)} kali, total {fmt_durasi(durasi_aliran)}."

    tabel = pd.DataFrame({
        "frame": np.arange(len(frames)),
        "t_mulai_s": starts.round(2),
        "t_selesai_s": (starts + bundle["frame_sec"]).round(2),
        "rms": rms.round(5),
        "hening": silent,
        "prob_aliran": proba.round(3),
        "prob_halus": p_smooth.round(3),
        "prediksi": np.where(pred, config.LABEL_NAMES[1], config.LABEL_NAMES[0]),
    })
    tabel = pd.concat([tabel, F.round(5)], axis=1)

    ringkasan = {
        "status": status, "warna": warna, "pesan": pesan,
        "durasi_rekaman_s": round(durasi_total, 2),
        "durasi_aliran_s": round(durasi_aliran, 2),
        "durasi_aliran_teks": fmt_durasi(durasi_aliran),
        "persen_aliran": round(100 * durasi_aliran / durasi_total, 1) if durasi_total else 0.0,
        "jumlah_kejadian": len(events),
        "kejadian_terpanjang_s": round(terpanjang, 2),
        "keyakinan_rata2": round(float(proba[pred].mean()) if pred.any() else float(1 - proba.mean()), 3),
        "frame_total": int(len(frames)),
        "frame_hening": int(silent.sum()),
        "frame_aliran": int(pred.sum()),
        "debit_asumsi_lpm": debit_lpm,
        "estimasi_volume_l": round(durasi_aliran / 60 * debit_lpm, 2),
    }
    return {"y16": y16, "sr": tsr, "tabel": tabel, "events": events, "ringkasan": ringkasan,
            "starts": starts, "proba": proba, "p_smooth": p_smooth, "pred": pred, "silent": silent}
