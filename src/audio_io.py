"""
audio_io.py
===========
Tahap 1-2 alur sistem: **Pilih/unggah audio -> validasi format & sampling**.

Fungsi utama:
- load_audio()     : membaca file WAV (path atau bytes hasil upload)
- validate_audio() : memeriksa format, kanal, sampling rate, durasi, clipping
- to_target_sr()   : resampling ke TARGET_SR (16 kHz) dengan filter polifase
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import config


@dataclass
class AudioInfo:
    """Metadata audio yang dibaca dari header file."""
    nama: str
    format: str
    subtype: str          # mis. PCM_16 = 16 bit
    sr: int               # sampling rate asli (Hz)
    channels: int
    n_samples: int
    durasi: float         # detik
    extra: dict = field(default_factory=dict)


def load_audio(source, nama: str | None = None) -> tuple[np.ndarray, AudioInfo]:
    """Membaca audio dari path atau bytes. Hasil: sinyal float32 mono [-1, 1] + info.

    Jika audio stereo, kanal dirata-rata menjadi mono:  x[n] = (L[n] + R[n]) / 2
    """
    if isinstance(source, (bytes, bytearray)):
        buf = io.BytesIO(source)
        nama = nama or "upload.wav"
    elif hasattr(source, "read"):              # objek UploadedFile Streamlit
        buf = io.BytesIO(source.read())
        nama = nama or getattr(source, "name", "upload.wav")
    else:
        buf = str(source)
        nama = nama or Path(source).name

    meta = sf.info(buf)
    if hasattr(buf, "seek"):
        buf.seek(0)
    data, sr = sf.read(buf, dtype="float32", always_2d=True)   # shape (N, kanal)
    y = data.mean(axis=1)                                      # -> mono

    info = AudioInfo(
        nama=nama, format=meta.format, subtype=meta.subtype, sr=int(sr),
        channels=int(meta.channels), n_samples=len(y), durasi=len(y) / sr,
    )
    return y.astype(np.float32), info


def to_target_sr(y: np.ndarray, sr: int, target: int = config.TARGET_SR) -> np.ndarray:
    """Resampling rasional dengan filter anti-aliasing (scipy.signal.resample_poly).

    Contoh 44100 -> 16000 : faktor = 160/441 (up=160, down=441).
    resample_poly otomatis memasang filter low-pass FIR sebelum decimasi,
    sehingga frekuensi > Nyquist baru (8 kHz) diredam -> mencegah aliasing.
    """
    if sr == target:
        return y.astype(np.float32)
    g = gcd(int(sr), int(target))
    up, down = target // g, sr // g
    return resample_poly(y, up, down).astype(np.float32)


def validate_audio(y: np.ndarray, info: AudioInfo) -> list[dict]:
    """Daftar hasil pemeriksaan. Setiap item: {cek, nilai, status, keterangan}.

    status: 'OK', 'PERINGATAN', atau 'GAGAL'. Jika ada GAGAL, audio tidak diproses.
    """
    hasil = []

    def add(cek, nilai, status, ket):
        hasil.append({"Pemeriksaan": cek, "Nilai": nilai, "Status": status, "Keterangan": ket})

    # 1. Format file
    if info.format.upper() == "WAV":
        add("Format file", info.format, "OK", "File WAV sesuai ketentuan proyek")
    else:
        add("Format file", info.format, "PERINGATAN",
            "Bukan WAV; tetap dibaca, tetapi ketentuan proyek meminta WAV")

    # 2. Resolusi (bit depth)
    add("Resolusi sampel", info.subtype, "OK",
        "PCM_16 = 16 bit -> 65.536 level kuantisasi ADC" if "16" in info.subtype
        else "Resolusi terbaca; akan dikonversi ke float32")

    # 3. Kanal
    if info.channels == 1:
        add("Jumlah kanal", "1 (mono)", "OK", "Siap diproses")
    else:
        add("Jumlah kanal", f"{info.channels}", "PERINGATAN",
            "Bukan mono; kanal dirata-rata menjadi mono")

    # 4. Sampling rate
    if info.sr < config.MIN_SR:
        add("Sampling rate", f"{info.sr} Hz", "GAGAL",
            f"Minimal {config.MIN_SR} Hz (Nyquist {config.MIN_SR // 2} Hz)")
    elif info.sr == config.TARGET_SR:
        add("Sampling rate", f"{info.sr} Hz", "OK", "Sudah sama dengan target 16 kHz")
    else:
        add("Sampling rate", f"{info.sr} Hz", "PERINGATAN",
            f"Akan di-resample ke {config.TARGET_SR} Hz (Nyquist {config.TARGET_SR // 2} Hz)")

    # 5. Durasi
    if info.durasi < config.MIN_DURATION:
        add("Durasi", f"{info.durasi:.2f} s", "GAGAL",
            f"Minimal {config.MIN_DURATION:.0f} s (1 frame)")
    elif info.durasi > config.MAX_DURATION:
        add("Durasi", f"{info.durasi:.1f} s", "GAGAL",
            f"Maksimal {config.MAX_DURATION:.0f} s agar dashboard tetap ringan")
    else:
        add("Durasi", f"{info.durasi:.2f} s", "OK",
            f"{info.n_samples:,} sampel".replace(",", "."))

    # 6. Clipping (sampel menyentuh batas ADC)
    clip = float(np.mean(np.abs(y) >= 0.999)) * 100
    add("Clipping", f"{clip:.3f} %", "OK" if clip < 0.1 else "PERINGATAN",
        "Tidak ada saturasi" if clip < 0.1 else "Ada saturasi ADC; gain mikrofon terlalu besar")

    # 7. Sinyal kosong / hening
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    if rms < 1e-4:
        add("Level sinyal (RMS)", f"{rms:.5f}", "GAGAL", "Sinyal hampir nol / file hening")
    else:
        add("Level sinyal (RMS)", f"{rms:.4f}", "OK", "Ada sinyal")

    # 8. DC offset
    dc = float(np.mean(y)) if len(y) else 0.0
    add("DC offset", f"{dc:+.4f}", "OK" if abs(dc) < 0.02 else "PERINGATAN",
        "Normal" if abs(dc) < 0.02 else "Ada DC offset; akan dihapus saat preprocessing")
    return hasil


def is_valid(hasil: list[dict]) -> bool:
    """True jika tidak ada pemeriksaan yang GAGAL."""
    return all(h["Status"] != "GAGAL" for h in hasil)
