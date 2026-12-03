"""Tahap 1-2: pilih/unggah audio dan validasi format & sampling."""
import pandas as pd
import streamlit as st

import config
from src import audio_io, dataset, plots, ui

st.title("📥 Unggah & Validasi Audio")
ui.stepper(["1", "2"])

sumber_opsi = ["Unggah file WAV", "Contoh audio bawaan"]
PUSTAKA = dataset.clip_library()
if PUSTAKA is not None:
    sumber_opsi.append("Klip dari dataset ESC-50")
sumber = st.radio("Sumber audio", sumber_opsi, horizontal=True)

raw, nama, label_asli = None, None, ""
if sumber == "Unggah file WAV":
    up = st.file_uploader("Pilih file WAV (mono/stereo, ≥ 8 kHz, 1 s – 10 menit)", type=["wav"])
    if up is not None:
        raw, nama = up.getvalue(), up.name
    label_asli = st.selectbox("Label sebenarnya (opsional, untuk evaluasi di histori)",
                              ["", "ALIRAN", "BUKAN ALIRAN"])
elif sumber == "Contoh audio bawaan":
    files = sorted(config.SAMPLE_DIR.glob("*.wav"))
    if not files:
        st.warning("Folder data/contoh_audio kosong.")
    else:
        f = st.selectbox("Pilih contoh", files, format_func=lambda p: p.name)
        raw, nama = f.read_bytes(), f.name
        if "pouring" in f.name or "toilet" in f.name:
            label_asli = "ALIRAN"
        elif "skenario" not in f.name:
            label_asli = "BUKAN ALIRAN"
        st.caption("Contoh diambil dari ESC-50 (CC BY-NC). Lihat data/contoh_audio/KETERANGAN.txt.")
else:
    meta, audio_dir, versi_web = PUSTAKA
    if versi_web:
        st.caption("Versi web memuat 50 klip contoh ESC-50 (1 klip per fold untuk tiap kelas); "
                   "kumpulan lengkap 2.000 klip ada di versi lokal. Klip ini ikut dipakai saat melatih model, "
                   "jadi hanya untuk peragaan.")
    c1, c2, c3 = st.columns([2, 1, 3])
    kats = sorted(meta["category"].unique())
    kat = c1.selectbox("Kategori", kats, index=kats.index("pouring_water") if "pouring_water" in kats else 0)
    fold = c2.selectbox("Fold", [1, 2, 3, 4, 5], index=4)
    pilihan = meta[(meta["category"] == kat) & (meta["fold"] == fold)]["filename"].tolist()
    f = c3.selectbox("File", pilihan)
    raw, nama = (audio_dir / f).read_bytes(), f
    label_asli = ("ALIRAN" if kat in config.KELAS_ALIRAN else
                  "BUKAN ALIRAN" if kat in config.KELAS_BUKAN else f"(di luar subset: {kat})")

if raw is None:
    st.stop()

try:
    y, info = audio_io.load_audio(raw, nama)
except Exception as e:  # file rusak / bukan audio
    st.error(f"File tidak dapat dibaca sebagai audio: {e}")
    st.stop()

checks = audio_io.validate_audio(y, info)
valid = audio_io.is_valid(checks)

st.audio(raw, format="audio/wav")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sampling rate", f"{info.sr:,} Hz".replace(",", "."))
c2.metric("Durasi", f"{info.durasi:.2f} s")
c3.metric("Kanal", info.channels)
c4.metric("Jumlah sampel", f"{info.n_samples:,}".replace(",", "."))

st.subheader("Hasil validasi")
df = pd.DataFrame(checks)


def warna(v):
    return {"OK": "background-color:#16a34a33", "PERINGATAN": "background-color:#eab30833",
            "GAGAL": "background-color:#dc262633"}.get(v, "")


st.dataframe(df.style.map(warna, subset=["Status"]), hide_index=True, width="stretch")

if valid:
    st.success("Audio lolos validasi dan siap diproses.")
else:
    st.error("Audio tidak lolos validasi (lihat baris GAGAL).")

with st.expander("Mengapa sampling rate penting? (teorema Nyquist)"):
    st.markdown(
        r"""
Sinyal analog diubah menjadi deretan angka oleh ADC dengan laju $f_s$ sampel/detik.
Frekuensi tertinggi yang dapat direpresentasikan tanpa *aliasing* adalah frekuensi Nyquist
$$f_N = \frac{f_s}{2}.$$
Sistem ini menyeragamkan semua audio ke $f_s = 16\,\text{kHz}$ → $f_N = 8\,\text{kHz}$, cukup untuk
desis aliran air (energi utamanya di bawah ~4 kHz). Resampling memakai filter polifase
(`scipy.signal.resample_poly`) yang sudah berisi filter anti-aliasing.
""")

ui.show(plots.waveform(y, info.sr, f"Waveform asli – {nama} ({info.sr} Hz)"))

st.session_state["audio"] = {"y": y, "sr": info.sr, "info": info, "raw": raw, "valid": valid,
                             "checks": checks, "label_asli": label_asli}
st.session_state.pop("hasil", None)
if valid:
    st.page_link("halaman/2_preprocessing.py", label="Lanjut ke Preprocessing & Segmentasi →", icon="✂️")
