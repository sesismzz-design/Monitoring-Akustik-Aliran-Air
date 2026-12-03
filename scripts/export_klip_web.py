"""
Salin subset kecil klip ESC-50 untuk versi web: 1 klip per fold untuk tiap kelas yang dipakai
(10 kelas x 5 fold = 50 klip, sekitar 22 MB). Dipakai oleh pilihan "Klip dari dataset ESC-50"
di halaman Unggah & Validasi pada Streamlit Cloud.

Cara pakai (di laptop, setelah ESC-50 diunduh):   python scripts/export_klip_web.py
Hasil: data/klip_web/meta.csv  dan  data/klip_web/audio/*.wav  -> commit ke GitHub.
"""
import shutil

import pandas as pd

import _path  # noqa: F401
import config

OUT = config.DATA_DIR / "klip_web"


def main():
    if not (config.ESC50_META.exists() and config.ESC50_AUDIO.exists()):
        raise SystemExit("ESC-50 belum ada. Jalankan dulu: python scripts/download_esc50.py")
    meta = pd.read_csv(config.ESC50_META)
    meta = meta[meta["category"].isin(config.KELAS_ALIRAN + config.KELAS_BUKAN)]
    pilih = (meta.sort_values("filename").groupby(["category", "fold"], as_index=False).first())
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    for f in pilih["filename"]:
        shutil.copy2(config.ESC50_AUDIO / f, OUT / "audio" / f)
    pilih[["filename", "category", "fold"]].to_csv(OUT / "meta.csv", index=False)
    mb = sum(p.stat().st_size for p in (OUT / "audio").glob("*.wav")) / 1e6
    print(f"Selesai: {len(pilih)} klip, {mb:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
