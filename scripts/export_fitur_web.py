"""
Ekspor tabel fitur kecil untuk versi web (Streamlit Cloud), yang tidak membawa audio ESC-50 (~600 MB).

Cara pakai (di laptop, setelah ESC-50 diunduh):   python scripts/export_fitur_web.py
Hasil: data/fitur_web/fitur_dwt_coif3_L6_lengkap.csv.gz  dan  data/fitur_web/daftar_klip.csv
Lalu commit kedua file itu ke GitHub.
"""
import _path  # noqa: F401
import config
from src import dataset


def main():
    if not dataset.esc50_available():
        raise SystemExit("ESC-50 belum ada. Jalankan dulu: python scripts/download_esc50.py")
    items = dataset.esc50_subset()          # 400 klip ESC-50 saja (tanpa rekaman sendiri)
    print(f"Mengekstrak fitur {len(items)} klip (DWT coif3 level 6, fitur lengkap) ...")
    df = dataset.build_feature_table(items, "dwt", "coif3", 6, config.RMS_SILENCE, feature_set="lengkap",
                                     progress=lambda i, n: print(f"\r  klip {i}/{n}", end=""))
    print()
    dataset.WEB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset.WEB_FEATURES, index=False, compression="gzip")
    items[["filename", "category", "label", "fold", "sumber"]].to_csv(dataset.WEB_ITEMS, index=False)
    print(f"Selesai: {len(df)} frame dari {df['file'].nunique()} klip -> {dataset.WEB_FEATURES}")
    print(f"Ukuran: {dataset.WEB_FEATURES.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
