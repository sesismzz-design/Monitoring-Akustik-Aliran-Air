"""
Melatih model akhir dari baris perintah (tanpa dashboard).

Contoh:
    python scripts/train_model.py
    python scripts/train_model.py --wavelet sym5 --level 6 --model "Random Forest" --trees 300
"""
import argparse

import _path  # noqa: F401
import config
from src import dataset, modeling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wavelet", default=config.WAVELET, choices=config.WAVELET_CHOICES)
    ap.add_argument("--level", type=int, default=config.DWT_LEVEL)
    ap.add_argument("--model", default="Random Forest", choices=modeling.MODEL_CHOICES)
    ap.add_argument("--trees", type=int, default=config.RF_N_ESTIMATORS)
    args = ap.parse_args()

    if not dataset.esc50_available():
        raise SystemExit("ESC-50 belum ada. Jalankan dulu: python scripts/download_esc50.py")

    print("1) Ekstraksi fitur ...")
    df = dataset.cached_feature_table("dwt", args.wavelet, args.level,
                                      progress=lambda i, n: print(f"   klip {i}/{n}") if i % 100 == 0 or i == n else None)
    print(f"\n   {len(df)} frame, {df['file'].nunique()} klip, ALIRAN={int(df.label.sum())}")

    print("2) Validasi silang 5-fold ...")
    cv = modeling.cross_validate(df, args.model, args.trees)
    print(cv["per_fold"].round(3).to_string(index=False))
    print("   rata-rata:", {k: round(v, 3) for k, v in cv["mean"].items()})
    print("   confusion matrix [[TN FP] [FN TP]]:\n", cv["confusion"])

    print("3) Latih model akhir pada seluruh data & simpan ...")
    bundle = modeling.train_final(df, args.model, args.trees, None, "dwt",
                                  args.wavelet, args.level, config.RMS_SILENCE, cv)
    modeling.save_bundle(bundle)
    print("   tersimpan:", config.DEFAULT_MODEL)


if __name__ == "__main__":
    main()
