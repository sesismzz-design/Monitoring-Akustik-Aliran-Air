"""
Menjalankan seluruh eksperimen perbandingan (wajib rubrik), menyimpan hasilnya ke
folder results/ (CSV + PNG), lalu melatih model akhir dengan konfigurasi terbaik.

    python scripts/run_experiments.py            (sekitar 5-10 menit)

Eksperimen:
  A) Wavelet (haar, db4, sym5, coif3) x level (3-6)  -> Random Forest, 5-fold CV
  B) Model: Random Forest vs Decision Tree vs SVM     -> pada konfigurasi terbaik A
  C) Fitur: DWT vs FFT, set dasar vs lengkap           -> pada konfigurasi terbaik A
  D) Sidik jari energi per kelas (grafik)
  E) Latih & simpan model akhir (models/model_aliran.joblib)
"""
import json

import matplotlib.pyplot as plt

import _path  # noqa: F401
import config
from src import dataset, modeling, plots


def prog(tag):
    return lambda i, n: print(f"   {tag}: {i}/{n}", flush=True)


def main():
    if not dataset.esc50_available():
        raise SystemExit("ESC-50 belum ada. Jalankan dulu: python scripts/download_esc50.py")
    out = config.RESULTS_DIR
    out.mkdir(exist_ok=True)

    print("A) Wavelet x level (Random Forest, 5-fold CV)")
    grid = modeling.run_grid(progress=prog("kombinasi"))
    grid.to_csv(out / "eksperimen_wavelet_level.csv", index=False)
    print(grid.round(3).to_string(index=False))
    fig = plots.grid_heatmap(grid); fig.savefig(out / "eksperimen_wavelet_level.png", dpi=130); plt.close(fig)
    best = grid.sort_values("F1_mean", ascending=False).iloc[0]
    w, L = str(best.wavelet), int(best.level)
    print(f"   terbaik: {w} level {L} (F1 {best.F1_mean:.3f})")

    print("B) Perbandingan model")
    df = dataset.cached_feature_table("dwt", w, L)
    models = modeling.compare_models(df, progress=prog("model"))
    models.to_csv(out / "eksperimen_model.csv", index=False)
    print(models.round(3).to_string(index=False))

    print("C) DWT vs FFT, dasar vs lengkap")
    methods = modeling.compare_methods(w, L, progress=prog("fitur"))
    methods.to_csv(out / "eksperimen_fitur.csv", index=False)
    print(methods.round(3).to_string(index=False))

    print("D) Sidik jari energi per kelas")
    fig = plots.class_fingerprint(df, L); fig.savefig(out / "sidik_jari_energi.png", dpi=130); plt.close(fig)

    print("E) Latih model akhir")
    cv = modeling.cross_validate(df)
    bundle = modeling.train_final(df, "Random Forest", wavelet=w, level=L, cv_result=cv)
    modeling.save_bundle(bundle)
    for name, cm in [("frame", cv["confusion"]), ("smoothing", cv["confusion_smoothing"]),
                     ("klip", cv["confusion_klip"])]:
        fig = plots.confusion(cm, f"Confusion matrix - {name}"); fig.savefig(out / f"confusion_{name}.png", dpi=130); plt.close(fig)
    imp = modeling.feature_importance(bundle)
    fig = plots.importance(imp); fig.savefig(out / "feature_importance.png", dpi=130); plt.close(fig)

    ringkas = {
        "terbaik": {"wavelet": w, "level": L},
        "cv_mean": cv["mean"], "cv_std": cv["std"],
        "confusion_frame": cv["confusion"].tolist(),
        "confusion_smoothing": cv["confusion_smoothing"].tolist(),
        "confusion_klip": cv["confusion_klip"].tolist(),
        "baseline_selalu_bukan": cv["baseline_selalu_bukan"],
        "n_frame": int(len(df)), "n_klip": int(df["file"].nunique()),
        "n_frame_aliran": int(df["label"].sum()),
        "feature_importance": imp.sort_values(ascending=False).round(4).to_dict(),
    }
    with open(out / "ringkasan_eksperimen.json", "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2)
    print("Selesai. Model tersimpan di", config.DEFAULT_MODEL, "dan hasil di", out)


if __name__ == "__main__":
    main()
