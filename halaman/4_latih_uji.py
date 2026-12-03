"""Tahap 5: latih / uji model + eksperimen perbandingan model & parameter."""
import pandas as pd
import streamlit as st

import config
from src import dataset, modeling, plots, ui

st.title("🧠 Latih & Uji Model")
ui.stepper(["5"])

tab_latih, tab_eks, tab_aktif = st.tabs(["Latih & validasi silang", "Eksperimen perbandingan", "Model aktif"])

# ---------------------------------------------------------------------------
with tab_latih:
    WEB = not dataset.esc50_available() and dataset.own_recordings().empty and dataset.web_features_available()
    if not dataset.esc50_available() and dataset.own_recordings().empty and not WEB:
        # Mode tampilan (mis. di Streamlit Cloud): dataset ESC-50 tidak disertakan di repo,
        # jadi tampilkan hasil pelatihan yang tersimpan dari pelatihan lokal.
        import json
        f_ring = config.RESULTS_DIR / "ringkasan_eksperimen.json"
        if f_ring.exists():
            r = json.loads(f_ring.read_text(encoding="utf-8"))
            st.info("Dataset ESC-50 (~600 MB) tidak disertakan di versi web ini, sehingga tombol pelatihan "
                    "tidak aktif. Di bawah ini adalah **hasil pelatihan tersimpan** (5-fold CV) dari "
                    "pelatihan lokal. Untuk melatih ulang, jalankan dashboard di komputer sendiri "
                    "setelah `python scripts/download_esc50.py`.")
            m, s = r["cv_mean"], r["cv_std"]
            st.subheader(f"Hasil tersimpan: Random Forest · DWT {r['terbaik']['wavelet']} "
                         f"L{r['terbaik']['level']} · fitur lengkap")
            k = st.columns(6)
            k[0].metric("Accuracy", f"{m['accuracy']:.3f}", help="Hati-hati: data tak seimbang")
            k[1].metric("Precision ALIRAN", f"{m['precision']:.3f}")
            k[2].metric("Recall ALIRAN", f"{m['recall']:.3f}")
            k[3].metric("F1 ALIRAN", f"{m['f1']:.3f} ± {s['f1']:.2f}", help="rata-rata ± simpangan baku 5 fold")
            k[4].metric("F1 + smoothing", f"{m['f1_smoothing']:.3f}")
            k[5].metric("F1 per klip", f"{m['f1_klip']:.3f}")
            st.caption(f"{r['n_frame']} frame non-hening dari {r['n_klip']} klip "
                       f"({r['n_frame_aliran']} frame ALIRAN). Model 'malas' yang selalu menjawab BUKAN "
                       f"sudah memperoleh accuracy {r['baseline_selalu_bukan']:.3f}, sehingga patokan utama "
                       "adalah F1/recall/precision kelas ALIRAN.")
            c1, c2, c3 = st.columns(3)
            with c1:
                ui.show(plots.confusion(r["confusion_frame"], "Per frame"))
            with c2:
                ui.show(plots.confusion(r["confusion_smoothing"], "Per frame + smoothing"))
            with c3:
                ui.show(plots.confusion(r["confusion_klip"], "Per klip (5 s)"))
            imp = pd.Series(r["feature_importance"]).sort_values(ascending=False)
            cA, cB = st.columns([3, 2])
            with cA:
                if (config.RESULTS_DIR / "sidik_jari_energi.png").exists():
                    st.image(str(config.RESULTS_DIR / "sidik_jari_energi.png"),
                             caption="Sidik jari energi per kelas")
            with cB:
                st.markdown("**Fitur terpenting (Random Forest)**")
                st.bar_chart(imp.head(10))
        else:
            st.warning("Data latih belum tersedia. Unduh ESC-50 dengan `python scripts/download_esc50.py` "
                       "atau letakkan rekaman sendiri di `data/rekaman_sendiri/aliran` dan `.../bukan`.")
    else:
        if WEB:
            st.info("Versi web memakai **tabel fitur tersimpan** (ekstraksi DWT coif3 level 6 dari audio ESC-50 "
                    "yang dilakukan di komputer lokal), karena audio ESC-50 (~600 MB) tidak disertakan. "
                    "Validasi silang 5-fold dan pelatihan model di bawah dijalankan sungguhan pada tabel itu. "
                    "Wavelet dan level dikunci; pilihan lain tersedia di versi lokal.")
        items = dataset.web_item_list() if WEB else dataset.all_items()
        with st.expander(f"Data latih: {len(items)} klip", expanded=False):
            ringkas = items.groupby(["sumber", "category", "label"]).size().reset_index(name="jumlah_klip")
            ringkas["label"] = ringkas["label"].map(config.LABEL_NAMES)
            st.dataframe(ringkas, hide_index=True, width="stretch")

        c1, c2, c3 = st.columns(3)
        wl = c1.selectbox("Wavelet", config.WAVELET_CHOICES, index=config.WAVELET_CHOICES.index(config.WAVELET), disabled=WEB)
        lv = c2.selectbox("Level DWT", config.LEVEL_CHOICES, index=config.LEVEL_CHOICES.index(config.DWT_LEVEL), disabled=WEB)
        fset = c3.selectbox("Set fitur", ["lengkap", "dasar"],
                            help="dasar = energi relatif + entropi + kurtosis; lengkap = dasar + CV energi pita + ZCR")
        c4, c5, c6 = st.columns(3)
        mname = c4.selectbox("Model", modeling.MODEL_CHOICES)
        n_est = c5.slider("n_estimators (Random Forest)", 10, 500, config.RF_N_ESTIMATORS, 10,
                          disabled=mname != "Random Forest")
        depth = c6.select_slider("max_depth", options=["None", 5, 10, 15, 20, 30], value="None",
                                 disabled=mname == "SVM (RBF)")
        depth = None if depth == "None" else int(depth)

        if st.button("▶️ Ekstrak fitur + validasi silang 5-fold", type="primary"):
            bar = st.progress(0.0, "Ekstraksi fitur ...")
            if WEB:
                df = dataset.web_feature_table(fset)
            else:
                df = dataset.cached_feature_table("dwt", wl, lv, feature_set=fset,
                                                  progress=lambda i, n: bar.progress(i / n, f"Ekstraksi fitur klip {i}/{n}"))
            bar.progress(0.0, "Validasi silang ...")
            cv = modeling.cross_validate(df, mname, n_est, depth,
                                         progress=lambda i, n: bar.progress(i / n, f"Fold {i}/{n}"))
            bar.progress(1.0, "Melatih model akhir pada seluruh data ...")
            tmp = modeling.train_final(df, mname, n_est, depth, "dwt", wl, lv, config.RMS_SILENCE, cv, fset)
            bar.empty()
            st.session_state["latih"] = {"df": df, "cv": cv, "wl": wl, "lv": lv, "fset": fset,
                                         "mname": mname, "n_est": n_est, "depth": depth, "bundle": tmp}

        hasil = st.session_state.get("latih")
        if hasil:
            cv, df = hasil["cv"], hasil["df"]
            st.subheader(f"Hasil: {hasil['mname']} · DWT {hasil['wl']} L{hasil['lv']} · fitur {hasil['fset']}")
            m = cv["mean"]; s = cv["std"]
            k = st.columns(6)
            k[0].metric("Accuracy", f"{m['accuracy']:.3f}", help="Hati-hati: data tak seimbang")
            k[1].metric("Precision ALIRAN", f"{m['precision']:.3f}")
            k[2].metric("Recall ALIRAN", f"{m['recall']:.3f}")
            k[3].metric("F1 ALIRAN", f"{m['f1']:.3f} ± {s['f1']:.2f}", help="rata-rata ± simpangan baku 5 fold")
            k[4].metric("F1 + smoothing", f"{m['f1_smoothing']:.3f}")
            k[5].metric("F1 per klip", f"{m['f1_klip']:.3f}")
            st.caption(f"{len(df)} frame non-hening dari {df['file'].nunique()} klip. Model 'malas' yang selalu "
                       f"menjawab BUKAN sudah memperoleh accuracy {cv['baseline_selalu_bukan']:.3f}, sehingga "
                       "patokan utama adalah F1/recall/precision kelas ALIRAN.")
            st.dataframe(cv["per_fold"].round(3), hide_index=True, width="stretch")

            c1, c2, c3 = st.columns(3)
            with c1:
                ui.show(plots.confusion(cv["confusion"], "Per frame"))
            with c2:
                ui.show(plots.confusion(cv["confusion_smoothing"], "Per frame + smoothing"))
            with c3:
                ui.show(plots.confusion(cv["confusion_klip"], "Per klip (5 s)"))

            cA, cB = st.columns([3, 2])
            with cA:
                ui.show(plots.class_fingerprint(df, hasil["lv"]))
            with cB:
                tmp = hasil["bundle"]
                imp = modeling.feature_importance(tmp)
                if imp is not None:
                    ui.show(plots.importance(imp))
                else:
                    st.info("Model ini tidak menyediakan feature importance.")

            st.divider()
            cS1, cS2 = st.columns(2)
            if cS1.button("✅ Pakai sebagai model aktif (sesi ini)"):
                st.session_state["bundle"] = tmp
                st.success("Model aktif diganti untuk sesi ini.")
            if not WEB and cS2.button("💾 Simpan ke models/model_aliran.joblib"):
                modeling.save_bundle(tmp)
                st.session_state["bundle"] = tmp
                st.cache_resource.clear()
                st.success("Model disimpan dan dijadikan model aktif.")

# ---------------------------------------------------------------------------
with tab_eks:
    st.markdown("Perbandingan wajib rubrik: **parameter DWT (wavelet × level)**, **model**, dan "
                "**metode fitur (DWT vs FFT, dasar vs lengkap)** – semuanya dengan validasi silang 5-fold.")
    R = config.RESULTS_DIR
    f_grid, f_mod, f_fit = R / "eksperimen_wavelet_level.csv", R / "eksperimen_model.csv", R / "eksperimen_fitur.csv"

    if f_grid.exists():
        grid = pd.read_csv(f_grid)
        st.subheader("A. Wavelet × level (Random Forest, set fitur lengkap)")
        c1, c2 = st.columns([2, 3])
        with c1:
            ui.show(plots.grid_heatmap(grid))
        with c2:
            st.dataframe(grid.round(3), hide_index=True, width="stretch", height=320)
        best = grid.sort_values("F1_mean", ascending=False).iloc[0]
        st.caption(f"Terbaik: **{best.wavelet} level {int(best.level)}** (F1 {best.F1_mean:.3f} ± {best.F1_std:.3f}). "
                   "Level 5–6 konsisten lebih baik daripada 3–4 karena pita frekuensi rendah (< 500 Hz) ikut terpisah; "
                   "perbedaan antar jenis wavelet kecil (masih di dalam simpangan baku).")
    if f_mod.exists():
        st.subheader("B. Perbandingan model")
        st.dataframe(pd.read_csv(f_mod).round(3), hide_index=True, width="stretch")
    if f_fit.exists():
        st.subheader("C. Perbandingan metode fitur")
        st.dataframe(pd.read_csv(f_fit).round(3), hide_index=True, width="stretch")
    if (R / "sidik_jari_energi.png").exists():
        st.subheader("D. Sidik jari energi per kelas")
        st.image(str(R / "sidik_jari_energi.png"))
    if not f_grid.exists():
        st.info("Belum ada hasil eksperimen tersimpan.")

    if dataset.esc50_available():
        st.divider()
        st.caption("Menjalankan ulang seluruh eksperimen memerlukan beberapa menit "
                   "(setara `python scripts/run_experiments.py`, tanpa melatih ulang model aktif).")
        if st.button("🔁 Jalankan ulang eksperimen A–C"):
            bar = st.progress(0.0, "Eksperimen A ...")
            grid = modeling.run_grid(progress=lambda i, n: bar.progress(i / n, f"Eksperimen A: kombinasi {i}/{n}"))
            grid.to_csv(f_grid, index=False)
            best = grid.sort_values("F1_mean", ascending=False).iloc[0]
            w, L = str(best.wavelet), int(best.level)
            df = dataset.cached_feature_table("dwt", w, L)
            modeling.compare_models(df, progress=lambda i, n: bar.progress(i / n, f"Eksperimen B: model {i}/{n}")
                                    ).to_csv(f_mod, index=False)
            modeling.compare_methods(w, L, progress=lambda i, n: bar.progress(i / n, f"Eksperimen C: {i}/{n}")
                                     ).to_csv(f_fit, index=False)
            bar.empty()
            st.rerun()

# ---------------------------------------------------------------------------
with tab_aktif:
    b = ui.get_bundle()
    if b is None:
        st.info("Belum ada model aktif.")
    else:
        st.json({k: v for k, v in b.items() if k not in ("model", "cv_per_fold")})
        if "cv_confusion" in b:
            c1, c2 = st.columns(2)
            with c1:
                ui.show(plots.confusion(b["cv_confusion"], "Confusion matrix CV (per frame)"))
            with c2:
                imp = modeling.feature_importance(b)
                if imp is not None:
                    ui.show(plots.importance(imp))
