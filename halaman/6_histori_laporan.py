"""Tahap 7: histori pengujian & ekspor laporan."""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src import history, plots, report, ui

st.title("📄 Histori Pengujian & Laporan")
ui.stepper(["7"])

hist = history.load()
if hist.empty:
    st.info("Histori masih kosong. Simpan hasil dari halaman **Prediksi & Indikator**.")
    st.page_link("halaman/5_prediksi.py", label="Ke halaman Prediksi & Indikator", icon="💧")
    st.stop()

k = st.columns(4)
k[0].metric("Jumlah pengujian", len(hist))
k[1].metric("Ada aliran", int((hist["status"] != "TIDAK ADA ALIRAN").sum()))
k[2].metric("Total durasi aliran", f"{hist['durasi_aliran_s'].sum():.1f} s")
k[3].metric("Total estimasi volume", f"{hist['estimasi_volume_l'].sum():.2f} L")

st.dataframe(hist, hide_index=True, width="stretch")

# Evaluasi sederhana bila label asli diisi
lab = hist[hist["label_asli"].isin(["ALIRAN", "BUKAN ALIRAN"])]
if len(lab):
    pred = np.where(lab["status"] == "TIDAK ADA ALIRAN", "BUKAN ALIRAN", "ALIRAN")
    acc = float(np.mean(pred == lab["label_asli"].values))
    st.subheader("Evaluasi terhadap label asli")
    st.write(f"Dari **{len(lab)}** pengujian berlabel, **{int((pred == lab['label_asli'].values).sum())}** benar "
             f"(akurasi per rekaman = **{acc:.2f}**).")
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(lab["label_asli"].values, pred):
        cm[int(t == "ALIRAN"), int(p == "ALIRAN")] += 1
    c1, _ = st.columns([1, 2])
    with c1:
        ui.show(plots.confusion(cm, "Confusion matrix histori (per rekaman)"))

fig, ax = plt.subplots(figsize=(10, 2.8))
ax.bar(range(len(hist)), hist["durasi_aliran_s"], color=plots.BIRU, width=0.6)
ax.set_xlim(-0.6, max(len(hist), 8) - 0.4)
ax.set_xticks(range(len(hist)))
ax.set_xticklabels([f"{i+1}" for i in range(len(hist))])
ax.set_xlabel("Pengujian ke-"); ax.set_ylabel("Durasi aliran (s)"); ax.set_title("Durasi aliran per pengujian")
ui.show(fig)

c1, c2, c3 = st.columns(3)
c1.download_button("⬇️ Histori (CSV)", hist.to_csv(index=False).encode(), "histori_pengujian.csv", "text/csv")
c2.download_button("⬇️ Histori (PDF)", report.history_pdf(hist), "histori_pengujian.pdf", "application/pdf")
if c3.button("🗑️ Hapus histori"):
    history.clear()
    st.rerun()
