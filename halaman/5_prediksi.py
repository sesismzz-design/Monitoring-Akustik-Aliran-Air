"""Tahap 6-7: prediksi per frame, indikator aliran akustik, visualisasi & ekspor."""
import pandas as pd
import streamlit as st

import config
from src import history, inference, plots, report, ui

st.title("💧 Prediksi & Indikator Aliran")
ui.stepper(["6", "7"])
a = ui.require_audio()
b = ui.require_model()

with st.expander("⚙️ Pengaturan pasca-pemrosesan", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    thr = c1.slider("Ambang probabilitas", 0.1, 0.9, config.PROB_THRESHOLD, 0.05,
                    help="Ambang rendah → recall naik (jarang terlewat) tetapi alarm palsu bertambah")
    win = c2.slider("Smoothing (frame)", 1, 9, config.SMOOTH_WINDOW, 2,
                    help="Rata-rata bergerak probabilitas; 1 = tanpa smoothing")
    min_ev = c3.slider("Durasi kejadian minimum (s)", 0.5, 10.0, config.MIN_EVENT_SEC, 0.5)
    debit = c4.number_input("Asumsi debit (L/menit)", 0.5, 30.0, config.DEFAULT_DEBIT_LPM, 0.5,
                            help="Untuk estimasi volume indikatif; kalibrasi dengan meteran air")

res = inference.analyze(a["y"], a["sr"], b, thr, win, min_ev, debit)
r = res["ringkasan"]
st.session_state["hasil"] = res

ui.status_card(r)
k = st.columns(3)
k[0].metric("Durasi rekaman", f"{r['durasi_rekaman_s']:.1f} s")
k[1].metric("Durasi aliran", f"{r['durasi_aliran_s']:.1f} s ({r['persen_aliran']:.0f}%)")
k[2].metric("Kejadian aliran", r["jumlah_kejadian"])
k2 = st.columns(3)
k2[0].metric("Terpanjang", f"{r['kejadian_terpanjang_s']:.1f} s")
k2[1].metric("Keyakinan rata-rata", f"{r['keyakinan_rata2']:.2f}")
k2[2].metric("Estimasi volume*", f"{r['estimasi_volume_l']:.2f} L")
st.caption(f"*Indikatif: durasi aliran × asumsi debit {debit} L/menit. Sistem tidak mengukur debit secara langsung. "
           f"Label asli (jika diketahui): **{a.get('label_asli') or '-'}**")

st.subheader("Timeline pemakaian air")
if res["events"]:
    st.markdown(f"**Air mengalir {r['jumlah_kejadian']} kali, total {r['durasi_aliran_teks']}** "
                f"dari rekaman {inference.fmt_durasi(r['durasi_rekaman_s'])} "
                f"(estimasi {r['estimasi_volume_l']:.2f} L, indikatif).")
    ui.show(plots.usage_timeline(res["events"], r["durasi_rekaman_s"]))
    for i, e in enumerate(res["events"], 1):
        st.markdown(f"{i}. **{inference.fmt_waktu(e['mulai_s'])} – {inference.fmt_waktu(e['selesai_s'])}**: "
                    f"air mengalir selama {inference.fmt_durasi(e['durasi_s'])}")
else:
    st.write("Tidak ada air mengalir pada rekaman ini.")

warna = []
for p_, h in zip(res["pred"], res["silent"]):
    warna.append(plots.BIRU if p_ else (plots.ABU if h else plots.HIJAU))
fi = pd.DataFrame({"t_mulai_s": res["starts"], "warna": warna})
ui.show(plots.waveform(res["y16"], res["sr"], "Waveform dengan hasil per frame "
                       "(biru = ALIRAN, hijau = bukan aliran, abu-abu = hening)", fi, b["frame_sec"]))
ui.show(plots.probability_timeline(res, thr))

c1, c2 = st.columns([2, 3])
with c1:
    st.subheader("Kejadian aliran")
    if res["events"]:
        ev = pd.DataFrame(res["events"])
        ev.index = ev.index + 1
        st.dataframe(ev, width="stretch")
    else:
        st.write("Tidak ada kejadian aliran.")
with c2:
    st.subheader("Hasil per frame")
    cols = ["frame", "t_mulai_s", "t_selesai_s", "rms", "hening", "prob_aliran", "prob_halus", "prediksi"]
    st.dataframe(res["tabel"][cols], hide_index=True, width="stretch", height=260)

with st.expander("Spektrogram rekaman"):
    ui.show(plots.spectrogram(res["y16"], res["sr"]))

st.divider()
st.subheader("Simpan & ekspor")
c1, c2, c3 = st.columns(3)
if c1.button("📝 Simpan ke histori pengujian", type="primary"):
    history.append(a["info"].nama, r, b, thr, win, a.get("label_asli", ""))
    st.success("Tersimpan ke results/histori_pengujian.csv")
c2.download_button("⬇️ Hasil per frame (CSV)", res["tabel"].to_csv(index=False).encode(),
                   f"hasil_{a['info'].nama}.csv", "text/csv")
if c3.button("📄 Buat laporan PDF"):
    with st.spinner("Menyusun PDF ..."):
        st.session_state["pdf"] = report.analysis_pdf(a["info"].nama, a["checks"], res, b, thr, win)
if "pdf" in st.session_state:
    c3.download_button("⬇️ Unduh laporan PDF", st.session_state["pdf"],
                       f"laporan_{a['info'].nama.rsplit('.', 1)[0]}.pdf", "application/pdf")
