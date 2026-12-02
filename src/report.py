"""
report.py
=========
Tahap 7 alur sistem: **visualisasi & ekspor laporan** (PDF dan CSV).
Memakai fpdf2 dengan font DejaVuSans bawaan matplotlib agar karakter Indonesia aman.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from fpdf import FPDF

import config
from src import plots

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


class _PDF(FPDF):
    def header(self):
        self.set_font("DejaVu", "B", 9)
        self.set_text_color(100)
        self.cell(0, 6, "Laporan Monitoring Akustik Aliran Air - Proyek Matematika 3 (26.18)",
                  new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(1)

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"Halaman {self.page_no()} - prototipe indikatif, bukan alat ukur tersertifikasi",
                  align="C")


def _new_pdf() -> _PDF:
    pdf = _PDF(format="A4")
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    return pdf


def _h(pdf, text, size=12):
    pdf.set_font("DejaVu", "B", size)
    pdf.ln(2)
    pdf.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)


def _kv_table(pdf, rows, w1=68):
    pdf.set_font("DejaVu", "", 9)
    for k, v in rows:
        pdf.set_font("DejaVu", "B", 9); pdf.cell(w1, 6, str(k), border=1)
        pdf.set_font("DejaVu", "", 9); pdf.cell(0, 6, str(v), border=1, new_x="LMARGIN", new_y="NEXT")


def _df_table(pdf, df, max_rows=40, col_w=None):
    df = df.head(max_rows)
    cols = list(df.columns)
    width = pdf.w - pdf.l_margin - pdf.r_margin
    col_w = col_w or [width / len(cols)] * len(cols)
    pdf.set_font("DejaVu", "B", 7.5)
    for c, w in zip(cols, col_w):
        pdf.cell(w, 5.5, str(c), border=1, align="C")
    pdf.ln()
    pdf.set_font("DejaVu", "", 7.5)
    for _, r in df.iterrows():
        for c, w in zip(cols, col_w):
            v = r[c]
            s = f"{v:.3f}" if isinstance(v, float) else str(v)
            pdf.cell(w, 5, s[:28], border=1, align="C")
        pdf.ln()


def _img(pdf, fig, w=180):
    png = plots.fig_to_png(fig)
    plt.close(fig)
    pdf.image(io.BytesIO(png), w=w)
    pdf.ln(1)


def analysis_pdf(nama_file: str, info_rows: list, res: dict, bundle: dict,
                 ambang: float, smoothing: int) -> bytes:
    """Laporan PDF untuk satu rekaman yang dianalisis."""
    pdf = _new_pdf()
    r = res["ringkasan"]
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 9, "Laporan Analisis Rekaman", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(0, 5, f"Dibuat: {datetime.now():%Y-%m-%d %H:%M}   |   File: {nama_file}",
             new_x="LMARGIN", new_y="NEXT")

    _h(pdf, "1. Hasil indikator aliran akustik")
    _kv_table(pdf, [
        ("Status", r["status"]), ("Keterangan", r["pesan"]),
        ("Durasi rekaman", f"{r['durasi_rekaman_s']} s"),
        ("Durasi aliran", f"{r['durasi_aliran_s']} s ({r['persen_aliran']} %)"),
        ("Jumlah kejadian aliran", r["jumlah_kejadian"]),
        ("Kejadian terpanjang", f"{r['kejadian_terpanjang_s']} s"),
        ("Keyakinan rata-rata", r["keyakinan_rata2"]),
        ("Estimasi volume (indikatif)", f"{r['estimasi_volume_l']} L (asumsi debit {r['debit_asumsi_lpm']} L/menit)"),
    ])

    _h(pdf, "2. Validasi audio")
    _kv_table(pdf, [(i["Pemeriksaan"], f"{i['Nilai']}  [{i['Status']}]  {i['Keterangan']}") for i in info_rows], 45)

    _h(pdf, "3. Parameter sistem")
    _kv_table(pdf, [
        ("Model", f"{bundle['model_name']} (n_estimators={bundle.get('n_estimators')})"),
        ("Fitur", f"{bundle['method'].upper()} {bundle['wavelet']} level {bundle['level']}: energi relatif, entropi, kurtosis"
                  + (", CV energi pita, ZCR" if bundle.get("feature_set") == "lengkap" else "")),
        ("Frame / hop", f"{bundle['frame_sec']} s / {bundle['hop_sec']} s, fs = {bundle['sr']} Hz"),
        ("Ambang probabilitas / smoothing", f"{ambang} / {smoothing} frame"),
        ("Kinerja CV (F1 ALIRAN)", f"{bundle.get('cv_mean', {}).get('f1', float('nan')):.3f}"),
    ])

    pdf.add_page()
    _h(pdf, "4. Visualisasi")
    _img(pdf, plots.waveform(res["y16"], res["sr"], "Waveform (16 kHz)"))
    _img(pdf, plots.spectrogram(res["y16"], res["sr"]))
    _img(pdf, plots.probability_timeline(res, ambang))

    if res["events"]:
        _h(pdf, "5. Daftar kejadian aliran")
        import pandas as pd
        _df_table(pdf, pd.DataFrame(res["events"]))

    pdf.add_page()
    _h(pdf, "6. Hasil per frame")
    cols = ["frame", "t_mulai_s", "rms", "prob_aliran", "prob_halus", "prediksi"]
    _df_table(pdf, res["tabel"][cols], max_rows=60)

    _h(pdf, "Catatan validitas", 10)
    pdf.multi_cell(0, 5, "Hasil merupakan prototipe indikatif berbasis pola akustik, bukan pengukuran debit "
                         "dan bukan sertifikasi alat. Estimasi volume bergantung pada asumsi debit. "
                         "Label anomali/aliran tidak otomatis membuktikan adanya kebocoran fisik.")
    return bytes(pdf.output())


def history_pdf(hist) -> bytes:
    pdf = _new_pdf()
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 9, "Histori Pengujian", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(0, 5, f"Dibuat: {datetime.now():%Y-%m-%d %H:%M}  |  {len(hist)} pengujian",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    cols = ["waktu", "file", "status", "durasi_aliran_s", "persen_aliran", "jumlah_kejadian", "keyakinan_rata2"]
    _df_table(pdf, hist[cols], max_rows=200, col_w=[30, 45, 38, 20, 18, 17, 22])
    return bytes(pdf.output())
