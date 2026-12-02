"""
config.py
=========
Semua parameter penting proyek dikumpulkan di satu tempat supaya mudah diubah
dan mudah dijelaskan di laporan.

Proyek  : Pengenalan Suara Air Mengalir untuk Monitoring Akustik (SOAL RPL 26.18)
MK      : Matematika 3 - D4 Teknik Elektronika
Metode  : DWT + energi + Random Forest
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Lokasi folder
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
ESC50_DIR = DATA_DIR / "ESC-50"                  # hasil unduhan dataset ESC-50
ESC50_AUDIO = ESC50_DIR / "audio"
ESC50_META = ESC50_DIR / "meta" / "esc50.csv"
OWN_REC_DIR = DATA_DIR / "rekaman_sendiri"       # rekaman sendiri: aliran/ dan bukan/
SAMPLE_DIR = DATA_DIR / "contoh_audio"           # beberapa WAV contoh untuk demo
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
HISTORY_FILE = RESULTS_DIR / "histori_pengujian.csv"
DEFAULT_MODEL = MODEL_DIR / "model_aliran.joblib"

# --------------------------------------------------------------------------
# Parameter sinyal (Sampling / ADC)
# --------------------------------------------------------------------------
TARGET_SR = 16_000        # Hz. Nyquist = 8 kHz, cukup untuk suara aliran air
MIN_SR = 8_000            # sampling rate minimum yang diterima saat validasi
MIN_DURATION = 1.0        # detik, minimal 1 frame
MAX_DURATION = 600.0      # detik, batas atas agar dashboard tetap ringan

# --------------------------------------------------------------------------
# Segmentasi (framing)
# --------------------------------------------------------------------------
FRAME_SEC = 1.0           # panjang frame (detik)
HOP_SEC = 0.5             # pergeseran frame (detik) -> overlap 50 %
RMS_SILENCE = 0.005       # frame dengan RMS di bawah ini dianggap hening

# --------------------------------------------------------------------------
# DWT
# --------------------------------------------------------------------------
WAVELET = "coif3"         # Coiflet-3 (terbaik pada eksperimen; db4 = Daubechies-4 juga baik)
DWT_LEVEL = 6             # 6 level -> 7 pita: A6, D6, D5, D4, D3, D2, D1
WAVELET_CHOICES = ["haar", "db4", "sym5", "coif3"]
FEATURE_SET = "lengkap"   # "dasar" = energi relatif + entropi + kurtosis
                          # "lengkap" = dasar + variasi temporal energi tiap pita (CV) + ZCR
LEVEL_CHOICES = [3, 4, 5, 6]

# --------------------------------------------------------------------------
# Kelas (subset ESC-50)
# --------------------------------------------------------------------------
KELAS_ALIRAN = ["pouring_water", "toilet_flush"]
KELAS_BUKAN = [
    "rain", "wind", "washing_machine", "vacuum_cleaner",
    "keyboard_typing", "footsteps", "clock_tick", "engine",
]
LABEL_NAMES = {0: "BUKAN ALIRAN", 1: "ALIRAN"}

# --------------------------------------------------------------------------
# Random Forest (default)
# --------------------------------------------------------------------------
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = None
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Indikator aliran (pasca-pemrosesan)
# --------------------------------------------------------------------------
PROB_THRESHOLD = 0.5      # probabilitas >= ambang -> frame dianggap ALIRAN
SMOOTH_WINDOW = 5         # voting mayoritas pada 5 frame berurutan
MIN_EVENT_SEC = 2.0       # kejadian aliran < 2 detik diabaikan (dianggap derau)
CONTINUOUS_ALERT_SEC = 60.0   # aliran tanpa henti >= 60 s -> peringatan (keran lupa ditutup?)
DEFAULT_DEBIT_LPM = 6.0   # debit keran rumah tipikal (liter/menit) untuk estimasi volume indikatif
