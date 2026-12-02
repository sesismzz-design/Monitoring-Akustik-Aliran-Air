"""
Unduh dataset ESC-50 (~600 MB) ke data/ESC-50.

Cara pakai:   python scripts/download_esc50.py
Alternatif manual: unduh ZIP dari https://github.com/karolpiczak/ESC-50
(tombol Code -> Download ZIP), ekstrak, lalu ganti nama foldernya menjadi data/ESC-50
sehingga ada data/ESC-50/audio/*.wav dan data/ESC-50/meta/esc50.csv
"""
import shutil
import subprocess
import urllib.request
import zipfile

import _path  # noqa: F401
import config

URL_ZIP = "https://github.com/karoldvl/ESC-50/archive/master.zip"


def main():
    if config.ESC50_META.exists():
        print("ESC-50 sudah ada di", config.ESC50_DIR)
        return
    config.DATA_DIR.mkdir(exist_ok=True)
    if shutil.which("git"):
        print("Mengunduh dengan git clone ...")
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/karolpiczak/ESC-50.git", str(config.ESC50_DIR)], check=True)
    else:
        zpath = config.DATA_DIR / "esc50.zip"
        print("Mengunduh ZIP (~600 MB), mohon tunggu ...")
        urllib.request.urlretrieve(URL_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(config.DATA_DIR)
        (config.DATA_DIR / "ESC-50-master").rename(config.ESC50_DIR)
        zpath.unlink()
    print("Selesai. Jumlah file audio:", len(list(config.ESC50_AUDIO.glob("*.wav"))))


if __name__ == "__main__":
    main()
