import os
import subprocess
from pathlib import Path

# Klasör yolu
folder = Path("tmp_segments")

# Tüm .npy dosyalarını sırala
files = sorted(folder.glob("*.npy"))

for f in files:
    cmd = [
        "python",
        "predict.py",
        "--ckpt", "best_efficientnet_lite0.pth",
        "--input", str(f),
        "--device", "cpu"
    ]
    print("Çalıştırılıyor:", " ".join(cmd))
    subprocess.run(cmd, shell=True)
