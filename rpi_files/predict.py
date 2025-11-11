#!/usr/bin/env python

from pathlib import Path
import argparse, numpy as np, torch, timm
from torchvision.transforms import functional as F

CLASS_DIRS = {"hw": 0, "fs": 1, "wl": 2}
IDX2NAME   = {v: k for k, v in CLASS_DIRS.items()}
IMG_SIZE   = 224

def load_npy(p: Path) -> torch.Tensor:
    a = np.load(p)
    a = (a - a.min()) / (a.max() - a.min() + 1e-6)
    t = torch.from_numpy(a).float()
    t = F.resize(t, [IMG_SIZE, IMG_SIZE], antialias=True)
    return t.unsqueeze(0)

def get_npy_files(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(p.glob("*.npy")))
        elif p.is_file() and p.suffix == ".npy":
            files.append(p)
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",  "-c", required=True, type=Path)
    ap.add_argument("--input", "-i", required=True, type=Path, nargs="+")
    ap.add_argument("-d", "--device", default="cpu", choices=["cpu","cuda"])
    args = ap.parse_args()
    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"

    model = timm.create_model("efficientnet_lite0",
                              pretrained=False, num_classes=len(CLASS_DIRS))
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(device).eval()

    files = get_npy_files(args.input)

    if not files:
        print("⚠️ Hiç .npy dosyası bulunamadı!")
        return

    with torch.inference_mode():
        for f in files:
            x = load_npy(f).to(device)
            pred = torch.argmax(model(x), 1).item()
            print(f"{f}: {IDX2NAME[pred]}")

if __name__ == "__main__":
    main()
