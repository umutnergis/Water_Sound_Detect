#!/usr/bin/env python

import os
from pathlib import Path
import argparse
import numpy as np
import librosa

# mel-spectrogram parameters – keep identical to training
SR          = 16_000
N_FFT       = 512
HOP_LENGTH  = 160
N_MELS      = 128
FMIN        = 20
FMAX        = 8_000
POWER       = 2.0

def process_audio_to_mel_segments(wav: Path, out_dir: Path,
                                  seg_len: float, overlap: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(wav, sr=SR, mono=False)      
    

    if y.ndim == 1:                                   
        y = y[np.newaxis, :]                          
    total, seg_samp = y.shape[-1], int(seg_len * sr)
    hop_samp = int((seg_len - overlap) * sr)
    if hop_samp <= 0:
        raise ValueError("overlap must be < seg_len")
    
    n = 0
    for start in range(0, total - seg_samp + 1, hop_samp):
        seg = y[..., start:start + seg_samp]          
        

        wav_mono = seg.mean(axis=0)                   
        
        
        mel = librosa.feature.melspectrogram(
            y=wav_mono, sr=sr, n_fft=N_FFT,
            hop_length=HOP_LENGTH, n_mels=N_MELS,
            fmin=FMIN, fmax=FMAX, power=POWER)
        mel_db = librosa.power_to_db(mel, ref=np.max) 
        
        
        mel_stack = np.repeat(mel_db[np.newaxis, ...], 3, axis=0)
        np.save(out_dir / f"segment_{n:06d}.npy", mel_stack)
        n += 1
    print(f"{wav.name}: {n} segments saved in '{out_dir}'")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav",   required=True, type=Path)
    ap.add_argument("--out",   required=True, type=Path,
                    help="Output directory for .npy segments")
    ap.add_argument("--seg",   type=float, default=3.0, help="segment length (s)")
    ap.add_argument("--ov",    type=float, default=1.5, help="overlap (s)")
    args = ap.parse_args()
    process_audio_to_mel_segments(args.wav, args.out, args.seg, args.ov)

if __name__ == "__main__":
    main()

