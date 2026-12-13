"""Cut a long cue down to trailer length by joining phrase-aligned stretches (e.g. at the SongMap's jump points).

    python scripts/cut_cue.py in.wav out.wav 0:27.5 67.49:108.33 141.66:end

Each boundary is snapped to the strongest transient within 60 ms (the cut lands 20 ms before it, between hits, so a downbeat's
attack is never clipped) and the stretches are joined with a short equal-power crossfade. Prints where every stretch
ended up on the new clock, so a SongMap of the original can be read against the edit.
"""
from __future__ import annotations

import sys

import librosa
import numpy as np
import soundfile as sf

SNAP = 0.06
PRE = 0.020
XFADE = 0.015


def snap(onset, t, sr, hop):
    if t <= 0:
        return 0.0
    i0, i1 = int((t - SNAP) * sr / hop), int((t + SNAP) * sr / hop) + 1
    i0, i1 = max(0, i0), min(len(onset), i1)
    if i1 <= i0:
        return t
    k = i0 + int(np.argmax(onset[i0:i1]))
    return max(0.0, k * hop / sr - PRE)


def main(argv):
    src, dst, *spans = argv
    y, sr = sf.read(src, always_2d=True, dtype="float32")
    dur = len(y) / sr
    hop = 64
    onset = librosa.onset.onset_strength(y=y.mean(1), sr=sr, hop_length=hop)
    parts = []
    for sp in spans:
        a, b = sp.split(":")
        a = snap(onset, float(a), sr, hop)
        b = dur if b == "end" else snap(onset, float(b), sr, hop)
        parts.append((a, b))
    n = int(XFADE * sr)
    ramp = np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32))[:, None]
    out = np.zeros((0, y.shape[1]), np.float32)
    clock = 0.0
    for a, b in parts:
        seg = y[int(a * sr):int(b * sr)].copy()
        if len(out):
            out[-n:] = out[-n:] * ramp[::-1] + seg[:n] * ramp
            seg = seg[n:]
            clock = len(out) / sr - XFADE
        print(f"  {a:8.3f}-{b:8.3f} s of the source  ->  {clock:7.3f} s on the new clock  (shift {clock - a:+.3f} s)")
        out = np.concatenate([out, seg])
    sf.write(dst, out, sr)
    print(f"wrote {dst}: {len(out) / sr:.2f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
