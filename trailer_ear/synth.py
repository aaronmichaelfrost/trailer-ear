"""A synthetic 42-second trailer cue with *known* events, rendered as four stems + mix.

Why: it lets us verify every detector against ground truth without a licensed
track, and independently of stem-separation quality (we feed the true stems).

Timeline (120 BPM, 0.5 s/beat, 2 s/bar), D minor:
   0-8    cold open   low drone + noise pad, fades in
   8-16   front end   piano plucks on beats 1 & 3 over the drone
  16-24   build       drums + bass enter at 16.0; riser 20-24 (noise sweep, accelerating snare roll)
  24.0    HIT         impact (sub boom + noise burst)
  24.1-26 pull-back   everything out except a quiet sustained pad
  26-36   back end    full drop: kick/snare/hats, bass 8ths, big pad + stabs; choir 28-34
  35.5-36 silence
  36.0    BUTTON      impact, then tail pad rings out to 42
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
import soundfile as sf

SR = 22050
BPM = 120.0
BEAT = 60.0 / BPM
DUR = 42.0

GROUND_TRUTH = {
    "bpm": BPM,
    "hits": [24.0, 36.0],
    "button": 36.0,
    "riser": {"start": 20.0, "end": 24.0},
    "dropouts": [{"start": 24.1, "end": 26.0, "kind": "pull_back"}, {"start": 35.5, "end": 36.0, "kind": "silence"}],
    "stem_events": [("drums", "in", 16.0), ("bass", "in", 16.0), ("bass", "out", 24.0), ("drums", "in", 26.0),
                    ("bass", "in", 26.0), ("vocals", "in", 28.0), ("vocals", "out", 34.0), ("drums", "out", 35.5),
                    ("bass", "out", 35.5), ("other", "out", 35.5), ("other", "in", 36.0)],
    "sections": [(0, 8, "intro", "cold_open"), (8, 16, "verse", "front_end"), (16, 24, "bridge", "build"),
                 (24, 26, "break", "pull_back"), (26, 36, "chorus", "back_end"), (36, 42, "outro", "tail")],
}

D = {"D2": 73.42, "A2": 110.0, "D3": 146.83, "F3": 174.61, "G3": 196.0, "A3": 220.0, "D4": 293.66, "F4": 349.23, "A4": 440.0, "D5": 587.33}


def _t(n: int) -> np.ndarray:
    return np.arange(n) / SR


def _place(buf: np.ndarray, start: float, sig: np.ndarray) -> None:
    i = int(round(start * SR))
    j = min(len(buf), i + len(sig))
    if j > i:
        buf[i:j] += sig[: j - i]


def _env_decay(n: int, tau: float) -> np.ndarray:
    return np.exp(-_t(n) / tau)


def _tone(freq: float, dur: float, amp: float, harmonics=(1.0,), tau: float | None = None, vib: float = 0.0) -> np.ndarray:
    n = int(dur * SR)
    t = _t(n)
    f = freq * (1 + 0.004 * np.sin(2 * np.pi * vib * t)) if vib else freq
    out = np.zeros(n)
    for k, hamp in enumerate(harmonics, start=1):
        out += hamp * np.sin(2 * np.pi * f * k * t)
    out *= amp / max(1e-9, sum(abs(h) for h in harmonics))
    if tau:
        out *= _env_decay(n, tau)
    return out


def _noise_burst(dur: float, amp: float, tau: float, hp: bool = False, rng=None) -> np.ndarray:
    n = int(dur * SR)
    x = rng.standard_normal(n) * amp * _env_decay(n, tau)
    if hp:
        x = np.diff(x, prepend=0.0)  # crude high-pass for hats
    return x


def _onepole_lp_sweep(x: np.ndarray, f0: float, f1: float) -> np.ndarray:
    """Time-varying one-pole low-pass, cutoff exponentially sweeping f0 -> f1."""
    n = len(x)
    cut = f0 * (f1 / f0) ** (np.arange(n) / max(1, n - 1))
    a = np.exp(-2 * np.pi * cut / SR)
    y = np.zeros(n)
    acc = 0.0
    for i in range(n):
        acc = a[i] * acc + (1 - a[i]) * x[i]
        y[i] = acc
    return y


def _fade(sig: np.ndarray, fin: float, fout: float) -> np.ndarray:
    n = len(sig)
    env = np.ones(n)
    a, b = int(fin * SR), int(fout * SR)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if b > 0:
        env[-b:] = np.linspace(1, 0, b)
    return sig * env


def render(out_dir: str, seed: int = 7) -> Dict[str, str]:
    rng = np.random.default_rng(seed)
    n = int(DUR * SR)
    stems = {k: np.zeros(n) for k in ("drums", "bass", "vocals", "other")}
    other, drums, bass, vocals = stems["other"], stems["drums"], stems["bass"], stems["vocals"]

    # --- other: drone 0-24 ------------------------------------------------------
    drone = _tone(55.0, 24.0, 0.07, harmonics=(1.0, 0.5, 0.25)) + _onepole_lp_sweep(rng.standard_normal(int(24 * SR)) * 0.03, 400, 400)
    _place(other, 0.0, _fade(drone, 2.0, 0.05))
    # piano plucks 8-24 on beats 1 & 3
    seq = ["D4", "F4", "A4", "D5", "A4", "F4"]
    k = 0
    for bar_start in np.arange(8.0, 24.0, 2.0):
        for off in (0.0, 1.0):
            _place(other, bar_start + off, _tone(D[seq[k % len(seq)]], 1.2, 0.22, harmonics=(1.0, 0.4, 0.2, 0.1), tau=0.5))
            k += 1
    # riser 20-24: noise sweep rising in level and brightness + pitch sweep
    rn = int(4.0 * SR)
    sweep_noise = _onepole_lp_sweep(rng.standard_normal(rn), 250.0, 7000.0) * np.linspace(0.02, 0.5, rn)
    tt = _t(rn)
    sweep_tone = 0.12 * np.linspace(0.2, 1.0, rn) * np.sin(2 * np.pi * (200.0 * (8.0 ** (tt / 4.0))) * tt)
    _place(other, 20.0, sweep_noise + sweep_tone)
    # hit 24.0: noise burst (impact body in drums)
    _place(other, 24.0, _noise_burst(0.6, 0.6, 0.08, rng=rng))
    # pull-back pad 24.1-26.0 (quiet, sustained)
    _place(other, 24.1, _fade(_tone(D["D3"], 1.9, 0.14, harmonics=(1.0, 0.6)) + _tone(D["A3"], 1.9, 0.09), 0.05, 0.05))
    # drop 26-36: big pad per bar + stab on beat 1
    chords = [("D3", "F3", "A3"), ("D3", "F3", "A3"), ("G3", "D3", "F3"), ("A2", "D3", "F3")]
    for i, bar_start in enumerate(np.arange(26.0, 35.5, 2.0)):
        notes = chords[i % 4]
        dur = min(2.0, 35.5 - bar_start)
        pad = sum(_tone(D[nm], dur, 0.08, harmonics=(1.0, 0.5, 0.33, 0.25, 0.2, 0.16), vib=5.0) for nm in notes)
        _place(other, bar_start, _fade(pad, 0.02, 0.02))
        _place(other, bar_start, _tone(D[notes[0]] * 2, 0.3, 0.25, harmonics=(1.0, 0.7, 0.5, 0.3), tau=0.12))
    # button 36.0 + tail ring-out
    _place(other, 36.0, _noise_burst(0.6, 0.7, 0.08, rng=rng))
    tail = sum(_tone(D[nm], 6.0, 0.09, harmonics=(1.0, 0.5, 0.33, 0.25), vib=5.0, tau=2.2) for nm in ("D3", "F3", "A3", "D4"))
    _place(other, 36.0, tail)

    # --- drums --------------------------------------------------------------------
    def kick(t0):
        nn = int(0.2 * SR)
        tt = _t(nn)
        _place(drums, t0, 0.9 * np.sin(2 * np.pi * (120 * np.exp(-tt * 20) + 50) * tt) * _env_decay(nn, 0.07))

    def hat(t0, amp=0.15):
        _place(drums, t0, _noise_burst(0.05, amp, 0.012, hp=True, rng=rng))

    def snare(t0, amp=0.5):
        _place(drums, t0, _noise_burst(0.12, amp, 0.03, rng=rng) + _tone(190.0, 0.12, amp * 0.4, tau=0.03))

    def impact(t0):
        nn = int(1.4 * SR)
        tt = _t(nn)
        _place(drums, t0, 0.95 * np.sin(2 * np.pi * (45 + 60 * np.exp(-tt * 12)) * tt) * _env_decay(nn, 0.45))

    for b in np.arange(16.0, 24.0, BEAT):
        kick(b)
        hat(b)
        hat(b + BEAT / 2)
    # accelerating snare roll 22-24
    for t0 in np.arange(22.0, 23.0, BEAT / 4):
        snare(t0, amp=0.18 + 0.25 * (t0 - 22.0))
    for t0 in np.arange(23.0, 24.0, BEAT / 8):
        snare(t0, amp=0.45 + 0.4 * (t0 - 23.0))
    impact(24.0)
    for b in np.arange(26.0, 35.5, BEAT):
        kick(b)
        hat(b, 0.12)
        hat(b + BEAT / 2, 0.12)
        beat_in_bar = int(round((b - 26.0) / BEAT)) % 4
        if beat_in_bar in (1, 3):
            snare(b, 0.55)
    impact(36.0)

    # --- bass ---------------------------------------------------------------------
    for b in np.arange(16.0, 24.0, BEAT):
        _place(bass, b, _fade(_tone(D["D2"], 0.45, 0.22, harmonics=(1.0, 0.3)), 0.01, 0.05))
    for i, b in enumerate(np.arange(26.0, 35.5, BEAT / 2)):
        nm = "D2" if (i // 8) % 2 == 0 else "A2"
        _place(bass, b, _fade(_tone(D[nm], 0.22, 0.26, harmonics=(1.0, 0.4, 0.2)), 0.005, 0.03))

    # --- vocals (choir) 28-34 -------------------------------------------------------
    for i, b in enumerate(np.arange(28.0, 34.0, 2.0)):
        nm = ["A3", "G3", "F3"][i % 3]
        ch = _tone(D[nm], 2.0, 0.34, harmonics=(1.0, 0.8, 0.6, 0.9, 0.4, 0.3), vib=5.5)
        _place(vocals, b, _fade(ch, 0.15 if i == 0 else 0.02, 0.15 if i == 2 else 0.02))

    # --- mix / normalise -------------------------------------------------------------
    mix = sum(stems.values())
    g = 0.9 / max(1e-9, float(np.max(np.abs(mix))))
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, s in stems.items():
        p = os.path.join(out_dir, f"{name}.wav")
        sf.write(p, (s * g).astype(np.float32), SR)
        paths[name] = p
    mix_path = os.path.join(out_dir, "mix.wav")
    sf.write(mix_path, (mix * g).astype(np.float32), SR)
    paths["mix"] = mix_path

    beats = [round(float(b), 3) for b in np.arange(0.0, DUR, BEAT)]
    struct = {"bpm": BPM, "beats": beats, "downbeats": beats[::4],
              "segments": [{"start": s, "end": e, "label": lab} for s, e, lab, _ in GROUND_TRUTH["sections"]]}
    sp = os.path.join(out_dir, "structure.json")
    with open(sp, "w") as f:
        json.dump(struct, f)
    paths["structure"] = sp
    return paths


if __name__ == "__main__":
    import sys
    print(render(sys.argv[1] if len(sys.argv) > 1 else "synth_cue"))
