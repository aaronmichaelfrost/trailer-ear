"""Frame-level signal features for the mix and (optionally) each stem.

Everything is computed on one common frame grid (sr=22050, hop=512 -> ~43 fps)
so detectors can index all curves by the same frame number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import librosa

SR = 22050
HOP = 512
N_FFT = 2048
FPS = SR / HOP  # ~43.07 frames per second

SILENCE_DBFS = -45.0      # below this the mix is "silent" for trailer purposes
STEM_ACTIVE_DBFS = -38.0  # a stem louder than this counts as present


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def smooth(x: np.ndarray, seconds: float) -> np.ndarray:
    """Centered moving average; seconds -> frames."""
    n = max(1, int(round(seconds * FPS)))
    if n <= 1:
        return x.copy()
    kernel = np.ones(n) / n
    pad = n // 2
    xp = np.pad(x, (pad, n - 1 - pad), mode="edge")
    return np.convolve(xp, kernel, mode="valid")


def smooth_asym(x: np.ndarray, past_seconds: float, future_seconds: float) -> np.ndarray:
    """Moving average over [t - past, t + future]: entries lag by at most `future`, exits by `past`."""
    n_past, n_fut = int(round(past_seconds * FPS)), int(round(future_seconds * FPS))
    n = n_past + n_fut + 1
    kernel = np.ones(n) / n
    xp = np.pad(x, (n_past, n_fut), mode="edge")
    return np.convolve(xp, kernel, mode="valid")


def db_to_01(db: np.ndarray, ref_db: float, range_db: float = 50.0) -> np.ndarray:
    return np.clip((db - (ref_db - range_db)) / range_db, 0.0, 1.0)


def rms_db(y: np.ndarray) -> np.ndarray:
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP, center=True)[0]
    return librosa.amplitude_to_db(rms, ref=1.0, amin=1e-6, top_db=None)


@dataclass
class StemFrames:
    loud_db: np.ndarray
    activity: np.ndarray      # 0..1 smoothed presence
    onset_env: np.ndarray     # 0..1


@dataclass
class Frames:
    sr: int
    hop: int
    times: np.ndarray
    duration: float
    # mix
    loud_db: np.ndarray           # absolute dBFS-ish, unsmoothed
    loud_fast: np.ndarray         # 0..1, 0.1 s smoothing (for dips / hits)
    energy: np.ndarray            # 0..1 absolute (50 dB below track peak = 0), 1.5 s smoothing
    energy_rel: np.ndarray        # 0..1 relative to the track's own 5th..95th percentile range (use for labels)
    hit_env: np.ndarray           # 0..1 composite transient envelope: spectral flux + low-band flux (+ drums stem)
    onset_env: np.ndarray         # 0..1 normalised spectral flux
    onset_frames: np.ndarray      # detected onsets (frame idx)
    density: np.ndarray           # 0..1 onsets/sec, 1 s smoothing
    brightness: np.ndarray        # 0..1 log spectral centroid, 0.5 s smoothing
    low_energy: np.ndarray        # 0..1 sub/low band loudness (impacts, sub-drops)
    chroma: np.ndarray            # 12 x T
    stems: Dict[str, StemFrames] = field(default_factory=dict)
    peak_db: float = 0.0

    # -- helpers -------------------------------------------------------------
    def frame(self, t: float) -> int:
        return int(np.clip(round(t * FPS), 0, len(self.times) - 1))

    def at(self, arr: np.ndarray, t: float) -> float:
        return float(arr[self.frame(t)])

    def mean_between(self, arr: np.ndarray, t0: float, t1: float) -> float:
        a, b = self.frame(t0), self.frame(t1)
        if b <= a:
            return float(arr[a])
        return float(np.mean(arr[a:b]))

    def sounding_stems_between(self, t0: float, t1: float, frac: float = 0.5) -> list:
        """Stems whose *instantaneous* level is above the presence threshold for >= frac of the span."""
        out = []
        a, b = self.frame(t0), max(self.frame(t1), self.frame(t0) + 1)
        for name, sf in self.stems.items():
            if np.mean(sf.loud_db[a:b] > STEM_ACTIVE_DBFS) >= frac:
                out.append(name)
        return out

    def active_stems_between(self, t0: float, t1: float, frac: float = 0.5) -> list:
        out = []
        for name, sf in self.stems.items():
            a, b = self.frame(t0), max(self.frame(t1), self.frame(t0) + 1)
            if np.mean(sf.activity[a:b] > 0.5) >= frac:
                out.append(name)
        return out


def _onset_env(y: np.ndarray, sr: int) -> np.ndarray:
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    ref = np.percentile(env, 99.5) if np.any(env > 0) else 1.0
    return np.clip(env / max(ref, 1e-9), 0.0, 1.0)


def compute_frames(y: np.ndarray, sr: int = SR, stems: Optional[Dict[str, np.ndarray]] = None) -> Frames:
    n_frames = 1 + len(y) // HOP
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=HOP)
    duration = len(y) / sr

    loud_db = rms_db(y)
    loud_db = _fit(loud_db, n_frames)
    peak_db = float(np.max(loud_db))
    loud01 = db_to_01(loud_db, ref_db=peak_db, range_db=50.0)
    loud_fast = smooth(loud01, 0.1)
    energy = smooth(loud01, 1.5)

    onset_env = _fit(_onset_env(y, sr), n_frames)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=HOP, units="frames",
        backtrack=False, pre_max=2, post_max=2, pre_avg=8, post_avg=8, delta=0.05, wait=1,
    )
    impulses = np.zeros(n_frames)
    impulses[np.clip(onset_frames, 0, n_frames - 1)] = 1.0
    density = smooth(impulses, 1.0) * FPS           # onsets per second
    density = np.clip(density / max(np.percentile(density, 99), 1e-9), 0, 1)

    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    cent = _fit(cent, n_frames)
    lo, hi = np.log2(200.0), np.log2(8000.0)
    brightness = np.clip((np.log2(np.maximum(cent, 1.0)) - lo) / (hi - lo), 0, 1)
    brightness = smooth(brightness, 0.5)

    # low band (20-150 Hz) loudness: impacts, braams, sub drops
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band = (freqs >= 20) & (freqs <= 150)
    low = _fit(S[band].mean(axis=0), n_frames)
    low_db = librosa.amplitude_to_db(low, ref=1.0, amin=1e-6, top_db=None)
    low_energy = smooth(db_to_01(low_db, ref_db=float(np.max(low_db)), range_db=50.0), 0.1)

    low_flux = np.maximum(0.0, np.diff(smooth(low_db, 0.05), prepend=low_db[0]))
    low_flux = np.clip(low_flux / max(np.percentile(low_flux, 99.5), 1e-9), 0, 1)
    hit_env = np.clip(0.6 * onset_env + 0.4 * low_flux, 0, 1)

    p5, p95 = np.percentile(energy, 5), np.percentile(energy, 95)
    energy_rel = np.clip((energy - p5) / max(p95 - p5, 1e-6), 0, 1)

    chroma = librosa.feature.chroma_stft(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP)
    chroma = chroma[:, :n_frames] if chroma.shape[1] >= n_frames else np.pad(chroma, ((0, 0), (0, n_frames - chroma.shape[1])), mode="edge")

    fr = Frames(
        sr=sr, hop=HOP, times=times, duration=duration,
        loud_db=loud_db, loud_fast=loud_fast, energy=energy, energy_rel=energy_rel, hit_env=hit_env,
        onset_env=onset_env, onset_frames=onset_frames, density=density,
        brightness=brightness, low_energy=low_energy, chroma=chroma, peak_db=peak_db,
    )

    for name, ys in (stems or {}).items():
        ys = _match_len(ys, len(y))
        sdb = _fit(rms_db(ys), n_frames)
        # presence judged on ~a beat of energy, so a kick every 500 ms reads as "drums present"
        win_db = librosa.power_to_db(np.maximum(smooth_asym(librosa.db_to_power(sdb), 0.45, 0.08), 1e-12), ref=1.0, top_db=None)
        act = (win_db > STEM_ACTIVE_DBFS).astype(float)
        senv = _fit(_onset_env(ys, sr), n_frames)
        fr.stems[name] = StemFrames(loud_db=sdb, activity=smooth_asym(act, 0.15, 0.05), onset_env=senv)
        if name == "drums":
            fr.hit_env = np.clip(np.maximum(fr.hit_env, 0.5 * fr.hit_env + 0.5 * senv), 0, 1)
    return fr


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) > n:
        return x[:n]
    return np.pad(x, (0, n - len(x)), mode="edge")


def _match_len(ys: np.ndarray, n: int) -> np.ndarray:
    if len(ys) == n:
        return ys
    if len(ys) > n:
        return ys[:n]
    return np.pad(ys, (0, n - len(ys)))
