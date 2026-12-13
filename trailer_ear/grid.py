"""Beats -> downbeats -> bars -> phrases, plus a per-bar trust score.

Editors cut on phrase boundaries first, downbeats second, beats third. Trailer
cues also routinely open in free time (drones, rubato piano) where any beat
tracker is guessing, so the grid carries explicit `free_time_regions`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import librosa

from .features import Frames, FPS, HOP
from .schema import Grid


def grid_from_beats(fr: Frames, beats: Sequence[float], downbeats: Sequence[float], bpm: float,
                    section_starts: Optional[Sequence[float]] = None, phrase_len: int = 4,
                    source: str = "provided") -> Grid:
    beats = sorted(float(b) for b in beats)
    downbeats = sorted(float(d) for d in downbeats)
    if len(downbeats) < 2:
        downbeats = beats[::4] if len(beats) >= 4 else [0.0, fr.duration]

    bars = [[downbeats[i], downbeats[i + 1]] for i in range(len(downbeats) - 1)]
    if bars and bars[-1][1] < fr.duration - 0.25:
        bar_len = float(np.median([b[1] - b[0] for b in bars])) if bars else 2.0
        bars.append([downbeats[-1], min(fr.duration, downbeats[-1] + bar_len)])

    # time signature: beats per bar
    bpb = []
    for s, e in bars:
        bpb.append(sum(1 for b in beats if s - 1e-3 <= b < e - 1e-3))
    time_sig = int(np.median(bpb)) if bpb else 4
    time_sig = time_sig if time_sig in (2, 3, 4, 6) else 4

    # per-bar trust: are the beats actually salient inside this bar?
    free = []
    trusted = 0.0
    total = 0.0
    cur = None
    for s, e in bars:
        a, b = fr.frame(s), max(fr.frame(e), fr.frame(s) + 1)
        bts = [t for t in beats if s - 1e-3 <= t < e - 1e-3]
        if len(bts) >= 2:
            half = 0.5 * float(np.median(np.diff(bts)))
            offs = [t + half for t in bts]
        else:
            offs = []
        on = float(np.mean([_peak_near(fr.hit_env, fr.frame(t)) for t in bts])) if bts else 0.0
        off = float(np.mean([_peak_near(fr.hit_env, fr.frame(t)) for t in offs])) if offs else 0.0
        loud = float(np.mean(fr.loud_fast[a:b]))
        # an audible pulse: transients sit on the beats clearly more than between them
        ok = (on > 0.02) and (on > 1.3 * (off + 0.005)) and loud > 0.05
        if not ok:
            # a dense wall (8ths / 16ths everywhere) fails the on-vs-off test yet is locked: strong transients
            # *on* the beats, at least as strong as between them, with plenty of onsets around
            dens = float(np.mean(fr.density[a:b]))
            ok = on >= 0.3 and on >= off and dens >= 0.5 and loud >= 0.5
        total += e - s
        if ok:
            trusted += e - s
            if cur is not None:
                free.append(cur)
                cur = None
        else:
            cur = [s, e] if cur is None else [cur[0], e]
    if cur is not None:
        free.append(cur)
    confidence = trusted / total if total else 0.0

    phrases = _phrases(bars, section_starts or [], phrase_len)
    return Grid(bpm=float(bpm), beats=beats, downbeats=downbeats, bars=bars, phrases=phrases,
                phrase_len_bars=phrase_len, time_signature=time_sig, confidence=float(confidence),
                free_time_regions=free, source=source)


def _peak_near(env: np.ndarray, i: int, w: int = 2) -> float:
    return float(np.max(env[max(0, i - w): min(len(env), i + w + 1)]))



def _phrases(bars: List[List[float]], section_starts: Sequence[float], phrase_len: int) -> List[List[float]]:
    """Group bars into phrases, restarting the count at every section boundary."""
    if not bars:
        return []
    starts = sorted(set(round(s, 3) for s in section_starts))
    phrases = []
    group: List[List[float]] = []
    for bar in bars:
        s = bar[0]
        at_section = any(abs(s - ss) < 0.12 for ss in starts)
        if group and (len(group) >= phrase_len or at_section):
            phrases.append([group[0][0], group[-1][1]])
            group = []
        group.append(bar)
    if group:
        phrases.append([group[0][0], group[-1][1]])
    return phrases


def grid_fallback_librosa(fr: Frames, y: np.ndarray, sr: int, section_starts=None) -> Grid:
    """No structure model available: librosa beat tracking + phase-picked downbeats."""
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=fr.onset_env, sr=sr, hop_length=HOP, units="frames", trim=False)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP).tolist()
    if len(beats) < 4:
        return grid_from_beats(fr, beats, [], tempo, section_starts, source="librosa")
    # pick the downbeat phase that lands on the most low-end + onset energy
    best, best_score = 0, -1.0
    for p in range(4):
        idx = [fr.frame(t) for t in beats[p::4]]
        score = float(np.mean(fr.low_energy[idx] + fr.onset_env[idx]))
        if score > best_score:
            best, best_score = p, score
    downbeats = beats[best::4]
    return grid_from_beats(fr, beats, downbeats, tempo, section_starts, source="librosa")


def nearest(times: Sequence[float], t: float) -> Optional[float]:
    if not times:
        return None
    arr = np.asarray(times)
    return float(arr[np.argmin(np.abs(arr - t))])


def snap(times: Sequence[float], t: float, tol: float) -> tuple[float, bool]:
    n = nearest(times, t)
    if n is not None and abs(n - t) <= tol:
        return n, True
    return t, False


def in_free_time(grid: Grid, t: float) -> bool:
    return any(s <= t < e for s, e in grid.free_time_regions)
