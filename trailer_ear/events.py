"""Detectors for the moments a trailer editor actually cuts on.

  hits        accents strong enough to carry a cut; ranked by *impact*, where a
              hit that lands after near-silence is worth far more than one
              inside a wall of sound
  dropouts    negative space: silence, pull-backs (drums leave, pad stays),
              breaths — where VO, a line, or a single SFX goes
  risers      multi-bar builds in loudness / brightness / onset density that
              resolve into a hit or a new section
  stem events drums / bass / vocals / other entering or leaving (needs stems)
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import librosa

from .features import Frames, FPS, SILENCE_DBFS, smooth
from .grid import nearest, snap
from .schema import Grid, Hit, Dropout, Riser, StemEvent


# ----------------------------------------------------------------------------
# hits
# ----------------------------------------------------------------------------

def detect_hits(fr: Frames, grid: Grid, section_starts: Sequence[float],
                min_strength: float = 0.30, max_hits: int = 48) -> List[Hit]:
    env = fr.hit_env
    beat_len = 60.0 / grid.bpm if grid.bpm > 0 else 0.5
    wait = max(3, int(round(0.25 * FPS)))
    flux_peaks = librosa.util.peak_pick(env, pre_max=wait, post_max=wait, pre_avg=int(FPS), post_avg=int(FPS * 0.5),
                                        delta=0.10, wait=wait)
    # second candidate source: loudness peaks — catches a hit at the top of a riser, where spectral flux is blind
    loud_peaks = librosa.util.peak_pick(fr.loud_fast, pre_max=wait, post_max=wait, pre_avg=int(FPS * 0.5),
                                        post_avg=int(FPS * 0.5), delta=0.03, wait=wait)
    cands = {int(p) for p in flux_peaks}
    for p in loud_peaks:
        lo, hi = max(0, int(p) - 4), min(len(env), int(p) + 5)
        cands.add(lo + int(np.argmax(env[lo:hi])))
    hits: List[Hit] = []
    d = fr.duration
    for p in sorted(cands):
        if hits and float(fr.times[p]) - hits[-1].time < 0.12:
            continue
        t = float(fr.times[p])
        flux_strength = float(np.max(env[max(0, p - 2): p + 3]))
        # loudness context: the half second before, the transient itself, the second after.
        before = fr.mean_between(fr.loud_fast, max(0.0, t - 0.5), max(0.0, t - 0.08))
        peak = float(np.max(fr.loud_fast[p: max(p + 1, fr.frame(min(d, t + 0.25)))]))
        after = fr.mean_between(fr.loud_fast, min(d - 0.1, t + 0.5), min(d, t + 1.5))
        # contrast: a hit changes the loudness picture — it arrives out of a dip, or it is followed by one.
        contrast = max(0.0, peak - before, peak - after)
        if t < 0.6:   # the file's own leading silence is not a dip an editor can exploit: keep the hit, cap its bonus
            contrast = min(contrast, 0.3)
        strength = max(flux_strength, min(1.0, contrast / 0.4))
        if strength < min_strength:
            continue
        before_db = fr.mean_between(fr.loud_db, max(0.0, t - 0.5), max(0.0, t - 0.08))
        peak_db = float(np.max(fr.loud_db[p: max(p + 1, fr.frame(min(d, t + 0.25)))]))
        dip = max(0.0, peak_db - before_db) if t >= 0.6 else min(12.0, max(0.0, peak_db - before_db))
        preceded = dip >= 10.0
        low = float(np.max(fr.low_energy[p: max(p + 1, fr.frame(min(d, t + 0.25)))]))
        on_db = _near(grid.downbeats, t, 0.08)
        on_ph = _near([ph[0] for ph in grid.phrases], t, 0.08)
        on_sec = _near(section_starts, t, 0.15)
        impact = strength * (0.7 + 0.3 * low) * (1.0 + 1.5 * min(contrast, 0.8)) \
            * (1.0 + 0.25 * on_db + 0.25 * on_ph + 0.3 * on_sec)
        hits.append(Hit(time=round(t, 3), strength=round(strength, 3), impact=impact,
                        preceded_by_dip=preceded, dip_depth_db=round(dip, 1),
                        on_downbeat=on_db, on_phrase=on_ph, on_section_boundary=on_sec))
    if not hits:
        return hits
    m = max(h.impact for h in hits)
    for h in hits:
        h.impact = round(h.impact / m, 3)
    hits.sort(key=lambda h: -h.impact)
    hits = hits[:max_hits]
    hits.sort(key=lambda h: h.time)
    _mark_button(fr, hits)
    _mark_clusters(hits, beat_len)
    return hits


def _mark_button(fr: Frames, hits: List[Hit]) -> None:
    """The button: the last big hit, after which the cue only rings out.  Late hits are tried by impact; the
    first one with nothing bigger after it whose aftermath decays - in loudness, or in rhythm (the onset
    density collapses: a long held chord after the final hit is still a button) - wins."""
    d = fr.duration
    late = [h for h in hits if h.time >= 0.8 * d and h.strength >= 0.4]
    for cand in sorted(late, key=lambda h: -h.impact):
        t = cand.time
        if any(h.time > t and (h.strength > cand.strength or h.impact > cand.impact + 0.1) for h in hits):
            continue
        early = fr.mean_between(fr.loud_fast, min(d - 0.3, t + 0.2), min(d - 0.1, t + 1.0))
        later = fr.mean_between(fr.loud_fast, min(d - 0.2, t + 2.0), min(d, t + 4.0))
        far = fr.mean_between(fr.loud_fast, min(d - 0.2, t + 4.0), min(d, t + 8.0))
        dens_after = fr.mean_between(fr.density, min(d - 0.2, t + 0.5), min(d, t + 4.0))
        dens_rest = fr.mean_between(fr.density, min(d - 0.2, t + 0.5), d)
        # the rhythm is gone for good (a held chord ringing out), not a stutter of hit-silence-hit before the real drop
        rhythm_gone = dens_after < 0.15 and dens_rest < 0.25 and not any(h.time > t + 1.0 and h.impact >= 0.6 for h in hits)
        ref = max(early, 1e-3)
        decays = (later < early - 0.08 or later < 0.7 * ref or far < 0.6 * ref or (d - t) <= 3.0 or rhythm_gone)
        if decays:
            cand.is_button = True
            return


def _mark_clusters(hits: List[Hit], beat_len: float) -> None:
    cid = 0
    i = 0
    while i < len(hits):
        j = i
        gaps = []
        while j + 1 < len(hits):
            g = hits[j + 1].time - hits[j].time
            if g <= 0.8 * beat_len + 0.05 and hits[j + 1].strength >= 0.35 and (not gaps or 0.6 <= g / gaps[-1] <= 1.6):
                gaps.append(g)
                j += 1
            else:
                break
        if j - i >= 1:
            for k in range(i, j + 1):
                hits[k].cluster_id = cid
            cid += 1
        i = j + 1


def _near(times: Sequence[float], t: float, tol: float) -> bool:
    n = nearest(list(times), t)
    return n is not None and abs(n - t) <= tol


# ----------------------------------------------------------------------------
# dropouts
# ----------------------------------------------------------------------------

def detect_dropouts(fr: Frames, hits: Sequence[Hit], depth_db: float = 12.0, min_dur: float = 0.35) -> List[Dropout]:
    loud = smooth(fr.loud_db, 0.1)
    slow = smooth(fr.loud_db, 1.0)
    n = len(loud)
    w0, w1 = int(4.5 * FPS), int(0.5 * FPS)     # reference = max of slow loudness in [t-4.5s, t-0.5s]
    ref = np.full(n, -120.0)
    for i in range(n):
        a, b = max(0, i - w0), max(0, i - w1)
        if b > a:
            ref[i] = np.max(slow[a:b])
    depth = ref - loud
    # ignore anything before the first real sound
    first_sound = int(np.argmax(fr.loud_db > SILENCE_DBFS)) if np.any(fr.loud_db > SILENCE_DBFS) else 0
    mask = depth >= depth_db
    mask[: first_sound + int(0.5 * FPS)] = False

    regions = _runs(mask, min_frames=int(min_dur * FPS), merge_gap=int(0.15 * FPS))
    out: List[Dropout] = []
    for a, b in regions:
        s, e = float(fr.times[a]), float(fr.times[min(b, n - 1)])
        if e >= fr.duration - 0.25:            # trailing fade-out is the tail, not a dropout
            continue
        mean_db = float(np.mean(fr.loud_db[a:b]))
        remaining = fr.sounding_stems_between(s, e, frac=0.5)
        if "drums" in remaining and float(np.max(fr.stems["drums"].onset_env[a:b])) < 0.2:
            # Demucs routes sub booms and impact tails to 'drums'; with no transients it is a sub, not a kit
            remaining = ["sub" if r == "drums" else r for r in remaining]
        if mean_db < SILENCE_DBFS:
            kind = "silence"
        elif fr.stems and "drums" not in remaining and remaining:
            kind = "pull_back"
        else:
            kind = "breath"
        follows = any(0.0 <= s - h.time <= 0.6 for h in hits)
        out.append(Dropout(start=round(s, 3), end=round(e, 3), kind=kind, depth_db=round(float(np.max(depth[a:b])), 1),
                           remaining_stems=remaining, follows_hit=follows, duration=round(e - s, 3)))
    return out


def _runs(mask: np.ndarray, min_frames: int, merge_gap: int) -> List[tuple]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    return [(a, b) for a, b in runs if b - a >= min_frames]


# ----------------------------------------------------------------------------
# risers
# ----------------------------------------------------------------------------

def detect_risers(fr: Frames, grid: Grid, hits: Sequence[Hit], section_starts: Sequence[float],
                  dropouts: Sequence[Dropout] = ()) -> List[Riser]:
    bar = (60.0 / grid.bpm) * grid.time_signature if grid.bpm > 0 else 2.0
    loud = smooth(fr.loud_fast, 0.5)
    anchors = [(h.time, "hit") for h in hits if h.impact >= 0.5] + [(s, "section") for s in section_starts if s > 1.0]
    anchors.sort()
    strong = sorted(h.time for h in hits if h.impact >= 0.5)
    risers: List[Riser] = []
    feats = (("loudness", loud, 0.12), ("brightness", fr.brightness, 0.06), ("density", fr.density, 0.12))
    # composite "tension" curve: z-scored mean of the three, used to pick the riser's start
    comp = np.mean([_z(loud), _z(fr.brightness), _z(fr.density)], axis=0)
    for e, kind in anchors:
        # a riser lives between the previous strong event and this one; it never spans a hit or a breath
        prev_hit = max([t for t in strong if t < e - 0.3], default=-1.0)
        prev_drop = max([dd.end for dd in dropouts if dd.end < e - 0.3], default=-1.0)
        s_min = max(0.2, prev_hit + 0.2, prev_drop, e - 8.0 * bar)
        a, b = fr.frame(s_min), fr.frame(e - 0.08)
        if b - a < int(1.0 * bar * FPS):
            continue
        seg = comp[a:b]
        base = float(np.percentile(seg, 10))
        top = float(np.percentile(seg[-max(2, len(seg) // 4):], 90))
        if top - base < 0.4:                     # not enough tension gained to call it a build
            continue
        knee = base + 0.10 * (top - base)        # the last moment the curve was still near its floor
        below = np.flatnonzero(seg <= knee)
        if below.size == 0:
            continue
        s = float(fr.times[a + int(below[-1])])
        if e - s < 1.0 * bar:                    # shorter than a bar is a swell, not a riser
            continue
        a2 = fr.frame(s)
        if not _distributed(comp[a2:b]):
            continue
        cues = []
        for name, arr, thr in feats:
            seg2 = arr[a2:b]
            k = max(1, len(seg2) // 10)
            if float(np.mean(seg2[-k:]) - np.mean(seg2[:k])) >= thr and _corr(seg2) >= 0.6:
                cues.append(name)
        if len(cues) >= 2:
            risers.append(Riser(start=round(s, 3), end=round(e, 3), duration=round(e - s, 3), cues=cues,
                                resolves_to=kind, resolve_time=round(e, 3)))
    # dedupe overlapping risers that resolve to the same moment
    out: List[Riser] = []
    for r in sorted(risers, key=lambda r: (r.end, -r.duration)):
        if out and abs(out[-1].end - r.end) < 0.3:
            continue
        out.append(r)
    return out


def _distributed(seg: np.ndarray, quarters: int = 4, max_share: float = 0.7) -> bool:
    """True if the rise is spread over the window (a build), not one step (an entrance)."""
    q = np.array_split(seg, quarters)
    means = np.array([np.mean(x) for x in q])
    jumps = np.diff(means)
    total = float(means[-1] - means[0])
    if total <= 0:
        return False
    if np.any(jumps < -0.35 * total):          # a real dip in the middle: not a build
        return False
    return float(np.max(jumps)) / total <= max_share


def _z(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-6 else 1.0)


def _corr(seg: np.ndarray) -> float:
    if len(seg) < 3 or np.std(seg) < 1e-6:
        return 0.0
    x = np.arange(len(seg))
    return float(np.corrcoef(x, seg)[0, 1])


# ----------------------------------------------------------------------------
# stem events
# ----------------------------------------------------------------------------

def detect_stem_events(fr: Frames, grid: Grid, min_state: float = 0.25) -> List[StemEvent]:
    events: List[StemEvent] = []
    min_frames = max(1, int(min_state * FPS))
    for name, sf in fr.stems.items():
        state = _hysteresis(sf.activity, on=0.6, off=0.4)
        state = _remove_short_runs(state, min_frames)
        for i in range(1, len(state)):
            if state[i] != state[i - 1]:
                t, snapped = snap(grid.beats, float(fr.times[i]), 0.12)
                events.append(StemEvent(time=round(t, 3), stem=name, kind="in" if state[i] else "out", snapped_to_beat=snapped))
    events.sort(key=lambda e: e.time)
    return events


def _hysteresis(act: np.ndarray, on: float, off: float) -> np.ndarray:
    out = np.zeros(len(act), dtype=bool)
    s = bool(act[0] > on)
    for i, v in enumerate(act):
        if s and v < off:
            s = False
        elif not s and v > on:
            s = True
        out[i] = s
    return out


def _remove_short_runs(state: np.ndarray, min_frames: int) -> np.ndarray:
    """Flip any run shorter than min_frames (except the first/last) so flicker never becomes an event."""
    out = state.copy()
    changed = True
    while changed:
        changed = False
        idx = np.flatnonzero(np.diff(out.astype(int))) + 1
        bounds = [0] + idx.tolist() + [len(out)]
        for k in range(1, len(bounds) - 2):
            a, b = bounds[k], bounds[k + 1]
            if b - a < min_frames:
                out[a:b] = ~out[a:b]
                changed = True
                break
    return out
