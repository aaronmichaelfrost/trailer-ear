"""Sections -> energy arc -> trailer-functional labels -> shot-length guidance.

Labels are *cue-relative*.  Real trailer cues are compressed: an absolute energy threshold called a
sparse hits-over-drone opening "back end" because it sat at 0.76 track-relative energy.  So "back end"
means the top of *this cue's* arc, "build" means driving but below it, and "front end" means no pulse
to cut to.  "Pulse" comes from the grid's audible-beat test, not from the Demucs drums stem, which
on trailer cues also carries sub booms, impact tails and noise sweeps.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .features import Frames, FPS
from .grid import snap
from .schema import Grid, Section, Hit, Dropout


def build_sections(fr: Frames, grid: Grid, segments: Sequence[Tuple[float, float, str]],
                   hits: Sequence[Hit], dropouts: Sequence[Dropout]) -> List[Section]:
    segs = _split_after_hole(list(segments), grid, dropouts)
    segs = _split_at_button(segs, hits, fr.duration)
    segs = _split_tail(segs, fr, grid, hits)
    secs: List[Section] = []
    for s, e, form in segs:
        a, b = fr.frame(s), max(fr.frame(e), fr.frame(s) + 1)
        en = fr.energy_rel[a:b]
        slope = _slope(en) * (len(en) / max(e - s, 1e-3))  # per frame -> per second
        change = slope * (e - s)
        trend = "rising" if change > 0.12 else "falling" if change < -0.12 else "flat"
        secs.append(Section(start=round(s, 3), end=round(e, 3), form_label=form, functional_label="bridge",
                            energy_mean=round(float(np.mean(en)), 3), energy_trend=trend, energy_slope=round(float(slope), 4),
                            stems_active=fr.active_stems_between(s, e), hit_count=sum(1 for h in hits if s <= h.time < e),
                            density_mean=round(float(np.mean(fr.density[a:b])), 3), pulse=round(_pulse_fraction(grid, s, e), 3)))
    _label_functional(secs, hits, dropouts, fr, grid)
    _shot_lengths(secs, grid)
    return secs


def _split_at_button(segs, hits: Sequence[Hit], duration: float):
    btn = next((h for h in hits if h.is_button), None)
    if not btn:
        return segs
    out = []
    for s, e, form in segs:
        if s < btn.time < e and (btn.time - s) > 1.0 and (e - btn.time) > 0.5:
            out.append((s, btn.time, form))
            out.append((btn.time, e, form))
        else:
            out.append((s, e, form))
    return out


def _split_after_hole(segs, grid: Grid, dropouts: Sequence[Dropout]):
    """A long segment that *opens* with a hole (a dropout >= 2 s starting within 2 s of its start) is
    "pull-back, then the next section": the structure model put its boundary at the hit before the hole."""
    bar = (60.0 / grid.bpm) * grid.time_signature if grid.bpm else 2.0
    out = []
    for s, e, form in segs:
        hole = next((d for d in dropouts if d.duration >= 2.0 and 0.0 <= d.start - s <= 2.0), None)
        if hole is None or e - s <= 12.0:
            out.append((s, e, form))
            continue
        t, _ = snap(grid.downbeats, hole.end, 0.5 * bar)
        if t - s < 2.0 or e - t < 4.0:
            out.append((s, e, form))
            continue
        out.append((s, t, form))
        out.append((t, e, form))
    return out


def _split_tail(segs, fr: Frames, grid: Grid, hits: Sequence[Hit]):
    """A last segment that holds a loud plateau and then fades out is "back end + tail", not one section."""
    if not segs:
        return segs
    s, e, form = segs[-1]
    btn = next((h for h in hits if h.is_button), None)
    if e - s < 6.0 or (btn is not None and btn.time >= s - 0.3):
        return segs
    a, b = fr.frame(s), fr.frame(e)
    en = fr.energy_rel[a:b]
    if len(en) < 20:
        return segs
    plateau = float(np.percentile(en, 90))
    tail_level = float(np.mean(en[-max(1, int(1.0 * FPS)):]))
    if plateau < 0.6 or tail_level > 0.35:
        return segs
    above = np.flatnonzero(en >= 0.75 * plateau)
    if above.size == 0:
        return segs
    t = float(fr.times[a + int(above[-1])])
    bar = (60.0 / grid.bpm) * grid.time_signature if grid.bpm else 2.0
    t, _ = snap(grid.downbeats, t, 0.5 * bar)
    if t - s < 2.0 or e - t < 2.0:
        return segs
    return segs[:-1] + [(s, t, form), (t, e, form)]


def _pulse_fraction(grid: Grid, s: float, e: float) -> float:
    if e <= s:
        return 0.0
    free = sum(max(0.0, min(b, e) - max(a, s)) for a, b in grid.free_time_regions)
    return max(0.0, 1.0 - free / (e - s))


def _label_functional(secs: List[Section], hits: Sequence[Hit], dropouts: Sequence[Dropout], fr: Frames, grid: Grid) -> None:
    n = len(secs)
    btn = next((h for h in hits if h.is_button), None)
    stems_known = bool(fr.stems)
    # cue-relative intensity: the loudest, busiest sections define what "the drop" means for this cue
    inten = [0.7 * s.energy_mean + 0.3 * s.density_mean for s in secs]
    peak = max(inten) if inten else 0.0

    def climax(i: int) -> bool:
        return inten[i] >= peak - 0.12 and secs[i].energy_mean >= 0.62

    def pulse(s: Section) -> bool:
        return s.pulse >= 0.5 or s.density_mean >= 0.45

    def driving(s: Section) -> bool:
        # a busy ostinato without a kit still drives; the drums stem is only required when onsets are sparse
        return pulse(s) and s.density_mean >= 0.3 and (not stems_known or "drums" in s.stems_active or s.density_mean >= 0.4)

    labels: List[str] = []
    for i, sec in enumerate(secs):
        prev = secs[i - 1] if i > 0 else None
        nxt = secs[i + 1] if i + 1 < n else None
        dur = sec.end - sec.start
        ends_on_hit = any(abs(h.time - sec.end) < 0.25 and h.impact >= 0.4 for h in hits)
        starts_after_hit = any(abs(h.time - sec.start) < 0.25 and h.impact >= 0.5 for h in hits)
        big_dropout_inside = any(d.start >= sec.start and d.end <= sec.end and d.duration >= 0.5 * dur for d in dropouts)
        start_energy = fr.mean_between(fr.energy_rel, sec.start, min(sec.end, sec.start + 2.0))
        a, b = fr.frame(sec.start), max(fr.frame(sec.end), fr.frame(sec.start) + 1)
        peak80 = float(np.percentile(fr.energy_rel[a:b], 80))
        later_climax = any(climax(j) for j in range(i + 1, n))
        # the end of the back end often dips before the button: still the back end if it starts and peaks up there
        in_climax_zone = climax(i) or (bool(labels) and labels[-1] == "back_end" and start_energy >= 0.6
                                       and 0.7 * peak80 + 0.3 * sec.density_mean >= peak - 0.12)
        drop = (prev.energy_mean - start_energy) if prev is not None else 0.0          # how it *starts*
        drop_mean = (prev.energy_mean - sec.energy_mean) if prev is not None else 0.0   # how it sits overall

        if btn and abs(sec.start - btn.time) < 0.3:
            lab = "button" if dur <= 4.0 else "tail"
        elif i == n - 1 and sec.energy_trend != "rising" and sec.energy_mean < 0.45:
            lab = "tail"
        elif i == 0 and sec.energy_mean < 0.45:
            lab = "cold_open"
        elif prev is not None and dur <= 16.0 and (
                ((drop >= 0.22 or drop_mean >= 0.3 or big_dropout_inside)
                 and (starts_after_hit or big_dropout_inside or drop >= 0.3 or drop_mean >= 0.4
                      or (driving(prev) and not driving(sec))))
                # the pulse stops while the level holds: the hold before the button is a pull-back too
                or (driving(prev) and not driving(sec) and dur <= 8.0 and sec.energy_trend != "rising")):
            lab = "pull_back"
        elif sec.energy_trend == "rising" and (ends_on_hit or (nxt is not None and nxt.energy_mean > sec.energy_mean + 0.12)):
            lab = "build"
        elif in_climax_zone:
            lab = "back_end"
        elif driving(sec) and later_climax and sec.energy_mean >= 0.45:
            lab = "build"            # driving, but below this cue's drop: the escalation act
        elif not driving(sec) and sec.energy_trend != "rising":
            lab = "front_end"        # melodic / atmospheric statement with no pulse to cut to
        elif sec.energy_trend == "rising":
            lab = "build"
        else:
            lab = "bridge"
        labels.append(lab)
        sec.functional_label = lab


def _shot_lengths(secs: List[Section], grid: Grid) -> None:
    beat = 60.0 / grid.bpm if grid.bpm else 0.5
    bar = beat * grid.time_signature
    for sec in secs:
        lab, e = sec.functional_label, sec.energy_mean
        if lab in ("tail", "button"):
            lo, hi = 3.0, 8.0
        elif lab == "pull_back":
            lo, hi = 1.5, 4.0
        elif e < 0.3:
            lo, hi = 2.0, 6.0
        elif e < 0.55:
            lo, hi = bar, 2 * bar
        elif e < 0.8:
            lo, hi = 0.5 * bar, bar
        else:
            lo, hi = beat, 0.5 * bar
        sec.shot_length_s = [round(lo, 2), round(hi, 2)]
        sec.shot_length_beats = [round(lo / beat, 2), round(hi / beat, 2)]


def _slope(y: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    denom = float(np.dot(x, x))
    return float(np.dot(x, y - y.mean()) / denom) if denom > 0 else 0.0
