"""Derived editing guidance: cuttability per beat, money moments, jump points."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .features import Frames
from .grid import in_free_time, nearest
from .schema import Grid, Section, Hit, Dropout, Riser, StemEvent, BeatScore, MoneyMoment, JumpPoint


def cuttability(fr: Frames, grid: Grid, sections: Sequence[Section], hits: Sequence[Hit]) -> List[BeatScore]:
    phrase_starts = [p[0] for p in grid.phrases]
    sec_starts = [s.start for s in sections]
    hit_times = [h.time for h in hits]
    hit_by_time = {h.time: h for h in hits}
    out: List[BeatScore] = []
    for b in grid.beats:
        score, reasons = 0.2, []
        if _near(grid.downbeats, b, 0.05):
            score += 0.2
            reasons.append("downbeat")
        if _near(phrase_starts, b, 0.05):
            score += 0.2
            reasons.append("phrase")
        if _near(sec_starts, b, 0.12):
            score += 0.25
            reasons.append("section")
        acc = fr.at(fr.onset_env, b)
        score += 0.25 * acc
        if acc > 0.5:
            reasons.append("accent")
        ht = nearest(hit_times, b)
        if ht is not None and abs(ht - b) <= 0.08:
            score += 0.35 * hit_by_time[ht].impact
            reasons.append("hit")
        if in_free_time(grid, b):
            score *= 0.4
            reasons.append("free-time (grid untrusted)")
        out.append(BeatScore(time=round(b, 3), score=round(min(score, 1.0), 3), reasons=reasons))
    return out


def money_moments(fr: Frames, grid: Grid, hits: Sequence[Hit], dropouts: Sequence[Dropout], risers: Sequence[Riser],
                  stem_events: Sequence[StemEvent]) -> List[MoneyMoment]:
    mm: List[MoneyMoment] = []
    dips = sorted([h for h in hits if h.preceded_by_dip], key=lambda h: -h.impact)[:3]
    for h in dips:
        mm.append(MoneyMoment(time=h.time, kind="hit_after_silence",
                              note=f"hit lands {h.dip_depth_db:.0f} dB above the second before it (impact {h.impact:.2f}): a reveal goes here"))
    btn = next((h for h in hits if h.is_button), None)
    if btn:
        mm.append(MoneyMoment(time=btn.time, kind="button", note="final hit: land the title card on this frame"))
    for r in risers:
        mm.append(MoneyMoment(time=r.end, kind="riser_release", end=None,
                              note=f"{r.duration:.1f}s build in {', '.join(r.cues)} releases here: start the escalation {r.duration:.1f}s earlier"))
    if dropouts:
        d = max(dropouts, key=lambda d: d.duration)
        rem = ", ".join(d.remaining_stems) if d.remaining_stems else "nothing"
        mm.append(MoneyMoment(time=d.start, end=d.end, kind="longest_breath",
                              note=f"{d.duration:.1f}s {d.kind} ({rem} remains): room for a line of VO or one SFX"))
    t_pulse = pulse_arrival(fr, grid)
    if t_pulse is not None:
        mm.append(MoneyMoment(time=t_pulse, kind="drums_in", note="pulse arrives: switch from mood to momentum"))
    if hits:
        top = max(hits, key=lambda h: h.impact)
        if not any(abs(m.time - top.time) < 0.1 for m in mm):
            mm.append(MoneyMoment(time=top.time, kind="biggest_hit", note=f"largest accent in the cue (impact {top.impact:.2f})"))
    mm.sort(key=lambda m: m.time)
    dedup: List[MoneyMoment] = []
    for m in mm:
        if dedup and abs(dedup[-1].time - m.time) < 0.1 and dedup[-1].kind == m.kind:
            continue
        dedup.append(m)
    return dedup


def pulse_arrival(fr: Frames, grid: Grid, min_bars: int = 4) -> Optional[float]:
    """Where the groove starts: the first run of >= min_bars bars with an audible pulse (and, when stems are
    known, the drums stem sounding) that comes after something *without* one.  The first Demucs 'drums'
    entry is not this: on trailer cues that is usually an impact or a sub boom."""
    bars = grid.bars
    if len(bars) < min_bars + 1:
        return None

    def locked(bar) -> bool:
        s, e = bar
        if in_free_time(grid, 0.5 * (s + e)):
            return False
        a, b = fr.frame(s), max(fr.frame(e), fr.frame(s) + 1)
        if float(np.mean(fr.density[a:b])) < 0.12:         # one hit on the downbeat passes the grid test; a pulse has onsets
            return False
        if "drums" in fr.stems and float(np.mean(fr.stems["drums"].activity[a:b])) < 0.5:
            return False
        return True

    run, seen_unlocked = 0, False
    for i, bar in enumerate(bars):
        if locked(bar):
            run += 1
            if run == min_bars:
                if not seen_unlocked:
                    return None          # the groove is there from bar one: nothing "arrives"
                return round(float(bars[i - min_bars + 1][0]), 3)
        else:
            run, seen_unlocked = 0, True
    return None


def jump_points(fr: Frames, grid: Grid, max_points: int = 10) -> List[JumpPoint]:
    """Bar pairs with near-identical texture at phrase starts: where the cue can be shortened."""
    if len(grid.bars) < 4:
        return []
    phrase_starts = {round(p[0], 3) for p in grid.phrases}
    vecs, starts = [], []
    for s, e in grid.bars:
        if round(s, 3) not in phrase_starts:
            continue
        a, b = fr.frame(s), max(fr.frame(e), fr.frame(s) + 1)
        v = [3 * np.mean(fr.energy_rel[a:b]), np.mean(fr.brightness[a:b]), np.mean(fr.density[a:b]), np.mean(fr.low_energy[a:b])]
        v += list(np.mean(fr.chroma[:, a:b], axis=1) * 0.3)
        v += [2 * np.mean(sf.activity[a:b]) for sf in fr.stems.values()]
        vecs.append(np.asarray(v, dtype=float))
        starts.append(s)
    out: List[JumpPoint] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            if starts[j] - starts[i] < 2 * (grid.bars[0][1] - grid.bars[0][0]):
                continue
            a, b = vecs[i], vecs[j]
            sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            if sim >= 0.97 and abs(a[0] - b[0]) < 0.3:   # a[0] is 3*energy_rel -> <0.1 energy difference
                out.append(JumpPoint(from_time=round(starts[i], 3), to_time=round(starts[j], 3), similarity=round(sim, 3),
                                     note=f"skip {starts[j] - starts[i]:.1f}s: texture at both phrase starts matches"))
    out.sort(key=lambda jp: -jp.similarity)
    return out[:max_points]


def _near(times: Sequence[float], t: float, tol: float) -> bool:
    n = nearest(list(times), t)
    return n is not None and abs(n - t) <= tol
