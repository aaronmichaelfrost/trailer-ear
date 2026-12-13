"""Outputs: JSON (the contract), EDL markers (Resolve / Premiere / FCP import),
CSV, a song-map PNG, and a direct push into a running DaVinci Resolve timeline.
"""

from __future__ import annotations

import csv
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import Frames
from .schema import SongMap

# Validated categorical palette (light surface). Fixed slot order, never cycled.
PAL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
       "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
STEM_COLOR = {"drums": PAL["blue"], "bass": PAL["orange"], "vocals": PAL["aqua"], "other": PAL["yellow"]}
FUNC_COLOR = {"cold_open": "#dfe9f6", "front_end": "#e6f1fb", "build": "#fbe7dc", "pull_back": "#eeeeea",
              "back_end": "#fde3e3", "button": "#efe9fb", "tail": "#e8f5ef", "bridge": "#f3f2ee"}

# Resolve marker colours per marker class
RESOLVE_COLOR = {"section": "Green", "hit": "Red", "button": "Purple", "dropout": "Blue", "riser": "Yellow",
                 "stem": "Cyan", "money": "Pink", "phrase": "Sand"}


# ----------------------------------------------------------------------------
# marker list (shared by EDL / CSV / Resolve push)
# ----------------------------------------------------------------------------

def marker_list(m: SongMap, include_phrases: bool = False) -> List[Dict]:
    mk: List[Dict] = []
    for s in m.sections:
        mk.append(dict(time=s.start, dur=s.end - s.start, cls="section",
                       name=f"{s.functional_label.upper()} ({s.form_label})",
                       note=f"energy {s.energy_mean:.2f} {s.energy_trend}; shots {s.shot_length_s[0]}-{s.shot_length_s[1]}s; {s.editor_note}".strip()))
    for h in m.hits:
        if h.impact < 0.35 and not h.is_button:
            continue
        mk.append(dict(time=h.time, dur=0, cls="button" if h.is_button else "hit",
                       name=("BUTTON" if h.is_button else "HIT") + f" {h.impact:.2f}" + (" after-dip" if h.preceded_by_dip else ""),
                       note=f"strength {h.strength:.2f}; dip {h.dip_depth_db} dB" + (f"; cluster {h.cluster_id}" if h.cluster_id is not None else "")))
    for d in m.dropouts:
        mk.append(dict(time=d.start, dur=d.duration, cls="dropout", name=f"{d.kind.upper()} {d.duration:.1f}s",
                       note=f"{d.depth_db} dB below; remains: {', '.join(d.remaining_stems) or 'nothing'}"))
    for r in m.risers:
        mk.append(dict(time=r.start, dur=r.duration, cls="riser", name=f"RISER {r.duration:.1f}s -> {r.resolves_to}",
                       note=", ".join(r.cues)))
    for e in m.stem_events:
        mk.append(dict(time=e.time, dur=0, cls="stem", name=f"{e.stem} {e.kind}", note=""))
    for mm in m.money_moments:
        mk.append(dict(time=mm.time, dur=(mm.end - mm.time) if mm.end else 0, cls="money", name=f"$ {mm.kind}", note=mm.note))
    if include_phrases:
        for p in m.grid.phrases:
            mk.append(dict(time=p[0], dur=0, cls="phrase", name="phrase", note=""))
    mk.sort(key=lambda d: d["time"])
    return mk


# ----------------------------------------------------------------------------
# EDL (CMX3600 with Resolve marker comments)
# ----------------------------------------------------------------------------

def _tc(seconds: float, fps: float, offset_frames: int = 0) -> str:
    total = int(round(seconds * fps)) + offset_frames
    f = total % int(round(fps))
    s = (total // int(round(fps))) % 60
    mnt = (total // (int(round(fps)) * 60)) % 60
    h = total // (int(round(fps)) * 3600)
    return f"{h:02d}:{mnt:02d}:{s:02d}:{f:02d}"


def write_edl(m: SongMap, path: str, fps: float = 24.0, timeline_start: str = "01:00:00:00",
              include_phrases: bool = False) -> str:
    hh, mm_, ss, ff = (int(x) for x in timeline_start.split(":"))
    offset = int(round(((hh * 3600 + mm_ * 60 + ss) * fps) + ff))
    lines = ["TITLE: trailer_ear song map", "FCM: NON-DROP FRAME", ""]
    for i, mk in enumerate(marker_list(m, include_phrases), start=1):
        t0 = _tc(mk["time"], fps, offset)
        t1 = _tc(mk["time"] + 1.0 / fps, fps, offset)
        dur_frames = max(1, int(round(mk["dur"] * fps)))
        lines.append(f"{i:03d}  001      V     C        {t0} {t1} {t0} {t1}  ")
        name = _ascii(mk["name"].replace("|", "/"))
        note = _ascii(mk["note"].replace("|", "/"))
        lines.append(f" |C:ResolveColor{RESOLVE_COLOR[mk['cls']]} |M:{name} - {note} |D:{dur_frames}")
        lines.append("")
    text = "\n".join(lines)
    with open(path, "w", encoding="ascii", errors="replace") as f:   # EDL is an ASCII format
        f.write(text)
    return text


def _ascii(s: str) -> str:
    return (s.replace("\u2014", "-").replace("\u2013", "-").replace("\u2265", ">=")
            .encode("ascii", "replace").decode("ascii"))


def write_csv(m: SongMap, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # BOM so Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(["time_s", "duration_s", "class", "name", "note"])
        for mk in marker_list(m, include_phrases=True):
            w.writerow([f"{mk['time']:.3f}", f"{mk['dur']:.3f}", mk["cls"], mk["name"], mk["note"]])


# ----------------------------------------------------------------------------
# DaVinci Resolve: push markers straight onto the current timeline
# ----------------------------------------------------------------------------

def push_to_resolve(m: SongMap, music_clip_start_frame: int = 0, fps: Optional[float] = None) -> int:
    """Requires Resolve running with scripting enabled (DaVinciResolveScript on sys.path).
    Markers are placed at music_clip_start_frame + time*fps on the current timeline."""
    import DaVinciResolveScript as dvr  # type: ignore
    resolve = dvr.scriptapp("Resolve")
    tl = resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
    fps = fps or float(tl.GetSetting("timelineFrameRate"))
    n = 0
    for mk in marker_list(m):
        frame = music_clip_start_frame + int(round(mk["time"] * fps))
        dur = max(1, int(round(mk["dur"] * fps)))
        if tl.AddMarker(frame, RESOLVE_COLOR[mk["cls"]], mk["name"], mk["note"], dur, ""):
            n += 1
    return n


# ----------------------------------------------------------------------------
# song map PNG
# ----------------------------------------------------------------------------

def plot_song_map(m: SongMap, fr: Frames, path: str, title: Optional[str] = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    has_stems = bool(fr.stems)
    rows = 3 if has_stems else 2
    heights = [3.2, 1.6, 1.0] if has_stems else [3.2, 1.0]
    fig, axes = plt.subplots(rows, 1, figsize=(16, 2.2 * sum(heights) / 1.6), sharex=True,
                             gridspec_kw=dict(height_ratios=heights, hspace=0.08))
    fig.patch.set_facecolor(SURFACE)
    ax0 = axes[0]
    t = fr.times

    # sections as background bands with functional labels
    for s in m.sections:
        for ax in axes:
            ax.axvspan(s.start, s.end, color=FUNC_COLOR.get(s.functional_label, "#f3f2ee"), lw=0, zorder=0)
        ax0.text(s.start + 0.15, 1.02, s.functional_label.replace("_", " "), fontsize=8.5, color=INK2, va="bottom",
                 transform=ax0.get_xaxis_transform(), clip_on=False)
        ax0.axvline(s.start, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=2)

    # free-time regions
    for a, b in m.grid.free_time_regions:
        ax0.axvspan(a, b, facecolor="none", edgecolor=MUTED, hatch="//", lw=0, alpha=0.35, zorder=1)

    # curves
    ax0.plot(t, fr.loud_fast, color=MUTED, lw=0.6, alpha=0.6, label="loudness (fast)")
    ax0.plot(t, fr.energy, color=INK, lw=2.0, label="energy arc")
    ax0.plot(t, fr.brightness, color=PAL["violet"], lw=1.1, alpha=0.9, label="brightness")
    ax0.plot(t, fr.density, color=PAL["aqua"], lw=1.1, alpha=0.9, label="onset density")

    # risers, dropouts, hits
    for r in m.risers:
        ax0.fill_between([r.start, r.end], [0, 0], [0.08, 0.35], color=PAL["violet"], alpha=0.18, lw=0)
        ax0.annotate("", xy=(r.end, 0.36), xytext=(r.start, 0.1), arrowprops=dict(arrowstyle="->", color=PAL["violet"], lw=1.2))
    for d in m.dropouts:
        ax0.axvspan(d.start, d.end, facecolor=PAL["blue"], alpha=0.12, lw=0)
        ax0.text(0.5 * (d.start + d.end), 0.9, d.kind.replace("_", " "), fontsize=7.5, color=PAL["blue"], ha="center")
    for h in m.hits:
        if h.impact < 0.35 and not h.is_button:
            continue
        col = PAL["violet"] if h.is_button else PAL["red"]
        ax0.vlines(h.time, 0, 0.55 + 0.45 * h.impact, color=col, lw=1.2 + 1.8 * h.impact, alpha=0.9, zorder=3)
        if h.is_button:
            ax0.plot(h.time, 1.0, marker="*", color=col, ms=12, zorder=4)
        elif h.preceded_by_dip:
            ax0.plot(h.time, 0.55 + 0.45 * h.impact, marker="v", color=col, ms=7, zorder=4)
    for mm in m.money_moments:
        ax0.plot(mm.time, -0.04, marker="D", color=PAL["magenta"], ms=6, clip_on=False, zorder=5)

    ax0.set_ylim(-0.08, 1.08)
    ax0.set_ylabel("0..1", color=INK2)
    handles = [Line2D([], [], color=INK, lw=2, label="energy arc"), Line2D([], [], color=PAL["violet"], lw=1.1, label="brightness"),
               Line2D([], [], color=PAL["aqua"], lw=1.1, label="onset density"), Line2D([], [], color=PAL["red"], lw=2, label="hit (▼ after dip)"),
               Line2D([], [], color=PAL["violet"], marker="*", lw=0, ms=10, label="button"),
               Patch(facecolor=PAL["blue"], alpha=0.2, label="dropout"), Patch(facecolor=PAL["violet"], alpha=0.25, label="riser"),
               Line2D([], [], color=PAL["magenta"], marker="D", lw=0, ms=6, label="money moment")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.01), ncol=8, fontsize=8, frameon=False)

    # stems
    if has_stems:
        ax1 = axes[1]
        names = [n for n in ("drums", "bass", "vocals", "other") if n in fr.stems]
        for k, name in enumerate(names):
            base = len(names) - 1 - k
            act = fr.stems[name].activity
            ax1.fill_between(t, base, base + 0.85 * act, color=STEM_COLOR[name], alpha=0.75, lw=0)
        for e in m.stem_events:
            k = names.index(e.stem)
            base = len(names) - 1 - k
            ax1.plot(e.time, base + 0.9, marker="^" if e.kind == "in" else "v", color=INK, ms=5, zorder=3)
        ax1.set_ylim(0, len(names))
        ax1.set_yticks([len(names) - 1 - k + 0.4 for k in range(len(names))], names)
        ax1.tick_params(axis="y", length=0)

    # cuttability
    axc = axes[-1]
    times = [b.time for b in m.cuttability]
    scores = [b.score for b in m.cuttability]
    cols = [PAL["green"] if "section" in b.reasons else PAL["blue"] if "phrase" in b.reasons else MUTED for b in m.cuttability]
    axc.bar(times, scores, width=0.08, color=cols, lw=0)
    axc.set_ylim(0, 1.05)
    axc.set_ylabel("cut score", color=INK2)
    axc.set_xlabel("seconds", color=INK2)

    for ax in axes:
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
    axes[-1].set_xlim(0, m.duration)
    fig.suptitle(title or f"Song map — {m.source_path}  ·  {m.grid.bpm:.0f} BPM · grid trust {m.grid.confidence:.0%}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.subplots_adjust(bottom=0.1)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
