"""Orchestration: audio -> SongMap."""

from __future__ import annotations

import os
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np

from . import structure as st
from .arc import build_sections
from .events import detect_hits, detect_dropouts, detect_risers, detect_stem_events
from .features import Frames, SR, compute_frames, load_audio
from .grid import grid_from_beats
from .guidance import cuttability, money_moments, jump_points
from .schema import SongMap, EnergyCurve

_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def analyze(path: str, structure: str = "auto", struct_json: Optional[str] = None, stems_dir: Optional[str] = None,
            listener: Optional[str] = None, work_dir: Optional[str] = None, phrase_len: int = 4,
            device: Optional[str] = None) -> Tuple[SongMap, Frames]:
    work_dir = work_dir or tempfile.mkdtemp(prefix="trailer_ear_")
    os.makedirs(work_dir, exist_ok=True)
    y = load_audio(path)
    prov: Dict[str, str] = {}

    # ---- structure + stems ---------------------------------------------------
    res: Optional[st.StructureResult] = None
    if structure == "provided":
        res = st.from_provided(struct_json, stems_dir)
    elif structure in ("auto", "local"):
        try:
            res = st.from_allin1_local(path, work_dir, device=device)
        except ImportError:
            if structure == "local":
                raise
    if res is None and structure in ("auto", "replicate") and os.environ.get("REPLICATE_API_TOKEN"):
        try:
            res = st.from_replicate(path, work_dir)
        except Exception as e:  # noqa: BLE001 — fall through to librosa, but say so
            prov["replicate_error"] = str(e)[:200]
    if res is not None and stems_dir and not res.stems:
        res.stems = st.load_stems_dir(stems_dir)

    stems = res.stems if res else (st.load_stems_dir(stems_dir) if stems_dir else {})
    fr = compute_frames(y, SR, stems)
    if res is None:
        res = st.from_librosa(fr, y, SR)
    prov["structure"] = res.source
    prov["stems"] = "yes" if fr.stems else "none (mix-only mode)"
    bar_len = (60.0 / res.bpm) * 4 if res.bpm else 2.0
    res.segments = st.clean_segments(res.segments, fr.duration, min_len=max(1.0, bar_len))

    section_starts = [s for s, _, _ in res.segments]
    grid = grid_from_beats(fr, res.beats, res.downbeats, res.bpm, section_starts, phrase_len=phrase_len, source=res.source)

    # ---- events --------------------------------------------------------------
    hits = detect_hits(fr, grid, section_starts)
    dropouts = detect_dropouts(fr, hits)
    risers = detect_risers(fr, grid, hits, section_starts, dropouts)
    stem_events = detect_stem_events(fr, grid)
    sections = build_sections(fr, grid, res.segments, hits, dropouts)

    # ---- guidance ------------------------------------------------------------
    cut = cuttability(fr, grid, sections, hits)
    mm = money_moments(fr, grid, hits, dropouts, risers, stem_events)
    jp = jump_points(fr, grid)

    m = SongMap(source_path=os.path.abspath(path), duration=round(fr.duration, 3), grid=grid, sections=sections,
                hits=hits, dropouts=dropouts, risers=risers, stem_events=stem_events, curves=_curves(fr),
                cuttability=cut, money_moments=mm, jump_points=jp, key=estimate_key(fr), provenance=prov)

    if listener == "gemini":
        from .listener import run_gemini, merge_listener
        out = run_gemini(path, m)
        m = merge_listener(m, out)
    return m, fr


def _curves(fr: Frames, hz: float = 10.0) -> EnergyCurve:
    step = max(1, int(round((fr.sr / fr.hop) / hz)))
    idx = np.arange(0, len(fr.times), step)
    r = lambda a: [round(float(v), 3) for v in a[idx]]  # noqa: E731
    return EnergyCurve(times=r(fr.times), energy=r(fr.energy), brightness=r(fr.brightness), density=r(fr.density),
                       stem_activity={k: r(v.activity) for k, v in fr.stems.items()})


def estimate_key(fr: Frames) -> str:
    """Krumhansl-Schmuckler key finding on the mean chroma. Coarse but useful for tags."""
    c = fr.chroma.mean(axis=1)
    if np.allclose(c, 0):
        return ""
    best, best_r = "", -2.0
    for i in range(12):
        for name, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            r = float(np.corrcoef(np.roll(prof, i), c)[0, 1])
            if r > best_r:
                best, best_r = f"{_NOTES[i]} {name}", r
    return best
