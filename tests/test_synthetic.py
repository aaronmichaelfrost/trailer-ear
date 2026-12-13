"""End-to-end check of every detector against the synthetic cue's ground truth.

Run:  pytest -q
The cue is rendered into a temp dir; analysis uses the *provided* structure
(true beats/sections) and the *true* stems, so this tests the detectors, not
the structure model or the stem separator.
"""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailer_ear.synth import render, GROUND_TRUTH  # noqa: E402
from trailer_ear.fuse import analyze                 # noqa: E402


@pytest.fixture(scope="module")
def songmap():
    d = tempfile.mkdtemp(prefix="te_synth_")
    paths = render(d)
    m, fr = analyze(paths["mix"], structure="provided", struct_json=paths["structure"], stems_dir=d,
                    work_dir=os.path.join(d, "work"))
    return m


def _closest(times, t):
    return min(times, key=lambda x: abs(x - t)) if times else None


def test_sections_functional_labels(songmap):
    got = [(s.start, s.end, s.functional_label) for s in songmap.sections]
    want = [(a, b, lab) for a, b, _, lab in GROUND_TRUTH["sections"]]
    assert len(got) == len(want)
    for (gs, ge, gl), (ws, we, wl) in zip(got, want):
        assert abs(gs - ws) < 0.05 and abs(ge - we) < 0.05
        assert gl == wl, f"section {ws}-{we}: wanted {wl}, got {gl}"


def test_hits_found_and_ranked(songmap):
    times = [h.time for h in songmap.hits]
    for t in GROUND_TRUTH["hits"]:
        assert abs(_closest(times, t) - t) <= 0.06, f"no hit near {t}"
    top = sorted(songmap.hits, key=lambda h: -h.impact)
    assert abs(top[0].time - 36.0) <= 0.06           # the button is the biggest moment in the cue
    btn = [h for h in songmap.hits if h.is_button]
    assert len(btn) == 1 and abs(btn[0].time - GROUND_TRUTH["button"]) <= 0.06
    assert btn[0].preceded_by_dip
    hit24 = next(h for h in songmap.hits if abs(h.time - 24.0) <= 0.06)
    assert hit24.impact >= 0.4                       # hit at the top of the riser still registers as a moment


def test_dropouts(songmap):
    kinds = {(d.kind) for d in songmap.dropouts}
    assert "pull_back" in kinds and "silence" in kinds
    pb = next(d for d in songmap.dropouts if d.kind == "pull_back")
    assert 24.0 <= pb.start <= 25.0 and abs(pb.end - 26.0) <= 0.2
    assert pb.remaining_stems == ["other"]
    si = next(d for d in songmap.dropouts if d.kind == "silence")
    assert abs(si.start - 35.5) <= 0.1 and abs(si.end - 36.0) <= 0.1
    assert si.remaining_stems == []


def test_riser(songmap):
    assert songmap.risers, "no riser found"
    r = min(songmap.risers, key=lambda r: abs(r.end - 24.0))
    assert abs(r.end - 24.0) <= 0.1
    assert abs(r.start - GROUND_TRUTH["riser"]["start"]) <= 1.25
    assert "loudness" in r.cues and "brightness" in r.cues
    # nothing in the drop should be called a riser (steps are not builds)
    assert not any(26.0 < r.end < 35.0 for r in songmap.risers)


def test_stem_events(songmap):
    ev = [(e.stem, e.kind, e.time) for e in songmap.stem_events]
    for stem, kind, t in GROUND_TRUTH["stem_events"]:
        cands = [x for x in ev if x[0] == stem and x[1] == kind]
        assert cands, f"missing {stem} {kind} near {t}"
        best = _closest([x[2] for x in cands], t)
        tol = 0.2 if kind == "in" else 0.6           # exits lag (ring-out + trailing window), entries must not
        assert abs(best - t) <= tol, f"{stem} {kind}: wanted {t}, got {best}"


def test_grid_trust_marks_the_drone_as_free_time(songmap):
    g = songmap.grid
    assert g.bpm == 120.0 and g.time_signature == 4
    assert any(a <= 4.0 and b >= 6.0 for a, b in g.free_time_regions), "drone intro should be untrusted"
    assert not any(a <= 17.0 and b >= 19.0 for a, b in g.free_time_regions), "drums at 16-20 should be trusted"


def test_money_moments_and_guidance(songmap):
    kinds = [mm.kind for mm in songmap.money_moments]
    assert "button" in kinds and "drums_in" in kinds and "riser_release" in kinds and "longest_breath" in kinds
    back_end = next(s for s in songmap.sections if s.functional_label == "back_end")
    cold = next(s for s in songmap.sections if s.functional_label == "cold_open")
    assert back_end.shot_length_s[1] <= cold.shot_length_s[0]   # cut faster in the drop than in the open
    top_beats = sorted(songmap.cuttability, key=lambda b: -b.score)[:6]
    assert any(abs(b.time - 36.0) < 0.05 for b in top_beats)
    assert any(abs(b.time - 16.0) < 0.05 for b in top_beats)
