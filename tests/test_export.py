"""The writers: EDL must be ASCII (Resolve / Premiere import), CSV and JSON must round-trip,
and all of them must work on a Windows console code page (the first real-cue run crashed on '>=')."""

import csv
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailer_ear.synth import render                       # noqa: E402
from trailer_ear.fuse import analyze                        # noqa: E402
from trailer_ear.export import write_edl, write_csv, marker_list, _ascii, RESOLVE_COLOR  # noqa: E402


@pytest.fixture(scope="module")
def songmap():
    d = tempfile.mkdtemp(prefix="te_export_")
    paths = render(d)
    m, _ = analyze(paths["mix"], structure="provided", struct_json=paths["structure"], stems_dir=d,
                   work_dir=os.path.join(d, "work"))
    return m


def test_ascii_helper():
    assert _ascii("hit — impact ≥ 0.5 – x") == "hit - impact >= 0.5 - x"
    assert _ascii("café") == "caf?"


def test_edl_is_ascii_and_has_every_marker(songmap):
    d = tempfile.mkdtemp(prefix="te_edl_")
    p = os.path.join(d, "m.edl")
    text = write_edl(songmap, p, fps=24.0, timeline_start="01:00:00:00")
    raw = open(p, "rb").read()
    raw.decode("ascii")                                     # raises if any non-ASCII byte slipped through
    assert text.startswith("TITLE: trailer_ear song map")
    marks = marker_list(songmap)
    assert text.count("|C:ResolveColor") == len(marks)
    assert all(f"|C:ResolveColor{c}" in text for c in {RESOLVE_COLOR[mk["cls"]] for mk in marks})
    # the first section marker sits at the timeline start (01:00:00:00) and the button marker is later
    assert "01:00:00:00 01:00:00:01" in text
    assert "BUTTON" in text


def test_csv_and_json_roundtrip(songmap):
    d = tempfile.mkdtemp(prefix="te_csv_")
    p = os.path.join(d, "m.csv")
    write_csv(songmap, p)
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time_s", "duration_s", "class", "name", "note"]
    assert len(rows) - 1 == len(marker_list(songmap, include_phrases=True))
    assert any(r[2] == "button" for r in rows[1:])
    jp = os.path.join(d, "m.json")
    songmap.to_json(jp)
    with open(jp, encoding="utf-8") as f:
        back = json.load(f)
    assert back["duration"] == songmap.duration and len(back["hits"]) == len(songmap.hits)
    assert all(mm["note"].isascii() for mm in back["money_moments"])   # generated notes stay ASCII
