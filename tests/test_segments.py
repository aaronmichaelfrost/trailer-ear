"""Segment hygiene for structure-model output (All-In-One emits zero-length 'start'/'end' stubs
and sub-bar slivers on real trailer cues)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailer_ear.structure import clean_segments  # noqa: E402


def test_zero_length_stub_is_dropped_and_coverage_extends_to_duration():
    segs = [(0.0, 0.0, "start"), (0.0, 24.0, "intro"), (24.0, 48.66, "outro")]
    out = clean_segments(segs, duration=56.8, min_len=2.667)
    assert out == [(0.0, 24.0, "intro"), (24.0, 56.8, "outro")]


def test_short_start_stub_merges_into_the_following_segment():
    segs = [(0.0, 0.66, "start"), (0.66, 24.66, "intro"), (24.66, 56.84, "outro")]
    out = clean_segments(segs, duration=56.84, min_len=2.667)
    assert out == [(0.0, 24.66, "intro"), (24.66, 56.84, "outro")]


def test_sub_bar_sliver_in_the_middle_merges_into_the_previous_segment():
    segs = [(0.0, 20.0, "verse"), (20.0, 21.0, "break"), (21.0, 40.0, "chorus")]
    out = clean_segments(segs, duration=40.0, min_len=2.0)
    assert out == [(0.0, 21.0, "verse"), (21.0, 40.0, "chorus")]


def test_segment_exactly_one_bar_long_is_kept():
    segs = [(0.0, 24.0, "a"), (24.0, 26.0, "break"), (26.0, 36.0, "b")]
    out = clean_segments(segs, duration=36.0, min_len=2.0)
    assert [s[2] for s in out] == ["a", "break", "b"]


def test_empty_input_yields_one_segment():
    assert clean_segments([], duration=10.0, min_len=2.0) == [(0.0, 10.0, "seg")]
