"""The hosted adapter, exercised without a token: a fake runner returns local files in the
exact shapes the Replicate models return (All-In-One: list of files; Demucs: dict of files)."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailer_ear.synth import render        # noqa: E402
from trailer_ear import structure as st     # noqa: E402


def _cue():
    d = tempfile.mkdtemp(prefix="te_rep_")
    return d, render(d)


def test_allin1_with_demux_returns_structure_and_stems():
    d, paths = _cue()
    calls = []

    def fake_run(model, inputs):
        calls.append((model, sorted(inputs)))
        assert "music_input" in inputs and inputs["demux"] is True
        return [paths["structure"], paths["bass"], paths["drums"], paths["other"], paths["vocals"]]

    res = st.from_replicate(paths["mix"], os.path.join(d, "work"), _run=fake_run)
    assert res.source == "replicate" and res.bpm == 120.0
    assert len(res.segments) == 6 and res.segments[2][2] == "bridge"
    assert set(res.stems) == {"drums", "bass", "vocals", "other"}
    assert len(calls) == 1                                  # no Demucs call needed


def test_old_version_without_demux_falls_back_to_demucs():
    d, paths = _cue()
    calls = []

    def fake_run(model, inputs):
        calls.append(model)
        if model == st.ALLIN1_REPLICATE:
            if "demux" in inputs:
                raise RuntimeError("422: input has unexpected field 'demux'")
            return [paths["structure"]]
        assert model == st.DEMUCS_REPLICATE and inputs["model"] == "htdemucs"
        return {"drums": paths["drums"], "bass": paths["bass"], "other": paths["other"], "vocals": paths["vocals"]}

    res = st.from_replicate(paths["mix"], os.path.join(d, "work"), _run=fake_run)
    assert calls == [st.ALLIN1_REPLICATE, st.ALLIN1_REPLICATE, st.DEMUCS_REPLICATE]
    assert set(res.stems) == {"drums", "bass", "vocals", "other"}
    assert [round(b, 1) for b in res.downbeats[:3]] == [0.0, 2.0, 4.0]
