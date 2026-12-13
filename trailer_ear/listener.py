"""The AI listener: an audio-capable LLM hears the track *with* the signal
analysis in front of it and returns the parts no signal feature can — mood
colour, instrumentation in words, lyric hooks, and an editor's note per section.

Backend: Gemini (audio input + structured JSON output).  Timestamps it returns
are advisory and get snapped to the nearest trusted downbeat.  Set GEMINI_API_KEY.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from .grid import snap, in_free_time
from .schema import SongMap, FUNCTIONAL_LABELS, MOOD_VOCAB

DEFAULT_MODEL = os.environ.get("TRAILER_EAR_GEMINI_MODEL", "gemini-3.5-flash")

EDITOR_EAR_PROMPT = """You are the ear of a world-class game-trailer editor. You are listening to a music cue
that will become the spine of a trailer. Attached is the audio, and below is a machine analysis of it
(beat grid, sections, hits, dropouts, risers, stem entries). The machine is precise about *when* things
happen but deaf to *what they feel like*. Your job is the feeling, and the editorial meaning.

Rules:
- Use the section boundaries given. Do not invent new section times; describe what is inside each.
- Timestamps as seconds (float). If you hear a transition the machine missed, list it under `transitions`.
- `moods`: 1-3 words per section from this vocabulary only: {moods}.
- `functional_label_suggestion` from: {labels}. Agree with the machine unless the audio clearly says otherwise.
- `instrumentation`: what is carrying the section (e.g. "solo piano over low drone", "full hybrid orchestra, taiko, choir").
- `editor_note`: one terse sentence in trailer-editor language: what footage belongs here and how fast to cut
  (e.g. "slow atmospheric wides, one line of VO fits in the hole at 0:14", "montage at one cut per beat, save the hero reveal for the hit").
- `arc_summary`: 2-3 sentences describing the emotional journey of the whole cue as a trailer structure.
- `key`: e.g. "D minor". If there are vocals, list any lyric lines that could sit under an on-screen title as `lyric_hooks`.
Be specific, be brief, and never pad.

MACHINE ANALYSIS (JSON):
{skeleton}
"""


def _schema_models():
    from pydantic import BaseModel  # pip install pydantic (comes with google-genai)

    class SectionNote(BaseModel):
        start: float
        end: float
        moods: List[str]
        instrumentation: str
        editor_note: str
        functional_label_suggestion: str

    class Transition(BaseModel):
        time: float
        kind: str          # hit | pull_back | entry | exit | key_change | tempo_change | other
        what_changes: str

    class LyricHook(BaseModel):
        start: float
        end: float
        text: str

    class ListenerOutput(BaseModel):
        key: str
        has_vocals: bool
        arc_summary: str
        sections: List[SectionNote]
        transitions: List[Transition]
        lyric_hooks: List[LyricHook]

    return ListenerOutput


def skeleton_for_prompt(m: SongMap) -> dict:
    return {
        "duration_s": round(m.duration, 2),
        "bpm": round(m.grid.bpm, 1),
        "time_signature": m.grid.time_signature,
        "free_time_regions": m.grid.free_time_regions,
        "sections": [{"start": s.start, "end": s.end, "form": s.form_label, "functional": s.functional_label,
                      "energy": s.energy_mean, "trend": s.energy_trend, "stems": s.stems_active} for s in m.sections],
        "hits": [{"t": h.time, "impact": h.impact, "after_dip": h.preceded_by_dip, "button": h.is_button} for h in m.hits if h.impact >= 0.4],
        "dropouts": [{"start": d.start, "end": d.end, "kind": d.kind, "remains": d.remaining_stems} for d in m.dropouts],
        "risers": [{"start": r.start, "end": r.end, "cues": r.cues} for r in m.risers],
        "stem_events": [{"t": e.time, "stem": e.stem, "kind": e.kind} for e in m.stem_events],
    }


def run_gemini(audio_path: str, m: SongMap, model: str = DEFAULT_MODEL) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client()  # reads GEMINI_API_KEY
    f = client.files.upload(file=audio_path)
    prompt = EDITOR_EAR_PROMPT.format(moods=", ".join(MOOD_VOCAB), labels=", ".join(FUNCTIONAL_LABELS),
                                      skeleton=json.dumps(skeleton_for_prompt(m)))
    schema = _schema_models()
    resp = client.models.generate_content(
        model=model,
        contents=[prompt, f],
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, temperature=0.3),
    )
    parsed = resp.parsed
    return parsed.model_dump() if parsed is not None else json.loads(resp.text)


def merge_listener(m: SongMap, out: dict) -> SongMap:
    """Attach listener output to the map; snap its times to trusted downbeats."""
    m.key = out.get("key", "") or m.key
    m.arc_summary = out.get("arc_summary", "")
    for sn in out.get("sections", []):
        mid = 0.5 * (float(sn["start"]) + float(sn["end"]))
        sec = next((s for s in m.sections if s.start <= mid < s.end), None)
        if sec is None:
            continue
        sec.moods = [w for w in sn.get("moods", []) if w in MOOD_VOCAB][:3]
        sec.instrumentation = sn.get("instrumentation", "")
        sec.editor_note = sn.get("editor_note", "")
        sug = sn.get("functional_label_suggestion", "")
        if sug in FUNCTIONAL_LABELS and sug != sec.functional_label:
            sec.editor_note = (sec.editor_note + f" [listener reads this as {sug}]").strip()
    hooks = []
    for h in out.get("lyric_hooks", []):
        hooks.append({"start": float(h["start"]), "end": float(h["end"]), "text": h.get("text", ""), "hook": True})
    m.lyrics = hooks
    extra = []
    for tr in out.get("transitions", []):
        t = float(tr["time"])
        if not in_free_time(m.grid, t):
            t, _ = snap(m.grid.downbeats, t, 0.35)
        extra.append({"time": round(t, 3), "kind": tr.get("kind", "other"), "what_changes": tr.get("what_changes", "")})
    m.provenance["listener"] = DEFAULT_MODEL
    m.provenance["listener_transitions"] = json.dumps(extra)
    return m
