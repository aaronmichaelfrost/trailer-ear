"""The SongMap contract: what "understanding a song like a trailer editor" means, as data.

Every downstream stage of the trailer tool (shot selection, auto-cut, review UI)
reads this and nothing else, so it is kept explicit and serialisable.
Times are seconds from the start of the audio file unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import json

# ----------------------------------------------------------------------------
# Vocabularies
# ----------------------------------------------------------------------------

# Trailer-functional section labels ("trailer-ese"), distinct from pop form labels.
FUNCTIONAL_LABELS = (
    "cold_open",   # atmosphere / hook, low energy, room for a line
    "front_end",   # first act: melodic statement, low-mid energy, flat trend
    "build",       # rising energy / tension into a payoff
    "pull_back",   # energy drops out after a hit: the breath
    "back_end",    # the drop / climax montage, full texture
    "button",      # the final hit that lands the title card
    "tail",        # ring-out after the button, for logos / CTA
    "bridge",      # anything else: a contrasting middle section
)

STEMS = ("drums", "bass", "vocals", "other")

MOOD_VOCAB = (
    "ominous", "dread", "tense", "melancholic", "hopeful", "wonder", "heroic",
    "triumphant", "aggressive", "playful", "mysterious", "sombre", "epic",
    "intimate", "chaotic", "serene",
)


# ----------------------------------------------------------------------------
# Layer 1: the grid
# ----------------------------------------------------------------------------

@dataclass
class Grid:
    bpm: float
    beats: List[float]
    downbeats: List[float]
    bars: List[List[float]]            # [start, end] per bar
    phrases: List[List[float]]         # [start, end] per phrase (4 or 8 bars)
    phrase_len_bars: int
    time_signature: int                # beats per bar (estimated)
    confidence: float                  # 0..1 overall beat-salience
    free_time_regions: List[List[float]]  # [start, end] where the grid is NOT trustworthy
    source: str                        # "allin1" | "replicate" | "provided" | "librosa"


# ----------------------------------------------------------------------------
# Layer 2: form
# ----------------------------------------------------------------------------

@dataclass
class Section:
    start: float
    end: float
    form_label: str                    # intro/verse/chorus/... from the structure model
    functional_label: str              # one of FUNCTIONAL_LABELS
    energy_mean: float                 # 0..1
    energy_trend: str                  # "rising" | "falling" | "flat"
    energy_slope: float                # d(energy)/dt (per second)
    stems_active: List[str]            # stems active for >50% of the section
    hit_count: int
    density_mean: float = 0.0          # 0..1 onset density (how busy it is)
    pulse: float = 0.0                 # fraction of the section where the beat grid is audible (see Grid.free_time_regions)
    moods: List[str] = field(default_factory=list)       # from listener
    instrumentation: str = ""                           # from listener
    editor_note: str = ""                               # from listener
    shot_length_s: List[float] = field(default_factory=list)  # [min, max] recommended
    shot_length_beats: List[float] = field(default_factory=list)


# ----------------------------------------------------------------------------
# Layer 3: events a trailer cuts on
# ----------------------------------------------------------------------------

@dataclass
class Hit:
    time: float
    strength: float                    # 0..1 onset strength, normalised over the track
    impact: float                      # 0..1 composite: strength * dip * grid alignment
    preceded_by_dip: bool              # a hit after near-silence lands hardest
    dip_depth_db: float
    on_downbeat: bool
    on_phrase: bool
    on_section_boundary: bool
    is_button: bool = False
    cluster_id: Optional[int] = None   # stutter / triplet hits share an id


@dataclass
class Dropout:
    start: float
    end: float
    kind: str                          # "silence" | "pull_back" | "breath"
    depth_db: float                    # how far below the preceding level
    remaining_stems: List[str]         # stem names; 'sub' = the drums stem without transients (a boom tail, not a kit)
    follows_hit: bool
    duration: float


@dataclass
class Riser:
    start: float
    end: float                         # the peak / release point
    duration: float
    cues: List[str]                    # which features rose: loudness, brightness, density
    resolves_to: str                   # "hit" | "section" | "none"
    resolve_time: Optional[float]


@dataclass
class StemEvent:
    time: float
    stem: str
    kind: str                          # "in" | "out"
    snapped_to_beat: bool


# ----------------------------------------------------------------------------
# Layer 4: derived editing guidance
# ----------------------------------------------------------------------------

@dataclass
class BeatScore:
    time: float
    score: float                       # 0..1 cuttability
    reasons: List[str]


@dataclass
class MoneyMoment:
    time: float
    kind: str                          # "hit_after_silence" | "button" | "riser_release" | "longest_breath" | "drums_in"
    note: str
    end: Optional[float] = None


@dataclass
class JumpPoint:
    from_time: float                   # bar boundary you can leave from
    to_time: float                     # bar boundary you can land on
    similarity: float                  # texture similarity 0..1
    note: str


# ----------------------------------------------------------------------------
# The map
# ----------------------------------------------------------------------------

@dataclass
class EnergyCurve:
    times: List[float]                 # ~10 Hz
    energy: List[float]                # 0..1 smoothed loudness
    brightness: List[float]            # 0..1 spectral centroid
    density: List[float]               # 0..1 onset density
    stem_activity: Dict[str, List[float]]  # per stem 0..1 (empty if no stems)


@dataclass
class SongMap:
    source_path: str
    duration: float
    grid: Grid
    sections: List[Section]
    hits: List[Hit]
    dropouts: List[Dropout]
    risers: List[Riser]
    stem_events: List[StemEvent]
    curves: EnergyCurve
    cuttability: List[BeatScore]
    money_moments: List[MoneyMoment]
    jump_points: List[JumpPoint]
    key: str = ""                      # e.g. "D minor" (from listener or chroma)
    arc_summary: str = ""              # from listener
    lyrics: List[Dict] = field(default_factory=list)   # [{start,end,text,hook:bool}]
    provenance: Dict[str, str] = field(default_factory=dict)  # which backend produced which layer

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        s = json.dumps(self.to_dict(), indent=indent)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        return s
