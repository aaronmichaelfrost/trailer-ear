"""Structure + stems backends.

Preferred: All-In-One (beats, downbeats, BPM, labelled sections) which runs
Demucs internally, so one call also yields the four stems we need for the
texture layer.  Backends:

  local      all-in-one-infer / allin1 installed in this Python env (GPU recommended)
  replicate  hosted All-In-One (+ a hosted Demucs for stems) via the Replicate API
  provided   you already have beats/downbeats/segments JSON (+ stems dir)
  none       librosa-only fallback: beat tracking + novelty segmentation, no stems
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import librosa

from .features import Frames, HOP, SR, load_audio
from .schema import STEMS


@dataclass
class StructureResult:
    bpm: float
    beats: List[float]
    downbeats: List[float]
    segments: List[Tuple[float, float, str]]      # (start, end, form_label)
    stems: Dict[str, np.ndarray] = field(default_factory=dict)   # name -> mono audio at SR
    source: str = "none"


# ----------------------------------------------------------------------------
# provided
# ----------------------------------------------------------------------------

def from_provided(struct_json: str, stems_dir: Optional[str] = None) -> StructureResult:
    with open(struct_json) as f:
        d = json.load(f)
    segs = [(float(s["start"]), float(s["end"]), str(s.get("label", "seg"))) for s in d["segments"]]
    stems = load_stems_dir(stems_dir) if stems_dir else {}
    return StructureResult(bpm=float(d["bpm"]), beats=[float(b) for b in d["beats"]],
                           downbeats=[float(b) for b in d["downbeats"]], segments=segs, stems=stems, source="provided")


def clean_segments(segments, duration: float, min_len: float):
    """All-In-One emits zero-length 'start'/'end' stubs and the odd sub-bar sliver; an editor's section is at
    least a bar.  Merge anything shorter than min_len into its neighbour (the first into the following one,
    the others into the previous one) and make the segments cover [0, duration]."""
    segs = sorted((float(s), float(e), str(l)) for s, e, l in segments if float(e) > float(s))
    if not segs:
        return [(0.0, float(duration), "seg")]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (s, e, l) in enumerate(segs):
            if e - s < min_len - 0.05 or (l in ("start", "end") and e - s < 2.0):
                if i == 0:
                    _, e2, l2 = segs[1]
                    segs[1] = (s, e2, l2)
                else:
                    s0, _, l0 = segs[i - 1]
                    segs[i - 1] = (s0, e, l0)
                del segs[i]
                changed = True
                break
    s, e, l = segs[0]
    segs[0] = (0.0, e, l)
    s, e, l = segs[-1]
    if e < duration:
        segs[-1] = (s, float(duration), l)
    return segs


def load_stems_dir(stems_dir: str) -> Dict[str, np.ndarray]:
    out = {}
    for name in STEMS:
        hits = glob.glob(os.path.join(stems_dir, "**", f"{name}.*"), recursive=True)
        hits = [h for h in hits if h.lower().endswith((".wav", ".flac", ".mp3", ".ogg"))]
        if hits:
            out[name] = load_audio(hits[0])
    return out


# ----------------------------------------------------------------------------
# local All-In-One
# ----------------------------------------------------------------------------

def from_allin1_local(path: str, work_dir: str, device: Optional[str] = None) -> StructureResult:
    try:
        import allin1_infer as allin1  # maintained fork: pip install all-in-one-infer
    except ImportError:
        import allin1                  # original: pip install allin1 (needs NATTEN)
    demix_dir = os.path.join(work_dir, "demix")
    # out_dir caches the model's JSON next to the stems, so re-running our detectors on a cue costs seconds, not minutes
    kwargs = dict(demix_dir=demix_dir, spec_dir=os.path.join(work_dir, "spec"), keep_byproducts=True,
                  out_dir=os.path.join(work_dir, "allin1"))
    if device:
        kwargs["device"] = device
    res = allin1.analyze(path, **kwargs)
    segs = [(float(s.start), float(s.end), str(s.label)) for s in res.segments]
    # Demucs writes <demix_dir>/htdemucs/<track_stem>/{bass,drums,other,vocals}.wav; read *this* track's
    # folder so a shared work dir holding several cues never hands back another cue's stems.
    track_dir = os.path.join(demix_dir, "htdemucs", os.path.splitext(os.path.basename(path))[0])
    stems = load_stems_dir(track_dir if os.path.isdir(track_dir) else demix_dir)
    return StructureResult(bpm=float(res.bpm), beats=[float(b) for b in res.beats],
                           downbeats=[float(b) for b in res.downbeats], segments=segs, stems=stems, source="allin1")


# ----------------------------------------------------------------------------
# Replicate (hosted)
#
# Verified against the cog sources (Nov 2026):
#   sakemin/all-in-one-music-structure-analyzer  (version 001b4137 = cwalo/cog-all-in-one)
#     inputs : music_input (file), demux (bool), model, visualize, sonify, activ, embed, include_*
#     output : List[File] -> [<name>.json, (viz.png), (sonif.mp3), bass.wav, drums.wav, other.wav, vocals.wav]
#   ryan5453/demucs
#     inputs : audio (file), model="htdemucs", format="wav", isolate_stem, shifts, split_overlap, seed, clip_mode
#     output : {drums, bass, other, vocals} -> File
# ----------------------------------------------------------------------------

ALLIN1_REPLICATE = os.environ.get("TRAILER_EAR_ALLIN1_MODEL", "sakemin/all-in-one-music-structure-analyzer")
DEMUCS_REPLICATE = os.environ.get("TRAILER_EAR_DEMUCS_MODEL", "ryan5453/demucs")


def from_replicate(path: str, work_dir: str, want_stems: bool = True, _run=None) -> StructureResult:
    """One hosted call for structure + stems. `_run(model, input) -> output` is injectable for tests."""
    run = _run or _replicate_run
    out_dir = os.path.join(work_dir, "replicate")
    os.makedirs(out_dir, exist_ok=True)

    with open(path, "rb") as f:
        try:
            out = run(ALLIN1_REPLICATE, {"music_input": f, "demux": bool(want_stems)})
        except Exception as e:  # an older pinned version without `demux` -> plain call, stems via Demucs
            if "demux" not in str(e).lower():
                raise
            f.seek(0)
            out = run(ALLIN1_REPLICATE, {"music_input": f})

    files = out if isinstance(out, (list, tuple)) else [out]
    json_file = None
    stems: Dict[str, np.ndarray] = {}
    for item in files:
        name = _file_name(item)
        if name.endswith(".json") and json_file is None:
            json_file = _fetch(item, os.path.join(out_dir, "structure.json"))
        else:
            stem = name.rsplit(".", 1)[0]
            if stem in STEMS and name.lower().endswith((".wav", ".flac", ".mp3")):
                stems[stem] = load_audio(_fetch(item, os.path.join(out_dir, name)))
    if json_file is None:
        raise ValueError(f"All-In-One on Replicate returned no JSON: {[_file_name(i) for i in files]}")
    with open(json_file) as fj:
        d = json.load(fj)
    segs = [(float(sg["start"]), float(sg["end"]), str(sg.get("label", "seg"))) for sg in d["segments"]]

    if want_stems and len(stems) < 4:
        with open(path, "rb") as f:
            sep = run(DEMUCS_REPLICATE, {"audio": f, "model": "htdemucs", "format": "wav"})
        for stem in STEMS:
            item = sep.get(stem) if isinstance(sep, dict) else None
            if item is not None:
                stems[stem] = load_audio(_fetch(item, os.path.join(out_dir, f"{stem}.wav")))

    return StructureResult(bpm=float(d["bpm"]), beats=[float(b) for b in d["beats"]],
                           downbeats=[float(b) for b in d["downbeats"]], segments=segs, stems=stems, source="replicate")


def _replicate_run(model: str, inputs: dict):
    import replicate  # pip install replicate ; needs REPLICATE_API_TOKEN
    return replicate.run(model, input=inputs)


def _file_name(item) -> str:
    url = getattr(item, "url", None) or str(item)
    from urllib.parse import urlparse
    return os.path.basename(urlparse(url).path)


def _fetch(item, dst: str) -> str:
    """item may be a replicate FileOutput (has .read()), an http(s) URL, or a local path."""
    if hasattr(item, "read") and callable(item.read):
        with open(dst, "wb") as fo:
            fo.write(item.read())
        return dst
    url = str(item)
    if url.startswith(("http://", "https://")):
        import requests
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        with open(dst, "wb") as fo:
            fo.write(r.content)
        return dst
    import shutil
    shutil.copyfile(url, dst)
    return dst


# ----------------------------------------------------------------------------
# fallback: librosa-only structure (no stems)
# ----------------------------------------------------------------------------

def from_librosa(fr: Frames, y: np.ndarray, sr: int = SR) -> StructureResult:
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=fr.onset_env, sr=sr, hop_length=HOP, units="frames", trim=False)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP).tolist()
    # downbeat phase by low-end + onset salience
    downbeats = beats[::4]
    if len(beats) >= 8:
        best, best_score = 0, -1.0
        for p in range(4):
            idx = [fr.frame(t) for t in beats[p::4]]
            score = float(np.mean(fr.low_energy[idx] + fr.onset_env[idx]))
            if score > best_score:
                best, best_score = p, score
        downbeats = beats[best::4]

    # novelty segmentation on beat-synchronous texture features
    # texture features only (chroma would make every section in the same key look alike)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8, hop_length=HOP)[1:]
    mfcc = mfcc[:, :len(fr.times)] if mfcc.shape[1] >= len(fr.times) else np.pad(mfcc, ((0, 0), (0, len(fr.times) - mfcc.shape[1])), mode="edge")
    feats = np.vstack([
        3 * fr.energy_rel[None, :], 2 * fr.brightness[None, :], 2 * fr.density[None, :], 2 * fr.low_energy[None, :],
        0.5 * mfcc / (np.abs(mfcc).max() + 1e-9),
    ] + [2 * sf.activity[None, :] for sf in fr.stems.values()])
    bf = np.asarray(beat_frames if len(beat_frames) > 8 else np.arange(0, feats.shape[1], FPS_INT() // 2))
    sync = librosa.util.sync(feats, bf, aggregate=np.mean)
    sync = (sync - sync.mean(axis=1, keepdims=True)) / (sync.std(axis=1, keepdims=True) + 1e-6)
    btimes = _novelty_boundaries(sync, bf, sr, fr.duration, kernel_beats=16, min_gap_beats=8)
    segs = [(btimes[i], btimes[i + 1], "seg") for i in range(len(btimes) - 1) if btimes[i + 1] - btimes[i] > 0.5]
    return StructureResult(bpm=tempo, beats=beats, downbeats=downbeats, segments=segs, stems={}, source="librosa")


def _novelty_boundaries(sync: np.ndarray, beat_frames: np.ndarray, sr: int, duration: float,
                        kernel_beats: int = 16, min_gap_beats: int = 8) -> list:
    """Foote-style checkerboard novelty on a beat-synchronous self-similarity matrix."""
    n = sync.shape[1]
    if n < 2 * kernel_beats:
        return [0.0, duration]
    X = sync / (np.linalg.norm(sync, axis=0, keepdims=True) + 1e-9)
    S = X.T @ X                                   # cosine self-similarity, n x n
    k = kernel_beats
    g = np.exp(-0.5 * (np.linspace(-1.5, 1.5, 2 * k) ** 2))
    sign = np.sign(np.arange(2 * k) - k + 0.5)
    K = np.outer(g, g) * np.outer(sign, sign)     # tapered checkerboard
    nov = np.zeros(n)
    Sp = np.pad(S, k, mode="edge")
    for i in range(n):
        nov[i] = np.sum(Sp[i:i + 2 * k, i:i + 2 * k] * K)
    nov = np.maximum(nov, 0)
    nov /= nov.max() + 1e-9
    peaks = librosa.util.peak_pick(nov, pre_max=min_gap_beats, post_max=min_gap_beats, pre_avg=2 * k, post_avg=2 * k,
                                   delta=0.08, wait=min_gap_beats)
    times = [0.0] + [float(librosa.frames_to_time(beat_frames[p], sr=sr, hop_length=HOP)) for p in peaks] + [duration]
    out = [times[0]]
    for t in times[1:]:
        if t - out[-1] >= 2.0:
            out.append(t)
    if out[-1] < duration:
        out[-1] = duration
    return out


def FPS_INT() -> int:
    return int(round(SR / HOP))
