# trailer-ear — design spec v0.2

*The song-understanding layer of a game-trailer tool. Local-first desktop pipeline; cloud APIs only where a heavy model earns it.*

---

## 1. Goal

Take any music cue and produce a **SongMap**: a machine-readable account of the cue as a trailer editor hears it — precise enough to drive cut placement, rich enough to drive footage selection, and honest about its own confidence.

Everything downstream (shot selection, auto-assembly, review UI, NLE push) reads the SongMap and nothing else. So this document is mostly about *what the SongMap must contain* and *how each part is obtained and verified*.

Out of scope for this layer: picking footage, cutting, re-arranging music (except flagging where it *could* be shortened).

---

## 2. How a trailer editor hears a cue

An editor does not hear "emotion over time" as a single curve. They hear **five things at once**, at different time scales, and they are asking five questions:

| Question | Time scale | What answers it |
|---|---|---|
| Where can I cut so it feels locked to the music? | 20–500 ms | beats, downbeats, phrase starts, accents |
| What is the *shape* of this cue — where does it build, land, breathe, climax, end? | 2–30 s | sections with trailer-functional labels, energy arc |
| What are the **moments** — the hits, the dropouts, the risers — that the trailer must be built around? | 50 ms – 8 s | hits (ranked by impact), dropouts, risers, stem entries |
| What does each part *feel* like, and what footage belongs there? | per section | mood colour, instrumentation, editor's note |
| How fast should I be cutting here, and where is there room for VO / SFX / a title? | per section | shot-length band, negative-space windows, cuttability |

The vocabulary editors actually use is not verse/chorus. It is **trailer-ese**, and the SongMap labels sections with it:

- **cold open** — atmosphere, a hook, one line of VO fits
- **front end** — the first melodic statement, usually no drums; wides, world-building
- **build** — energy and tension rising into a payoff; escalation montage
- **pull-back** (the breath) — after a hit, everything drops out; one shot, one line, or silence
- **back end** — the drop; full texture; fast montage, one cut per bar → per beat
- **button** — the final hit that lands the title card
- **tail** — ring-out for logos / date / CTA

And the **moments** that carry a trailer, in order of value:

1. **Hit after silence** — a transient that arrives out of a dip. The single most valuable thing in a cue; a reveal goes here.
2. **Button** — the last big hit, followed by decay. Title card.
3. **Hit → pull-back** — a hit that is *followed* by everything dropping out. Equal to (1); often the mid-trailer turn.
4. **Riser release** — the end of a multi-bar build. The escalation montage ends here.
5. **Drums in** — the pulse arrives; the trailer changes gear from mood to momentum.
6. **Longest breath** — the biggest hole; where the one line of dialogue goes.
7. **Stutter / triplet hits** — 2–4 equally spaced hits; 2–4 quick cuts.

A key insight that shapes the whole pipeline: **most of these are measurable signal changes, not "emotion."** A hit is a loudness/transient contrast. A pull-back is drums leaving while a pad stays. A riser is loudness + brightness + onset density rising together over bars. Mood is the one layer that is not computable from signal rules — that is what the AI listener is for, and *only* that.

---

## 3. The SongMap contract

`trailer_ear/schema.py` is the source of truth. Summary:

```
SongMap
├─ grid         bpm, beats[], downbeats[], bars[], phrases[], time_signature,
│               confidence, free_time_regions[]   ← where no pulse is audible
├─ sections[]   start, end, form_label (model), functional_label (trailer-ese),
│               energy_mean/trend/slope, density_mean, pulse (0..1, how much of it has an audible grid),
│               stems_active[], hit_count,
│               moods[], instrumentation, editor_note   ← listener
│               shot_length_s[min,max], shot_length_beats[min,max]
├─ hits[]       time, strength, impact, preceded_by_dip, dip_depth_db,
│               on_downbeat/on_phrase/on_section_boundary, is_button, cluster_id
├─ dropouts[]   start, end, kind (silence|pull_back|breath), depth_db,
│               remaining_stems[] ('sub' = drums stem with no transients), follows_hit, duration
├─ risers[]     start, end, duration, cues[] (loudness|brightness|density),
│               resolves_to (hit|section), resolve_time
├─ stem_events[] time, stem, in|out, snapped_to_beat
├─ curves       10 Hz: energy, brightness, density, stem_activity{}
├─ cuttability[] per beat: score 0..1 + reasons[]
├─ money_moments[] time, kind, note   ← the list a trailer must use
├─ jump_points[] from_time, to_time, similarity   ← where the cue can be shortened
├─ key, arc_summary, lyrics[]          ← listener
└─ provenance{}                        ← which backend produced which layer
```

Design rules for the contract:

- **Times are seconds from file start.** Frame conversion happens only at export (EDL / Resolve API).
- **Everything carries its own confidence.** `grid.confidence`, `free_time_regions`, `hit.impact`, `riser.cues`, `snapped_to_beat`. Downstream must be able to tell "cut here, it is locked" from "cut here, nobody will hear the grid anyway."
- **Two labels per section, never one.** `form_label` is what the structure model said (verse/chorus); `functional_label` is what an editor would call it. They disagree constantly on orchestral cues and both are useful.
- **Energy is reported both absolute and relative.** `curves.energy` is dBFS-anchored (so a quiet cue stays quiet); section labelling uses the track-relative version (so a compressed pop song and a 50 dB-range orchestral cue both get sensible labels).

---

## 4. Pipeline (local-first)

```
audio ─┬─> [A] structure + stems ──> beats, downbeats, BPM, sections, 4 stems
       │        all-in-one-infer (local, GPU) | Replicate (hosted) | provided | librosa fallback
       │
       └─> [B] signal features (librosa, CPU, always local)
                loudness (fast/arc/relative), spectral flux, low-band flux, composite hit envelope,
                onset density, brightness, chroma, per-stem presence
                       │
                       ▼
            [C] grid: bars, phrases (reset at section starts), audible-pulse trust per bar
                       │
                       ▼
            [D] detectors (rules, deterministic, unit-tested on a synthetic cue)
                hits · dropouts · risers · stem events
                       │
                       ▼
            [E] arc + labels: energy per section, trend, trailer-functional label, shot-length band
                       │
                       ▼
            [F] guidance: cuttability per beat · money moments · jump points
                       │
                       ▼
            [G] AI listener (Gemini, audio in, JSON out) — mood, instrumentation, editor notes,
                arc summary, key, lyric hooks. Receives [A–F] as context; its timestamps are
                advisory and snapped to trusted downbeats.
                       │
                       ▼
            SongMap  ──>  JSON · EDL markers · CSV · song-map PNG · Resolve API push
```

### [A] Structure + stems

All-In-One (Kim & Nam, 2023) is the primary backend because one call gives beats, downbeats, BPM, labelled sections **and** the Demucs stems it separates internally. Hosted (the default now): `sakemin/all-in-one-music-structure-analyzer` on Replicate, called with `demux=True`, returns `[<name>.json, bass.wav, drums.wav, other.wav, vocals.wav]`; `ryan5453/demucs` is only the fallback for an older pinned version. Local: the maintained fork `all-in-one-infer` (pure PyTorch, no NATTEN compile), GPU strongly recommended.

The local path is verified (Windows 11, RTX 5070 laptop, torch 2.11 + cu128, `all-in-one-infer` 3.1): about 4 min for the first cue (weight downloads), then 60–110 s per two-minute cue, most of it CPU spectrogram extraction. The model's JSON is cached in `work/allin1/` and the stems in `work/demix/`, so re-running the detectors on a cue takes 20–45 s.

Known weaknesses the pipeline compensates for (all seen on the eight real cues in §6):
- Trained on pop (Harmonix). On trailer cues the *labels* (intro/inst/solo/chorus/outro) are near-meaningless; the *boundaries* are usable. We keep the labels as `form_label` and derive `functional_label` ourselves.
- It emits zero-length `start`/`end` stubs and the odd sub-bar sliver (5 of 8 cues). `structure.clean_segments` merges anything shorter than a bar into its neighbour before anything else looks at the segments.
- Beat tracking is unreliable in free-time passages (drones, rubato piano) — exactly where trailer cues open. Hence the per-bar audible-pulse test in [C].
- **Demucs' `drums` stem is not "the kit" on hybrid trailer cues.** It also carries sub booms, impact tails and noise sweeps: in one cue it sat at −11 dBFS during a riser with no drums playing, and in every "breath" before a hit it was the loudest stem. So nothing downstream treats "drums stem present" as "pulse present"; the pulse comes from the grid test, and a breath reports `sub` rather than `drums` when the stem has no transients.

The librosa-only fallback (beat tracking + checkerboard novelty on texture features) is a stopgap: on the synthetic cue it finds 3 of 5 boundaries, half a bar off, and cannot see a 2-second pull-back. Do not ship on it.

### [B] Signal features

All on one frame grid (22.05 kHz, hop 512, ~43 fps). Two decisions that mattered in testing:

- **Spectral flux is blind to a hit at the top of a riser.** When the spectrum is already full (noise sweep + snare roll), an impact adds almost no *new* energy per band. The composite `hit_env` adds low-band flux and the drums-stem onset envelope, and the hit detector takes a second candidate set from **loudness peaks**. Without this the 24.0 s hit in the test cue was missed entirely.
- **Stem presence is judged over ~a beat of energy, with an asymmetric window** (0.45 s past, 0.08 s future). A kick every 500 ms must read as "drums present"; an entry must not be reported early. Exits lag by up to half a second — acceptable, since the sound is still ringing.

### [C] Grid

Phrases are 4 bars (configurable) and **restart at every section boundary**, so phrase starts line up with what the ear hears as "a new idea." The per-bar trust test compares transient energy *on* the beats to *between* the beats; bars that fail become `free_time_regions`, and cuttability there is scaled down ×0.4. The grid still exists in those regions (the composer wrote to a tempo) — it is just marked as inaudible.

Two things learned on real cues: a dense wall (8ths or 16ths everywhere) fails the on-vs-off test although it is perfectly locked, so a second rule accepts bars with strong on-beat transients at least as strong as the off-beats and high onset density. And a beat-lag autocorrelation is *not* a usable periodicity test: it scored 0.75 inside a drone (any smooth envelope correlates with itself at short lags) and 0.04 inside a glitchy wall. Don't bring it back.

### [D] Detectors

| Detector | Core rule | Verified on synthetic cue |
|---|---|---|
| **hits** | peaks of `hit_env` ∪ loudness peaks; `impact = strength × low-end × (1 + 1.5·contrast) × grid bonuses`, where `contrast = max(peak−before, peak−after)`. A groove kick has contrast ≈ 0.1; a hit after silence or a hit→pull-back has 0.4–1.0. A hit in the first 0.6 s has its contrast and dip capped: the file's own leading silence is not a dip an editor can exploit (uncapped, a braam at 0.4 s outranked every real moment in three cues). | both hits found ±10 ms; button ranked #1; groove kicks < 0.4 |
| **button** | late hits (last 20 %) tried by impact; the first with nothing bigger after it (by strength *or* impact) whose aftermath decays wins. "Decays" = loudness falls over 2–8 s, **or** the rhythm is gone for good (onset density collapses after the hit and stays down to the end, with no big hit later: a held chord ringing out is still a button), or the file ends within 3 s. The rhythm rule is what catches buttons with long ring-outs; the "stays down to the end" part is what keeps a hit–silence–hit stutter before the real drop from being called one. | ✓; on real cues 8/8 cues get a button an editor would accept |
| **dropouts** | 0.1 s loudness ≥ 12 dB below the max of the preceding 4.5 s (excluding the last 0.5 s), ≥ 0.35 s long, not a trailing fade. `silence` < −45 dBFS; `pull_back` = drums absent but something sounding (judged on *instantaneous* stem level, so a ringing impact does not count); else `breath`. If the drums stem is what remains but has no transients, it is reported as `sub` and the hole counts as a pull-back. | pull-back 24.9–26.0 (other remains), silence 35.5–36.0 (nothing remains) |
| **risers** | anchored at each strong hit / section start; window bounded by the previous strong event; start = the *knee* (last moment the z-scored tension composite was within 10 % of its floor); must gain ≥ 0.4 σ, be ≥ 1 bar, and the rise must be **distributed** (no single quarter carries > 70 % of it — that is an entrance, not a build). ≥ 2 of {loudness, brightness, density} must rise with r ≥ 0.6. **Known gap:** the most common riser shape on the real cues — a bright sweep up, then everything but the sub drops out for ~0.5 s, then the hit — is not caught (only brightness rises; loudness and density fall). The hit itself is still a `hit_after_silence` money moment. | found, end exact, start 1.0 s late (20.0 → 21.0); zero false risers in the drop; 2 found on 8 real cues |
| **stem events** | hysteresis 0.6/0.4 on presence, runs < 0.25 s removed, snapped to the nearest beat within 120 ms | all 11 entries/exits; entries ≤ 0.2 s, exits ≤ 0.6 s |

### [E] Arc and functional labels

Labels are **cue-relative**. The first real-cue run used an absolute threshold (back end = energy ≥ 0.62 with drums) and, because trailer cues are compressed, called a sparse hits-over-drone opening "back end" and produced "back end ×4" on two cues. Now:

- *intensity* = 0.7·energy_mean + 0.3·density_mean per section; a section is **at climax level** when it is within 0.12 of the cue's peak intensity and its energy is ≥ 0.62 (or it directly follows a back end, starts ≥ 0.6 and its 80th-percentile energy is up there — the end of the drop often dips before the button).
- *pulse* = the section has an audible grid for ≥ 50 % of its length, or onset density ≥ 0.45. *driving* = pulse **and** density ≥ 0.3 **and** (the drums stem is active, or density ≥ 0.4 — a busy ostinato without a kit still drives). Neither uses the Demucs drums stem alone, for the reason given in [A].

Before labelling, three splits are applied to the model's segments: a long segment that *opens* with a hole (a dropout ≥ 2 s starting within 2 s of its start) is split at the hole's end — the model put its boundary at the hit before the hole, the editor hears "pull-back, then the next section"; a segment containing the button is split at it; and a last segment that holds a loud plateau and then fades is split at the knee into back end + tail.

Rules, in priority order: button/tail → tail (last, not rising, energy < 0.45) → cold open (first, energy < 0.45) → pull-back (≤ 16 s; the level drops ≥ 0.22 at its start or ≥ 0.3 overall, or a dropout covers it, and it starts after a hit / the drop is big / the pulse stops — or, for ≤ 8 s sections, the pulse stops while the level holds: the hold before the button) → build (rising, and ends on a hit ≥ 0.4 or the next section is louder) → back end (at climax level) → build (driving, below climax level, with a climax still to come: the escalation act) → front end (not driving, not rising: the melodic / atmospheric statement with no pulse to cut to) → build (rising) → bridge.

Shot-length bands: cold open 2–6 s · front end 1–2 bars · build / mid 0.5–1 bar · back end 1 beat – 0.5 bar · pull-back 1.5–4 s · button/tail 3–8 s hold. These are starting points for the cut layer, expressed in both seconds and beats.

### [F] Guidance

- **Cuttability per beat**: 0.2 base + downbeat 0.2 + phrase 0.2 + section 0.25 + accent up to 0.25 + hit up to 0.35, ×0.4 in free time, capped at 1.
- **Money moments**: the ranked list in §2, generated from the detectors. This is the first thing a human should read. "Drums in" is **pulse arrival**: the start of the first run of 4 bars with an audible grid, real onsets and (when stems are known) the drums stem sounding, provided something *without* a pulse came before it; the cue gets none if the groove is there from bar one. The first Demucs drums entry was wrong on 7 of 8 real cues (it is usually the opening impact).
- **Jump points**: phrase-start bars whose texture vector (energy, brightness, density, low end, stem presence, a little chroma) matches at cosine ≥ 0.97 — candidate edits for shortening the cue. v0; Premiere Remix / Resolve AI Music Editor do this better today, but the SongMap should know where the seams are.

### [G] The AI listener

What it is for: the things no signal rule can give — mood colour from a fixed vocabulary, instrumentation in words, a one-line editor's note per section, the arc summary, key confirmation, lyric hooks. What it is **not** for: timing. It gets the full machine analysis in its prompt so it describes *our* sections rather than inventing its own, and any transition it adds is snapped to the nearest trusted downbeat.

Backend: Gemini audio input with a structured-output schema (`listener.py`). The prompt (`EDITOR_EAR_PROMPT`) is the editor's brief and is meant to be iterated on. Model name is an env var; audio-capable alternatives can be swapped in behind the same `run_*` / `merge_listener` interface. Cyanite's segment-wise mood tags are an optional second opinion at 15 s resolution.

---

## 5. NLE integration

Local-first means the tool should put markers *into the editor*, not into a browser:

- **DaVinci Resolve** — the Python scripting API (`DaVinciResolveScript`) can add colour-coded markers with notes directly to the open timeline (`export.push_to_resolve`). Resolve 20 also has native AI beat markers; ours add the semantic layer (sections, moments, breaths) on top.
- **EDL** — CMX3600 with Resolve marker comments imports into Resolve, Premiere and FCP (`export.write_edl`). Marker colour encodes class: section green, hit red, button purple, dropout blue, riser yellow, stem cyan, money pink.
- **Premiere** — EDL import, or a UXP panel later that reads the SongMap JSON directly.

---

## 6. Validation — how we know it "hears like an editor"

Three tiers, cheapest first:

1. **Synthetic cue with ground truth** (`synth.py`, `tests/`). A 42 s cue rendered as four true stems with every event at a known time. Tests the *detectors* independent of the structure model and separator. **Status: 7/7 passing.** This is the regression suite; every detector change runs against it.
2. **Hand-annotated real cues.** 10–20 licensed trailer cues (Audiomachine / Two Steps From Hell style, plus a few licensed songs with vocals), annotated by a trailer editor: sections, hits, breaths, risers, the button. Measures the full pipeline including All-In-One and Demucs. Metrics: hit precision/recall at ±50 ms, boundary F-measure at ±0.5 s, functional-label accuracy, riser start/end error. **Status:** eight licensed horror/thriller cues (57–144 s) have been run through the full local pipeline and reviewed against their song-map images and curves — not yet against an editor's annotations. `scripts/report.py` condenses every SongMap under `out/` into one table for this. The detector changes in §4 all came out of that review; the regression suite still passes.
3. **Published trailers as ground truth.** Take real game trailers whose cue is identifiable, run shot-cut detection on the video (PySceneDetect), align the cue, and ask: *do real editors' cuts land on our high-cuttability beats, and do their act changes land on our section boundaries?* This is the metric that answers the actual question — "does the tool hear what a great editor heard" — using the editor's own work as the label. Report: fraction of real cuts within ±1 frame of a beat we scored ≥ 0.6; fraction of our money moments that coincide with a visible reveal / title card.

---

## 7. Status and roadmap

**Verified (synthetic cue, provided structure + true stems):** all six functional labels, both hits, button, pull-back and silence with correct remaining stems, the riser, all stem entries/exits, grid trust (drone marked free-time, drums trusted), money moments, shot-length ordering, EDL/CSV/PNG/JSON export. 17 tests.

**Verified (eight real cues, local All-In-One + Demucs on an RTX 5070):** the pipeline end to end on Windows; every cue gets a button an editor would accept (including long ring-outs, fades and an abrupt end hit); the three highest cuttability beats are the real section hits; hits after silence are the right reveal moments; sparse openings are marked free-time; functional labels read as a trailer shape on all eight (e.g. cold open › build › build › back end ×3 › pull-back › tail). Two cues are "back end ×3": they open hard and stay there, and the labels are honest about it.

**Not yet verified:** the Replicate adapters (written defensively, exercised only by the fake-runner tests); the Gemini listener (needs a key); Resolve push (needs Resolve running); any of this against a human editor's annotations.

Roadmap, in order:
1. Tier-2 annotations: have an editor mark sections, hits, breaths, risers and the button on these eight cues; score with the metrics in §6 and tune against numbers rather than plots.
2. The sweep-then-hole riser shape (see [D]); stutter/triplet hit clusters as an explicit money moment; sub-drop detection (low-band energy falling while mids stay).
3. Stem events are noisy on real cues (40–120 per cue, mostly flicker at section boundaries); raise the minimum state length and merge events within a beat.
4. Wire the listener; iterate the prompt against the editor's notes on the same cues.
5. Key estimation is weak on drone-heavy cues (two horror cues came out "C major"); try energy-weighted chroma or let the listener decide.
6. Lyrics: word-level timestamps (Whisper / Gemini) when `has_vocals`; mark hooks that can sit under a title.
7. Resolve panel / Premiere UXP panel that renders the song map and lets the editor accept/reject markers.

---

## 8. Open decisions

- ~~Where does the heavy lifting run?~~ **Decided: hosted by default, local when there is a GPU.** Replicate runs All-In-One + Demucs (one call, `demux=True`, ~$0.10 / ~90 s per track). Local `all-in-one-infer` is the path that has actually been verified (RTX 5070, ~90 s per cue, free); the hosted adapters have not been run with a real token yet.
- **Which listener?** Gemini is wired because its API accepts raw audio with timestamps and structured output. If you have a preferred audio-capable model, the adapter is ~40 lines.
- **Which NLE first?** Resolve has the cleanest scripting path; Premiere needs a panel for anything beyond EDL import.
