# trailer-ear

Hear a song the way a game-trailer editor does.

Give it a music cue. It gives back a **SongMap**: the beat grid, the sections in trailer terms (cold open, build, pull
back, back end, tail), the hits ranked by impact, the breaths, the risers, where each stem comes in and drops out, a cut
score for every beat, and the "money moments" an editor would cut to. You get it as JSON, as markers you can import into
DaVinci Resolve, Premiere or Final Cut, as a CSV, as an image, and as an HTML player that follows along while the song plays.

![Song map of the example cue](examples/output/mix.songmap.png)

**Try the player:** [the example in your browser](https://aaronmichaelfrost.github.io/trailer-ear/examples/output/mix.player.html)
(press space to play; `[` and `]` jump between money moments).

## What it hears

| | |
|---|---|
| **Grid** | BPM, beats, downbeats, bars and phrases, and per bar whether the pulse is really audible (so it can mark free-time stretches where cutting on the beat means nothing) |
| **Sections** | trailer-functional labels with each section's energy, trend (rising, flat, falling) and a suggested shot length |
| **Hits** | every impact ranked; hits after silence flagged as reveal moments; the **button** (the final hit to land the title card on) |
| **Breaths** | dropouts and silences, with what is left playing in them (room for a line of VO or one sound effect) |
| **Risers** | build-ups in loudness or brightness and the moment they release |
| **Stems** | drums, bass, vocals and other coming in and out (Demucs stems, or your own) |
| **Cut score** | for every beat, how well a cut lands there and why |
| **Money moments** | the handful of moments an editor would build the trailer around |
| **Jump points** | phrase starts that sound alike, so you can shorten the cue without a bump |

The design, the SongMap contract and how each detector was tuned are in [SPEC.md](SPEC.md).

## The example

[`examples/output/`](examples/output) is the full output for a 42-second synthetic trailer cue that the tool renders
itself (no licensed music, ground truth known):

```
mix.wav  42.0s  120.0 BPM  4/4  key D minor  grid trust 76%  [structure: provided, stems: yes]

SECTIONS
    0.00-  8.00  cold_open  (intro  ) energy 0.31 rising  pulse  25% stems -                        shots 2.0-4.0s
    8.00- 16.00  front_end  (verse  ) energy 0.53 flat    pulse  75% stems other                    shots 2.0-4.0s
   16.00- 24.00  build      (bridge ) energy 0.90 rising  pulse 100% stems drums,bass,other         shots 0.5-1.0s
   24.00- 26.00  pull_back  (break  ) energy 0.86 falling pulse 100% stems drums,other              shots 1.5-4.0s
   26.00- 36.00  back_end   (chorus ) energy 0.87 falling pulse  80% stems drums,bass,vocals,other  shots 0.5-1.0s
   36.00- 42.00  tail       (outro  ) energy 0.28 falling pulse 100% stems -                        shots 3.0-8.0s

MONEY MOMENTS
   16.00  drums_in          pulse arrives: switch from mood to momentum
   16.02  hit_after_silence hit lands 20 dB above the second before it (impact 0.69): a reveal goes here
   24.00  riser_release     3.0s build in loudness, brightness releases here: start the escalation 3.0s earlier
   24.89-25.96  longest_breath    1.1s pull_back (other remains): room for a line of VO or one SFX
   26.03  hit_after_silence hit lands 13 dB above the second before it (impact 0.49): a reveal goes here
   36.01  hit_after_silence hit lands 99 dB above the second before it (impact 1.00): a reveal goes here
   36.01  button            final hit: land the title card on this frame
```

(That is part of what `trailer-ear analyze` prints; it also lists every hit, dropout, riser, stem entry and jump point.)

| file | what it is |
|---|---|
| [`mix.songmap.json`](examples/output/mix.songmap.json) | the SongMap, everything above as data |
| [`mix.markers.edl`](examples/output/mix.markers.edl) | timeline markers, coloured by kind; import into Resolve / Premiere / FCP |
| [`mix.markers.csv`](examples/output/mix.markers.csv) | the same markers as a table |
| [`mix.songmap.png`](examples/output/mix.songmap.png) | the image at the top of this page |
| [`mix.player.html`](examples/output/mix.player.html) | the live player (one self-contained page) |

`python examples/build_example.py` rebuilds all of it through the Python API in about 20 seconds.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/aaronmichaelfrost/trailer-ear
cd trailer-ear
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .                                     # core: runs anywhere, no GPU, no keys
```

Optional extras:

```bash
pip install -e ".[local]"       # All-In-One structure model + Demucs stems, in-process (a GPU helps a lot)
pip install -e ".[replicate]"   # the same two models, hosted on Replicate (REPLICATE_API_TOKEN, ~$0.10 per track)
pip install -e ".[listener]"    # Gemini listens to the cue and adds moods, instruments and editor notes (GEMINI_API_KEY)
pip install -e ".[dev]"         # pytest; then: pytest -q
```

For `[local]` on an NVIDIA card, install a CUDA build of torch first, for example
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`.

## Run it yourself

The synthetic cue, from scratch:

```bash
trailer-ear synth synth_cue/
trailer-ear analyze synth_cue/mix.wav --structure provided --struct-json synth_cue/structure.json --stems-dir synth_cue --out out/synth/
trailer-ear play out/synth/mix.songmap.json --serve
```

Your own cue:

```bash
trailer-ear analyze cue.wav --out out/cue/                                   # picks the best backend you have installed
trailer-ear analyze cue.wav --structure local --device cuda --out out/cue/   # All-In-One + Demucs on your GPU
trailer-ear analyze cue.wav --structure replicate --listener gemini --out out/cue/
trailer-ear analyze cue.wav --fps 24 --edl-start 01:00:00:00 --out out/cue/  # match your timeline for the EDL
trailer-ear doctor                                                           # checks keys and hosted models before you spend anything
```

With no structure model installed it falls back to librosa alone: the grid, hits, breaths and cut scores still work, but
the sections are rougher and there are no stems. With `[local]` the first cue takes a few minutes (model weights
download), then about 60 to 110 seconds per two-minute cue on a laptop GPU; re-runs on the same cue reuse the cached
model output and take 20 to 45 seconds.

## The player

```bash
trailer-ear play out/cue/cue.songmap.json            # open the player as a file
trailer-ear play out/cue/cue.songmap.json --serve    # serve it locally so seeking works (--bind 0.0.0.0 to open it on a tablet)
```

The song map scrolls under a playhead while the cue plays, with four live cards:

- **Now**: the section you are in, its energy and trend, the pulse, the suggested shot length, which stems are playing.
- **Feel**: moods and instruments when the Gemini listener has run; otherwise intensity, tension and density read from the signal.
- **Next**: the next money moment, big hit and section, with countdowns.
- **Cut**: the nearest beat's cut score and why. It flashes green on a strong beat; the Now card flashes red on a hit.

Keys: space play/pause, arrows ±2 s (shift ±10 s), `[` `]` previous/next money moment, `,` `.` previous/next section,
`0` back to the start. Click anywhere on the map to seek.

## More tools

```bash
python scripts/report.py                                                  # one comparison table for every SongMap under out/
python scripts/cut_cue.py song.wav cues/song_edit.wav 0:27.5 67.49:108.33 141.66:end   # cut a song to trailer length; splices snap to the drum hits
```

Push the markers straight into a running DaVinci Resolve timeline:

```python
from trailer_ear import analyze
from trailer_ear.export import push_to_resolve

m, _ = analyze("cue.wav", structure="local")
push_to_resolve(m, music_clip_start_frame=86400)   # the frame where the cue starts on your timeline
```

## Layout

```
trailer_ear/
  schema.py      the SongMap contract (dataclasses)
  features.py    frame features: loudness, flux, hit envelope, onset density, brightness, stem presence
  structure.py   structure backends: All-In-One (local) | Replicate | your own JSON | librosa fallback
  grid.py        bars, phrases, per-bar pulse trust, free-time regions
  events.py      hits (and the button), dropouts, risers, stem entries and exits
  arc.py         energy per section, trend, trailer-functional labels, shot-length bands
  guidance.py    cut score per beat, money moments, jump points
  listener.py    the Gemini listener: prompt, structured output, merge
  fuse.py        analyze(): runs the whole pipeline
  export.py      JSON, EDL, CSV, PNG, Resolve push
  synth.py       the synthetic trailer cue with its ground truth
  player.py      the HTML player and a small local server with range requests (for seeking)
  cli.py
examples/        the example cue, its outputs and the script that rebuilds them
scripts/         report.py (compare many cues), cut_cue.py (cut a song to length)
tests/           regression suite on the synthetic cue, export writers, segment cleaning, the Replicate adapter
```

## Status

Tested end to end with the local models on eight licensed horror and thriller trailer cues (57 to 144 seconds); the
tuning that came out of that is written up in [SPEC.md](SPEC.md) sections 6 and 7. The Replicate and Gemini adapters
are written (the Replicate one is tested against a fake runner) but neither has been run against the live service yet.

## License

[MIT](LICENSE)
