"""CLI.

  trailer-ear analyze track.wav --out out/                        # auto backend
  trailer-ear analyze track.wav --structure local --out out/      # all-in-one-infer in this env
  trailer-ear analyze track.wav --structure replicate --out out/  # hosted (REPLICATE_API_TOKEN)
  trailer-ear analyze track.wav --listener gemini --out out/      # + AI listener (GEMINI_API_KEY)
  trailer-ear analyze mix.wav --structure provided --struct-json s.json --stems-dir stems/ --out out/
  trailer-ear synth synth_cue/                                    # render the test cue
  trailer-ear play out/track.songmap.json                          # open the song-map player in the browser
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .fuse import analyze
from .export import write_edl, write_csv, plot_song_map, marker_list


def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; keep the summary printable whatever the listener returns.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    p = argparse.ArgumentParser(prog="trailer-ear")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a track into a SongMap")
    a.add_argument("audio")
    a.add_argument("--out", default="out")
    a.add_argument("--structure", default="auto", choices=["auto", "local", "replicate", "provided", "none"])
    a.add_argument("--struct-json")
    a.add_argument("--stems-dir")
    a.add_argument("--listener", choices=["gemini"], default=None)
    a.add_argument("--fps", type=float, default=24.0)
    a.add_argument("--edl-start", default="01:00:00:00", help="timeline start TC for the EDL (Resolve default 01:00:00:00)")
    a.add_argument("--phrase-len", type=int, default=4)
    a.add_argument("--device", default=None, help="cuda|cpu|mps for the local All-In-One backend")
    a.add_argument("--no-plot", action="store_true")

    s = sub.add_parser("synth", help="render the synthetic test cue (stems + mix + structure.json)")
    s.add_argument("out_dir", nargs="?", default="synth_cue")

    sub.add_parser("doctor", help="check hosted backends: tokens, SDKs, and that the Replicate models accept what we send")

    pl = sub.add_parser("play", help="write the song-map player (HTML: playhead over the map + live readers) and open it")
    pl.add_argument("songmap", help="<name>.songmap.json")
    pl.add_argument("--audio", help="audio file to play (default: the SongMap's source_path)")
    pl.add_argument("--out", help="where to write the .player.html (default: next to the JSON)")
    pl.add_argument("--no-open", action="store_true", help="write the file but do not open a browser")
    pl.add_argument("--serve", action="store_true", help="serve the player over HTTP instead of opening the file (seekable; use --bind 0.0.0.0 for other devices)")
    pl.add_argument("--port", type=int, default=8794)
    pl.add_argument("--bind", default="127.0.0.1")

    args = p.parse_args(argv)

    if args.cmd == "doctor":
        return doctor()

    if args.cmd == "play":
        return play(args.songmap, audio=args.audio, out=args.out, open_browser=not args.no_open,
                    serve=args.serve, port=args.port, bind=args.bind)

    if args.cmd == "synth":
        from .synth import render
        paths = render(args.out_dir)
        print(json.dumps(paths, indent=2))
        return 0

    os.makedirs(args.out, exist_ok=True)
    m, fr = analyze(args.audio, structure=args.structure, struct_json=args.struct_json, stems_dir=args.stems_dir,
                    listener=args.listener, work_dir=os.path.join(args.out, "work"), phrase_len=args.phrase_len,
                    device=args.device)
    base = os.path.splitext(os.path.basename(args.audio))[0]
    m.to_json(os.path.join(args.out, f"{base}.songmap.json"))
    write_edl(m, os.path.join(args.out, f"{base}.markers.edl"), fps=args.fps, timeline_start=args.edl_start)
    write_csv(m, os.path.join(args.out, f"{base}.markers.csv"))
    if not args.no_plot:
        plot_song_map(m, fr, os.path.join(args.out, f"{base}.songmap.png"))
    from .player import write_player
    player_path = write_player(m, os.path.join(args.out, f"{base}.player.html"))
    print_summary(m)
    print(f"\nplayer: {player_path}   (open it in a browser, or: trailer-ear play {os.path.join(args.out, base + '.songmap.json')})")
    return 0


def play(songmap_json: str, audio=None, out=None, open_browser: bool = True, serve: bool = False,
         port: int = 8794, bind: str = "127.0.0.1") -> int:
    """Write the HTML player for an existing SongMap JSON and open it (as a file, or served over HTTP)."""
    import pathlib
    import webbrowser
    from .player import write_player, serve as _serve
    with open(songmap_json, encoding="utf-8") as f:
        d = json.load(f)
    if not out:
        name = os.path.basename(songmap_json)
        name = name[: -len(".songmap.json")] if name.endswith(".songmap.json") else os.path.splitext(name)[0]
        out = os.path.join(os.path.dirname(os.path.abspath(songmap_json)), name + ".player.html")
    p = os.path.abspath(write_player(d, out, audio_path=audio))
    print(p)
    if serve:
        audio_abs = os.path.abspath(audio or d.get("source_path", "") or p)
        try:
            root = os.path.commonpath([p, audio_abs])
        except ValueError:                       # different drives: the audio will not be reachable
            root = os.path.dirname(p)
        if os.path.isfile(root):
            root = os.path.dirname(root)
        _serve(root, open_path=os.path.relpath(p, root), port=port, bind=bind, open_browser=open_browser)
        return 0
    if open_browser:
        webbrowser.open(pathlib.Path(p).resolve().as_uri())
    return 0


def doctor() -> int:
    """Pre-flight for the hosted path. Costs nothing: only metadata calls."""
    from . import structure as st
    ok = True

    def line(good, msg):
        nonlocal ok
        ok = ok and good
        print(("  ok   " if good else "  FAIL ") + msg)

    print("Replicate (structure + stems)")
    tok = bool(os.environ.get("REPLICATE_API_TOKEN"))
    line(tok, "REPLICATE_API_TOKEN set" if tok else "REPLICATE_API_TOKEN not set  (export REPLICATE_API_TOKEN=r8_...)")
    try:
        import replicate  # noqa: F401
        line(True, "replicate SDK installed")
        if tok:
            for ref, want in ((st.ALLIN1_REPLICATE, "demux"), (st.DEMUCS_REPLICATE, "audio")):
                try:
                    mdl = replicate.models.get(ref)
                    ver = mdl.latest_version
                    props = (ver.openapi_schema.get("components", {}).get("schemas", {}).get("Input", {}).get("properties", {})
                             if ver and getattr(ver, "openapi_schema", None) else {})
                    has = want in props
                    line(has, f"{ref} reachable; latest version {ver.id[:8] if ver else '?'}; input '{want}' "
                              f"{'present' if has else 'MISSING (adapter will fall back)'}")
                except Exception as e:  # noqa: BLE001
                    line(False, f"{ref}: {str(e)[:160]}")
    except ImportError:
        line(False, "replicate SDK missing  (pip install -e '.[replicate]')")

    print("Gemini (listener)")
    key = bool(os.environ.get("GEMINI_API_KEY"))
    line(key, "GEMINI_API_KEY set" if key else "GEMINI_API_KEY not set  (listener disabled until you export it)")
    try:
        import google.genai  # noqa: F401
        line(True, "google-genai SDK installed")
    except ImportError:
        line(False, "google-genai SDK missing  (pip install -e '.[listener]')")
    print("\n" + ("All good - run: trailer-ear analyze cue.wav --structure replicate --listener gemini --out out/" if ok
                   else "Fix the FAIL lines above; the librosa-only fallback still works for hits and breaths."))
    return 0 if ok else 1


def print_summary(m) -> None:
    g = m.grid
    print(f"\n{os.path.basename(m.source_path)}  {m.duration:.1f}s  {g.bpm:.1f} BPM  {g.time_signature}/4  key {m.key or '?'}  "
          f"grid trust {g.confidence:.0%}  [structure: {m.provenance.get('structure')}, stems: {m.provenance.get('stems')}]")
    if g.free_time_regions:
        print("  free-time regions:", ", ".join(f"{a:.1f}-{b:.1f}" for a, b in g.free_time_regions))
    print("\nSECTIONS")
    for s in m.sections:
        moods = f"  [{', '.join(s.moods)}]" if s.moods else ""
        print(f"  {s.start:6.2f}-{s.end:6.2f}  {s.functional_label:<10} ({s.form_label:<7}) energy {s.energy_mean:.2f} {s.energy_trend:<7} pulse {s.pulse:4.0%} "
              f"stems {','.join(s.stems_active) or '-':<24} shots {s.shot_length_s[0]}-{s.shot_length_s[1]}s{moods}")
        if s.editor_note:
            print(f"           note: {s.editor_note}")
    print("\nHITS (impact >= 0.35)")
    for h in m.hits:
        if h.impact >= 0.35 or h.is_button:
            flags = " ".join(f for f, on in (("after-dip", h.preceded_by_dip), ("downbeat", h.on_downbeat), ("phrase", h.on_phrase),
                                             ("section", h.on_section_boundary), ("BUTTON", h.is_button)) if on)
            print(f"  {h.time:6.2f}  impact {h.impact:.2f}  strength {h.strength:.2f}  dip {h.dip_depth_db:5.1f} dB  {flags}")
    print("\nDROPOUTS")
    for d in m.dropouts:
        print(f"  {d.start:6.2f}-{d.end:6.2f}  {d.kind:<9} {d.duration:.2f}s  {d.depth_db:.0f} dB  remains: {', '.join(d.remaining_stems) or '-'}")
    print("\nRISERS")
    for r in m.risers:
        print(f"  {r.start:6.2f}-{r.end:6.2f}  {r.duration:.1f}s  {', '.join(r.cues)}  -> {r.resolves_to}")
    print("\nSTEM EVENTS")
    print("  " + "  ".join(f"{e.stem} {e.kind}@{e.time:.2f}" for e in m.stem_events))
    print("\nMONEY MOMENTS")
    for mm in m.money_moments:
        rng = f"-{mm.end:.2f}" if mm.end else ""
        print(f"  {mm.time:6.2f}{rng}  {mm.kind:<17} {mm.note}")
    if m.jump_points:
        print("\nJUMP POINTS (shorten the cue)")
        for jp in m.jump_points[:5]:
            print(f"  {jp.from_time:6.2f} -> {jp.to_time:6.2f}  sim {jp.similarity:.2f}  {jp.note}")
    if m.arc_summary:
        print("\nARC\n  " + m.arc_summary)


if __name__ == "__main__":
    sys.exit(main())
