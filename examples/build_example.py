"""Rebuild the example in examples/output/ from the synthetic cue, using the Python API.

    python examples/build_example.py

1. Renders the synthetic trailer cue (seeded, so it comes out the same every time): a 42 s mix,
   its four stems and the ground-truth structure, into examples/synth_cue/.
2. Analyses the mix with that structure and those stems (no model download, no GPU, ~20 s).
3. Writes every output (SongMap JSON, EDL and CSV markers, song-map image, HTML player) to
   examples/output/, with paths relative to the repo so the files work on any machine and on
   GitHub Pages.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from trailer_ear import analyze                                     # noqa: E402
from trailer_ear.export import plot_song_map, write_csv, write_edl  # noqa: E402
from trailer_ear.player import write_player                         # noqa: E402
from trailer_ear.synth import render                                # noqa: E402


def main() -> None:
    os.chdir(ROOT)
    cue_dir, out_dir = "examples/synth_cue", "examples/output"
    os.makedirs(out_dir, exist_ok=True)

    paths = render(cue_dir)
    m, frames = analyze(paths["mix"], structure="provided", struct_json=paths["structure"],
                        stems_dir=cue_dir, work_dir=os.path.join(out_dir, "work"))
    m.source_path = "examples/synth_cue/mix.wav"      # repo-relative instead of this machine's path

    m.to_json(f"{out_dir}/mix.songmap.json")
    write_edl(m, f"{out_dir}/mix.markers.edl", fps=24)
    write_csv(m, f"{out_dir}/mix.markers.csv")
    plot_song_map(m, frames, f"{out_dir}/mix.songmap.png")

    player = write_player(m, f"{out_dir}/mix.player.html", audio_path=paths["mix"], title="example (synthetic cue)")
    with open(player, encoding="utf-8") as f:
        page = f.read()
    page = re.sub(r'\n\s*<source src="file:[^"]*">', "", page)   # drop the absolute file:// fallback
    with open(player, "w", encoding="utf-8") as f:
        f.write(page)

    print(f"wrote {out_dir}/: mix.songmap.json, mix.markers.edl, mix.markers.csv, mix.songmap.png, mix.player.html")


if __name__ == "__main__":
    main()
