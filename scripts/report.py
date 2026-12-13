"""Condense every SongMap under out/ into one comparison table (markdown to stdout).

  python scripts/report.py            # all cues under out/
  python scripts/report.py out/x out/y
"""
from __future__ import annotations

import glob
import json
import os
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def one(m):
    g = m["grid"]
    name = os.path.splitext(os.path.basename(m["source_path"]))[0]
    secs = m["sections"]
    labels = " > ".join(s["functional_label"].replace("_", " ") for s in secs)
    forms = " > ".join(s["form_label"] for s in secs)
    big = [h for h in m["hits"] if h["impact"] >= 0.5]
    dips = [h for h in m["hits"] if h["preceded_by_dip"] and h["impact"] >= 0.5]
    btn = next((h for h in m["hits"] if h["is_button"]), None)
    kinds = {}
    for d in m["dropouts"]:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    free = sum(b - a for a, b in g["free_time_regions"])
    return {
        "cue": name, "dur": m["duration"], "bpm": g["bpm"], "sig": g["time_signature"], "trust": g["confidence"],
        "free_s": free, "n_sec": len(secs), "labels": labels, "forms": forms,
        "hits50": len(big), "dips50": len(dips), "button": f"{btn['time']:.1f}" if btn else "-",
        "dropouts": ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())) or "-",
        "risers": len(m["risers"]), "stem_ev": len(m["stem_events"]), "key": m["key"],
        "mm": "; ".join(f"{x['kind']}@{x['time']:.1f}" for x in m["money_moments"]),
        "sections": secs, "risers_l": m["risers"], "dropouts_l": m["dropouts"], "hits_l": m["hits"],
    }


def main(argv):
    dirs = argv or sorted(glob.glob("out/*/"))
    rows = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.songmap.json")):
            rows.append(one(load(p)))
    rows.sort(key=lambda r: r["dur"])
    print("| cue | dur | BPM | trust | free-time s | sections (functional) | hits>=.5 | after-dip | button | dropouts | risers | stem ev | key |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['cue']} | {r['dur']:.0f} | {r['bpm']:.0f} | {r['trust']:.0%} | {r['free_s']:.0f} | {r['labels']} | {r['hits50']} | {r['dips50']} | "
              f"{r['button']} | {r['dropouts']} | {r['risers']} | {r['stem_ev']} | {r['key']} |")
    print()
    for r in rows:
        print(f"### {r['cue']}  ({r['dur']:.0f}s, {r['bpm']:.0f} BPM, trust {r['trust']:.0%})")
        print(f"form labels: {r['forms']}")
        for s in r["sections"]:
            print(f"  {s['start']:6.1f}-{s['end']:6.1f}  {s['functional_label']:<10} ({s['form_label']:<7}) e={s['energy_mean']:.2f} {s['energy_trend']:<7} d={s.get('density_mean', 0):.2f} p={s.get('pulse', 0):.0%} "
                  f"stems={','.join(s['stems_active']) or '-':<22} hits={s['hit_count']:<3} shots {s['shot_length_s'][0]}-{s['shot_length_s'][1]}s")
        print("  big hits: " + "  ".join(f"{h['time']:.1f}({h['impact']:.2f}{'*' if h['preceded_by_dip'] else ''}{'B' if h['is_button'] else ''})"
                                         for h in r["hits_l"] if h["impact"] >= 0.5))
        if r["dropouts_l"]:
            print("  dropouts: " + "  ".join(f"{d['start']:.1f}-{d['end']:.1f} {d['kind']}[{','.join(d['remaining_stems']) or '-'}]" for d in r["dropouts_l"]))
        if r["risers_l"]:
            print("  risers:   " + "  ".join(f"{x['start']:.1f}->{x['end']:.1f} {'+'.join(x['cues'])}" for x in r["risers_l"]))
        print("  money:    " + r["mm"])
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
