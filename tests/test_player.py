"""The HTML player: self-contained, embeds the SongMap, points at the audio, survives '</' in the data;
the local server honours byte ranges (without that a browser cannot seek inside the audio)."""

import json
import os
import re
import sys
import tempfile
import threading
import urllib.request

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailer_ear.synth import render                    # noqa: E402
from trailer_ear.fuse import analyze                     # noqa: E402
from trailer_ear.player import write_player, make_server  # noqa: E402
from trailer_ear.cli import main                         # noqa: E402


@pytest.fixture(scope="module")
def cue():
    d = tempfile.mkdtemp(prefix="te_player_")
    paths = render(d)
    m, _ = analyze(paths["mix"], structure="provided", struct_json=paths["structure"], stems_dir=d,
                   work_dir=os.path.join(d, "work"))
    return d, paths, m


def _embedded_json(html_text: str) -> dict:
    mm = re.search(r'<script type="application/json" id="songmap">(.*?)</script>', html_text, re.S)
    assert mm, "no embedded SongMap"
    return json.loads(mm.group(1))


def test_player_embeds_songmap_and_audio(cue):
    d, paths, m = cue
    m.arc_summary = "ends with </script> inside a note"          # must not break the page
    out = os.path.join(d, "mix.player.html")
    write_player(m, out)
    text = open(out, encoding="utf-8").read()
    assert text.startswith("<!DOCTYPE html>")
    assert "__TITLE__" not in text and "__SONGMAP__" not in text and "__AUDIO_URI__" not in text
    back = _embedded_json(text)
    assert back["duration"] == m.duration and len(back["sections"]) == len(m.sections)
    assert back["arc_summary"] == "ends with </script> inside a note"
    assert '<source src="mix.wav">' in text                         # relative path, same folder
    assert 'file:///' in text and text.count("<source src=") == 2  # plus the absolute file URI


def test_play_subcommand_writes_next_to_json(cue, capsys):
    d, paths, m = cue
    js = os.path.join(d, "mix.songmap.json")
    m.to_json(js)
    assert main(["play", js, "--no-open"]) == 0
    html_path = os.path.join(d, "mix.player.html")
    assert os.path.exists(html_path)
    assert capsys.readouterr().out.strip().endswith("mix.player.html")
    back = _embedded_json(open(html_path, encoding="utf-8").read())
    assert back["grid"]["bpm"] == 120.0


def test_server_honours_byte_ranges(cue):
    d, paths, m = cue
    httpd = make_server(d, port=0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/mix.wav"
        size = os.path.getsize(paths["mix"])
        with open(paths["mix"], "rb") as f:
            f.seek(1000)
            want = f.read(500)
        req = urllib.request.Request(url, headers={"Range": "bytes=1000-1499"})
        with urllib.request.urlopen(req) as r:
            assert r.status == 206
            assert r.headers["Content-Range"] == f"bytes 1000-1499/{size}"
            assert r.headers["Content-Length"] == "500"
            assert r.read() == want
        req = urllib.request.Request(url, headers={"Range": "bytes=0-"})     # how Chrome probes media
        with urllib.request.urlopen(req) as r:
            assert r.status == 206 and r.headers["Content-Range"] == f"bytes 0-{size - 1}/{size}"
        with urllib.request.urlopen(url) as r:                                # plain request still works
            assert r.status == 200 and int(r.headers["Content-Length"]) == size
        req = urllib.request.Request(url, headers={"Range": f"bytes={size + 10}-"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 416
    finally:
        httpd.shutdown()
        httpd.server_close()
