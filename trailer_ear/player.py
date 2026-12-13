"""A self-contained HTML player for a SongMap: the song map drawn on a canvas, a playhead that follows
the audio, click-to-seek, and live readers (current section, feel, next moment, cut score) so an
editor can confirm what the map says against what they hear.

No server and no dependencies: the SongMap JSON is embedded, the audio is referenced by a relative
path and by an absolute file URI, and a file picker appears if neither loads.  `serve()` is there for
when a file:// page is inconvenient (another machine, a tablet): it is the stock http.server plus
byte-range support, without which a browser cannot seek inside the audio.
"""

from __future__ import annotations

import html
import json
import os
import pathlib
from typing import Optional, Union

from .schema import SongMap


def write_player(m: Union[SongMap, dict], path: str, audio_path: Optional[str] = None, title: Optional[str] = None) -> str:
    d = m.to_dict() if isinstance(m, SongMap) else m
    audio_path = audio_path or d.get("source_path", "")
    audio_abs = os.path.abspath(audio_path) if audio_path else ""
    audio_uri = pathlib.Path(audio_abs).as_uri() if audio_abs else ""
    try:
        audio_rel = os.path.relpath(audio_abs, os.path.dirname(os.path.abspath(path))).replace(os.sep, "/") if audio_abs else ""
    except ValueError:            # different drive on Windows: no relative path exists
        audio_rel = ""
    name = title or os.path.basename(audio_path or "song map")
    payload = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    out = (TEMPLATE.replace("__TITLE__", html.escape(name))
           .replace("__AUDIO_REL__", html.escape(audio_rel))
           .replace("__AUDIO_URI__", html.escape(audio_uri))
           .replace("__SONGMAP__", payload))
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    return path


def make_server(root: str, port: int = 8794, bind: str = "127.0.0.1"):
    """An HTTP server for `root` that honours Range requests (needed for audio seeking)."""
    import functools
    import http.server

    class Handler(http.server.SimpleHTTPRequestHandler):
        def send_head(self):
            self.byte_range = None
            rng = self.headers.get("Range", "")
            path = self.translate_path(self.path)
            if not rng.startswith("bytes=") or not os.path.isfile(path):
                return super().send_head()
            size = os.path.getsize(path)
            try:
                a, b = rng[len("bytes="):].split("-", 1)
                start = int(a) if a else max(0, size - int(b))
                end = min(size - 1, int(b)) if (a and b) else size - 1
            except ValueError:
                return super().send_head()
            if start > end or start >= size:
                self.send_response(416, "Requested Range Not Satisfiable")
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return None
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.byte_range = (start, end)
            return open(path, "rb")

        def copyfile(self, source, outputfile):
            if not getattr(self, "byte_range", None):
                return super().copyfile(source, outputfile)
            start, end = self.byte_range
            source.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = source.read(min(1 << 16, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)

        def log_message(self, fmt, *args):  # quiet
            pass

    return http.server.ThreadingHTTPServer((bind, port), functools.partial(Handler, directory=root))


def serve(root: str, open_path: Optional[str] = None, port: int = 8794, bind: str = "127.0.0.1",
          open_browser: bool = True) -> None:
    """Serve `root` and (optionally) open `open_path` (relative to root) in the browser. Blocks until Ctrl-C."""
    import webbrowser
    httpd = make_server(root, port, bind)
    host = "127.0.0.1" if bind in ("", "0.0.0.0") else bind
    url = f"http://{host}:{httpd.server_address[1]}/" + (open_path or "").replace(os.sep, "/")
    print(f"serving {root} at {url}   (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>trailer-ear — __TITLE__</title>
<style>
  :root { --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9; --surface:#fcfcfb; --card:#ffffff;
          --blue:#2a78d6; --orange:#eb6834; --aqua:#1baf7a; --yellow:#eda100; --magenta:#e87ba4; --green:#008300; --violet:#6250d6; --red:#e34948; }
  * { box-sizing: border-box; }
  body { margin:0; font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--surface); }
  header { display:flex; align-items:center; gap:14px; padding:10px 16px; border-bottom:1px solid var(--grid); flex-wrap:wrap; background:var(--card); position:sticky; top:0; z-index:5; }
  header h1 { font-size:15px; margin:0; font-weight:600; }
  header .meta { color:var(--ink2); }
  header .arc { flex-basis:100%; color:var(--ink2); font-style:italic; margin-top:-4px; }
  button { font:inherit; padding:5px 12px; border:1px solid var(--grid); background:var(--card); border-radius:6px; cursor:pointer; }
  button:hover { border-color:var(--ink2); }
  button.primary { background:var(--ink); color:#fff; border-color:var(--ink); min-width:76px; }
  select { font:inherit; padding:4px 6px; border:1px solid var(--grid); border-radius:6px; background:var(--card); }
  .time { font-variant-numeric: tabular-nums; font-weight:600; min-width:120px; }
  .hint { color:var(--muted); font-size:12px; margin-left:auto; }
  #banner { display:none; background:#fff4e5; border-bottom:1px solid #f3d9a4; padding:8px 16px; }
  #banner.show { display:block; }
  #mapwrap { overflow-x:auto; overflow-y:hidden; position:relative; background:var(--surface); border-bottom:1px solid var(--grid); }
  #stack { position:relative; }
  #stack canvas { position:absolute; left:0; top:0; display:block; }
  #stack canvas#map { position:relative; }
  #overlay { pointer-events:none; }
  .legend { display:flex; gap:16px; flex-wrap:wrap; padding:6px 16px; color:var(--ink2); font-size:12px; border-bottom:1px solid var(--grid); }
  .legend i { display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:5px; border-radius:2px; }
  .legend b { display:inline-block; width:10px; height:10px; vertical-align:middle; margin-right:5px; border-radius:2px; }
  main { display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:12px; padding:12px 16px; }
  .card { background:var(--card); border:1px solid var(--grid); border-radius:10px; padding:12px 14px; min-height:120px; transition: box-shadow .12s; }
  .card h3 { margin:0 0 8px; font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:600; }
  .card.flash-hit { box-shadow: 0 0 0 3px var(--red); }
  .card.flash-beat { box-shadow: 0 0 0 3px var(--green); }
  .big { font-size:26px; font-weight:700; line-height:1.1; margin-bottom:4px; }
  .big small { font-size:13px; font-weight:400; color:var(--ink2); margin-left:8px; }
  .kv { display:grid; grid-template-columns: max-content 1fr; gap:2px 10px; color:var(--ink2); }
  .kv b { color:var(--ink); font-weight:600; }
  .chips span { display:inline-block; padding:2px 9px; border-radius:999px; background:#efe9fb; color:var(--violet); margin:0 6px 6px 0; font-weight:600; }
  .chips span.signal { background:#eef3f8; color:var(--ink2); font-weight:500; }
  .meter { display:grid; grid-template-columns: 70px 1fr 42px; align-items:center; gap:8px; margin:3px 0; font-size:12px; color:var(--ink2); }
  .meter .bar { height:8px; background:var(--grid); border-radius:4px; overflow:hidden; }
  .meter .bar i { display:block; height:100%; width:0; background:var(--ink); transition: width .08s linear; }
  .meter b { text-align:right; font-variant-numeric: tabular-nums; }
  .next-item { padding:6px 0; border-top:1px dashed var(--grid); }
  .next-item:first-child { border-top:0; padding-top:0; }
  .next-item .k { font-weight:600; }
  .next-item .cd { float:right; font-variant-numeric: tabular-nums; color:var(--magenta); font-weight:700; }
  .note { margin-top:6px; color:var(--ink); }
  .muted { color:var(--muted); }
  ol.list { margin:0; padding:0; list-style:none; max-height:260px; overflow:auto; }
  ol.list li { padding:4px 6px; border-radius:6px; cursor:pointer; display:grid; grid-template-columns: 56px 1fr; gap:8px; }
  ol.list li:hover { background:#f3f2ee; }
  ol.list li.cur { background:#fde3e3; }
  ol.list li .t { font-variant-numeric: tabular-nums; color:var(--ink2); }
  .score { font-size:30px; font-weight:700; }
  .score.hi { color:var(--green); }
  .reasons { color:var(--ink2); }
  #live { display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--grid); margin-right:6px; vertical-align:middle; }
  #live.on { background:var(--green); }
</style>
</head>
<body>
<header>
  <h1><span id="live"></span>__TITLE__</h1>
  <span class="meta" id="hdrMeta"></span>
  <button class="primary" id="playBtn">Play</button>
  <span class="time" id="time">00:00.0 / 00:00.0</span>
  <label>speed <select id="speed"><option>0.5</option><option>0.75</option><option selected>1</option></select></label>
  <label>zoom <select id="zoom"><option selected>1</option><option>2</option><option>4</option></select></label>
  <span class="hint">space play/pause · ←/→ 2 s (shift 10 s) · [ ] money moments · , . sections · 0 start · click the map to seek</span>
  <div class="arc" id="arc"></div>
</header>
<div id="banner">Could not load the audio. Pick the cue file: <input type="file" id="pick" accept="audio/*,.wav,.mp3,.flac,.m4a,.aif,.aiff"></div>
<audio id="audio" preload="auto">
  <source src="__AUDIO_REL__">
  <source src="__AUDIO_URI__">
</audio>
<div id="mapwrap"><div id="stack"><canvas id="map"></canvas><canvas id="overlay"></canvas></div></div>
<div class="legend">
  <span><i style="background:#0b0b0b"></i>energy arc</span><span><i style="background:#6250d6"></i>brightness</span><span><i style="background:#1baf7a"></i>onset density</span>
  <span><i style="background:#e34948"></i>hit (▼ after dip)</span><span>★ button</span><span><b style="background:#2a78d6;opacity:.3"></b>dropout</span>
  <span><b style="background:#6250d6;opacity:.3"></b>riser</span><span><b style="background:#e87ba4"></b>money moment</span><span>hatched = grid untrusted</span>
  <span><b style="background:#008300"></b>cut score on a section start</span><span><b style="background:#2a78d6"></b>on a phrase start</span>
</div>
<main>
  <div class="card" id="nowCard"><h3>Now</h3><div class="big" id="nowLabel">—</div><div class="kv" id="nowMeta"></div></div>
  <div class="card" id="feelCard"><h3>Feel</h3><div class="chips" id="moods"></div><div id="instr" class="muted"></div><div id="note" class="note"></div><div id="meters"></div></div>
  <div class="card" id="nextCard"><h3>Next</h3><div id="next"></div></div>
  <div class="card" id="cutCard"><h3>Cut</h3><div id="cut"></div></div>
  <div class="card"><h3>Money moments</h3><ol class="list" id="mmList"></ol></div>
  <div class="card"><h3>Sections</h3><ol class="list" id="secList"></ol></div>
</main>
<script type="application/json" id="songmap">__SONGMAP__</script>
<script>
(function () {
  const M = JSON.parse(document.getElementById('songmap').textContent);
  const $ = (id) => document.getElementById(id);
  const audio = $('audio'), wrap = $('mapwrap'), stack = $('stack'), map = $('map'), ov = $('overlay');
  const FUNC = {cold_open:'#dfe9f6', front_end:'#e6f1fb', build:'#fbe7dc', pull_back:'#eeeeea', back_end:'#fde3e3', button:'#efe9fb', tail:'#e8f5ef', bridge:'#f3f2ee'};
  const C = {ink:'#0b0b0b', ink2:'#52514e', muted:'#898781', grid:'#e1e0d9', blue:'#2a78d6', orange:'#eb6834', aqua:'#1baf7a', yellow:'#eda100', magenta:'#e87ba4', green:'#008300', violet:'#6250d6', red:'#e34948'};
  const STEM = {drums:C.blue, bass:C.orange, vocals:C.aqua, other:C.yellow};
  const D = M.duration;
  const stems = ['drums','bass','vocals','other'].filter(n => M.curves.stem_activity && M.curves.stem_activity[n]);
  const bigHits = M.hits.filter(h => h.impact >= 0.5 || h.is_button);
  let zoom = 1, W = 0, H = 0, dpr = window.devicePixelRatio || 1;
  const PAD_L = 8, PAD_R = 8;
  const ROW = {a:{top:26, h:230}, s:{top:0, h:0}, c:{top:0, h:70}, axis:22};

  function layout() {
    ROW.s.top = ROW.a.top + ROW.a.h + 8; ROW.s.h = stems.length * 22;
    ROW.c.top = ROW.s.top + ROW.s.h + (stems.length ? 8 : 0);
    H = ROW.c.top + ROW.c.h + ROW.axis;
    W = Math.max(300, wrap.clientWidth) * zoom;
    stack.style.width = W + 'px'; stack.style.height = H + 'px';
    for (const cv of [map, ov]) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + 'px'; cv.style.height = H + 'px'; }
  }
  const X = (t) => PAD_L + (W - PAD_L - PAD_R) * t / D;
  const T = (x) => Math.min(D, Math.max(0, (x - PAD_L) / (W - PAD_L - PAD_R) * D));
  const yA = (v) => ROW.a.top + ROW.a.h * (1 - 0.06 - 0.88 * v);
  const fmt = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s.toFixed(1); };
  const fmt2 = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return m + ':' + (s < 10 ? '0' : '') + s.toFixed(2); };

  function line(ctx, x0, y0, x1, y1) { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
  function star(ctx, cx, cy, r, col) { ctx.fillStyle = col; ctx.beginPath(); for (let i = 0; i < 10; i++) { const rr = i % 2 ? r * 0.45 : r, a = -Math.PI / 2 + i * Math.PI / 5; ctx.lineTo(cx + rr * Math.cos(a), cy + rr * Math.sin(a)); } ctx.closePath(); ctx.fill(); }
  function tri(ctx, cx, cy, r, col) { ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(cx - r, cy - r); ctx.lineTo(cx + r, cy - r); ctx.lineTo(cx, cy + r * 0.6); ctx.closePath(); ctx.fill(); }
  function diamond(ctx, cx, cy, r, col) { ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy); ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r, cy); ctx.closePath(); ctx.fill(); }
  function hatch(ctx) { const p = document.createElement('canvas'); p.width = p.height = 8; const c = p.getContext('2d'); c.strokeStyle = 'rgba(137,135,129,0.45)'; c.lineWidth = 1; c.beginPath(); c.moveTo(0, 8); c.lineTo(8, 0); c.stroke(); return ctx.createPattern(p, 'repeat'); }
  function curve(ctx, ts, vs, col, lw) { ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); for (let i = 0; i < ts.length; i++) { const x = X(ts[i]), y = yA(vs[i]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke(); }

  function drawStatic() {
    const ctx = map.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#fcfcfb'; ctx.fillRect(0, 0, W, H);
    const a = ROW.a, bottom = H - ROW.axis;
    for (const s of M.sections) { ctx.fillStyle = FUNC[s.functional_label] || '#f3f2ee'; ctx.fillRect(X(s.start), a.top, X(s.end) - X(s.start), bottom - a.top); }
    ctx.save(); ctx.fillStyle = hatch(ctx); for (const fr of M.grid.free_time_regions) ctx.fillRect(X(fr[0]), a.top, X(fr[1]) - X(fr[0]), a.h); ctx.restore();
    // grid lines on phrase starts
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1; for (const p of M.grid.phrases) line(ctx, X(p[0]), a.top, X(p[0]), bottom);
    ctx.font = '11px system-ui'; ctx.textBaseline = 'alphabetic';
    for (const s of M.sections) {
      ctx.strokeStyle = C.ink2; ctx.setLineDash([3, 3]); line(ctx, X(s.start), a.top, X(s.start), bottom); ctx.setLineDash([]);
      ctx.fillStyle = C.ink2; ctx.fillText(s.functional_label.replace('_', ' '), X(s.start) + 4, a.top - 6);
    }
    for (const d of M.dropouts) {
      ctx.fillStyle = 'rgba(42,120,214,0.14)'; ctx.fillRect(X(d.start), a.top, Math.max(2, X(d.end) - X(d.start)), a.h);
      ctx.fillStyle = C.blue; ctx.font = '10px system-ui'; ctx.textAlign = 'center'; ctx.fillText(d.kind.replace('_', ' '), (X(d.start) + X(d.end)) / 2, a.top + 14); ctx.textAlign = 'left';
    }
    for (const r of M.risers) {
      ctx.fillStyle = 'rgba(98,80,214,0.18)'; ctx.beginPath(); ctx.moveTo(X(r.start), yA(0.08)); ctx.lineTo(X(r.end), yA(0.08)); ctx.lineTo(X(r.end), yA(0.36)); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = C.violet; ctx.lineWidth = 1.2; line(ctx, X(r.start), yA(0.1), X(r.end), yA(0.36));
    }
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1; line(ctx, PAD_L, yA(0), W - PAD_R, yA(0));
    curve(ctx, M.curves.times, M.curves.energy, C.ink, 2);
    curve(ctx, M.curves.times, M.curves.brightness, C.violet, 1.1);
    curve(ctx, M.curves.times, M.curves.density, C.aqua, 1.1);
    for (const h of M.hits) {
      if (h.impact < 0.35 && !h.is_button) continue;
      const col = h.is_button ? C.violet : C.red, top = 0.55 + 0.45 * h.impact;
      ctx.strokeStyle = col; ctx.lineWidth = 1.2 + 1.8 * h.impact; line(ctx, X(h.time), yA(0), X(h.time), yA(top));
      if (h.is_button) star(ctx, X(h.time), yA(1.0), 8, col); else if (h.preceded_by_dip) tri(ctx, X(h.time), yA(top), 5, col);
    }
    for (const mm of M.money_moments) diamond(ctx, X(mm.time), a.top + a.h + 2, 5, C.magenta);
    stems.forEach((n, k) => {
      const top = ROW.s.top + k * 22, act = M.curves.stem_activity[n], ts = M.curves.times;
      ctx.fillStyle = STEM[n]; ctx.globalAlpha = 0.75; ctx.beginPath(); ctx.moveTo(X(ts[0]), top + 20);
      for (let i = 0; i < ts.length; i++) ctx.lineTo(X(ts[i]), top + 20 - 18 * act[i]);
      ctx.lineTo(X(ts[ts.length - 1]), top + 20); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
      ctx.fillStyle = C.ink2; ctx.font = '10px system-ui'; ctx.fillText(n, PAD_L + 3, top + 10);
    });
    for (const b of M.cuttability) {
      const col = b.reasons.includes('section') ? C.green : b.reasons.includes('phrase') ? C.blue : C.muted;
      ctx.fillStyle = col; const h = ROW.c.h * b.score; ctx.fillRect(X(b.time) - 0.75, ROW.c.top + ROW.c.h - h, 1.5, h);
    }
    ctx.fillStyle = C.muted; ctx.font = '10px system-ui'; ctx.fillText('cut score', PAD_L + 3, ROW.c.top + 10);
    const pxPerSec = (W - PAD_L - PAD_R) / D, step = pxPerSec > 60 ? 1 : pxPerSec > 25 ? 2 : pxPerSec > 10 ? 5 : pxPerSec > 4 ? 10 : 30;
    ctx.strokeStyle = C.grid; ctx.fillStyle = C.muted; ctx.textAlign = 'center';
    for (let t = 0; t <= D; t += step) { line(ctx, X(t), bottom, X(t), bottom + 4); ctx.fillText(t % 60 === 0 && t ? (t / 60) + ':00' : t + 's', X(t), bottom + 15); }
    ctx.textAlign = 'left';
  }

  function drawOverlay(t) {
    const ctx = ov.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    const x = X(t);
    ctx.strokeStyle = C.red; ctx.lineWidth = 2; line(ctx, x, 4, x, H - ROW.axis);
    const right = x > W - 60, label = fmt(t), ly = ROW.c.top + 13;
    ctx.font = 'bold 11px system-ui'; const tw = ctx.measureText(label).width;
    ctx.fillStyle = 'rgba(252,252,251,0.9)'; ctx.fillRect(right ? x - tw - 9 : x + 3, ly - 11, tw + 6, 14);
    ctx.fillStyle = C.red; ctx.textAlign = right ? 'right' : 'left'; ctx.fillText(label, x + (right ? -6 : 6), ly); ctx.textAlign = 'left';
  }

  // ---- lookups --------------------------------------------------------------
  function bsearch(arr, t) { let lo = 0, hi = arr.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < t) lo = mid + 1; else hi = mid; } return lo; }
  const curveAt = (name, t) => { const i = Math.min(M.curves.times.length - 1, bsearch(M.curves.times, t)); return M.curves[name] ? M.curves[name][i] : 0; };
  const stemAt = (name, t) => { const i = Math.min(M.curves.times.length - 1, bsearch(M.curves.times, t)); return M.curves.stem_activity[name][i]; };
  const sectionAt = (t) => M.sections.find(s => s.start <= t && t < s.end) || (t >= D - 0.01 ? M.sections[M.sections.length - 1] : null);
  const beatTimes = M.cuttability.map(b => b.time);
  const level = (v) => v < 0.33 ? 'low' : v < 0.66 ? 'mid' : 'high';

  // ---- readers --------------------------------------------------------------
  const cache = {};
  function setHTML(id, h) { if (cache[id] !== h) { cache[id] = h; $(id).innerHTML = h; } }
  function meter(name, v, col) { return `<div class="meter"><span>${name}</span><div class="bar"><i style="width:${(100 * v).toFixed(0)}%;background:${col}"></i></div><b>${v.toFixed(2)}</b></div>`; }
  const esc = (s) => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

  function updateReaders(t) {
    const s = sectionAt(t);
    if (s) {
      setHTML('nowLabel', `${esc(s.functional_label.replace('_', ' '))}<small>${esc(s.form_label)} · ${fmt(s.start)}–${fmt(s.end)}</small>`);
      const dropout = M.dropouts.find(d => d.start <= t && t < d.end);
      const riser = M.risers.find(r => r.start <= t && t < r.end);
      setHTML('nowMeta',
        `<span>energy</span><b>${s.energy_mean.toFixed(2)} ${esc(s.energy_trend)}</b>` +
        `<span>pulse</span><b>${Math.round(100 * (s.pulse || 0))}% of this section has an audible grid</b>` +
        `<span>shots</span><b>${s.shot_length_s[0]}–${s.shot_length_s[1]} s (${s.shot_length_beats[0]}–${s.shot_length_beats[1]} beats)</b>` +
        `<span>stems</span><b>${esc(s.stems_active.join(', ') || '—')}</b>` +
        `<span>hits</span><b>${s.hit_count} in this section</b>` +
        (dropout ? `<span>hole</span><b style="color:${C.blue}">${esc(dropout.kind.replace('_', ' '))} ${dropout.duration.toFixed(1)} s · ${esc(dropout.remaining_stems.join(', ') || 'nothing')} remains</b>` : '') +
        (riser ? `<span>riser</span><b style="color:${C.violet}">building (${esc(riser.cues.join(', '))}) → ${esc(riser.resolves_to)} in ${(riser.end - t).toFixed(1)} s</b>` : ''));
    }
    // feel
    const e = curveAt('energy', t), br = curveAt('brightness', t), de = curveAt('density', t);
    const tension = 0.5 * (br + de);
    let chips = '';
    if (s && s.moods && s.moods.length) chips += s.moods.map(m => `<span>${esc(m)}</span>`).join('');
    chips += `<span class="signal">intensity ${level(e)}</span><span class="signal">tension ${level(tension)}</span><span class="signal">${level(de) === 'high' ? 'busy' : level(de) === 'mid' ? 'moving' : 'sparse'}</span>`;
    setHTML('moods', chips);
    setHTML('instr', s && s.instrumentation ? esc(s.instrumentation) : (M.provenance && M.provenance.listener ? '' : 'moods, instrumentation and notes come from the listener (run with --listener gemini); the chips above are signal-derived'));
    const lyric = (M.lyrics || []).find(l => l.start <= t && t < l.end);
    setHTML('note', (s && s.editor_note ? esc(s.editor_note) : '') + (lyric ? `<div class="muted">♪ ${esc(lyric.text)}</div>` : ''));
    let ms = meter('energy', e, C.ink) + meter('brightness', br, C.violet) + meter('density', de, C.aqua);
    for (const n of stems) ms += meter(n, stemAt(n, t), STEM[n]);
    setHTML('meters', ms);
    // next
    const mm = M.money_moments.find(x => x.time > t + 0.05);
    const hit = bigHits.find(h => h.time > t + 0.05);
    const nsec = M.sections.find(x => x.start > t + 0.05);
    let nx = '';
    if (mm) nx += `<div class="next-item"><span class="cd">${(mm.time - t).toFixed(1)} s</span><div class="k">$ ${esc(mm.kind.replace(/_/g, ' '))} @ ${fmt(mm.time)}</div><div class="muted">${esc(mm.note)}</div></div>`;
    if (hit) nx += `<div class="next-item"><span class="cd">${(hit.time - t).toFixed(1)} s</span><div class="k">${hit.is_button ? 'BUTTON' : 'hit'} impact ${hit.impact.toFixed(2)}${hit.preceded_by_dip ? ' · after a dip' : ''}${hit.cluster_id != null ? ' · stutter cluster' : ''}</div></div>`;
    if (nsec) nx += `<div class="next-item"><span class="cd">${(nsec.start - t).toFixed(1)} s</span><div class="k">${esc(nsec.functional_label.replace('_', ' '))}</div><div class="muted">energy ${nsec.energy_mean.toFixed(2)} ${esc(nsec.energy_trend)} · shots ${nsec.shot_length_s[0]}–${nsec.shot_length_s[1]} s</div></div>`;
    setHTML('next', nx || '<span class="muted">end of cue</span>');
    // cut
    const bi = bsearch(beatTimes, t); const cands = [bi - 1, bi].filter(i => i >= 0 && i < beatTimes.length);
    let near = null; for (const i of cands) if (!near || Math.abs(beatTimes[i] - t) < Math.abs(near.time - t)) near = M.cuttability[i];
    if (near) {
      const dt = near.time - t, nextBeat = M.cuttability[bsearch(beatTimes, t + 0.02)];
      setHTML('cut', `<div class="score ${near.score >= 0.6 ? 'hi' : ''}">${near.score.toFixed(2)}</div><div class="reasons">nearest beat ${fmt2(near.time)} (${dt >= 0 ? '+' : ''}${dt.toFixed(2)} s): ${esc(near.reasons.join(', ') || 'plain beat')}</div>` +
        (nextBeat ? `<div class="muted">next beat in ${Math.max(0, nextBeat.time - t).toFixed(2)} s · ${M.grid.bpm.toFixed(0)} BPM · ${M.grid.time_signature}/4</div>` : ''));
    }
    // flashes
    const hitNow = bigHits.some(h => t - h.time >= 0 && t - h.time < 0.25);
    $('nowCard').classList.toggle('flash-hit', hitNow);
    const beatNow = near && Math.abs(near.time - t) < 0.06 && near.score >= 0.6;
    $('cutCard').classList.toggle('flash-beat', !!beatNow);
    // lists
    const curMM = M.money_moments.reduce((best, x, i) => (x.time <= t && (best < 0 || x.time >= M.money_moments[best].time) ? i : best), -1);
    [...$('mmList').children].forEach((li, i) => li.classList.toggle('cur', i === curMM));
    const curSec = M.sections.indexOf(s);
    [...$('secList').children].forEach((li, i) => li.classList.toggle('cur', i === curSec));
    $('time').textContent = fmt(t) + ' / ' + fmt(D);
  }

  function buildLists() {
    $('mmList').innerHTML = M.money_moments.map(x => `<li data-t="${x.time}"><span class="t">${fmt(x.time)}</span><span><b>${esc(x.kind.replace(/_/g, ' '))}</b><br><span class="muted">${esc(x.note)}</span></span></li>`).join('');
    $('secList').innerHTML = M.sections.map(x => `<li data-t="${x.start}"><span class="t">${fmt(x.start)}</span><span><b>${esc(x.functional_label.replace('_', ' '))}</b> <span class="muted">(${esc(x.form_label)}) energy ${x.energy_mean.toFixed(2)} ${esc(x.energy_trend)}${x.moods && x.moods.length ? ' · ' + esc(x.moods.join(', ')) : ''}</span></span></li>`).join('');
    for (const ol of [$('mmList'), $('secList')]) ol.addEventListener('click', (ev) => { const li = ev.target.closest('li'); if (li) seek(parseFloat(li.dataset.t)); });
    const g = M.grid;
    $('hdrMeta').textContent = `${D.toFixed(1)} s · ${g.bpm.toFixed(0)} BPM · ${g.time_signature}/4 · key ${M.key || '?'} · grid trust ${Math.round(100 * g.confidence)}% · structure: ${(M.provenance || {}).structure || '?'}`;
    $('arc').textContent = M.arc_summary || '';
  }

  // ---- transport --------------------------------------------------------------
  function seek(t) { audio.currentTime = Math.min(D, Math.max(0, t)); drawOverlay(audio.currentTime); updateReaders(audio.currentTime); }
  function toggle() { if (audio.paused) audio.play(); else audio.pause(); }
  $('playBtn').addEventListener('click', toggle);
  audio.addEventListener('play', () => { $('playBtn').textContent = 'Pause'; $('live').classList.add('on'); });
  audio.addEventListener('pause', () => { $('playBtn').textContent = 'Play'; $('live').classList.remove('on'); });
  audio.addEventListener('error', () => $('banner').classList.add('show'));
  for (const src of audio.querySelectorAll('source')) src.addEventListener('error', () => { if (src === audio.querySelector('source:last-child')) $('banner').classList.add('show'); });
  $('pick').addEventListener('change', (ev) => { const f = ev.target.files[0]; if (f) { audio.src = URL.createObjectURL(f); audio.load(); $('banner').classList.remove('show'); } });
  $('speed').addEventListener('change', (ev) => { audio.playbackRate = parseFloat(ev.target.value); });
  $('zoom').addEventListener('change', (ev) => { zoom = parseInt(ev.target.value, 10); layout(); drawStatic(); drawOverlay(audio.currentTime); autoScroll(audio.currentTime, true); });
  ov.style.pointerEvents = 'none';
  map.addEventListener('click', (ev) => { const r = map.getBoundingClientRect(); seek(T(ev.clientX - r.left)); });
  document.addEventListener('keydown', (ev) => {
    if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
    const t = audio.currentTime, k = ev.key, c = ev.code;
    const is = (key, code) => k === key || c === code;
    if (is(' ', 'Space')) { ev.preventDefault(); toggle(); }
    else if (is('ArrowLeft', 'ArrowLeft')) { ev.preventDefault(); seek(t - (ev.shiftKey ? 10 : 2)); }
    else if (is('ArrowRight', 'ArrowRight')) { ev.preventDefault(); seek(t + (ev.shiftKey ? 10 : 2)); }
    else if (is('0', 'Digit0') || c === 'Numpad0') seek(0);
    else if (is(']', 'BracketRight')) { const x = M.money_moments.find(m => m.time > t + 0.3); if (x) seek(x.time); }
    else if (is('[', 'BracketLeft')) { const xs = M.money_moments.filter(m => m.time < t - 0.3); if (xs.length) seek(xs[xs.length - 1].time); }
    else if (is('.', 'Period')) { const x = M.sections.find(s => s.start > t + 0.3); if (x) seek(x.start); }
    else if (is(',', 'Comma')) { const xs = M.sections.filter(s => s.start < t - 0.3); if (xs.length) seek(xs[xs.length - 1].start); }
  });
  function autoScroll(t, force) {
    if (zoom === 1) return;
    const x = X(t), vw = wrap.clientWidth, sl = wrap.scrollLeft;
    if (force || x < sl + 0.08 * vw || x > sl + 0.85 * vw) wrap.scrollLeft = Math.max(0, x - 0.3 * vw);
  }
  let last = -1;
  function tick() {
    const t = audio.currentTime;
    if (t !== last || !audio.paused) { drawOverlay(t); updateReaders(t); autoScroll(t, false); last = t; }
    requestAnimationFrame(tick);
  }
  window.addEventListener('resize', () => { layout(); drawStatic(); drawOverlay(audio.currentTime); });
  layout(); drawStatic(); buildLists(); updateReaders(0); drawOverlay(0); tick();
})();
</script>
</body>
</html>
"""
