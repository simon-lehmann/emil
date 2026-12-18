#!/usr/bin/env python3
"""Label Clef frame cases by hand — the `human` half of eval/frames/.

Serves a page on loopback that shows one real decision Emil faced (the exact
picture and state text Clef was shown) and the whole control menu. Click an
option once for ✓ (acceptable here), again for ✗ (wrong here), again to clear.
Save writes eval/frames/<id>/{case.json,frame.png}; skip draws another.

What counts as acceptable is the labeller's judgment — that is the point of
this half of the set. Clef's own logged choice is hidden unless you ask for it,
so it can't anchor the label.

    eval/clef_label.py              # http://127.0.0.1:8790
    eval/clef_label.py --port 9000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_common import CASES, case_from_step, case_id, clef_episodes, episode_steps, save_case  # noqa: E402

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Clef labels</title>
<style>
:root{--bg:#111;--fg:#ddd;--dim:#888;--ok:#2e7d32;--bad:#b71c1c;--card:#1c1c1c}
@media (prefers-color-scheme: light){:root{--bg:#fafafa;--fg:#222;--dim:#666;--card:#fff}}
body{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0;padding:16px}
.wrap{display:grid;grid-template-columns:minmax(0,768px) minmax(0,1fr);gap:16px}
@media (max-width:1000px){.wrap{grid-template-columns:1fr}}
img{width:100%;image-rendering:pixelated;border-radius:6px}
pre{white-space:pre-wrap;background:var(--card);padding:10px;border-radius:6px;font-size:12px;max-height:340px;overflow:auto}
.opts{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.opt{border:1px solid var(--dim);background:var(--card);color:var(--fg);border-radius:14px;padding:5px 10px;cursor:pointer}
.opt.ok{background:var(--ok);color:#fff;border-color:var(--ok)}.opt.bad{background:var(--bad);color:#fff;border-color:var(--bad)}
.opt .p{color:var(--dim);font-size:11px;margin-left:4px}
button.act{padding:8px 16px;margin-right:8px;border-radius:6px;border:0;cursor:pointer}
input{width:100%;padding:6px;margin:4px 0;background:var(--card);color:var(--fg);border:1px solid var(--dim);border-radius:4px}
.dim{color:var(--dim)}
</style></head><body>
<div class="dim" id="meta"></div>
<div class="wrap"><div><img id="img"><pre id="state"></pre></div>
<div><div class="dim">click: ✓ acceptable → ✗ wrong → clear</div><div class="opts" id="opts"></div>
<input id="note" placeholder="note (optional): why">
<input id="tags" placeholder="tags (optional, comma separated): combat, cave, chat …">
<div style="margin-top:8px"><button class="act" id="save">save (s)</button><button class="act" id="skip">skip (n)</button>
<label class="dim"><input type="checkbox" id="peek" style="width:auto"> show Clef's logged probabilities</label></div>
<p class="dim" id="msg"></p></div></div>
<script>
let cur=null, marks={};
const $=id=>document.getElementById(id);
async function next(){
  const r=await fetch('/api/next'); cur=await r.json(); marks={};
  if(cur.error){$('msg').textContent=cur.error;return}
  $('img').src='/frame?ref='+encodeURIComponent(cur.ref);
  $('state').textContent=cur.state; $('note').value=''; $('tags').value='';
  $('meta').textContent=`${cur.ref} · ${cur.labeled} labeled so far`;
  render();
}
function render(){
  const peek=$('peek').checked;
  $('opts').innerHTML=Object.entries(cur.criteria).map(([k,d])=>{
    const m=marks[k]||'', p=peek&&cur.logged_probs?`<span class="p">${(100*(cur.logged_probs[k]||0)).toFixed(0)}%</span>`:'';
    return `<button class="opt ${m}" title="${d}" data-k="${k}">${m==='ok'?'✓ ':m==='bad'?'✗ ':''}${k}${p}</button>`}).join('');
  document.querySelectorAll('.opt').forEach(b=>b.onclick=()=>{const k=b.dataset.k;
    marks[k]=marks[k]===undefined||marks[k]===''?'ok':marks[k]==='ok'?'bad':'';render()});
}
async function save(){
  const ok=Object.keys(marks).filter(k=>marks[k]==='ok'), bad=Object.keys(marks).filter(k=>marks[k]==='bad');
  if(!ok.length&&!bad.length){$('msg').textContent='mark at least one option';return}
  const r=await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({ref:cur.ref,acceptable:ok,wrong:bad,note:$('note').value,
      tags:$('tags').value.split(',').map(s=>s.trim()).filter(Boolean)})});
  const d=await r.json(); $('msg').textContent=d.error||`saved ${d.id}`; if(!d.error) next();
}
$('save').onclick=save; $('skip').onclick=next; $('peek').onchange=render;
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
  if(e.key==='s')save(); if(e.key==='n')next();});
next();
</script></body></html>"""


class Pool:
    """Every step with a saved frame, drawn at random, minus what is labeled."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.steps = []
        for ep in clef_episodes():
            for menu, row, frame in episode_steps(ep):
                if frame is not None:
                    self.steps.append((ep, menu, row, frame))
        self.by_ref = {f"{ep.name.split('.jsonl')[0]}:{row['step']}": (ep, menu, row, frame)
                       for ep, menu, row, frame in self.steps}

    def labeled(self) -> set[str]:
        out = set()
        for cj in CASES.glob("*/case.json"):
            c = json.loads(cj.read_text())
            if c.get("source") == "human":
                out.add(c["id"])
        return out

    def draw(self):
        done = self.labeled()
        for _ in range(200):
            ep, menu, row, frame = self.rng.choice(self.steps)
            if case_id(ep.name.split(".jsonl")[0], row["step"]) not in done:
                return ep, menu, row, frame, len(done)
        return None


POOL: Pool | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if u.path == "/api/next":
            got = POOL.draw()
            if not got:
                return self.send(200, {"error": "no unlabeled frames left"})
            ep, menu, row, frame, n = got
            return self.send(200, {"ref": f"{ep.name.split('.jsonl')[0]}:{row['step']}", "state": row["state"],
                                   "criteria": menu["criteria"], "logged_probs": row.get("probs"), "labeled": n})
        if u.path == "/frame":
            ref = parse_qs(u.query).get("ref", [""])[0]
            if ref not in POOL.by_ref:  # refs are looked up, never joined onto a path
                return self.send(404, {"error": "unknown"})
            return self.send(200, POOL.by_ref[ref][3].read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/label":
            return self.send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        hit = POOL.by_ref.get(body.get("ref", ""))
        if not hit:
            return self.send(400, {"error": "unknown ref"})
        ep, menu, row, frame = hit
        case = case_from_step(ep, menu, row, "human")
        valid = set(menu["criteria"])
        case["acceptable"] = [c for c in body.get("acceptable", []) if c in valid]
        case["wrong"] = [c for c in body.get("wrong", []) if c in valid]
        case["note"] = str(body.get("note", ""))[:500]
        case["tags"] = [str(t)[:40] for t in body.get("tags", [])][:10]
        case["labeled_at"] = int(time.time())
        save_case(case, frame.read_bytes())
        self.send(200, {"id": case["id"]})


def main() -> int:
    global POOL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--seed", type=int, default=int(time.time()))
    args = ap.parse_args()
    POOL = Pool(args.seed)
    print(f"{len(POOL.steps)} frames to draw from; labeling on http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
