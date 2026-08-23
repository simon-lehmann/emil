#!/usr/bin/env python3
"""Generate the synced video+transcript player block for the blog post.

Usage: gen_embed.py <transcript.json> > block.html
The block replaces whatever sits between the BENCH-PLAYER markers in
meet-emil.md. Paths of video/poster are fixed site paths.
"""
import json
import sys

transcript = json.load(open(sys.argv[1]))

KIND_LABEL = {
    "obs": "OBS", "reasoning": "MODEL", "action": "CALL",
    "result": "HARNESS", "error": "HARNESS",
}

rows = []
for _i, e in enumerate(transcript):
    kind, text = e["kind"], e["text"]
    rows.append(
        f'<div class="bp-row bp-{kind}" data-t="{e["t"]}">'
        f'<span class="bp-tag">{KIND_LABEL[kind]}</span>'
        f'<span class="bp-time">{int(e["t"]//60)}:{int(e["t"]%60):02d}</span>'
        f'<span class="bp-text"></span></div>'
    )

texts = [e["text"] for e in transcript]

print(f"""<figure class="bench-player">
  <div class="bp-grid">
    <video id="bp-video" controls muted playsinline preload="none"
      poster="/videos/emil-bench-poster.jpg" src="/videos/emil-bench-s1.webm"></video>
    <div class="bp-log" id="bp-log" aria-label="Agent transcript, synced to the video">
{chr(10).join('      ' + r for r in rows)}
    </div>
  </div>
  <figcaption>
    Bench scenario s1, one take, start to PASS. OBS is the observation the
    harness sends, MODEL the model's reasoning, CALL its tool calls, HARNESS
    what the loop answers. Click any line to jump the video there.
  </figcaption>
</figure>

<style>
  .bench-player .bp-grid {{ display: grid; gap: 0.75rem; grid-template-columns: 1fr; }}
  @media (min-width: 768px) {{ .bench-player .bp-grid {{ grid-template-columns: 3fr 2fr; align-items: stretch; }} }}
  .bench-player video {{ width: 100%; border-radius: 0.5rem; margin: 0; }}
  .bp-log {{ position: relative; overflow-y: auto; max-height: 420px; border: 1px solid rgb(51 65 85);
    border-radius: 0.5rem; padding: 0.5rem; font-family: ui-monospace, monospace; font-size: 0.72rem;
    line-height: 1.35; background: rgb(2 6 23 / 0.6); }}
  @media (min-width: 768px) {{ .bp-log {{ max-height: none; height: 0; min-height: 100%; }} }}
  .bp-row {{ display: block; padding: 0.3rem 0.4rem; border-radius: 0.3rem; margin: 0.15rem 0;
    opacity: 0.28; transition: opacity 0.3s; cursor: pointer; }}
  .bp-row.bp-past {{ opacity: 0.75; }}
  .bp-row.bp-now {{ opacity: 1; background: rgb(30 41 59); }}
  .bp-tag {{ display: inline-block; min-width: 4.2em; font-weight: 700; letter-spacing: 0.03em; }}
  .bp-obs .bp-tag {{ color: rgb(148 163 184); }}
  .bp-reasoning .bp-tag {{ color: rgb(196 181 253); }}
  .bp-action .bp-tag {{ color: rgb(103 232 249); }}
  .bp-result .bp-tag {{ color: rgb(134 239 172); }}
  .bp-error .bp-tag {{ color: rgb(252 165 165); }}
  .bp-time {{ color: rgb(100 116 139); margin-right: 0.5em; }}
  .bp-text {{ color: rgb(203 213 225); white-space: pre-wrap; word-break: break-word; }}
  .bp-reasoning .bp-text {{ font-style: italic; }}
</style>

<script type="module">
  const texts = {json.dumps(texts, ensure_ascii=False)};
  // Fill row texts now and after every view-transition swap.
  const fill = () => document.querySelectorAll('#bp-log .bp-text').forEach((el, i) => {{
    if (!el.textContent) el.textContent = texts[i];
  }});
  fill();
  document.addEventListener('astro:page-load', fill);
  // Everything else is delegated at the document level and bound exactly
  // once per document, so it survives Astro view-transition DOM swaps and
  // works no matter when the player enters the page.
  // Hosts without HTTP range support (Cloudflare Pages) leave the video
  // unseekable until the whole file is downloaded. Fetch it once in the
  // background and swap in a blob: URL — blobs are fully seekable instantly.
  const upgrade = async () => {{
    const video = document.getElementById('bp-video');
    if (!video || video.dataset.bpBlob) return;
    video.dataset.bpBlob = '1';
    try {{
      const res = await fetch(video.getAttribute('src'));
      const url = URL.createObjectURL(await res.blob());
      const t = video.currentTime, playing = !video.paused;
      video.src = url;
      video.addEventListener('loadedmetadata', () => {{
        if (window.__bpPending !== null && window.__bpPending !== undefined) {{
          video.currentTime = window.__bpPending; window.__bpPending = null; video.play();
        }} else {{ video.currentTime = t; if (playing) video.play(); }}
      }}, {{ once: true }});
      video.load();
    }} catch {{ delete video.dataset.bpBlob; }}
  }};
  upgrade();
  document.addEventListener('astro:page-load', upgrade);
  if (!window.__bpInit) {{
    window.__bpInit = true;
    window.__bpPending = null;
    // Seeking is only possible inside video.seekable. On hosts without
    // HTTP range support (Cloudflare Pages) that range only grows as the
    // download progresses — so an early click parks a pending seek that is
    // retried on every progress/canplay event until the buffer reaches it.
    const coverage = (video, t) => {{
      for (let i = 0; i < video.seekable.length; i++)
        if (video.seekable.start(i) <= t && t <= video.seekable.end(i)) return true;
      return false;
    }};
    const applySeek = () => {{
      const video = document.getElementById('bp-video');
      if (!video || window.__bpPending === null) return;
      if (coverage(video, window.__bpPending)) {{ video.currentTime = window.__bpPending; window.__bpPending = null; video.play(); }}
    }};
    ['progress', 'canplay', 'canplaythrough', 'loadedmetadata'].forEach(evName =>
      document.addEventListener(evName, (ev) => {{ if (ev.target && ev.target.id === 'bp-video') applySeek(); }}, true));
    document.addEventListener('click', (ev) => {{
      const row = ev.target.closest && ev.target.closest('.bp-row');
      if (!row) return;
      const video = document.getElementById('bp-video');
      if (!video) return;
      window.__bpPending = Number(row.dataset.t);
      if (video.readyState === 0) video.load(); // preload=none: first gesture starts the load
      applySeek();
      if (window.__bpPending !== null) video.play(); // buffering toward it; play meanwhile
    }});
    document.addEventListener('timeupdate', (ev) => {{
      const video = ev.target;
      if (!video || video.id !== 'bp-video') return;
      const rows = [...document.querySelectorAll('#bp-log .bp-row')];
      const t = video.currentTime;
      let current = null;
      rows.forEach(r => {{
        const past = Number(r.dataset.t) <= t;
        r.classList.toggle('bp-past', past);
        if (past) current = r;
      }});
      rows.forEach(r => r.classList.toggle('bp-now', r === current));
      // Scroll ONLY the log panel — scrollIntoView also scrolls the page,
      // which hijacks the reader's scroll position while the video plays.
      const log = document.getElementById('bp-log');
      if (current && log && !video.paused) {{
        const top = current.offsetTop - log.clientHeight / 2 + current.clientHeight / 2;
        log.scrollTo({{ top: Math.max(0, top), behavior: 'smooth' }});
      }}
    }}, true);
  }}
</script>""")
