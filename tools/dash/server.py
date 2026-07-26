#!/usr/bin/env python3
"""emil-dash — a read-only dashboard for the live NPC, served on loopback.

Binds 127.0.0.1 by default and is meant to be reached ONLY through a Cloudflare
tunnel with an Access policy in front (see tools/dash/README.md). The security
model rests on three things, in order of importance:

  1. This process exposes no way to change anything. Every endpoint is a GET
     that reads files, runs a fixed read-only probe (nvidia-smi, docker ps,
     free, df), or curls the local vLLM /v1/models. There is no command
     endpoint, no path traversal (episode ids are regex-validated against the
     episode directory), no shell interpolation of anything a client sends.
  2. It listens on loopback. Nothing on the LAN reaches it either; cloudflared
     is the only client, and cloudflared's ingress maps exactly one hostname to
     exactly this port. vLLM (:8000) and the Minecraft server (:25565) are NOT
     reachable through the tunnel.
  3. Cloudflare Access authenticates at the edge, so an unauthenticated request
     never reaches this box at all.

Endpoints:
    GET /                        the dashboard page
    GET /api/status              Emil right now: pos, health, plan, last turn
    GET /api/health              box + serve: GPU, RAM, disk, vLLM, containers
    GET /api/bench               bench ladder history + latest run
    GET /api/context             window budget, fill, and the compression ladder
    GET /api/cam                 camera state;  POST /api/cam/start|stop toggles
    GET /api/episodes            every episode, newest first
    GET /api/train               dataset files + MANIFEST;  /api/train/rows, /stats
    GET /api/train/flags         current review flags;  POST /api/train/flag|unflag
    GET /api/memory/knowledge    the RAG corpus;  /api/memory/doc, /api/memory/diary
    GET /api/tail?pos=<byte>     new records from the live episode since <byte>
    GET /api/episode/<id>?pos=   the same, for a specific (possibly cold) episode

Run:
    tools/dash/server.py                  # 127.0.0.1:8787
    tools/dash/server.py --port 9000
    systemctl --user start emil-dash      # see README
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
EPISODES = ROOT / "data" / "episodes"
DIARY = ROOT / "data" / "diary"
RESULTS = ROOT / "eval" / "results"
EPISODE_RE = re.compile(r"^ep-\d+-[A-Za-z0-9_]{1,16}$")
NPC = os.environ.get("MC_USERNAME", "Emil")
LIVE_WINDOW_S = 20 * 60

# Probes are cheap but not free (nvidia-smi ~50ms, docker ps ~80ms). The page
# polls every few seconds; cache so a refresh storm can't turn into fork storm.
_cache: dict[str, tuple[float, object]] = {}
_cache_lock = threading.Lock()


def cached(key: str, ttl: float, fn):
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _cache_lock:
        _cache[key] = (time.time(), val)
    return val


def sh(*cmd: str, timeout: float = 5.0) -> str:
    """Run a FIXED argv (never client input) and return stdout, or ''."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception:
        return ""


# ---------------------------------------------------------------- episodes


def episode_files() -> list[Path]:
    files = [p for p in EPISODES.glob(f"ep-*-{NPC}.jsonl*") if EPISODE_RE.match(p.name.split(".jsonl")[0])]
    return sorted(files, key=lambda p: int(p.name.split("-")[1]), reverse=True)


def live_episode() -> Path | None:
    for p in episode_files():
        if p.suffix != ".gz" and time.time() - p.stat().st_mtime < LIVE_WINDOW_S:
            return p
    return episode_files()[0] if episode_files() else None


def resolve_episode(ep_id: str) -> Path | None:
    """Map a client-supplied id to a file without ever touching the string."""
    if not EPISODE_RE.match(ep_id):
        return None
    for p in episode_files():
        if p.name.split(".jsonl")[0] == ep_id:
            return p
    return None


def read_since(path: Path, pos: int) -> dict:
    """Records appended after byte offset <pos>. Gzipped files are read whole."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as fh:
            lines = fh.read().splitlines()
        return {"pos": 0, "eof": True, "records": [r for r in map(safe_json, lines) if r]}
    size = path.stat().st_size
    if pos > size:  # file was rotated or replaced under us — start over
        pos = 0
    with path.open("rb") as fh:
        fh.seek(pos)
        blob = fh.read()
    # A trailing partial line means the bot is mid-write: leave it for next poll.
    cut = blob.rfind(b"\n") + 1
    text = blob[:cut].decode("utf-8", "replace")
    records = [r for r in (safe_json(l) for l in text.splitlines() if l.strip()) if r]
    return {"pos": pos + cut, "eof": True, "records": records}


def safe_json(line: str):
    try:
        return json.loads(line)
    except Exception:
        return None


def tail_records(path: Path, n: int) -> list[dict]:
    """Last n parsed records — used for the status card, not the transcript."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as fh:
            lines = fh.read().splitlines()[-n * 4 :]
    else:
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - 400_000))
            lines = fh.read().decode("utf-8", "replace").splitlines()[1:]
    out = [r for r in map(safe_json, lines) if r]
    return out[-n:]


# ---------------------------------------------------------------- panels


def api_status() -> dict:
    path = live_episode()
    if not path:
        return {"running": False, "reason": "no episodes yet"}
    recs = tail_records(path, 400)
    obs, last_turn_ts, turns = None, None, 0
    actions, errors = 0, 0
    for r in recs:
        if r.get("kind") == "turn":
            obs, last_turn_ts, turns = r.get("obs"), r.get("ts"), turns + 1
        elif r.get("kind") == "action":
            actions += 1
        elif r.get("kind") == "result" and r.get("is_error"):
            errors += 1
    you = {}
    extra = {}
    if obs:
        try:
            o = json.loads(obs)
            you = o.get("you", {})
            extra = {
                k: o.get(k)
                for k in ("plan", "progression", "players_nearby", "recent_chat", "hostile_mobs", "craftable_now")
            }
        except Exception:
            pass
    fresh = time.time() - path.stat().st_mtime
    return {
        "running": fresh < 120,
        "episode": path.name.split(".jsonl")[0],
        "episode_bytes": path.stat().st_size,
        "seconds_since_write": round(fresh, 1),
        "last_turn_ts": last_turn_ts,
        "turns_in_window": turns,
        "calls_in_window": actions,
        "error_rate": round(errors / actions, 3) if actions else None,
        "supervisor": "running" in sh("bash", str(ROOT / "run" / "live.sh"), "status"),
        "you": you,
        **extra,
    }


def api_health() -> dict:
    def probe() -> dict:
        gpu = sh("nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits")
        util, temp, power = (gpu.split(", ") + ["", "", ""])[:3] if gpu else ("", "", "")
        # GB10 is unified memory: nvidia-smi reports N/A, so the honest number
        # is the box-wide one from /proc/meminfo.
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.split()[0]) // 1024  # MiB
        disk = sh("df", "-BG", "--output=used,size,pcent", str(ROOT)).splitlines()
        vllm = {}
        try:
            import urllib.request

            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
                d = json.load(r)["data"][0]
                vllm = {"up": True, "model": d["id"], "max_model_len": d.get("max_model_len"), "path": d.get("root")}
        except Exception as e:
            vllm = {"up": False, "error": str(e)[:120]}
        containers = [
            dict(zip(("name", "status", "image"), line.split("\t")))
            for line in sh("docker", "ps", "--format", "{{.Names}}\t{{.Status}}\t{{.Image}}").splitlines()
            if line
        ]
        return {
            "gpu": {"util_pct": util, "temp_c": temp, "power_w": power},
            "mem_total_mib": mem.get("MemTotal"),
            "mem_available_mib": mem.get("MemAvailable"),
            "disk": disk[1].split() if len(disk) > 1 else [],
            "vllm": vllm,
            "containers": containers,
            "tokens_per_s": vllm_tps(),
            "uptime": sh("uptime", "-p"),
        }

    return cached("health", 4.0, probe)


_tps_prev: dict[str, float] = {}


def vllm_tps() -> float | None:
    """Generation throughput, differenced from vLLM's prometheus counter."""
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=2) as r:
            body = r.read().decode()
    except Exception:
        return None
    total = None
    for line in body.splitlines():
        if line.startswith("vllm:generation_tokens_total"):
            total = float(line.rsplit(" ", 1)[1])
            break
    if total is None:
        return None
    now = time.time()
    prev_t, prev_v = _tps_prev.get("t"), _tps_prev.get("v")
    _tps_prev["t"], _tps_prev["v"] = now, total
    if prev_t is None or now - prev_t < 1:
        return None
    return round((total - prev_v) / (now - prev_t), 1)


def api_bench() -> dict:
    hist_file = RESULTS / "history.jsonl"
    runs = []
    if hist_file.exists():
        runs = [r for r in map(safe_json, hist_file.read_text().splitlines()) if r]
    runs = runs[-40:][::-1]
    dirs = sorted((p.name for p in RESULTS.glob("bench-*") if p.is_dir()), reverse=True)[:10]
    return {"runs": runs, "recent_dirs": dirs}


# ---------------------------------------------------------------- explorers
#
# Two browsers over data the flywheel already produces: the SFT dataset
# (train/data/*.jsonl) and the two stores the RAG recalls from — the knowledge
# corpus (markdown, chunked by heading) and Emil's own diary.
#
# Client-supplied file names never touch a path. Every lookup resolves the name
# against a directory listing and returns the matching Path or None, the same
# rule the episode endpoints follow.
TRAIN_DIR = ROOT / "train" / "data"
KNOWLEDGE_DIR = ROOT / "data" / "datasets" / "knowledge"

# Random access into a 33 MB jsonl needs line offsets. Built once per file and
# invalidated on (size, mtime), so paging is O(1) instead of re-reading.
_line_index: dict[str, tuple[tuple[int, float], list[int]]] = {}


def line_offsets(path: Path) -> list[int]:
    st = path.stat()
    key, stamp = str(path), (st.st_size, st.st_mtime)
    with _cache_lock:
        hit = _line_index.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
    offsets, pos = [], 0
    with path.open("rb") as fh:
        for line in fh:
            offsets.append(pos)
            pos += len(line)
    with _cache_lock:
        _line_index[key] = (stamp, offsets)
    return offsets


def read_rows(path: Path, offset: int, limit: int) -> list:
    offsets = line_offsets(path)
    out = []
    with path.open("rb") as fh:
        for i in range(offset, min(offset + limit, len(offsets))):
            fh.seek(offsets[i])
            raw = fh.readline().decode("utf-8", "replace")
            rec = safe_json(raw)
            out.append({"i": i, "row": rec if rec is not None else {"_unparsed": raw[:500]}})
    return out


def search_rows(path: Path, needle: str, limit: int) -> list:
    """Substring scan. Cheap enough on these files, and honest about the cap."""
    needle_l = needle.lower()
    out = []
    with path.open("r", errors="replace") as fh:
        for i, line in enumerate(fh):
            if needle_l in line.lower():
                rec = safe_json(line)
                out.append({"i": i, "row": rec if rec is not None else {"_unparsed": line[:500]}})
                if len(out) >= limit:
                    break
    return out


def train_files() -> dict:
    files = []
    for p in sorted(TRAIN_DIR.glob("*.jsonl")):
        st = p.stat()
        files.append({"name": p.name, "bytes": st.st_size, "rows": len(line_offsets(p)), "mtime": st.st_mtime})
    manifest = safe_json((TRAIN_DIR / "MANIFEST.json").read_text()) if (TRAIN_DIR / "MANIFEST.json").is_file() else None
    return {"files": files, "manifest": manifest}


def resolve_train(name: str) -> Path | None:
    return next((p for p in TRAIN_DIR.glob("*.jsonl") if p.name == name), None)


def train_stats(path: Path) -> dict:
    """Source mix + which turn shapes are in the file — the two things you
    actually want to know before reading rows. Cached: it reads the whole file."""
    def compute() -> dict:
        sources, roles, tools = {}, {}, {}
        with path.open(errors="replace") as fh:
            for line in fh:
                rec = safe_json(line)
                if not isinstance(rec, dict):
                    continue
                meta = rec.get("meta")
                if isinstance(meta, str):
                    meta = safe_json(meta) or {}
                src = (meta or {}).get("source", "—")
                sources[src] = sources.get(src, 0) + 1
                msgs = rec.get("messages") or []
                roles[len(msgs)] = roles.get(len(msgs), 0) + 1
                for m in msgs:
                    for call in m.get("tool_calls") or []:
                        fn = (call.get("function") or {}).get("name") or call.get("name")
                        if fn:
                            tools[fn] = tools.get(fn, 0) + 1
        return {"sources": sources, "messages_per_row": roles, "tools": tools}

    return cached(f"train_stats:{path}:{path.stat().st_mtime}", 3600, compute)


# --- review flags -----------------------------------------------------------
#
# Marking a training row as suspect. Append-only: a flag and an unflag are both
# records, so the file is a history rather than a state blob, and an analysis
# pass can see that a row was flagged and later cleared. Folded on read.
#
# Row identity is (file, index, sha1-of-the-line). The hash is computed HERE
# from the row the index actually points at — never taken from the client — so
# a rebuilt dataset shows up as a hash mismatch instead of silently
# re-pointing the flag at whatever row landed on that index.
FLAG_FILE = ROOT / "data" / "review" / "dataset_flags.jsonl"
FLAG_REASONS = {
    "wrong-action", "bad-observation", "hallucinated", "truncated",
    "duplicate", "bad-formatting", "leaks-world-facts", "other",
}
MAX_NOTE = 2000


def row_sha1(path: Path, i: int) -> str | None:
    offsets = line_offsets(path)
    if not 0 <= i < len(offsets):
        return None
    with path.open("rb") as fh:
        fh.seek(offsets[i])
        return __import__("hashlib").sha1(fh.readline()).hexdigest()[:16]


def read_flags() -> dict:
    """Fold the append-only log into current state, keyed 'file:index'."""
    state: dict[str, dict] = {}
    if not FLAG_FILE.is_file():
        return state
    for line in FLAG_FILE.read_text(errors="replace").splitlines():
        rec = safe_json(line)
        if not rec or "file" not in rec or "i" not in rec:
            continue
        key = f"{rec['file']}:{rec['i']}"
        if rec.get("action") == "unflag":
            state.pop(key, None)
        else:
            state[key] = rec
    return state


def add_flag(path: Path, i: int, reason: str, note: str, action: str) -> dict:
    rec = {
        "ts": int(time.time()),
        "action": action,
        "file": path.name,
        "i": i,
        "sha1": row_sha1(path, i),
        "reason": reason,
        "note": note[:MAX_NOTE],
    }
    FLAG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FLAG_FILE.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def api_flags() -> dict:
    state = read_flags()
    by_file: dict[str, int] = {}
    stale = 0
    for key, rec in state.items():
        by_file[rec["file"]] = by_file.get(rec["file"], 0) + 1
        path = resolve_train(rec["file"])
        # A dataset rebuild moves rows; a mismatch means this flag no longer
        # points at the row it was raised against.
        if path and rec.get("sha1") and row_sha1(path, rec["i"]) != rec["sha1"]:
            rec["stale"] = True
            stale += 1
    return {
        "flags": sorted(state.values(), key=lambda r: (r["file"], r["i"])),
        "by_file": by_file,
        "stale": stale,
        "total": len(state),
        "path": str(FLAG_FILE.relative_to(ROOT)),
        "reasons": sorted(FLAG_REASONS),
    }


def api_memory_knowledge() -> dict:
    # Deliberately non-recursive, mirroring lc_rag::KnowledgeStore::open, which
    # walks the directory with a flat read_dir and skips anything that is not a
    # top-level *.md. Files in subdirectories are NOT in the RAG, so listing
    # them as if they were would misrepresent what Emil can recall — they are
    # reported separately as unloaded instead.
    unloaded = sorted(
        str(p.relative_to(KNOWLEDGE_DIR))
        for p in KNOWLEDGE_DIR.rglob("*.md")
        if p.parent != KNOWLEDGE_DIR
    )
    docs = []
    for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = p.read_text(errors="replace")
        # KnowledgeStore chunks on markdown headings; count them so the doc list
        # reflects retrievable units, not just files.
        headings = re.findall(r"^#{1,6} +(.+)$", text, re.M)
        docs.append({
            "name": p.name,
            "bytes": p.stat().st_size,
            "chunks": len(headings),
            "headings": headings[:40],
            "title": headings[0] if headings else p.stem,
        })
    return {"dir": str(KNOWLEDGE_DIR.relative_to(ROOT)), "docs": docs, "unloaded": unloaded}


def resolve_knowledge(name: str) -> Path | None:
    return next((p for p in KNOWLEDGE_DIR.glob("*.md") if p.name == name), None)


def api_memory_diary(npc: str, q: str, limit: int) -> dict:
    path = DIARY / f"{npc}.jsonl"
    if not path.is_file():
        return {"entries": [], "total": 0}
    entries = []
    for line in path.read_text(errors="replace").splitlines():
        rec = safe_json(line)
        if not rec:
            continue
        if q and q.lower() not in json.dumps(rec).lower():
            continue
        entries.append(rec)
    total = len(entries)
    entries.sort(key=lambda r: r.get("ts", 0), reverse=True)
    return {"entries": entries[:limit], "total": total, "npc": npc, "file": path.name}


# ---------------------------------------------------------------- context
#
# What the model is actually carrying, and how hard the harness is working to
# keep it under the window. lc-agent's backstop is an escalating ladder
# (lc_agent::enforce_window): evict tool outputs -> compact -> trim oldest
# messages -> shed recall snippets -> hard reset. Every rung announces itself
# through EventSink::notice, and bot/src/brain.rs writes those into the episode
# as {"kind":"event","event":"notice"} — so the whole compression history of a
# session is already on disk. This just counts it.
SESSIONS = ROOT / "data" / "sessions"
WINDOW_GUARD_PCT = 90  # lc_core::Limits default; the bot never overrides it

CTX_PATTERNS = [
    ("evictions", re.compile(r"evicted (\d+) tool output")),
    ("trims", re.compile(r"trimmed (\d+) oldest message")),
    ("compactions", re.compile(r"compacted context ~(\d+)→~(\d+) tokens")),
    ("snippet_drops", re.compile(r"dropped recall snippets")),
    ("hard_resets", re.compile(r"context hard reset")),
]

# The serve's 400 on an oversized prompt is the ONLY place a real token count
# appears — nothing logs usage. Each one is also a dead turn, so counting them
# matters twice: it calibrates the char/4 estimate against reality, and it
# measures how often the window guard failed to prevent an overrun.
OVERRUN_RE = re.compile(r"maximum context length is (\d+) tokens.*?"
                        r"you requested (\d+) output tokens.*?"
                        r"contains at least (\d+) input tokens", re.S)

# Incremental scan state: the episode is append-only, so each poll parses only
# the bytes added since the last one. Re-reading 7 MB every 4 seconds would be
# the one genuinely expensive thing this service does.
_ctx_state: dict = {"path": None, "pos": 0, "counts": {}, "last": {}, "saved": 0}


def scan_compression(path: Path) -> dict:
    with _cache_lock:
        if _ctx_state["path"] != str(path):
            _ctx_state.update(path=str(path), pos=0, counts={}, last={}, saved=0)
        start = _ctx_state["pos"]
    if path.suffix == ".gz":  # archived episode: read once, whole
        with gzip.open(path, "rt", errors="replace") as fh:
            text, end = fh.read(), 0
    else:
        size = path.stat().st_size
        if start > size:
            start = 0
        with path.open("rb") as fh:
            fh.seek(start)
            blob = fh.read()
        cut = blob.rfind(b"\n") + 1
        text, end = blob[:cut].decode("utf-8", "replace"), start + cut

    counts = dict(_ctx_state["counts"])
    last = dict(_ctx_state["last"])
    saved = _ctx_state["saved"]
    for line in text.splitlines():
        if '"notice"' not in line and "maximum context length" not in line:
            continue
        rec = safe_json(line)
        if not rec or rec.get("kind") != "event":
            continue
        detail, ts = rec.get("detail", ""), rec.get("ts")

        if rec.get("event") == "model_error":
            m = OVERRUN_RE.search(detail)
            if m:
                limit, out, inp = (int(g) for g in m.groups())
                counts["overruns"] = counts.get("overruns", 0) + 1
                last["overruns"] = {"ts": ts, "input_tokens": inp, "output_reserved": out, "limit": limit}
            continue
        if rec.get("event") != "notice":
            continue
        for key, pat in CTX_PATTERNS:
            m = pat.search(detail)
            if not m:
                continue
            if key == "compactions":
                before, after = int(m.group(1)), int(m.group(2))
                counts[key] = counts.get(key, 0) + 1
                saved += max(0, before - after)
                last[key] = {"ts": ts, "before": before, "after": after}
            else:
                # eviction/trim notices carry a count; the others are one event.
                n = int(m.group(1)) if m.groups() else 1
                counts[key] = counts.get(key, 0) + n
                last[key] = {"ts": ts, "detail": detail}
            break

    with _cache_lock:
        _ctx_state.update(pos=end, counts=counts, last=last, saved=saved)
    return {"counts": counts, "last": last, "saved_tokens_est": saved}


def session_estimate(npc: str) -> dict:
    """Reproduce lc_core::Context::token_estimate over the persisted history.

    Same formula the harness uses to decide when to compress: chars / 4, over
    system + message content + tool-call name/arguments. Tool SPECS are part of
    the real estimate and are not available here, so this is a floor — the
    number the harness sees is higher by a fixed per-turn overhead.
    """
    path = SESSIONS / f"{npc}.jsonl"
    if not path.is_file():
        return {"tokens": None, "reason": "no session file"}
    chars, messages = 0, 0
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        messages += 1
        rec = safe_json(line)
        if not isinstance(rec, dict):
            chars += len(line)
            continue
        chars += len(str(rec.get("content", "")))
        for call in rec.get("tool_calls") or []:
            chars += len(str(call.get("name", ""))) + len(json.dumps(call.get("arguments", "")))
    return {"tokens": chars // 4, "messages": messages, "chars": chars, "bytes": path.stat().st_size}


def api_context() -> dict:
    ep = live_episode()
    session_rec = {}
    if ep:
        # The session record is the FIRST line of the episode.
        with (gzip.open(ep, "rt", errors="replace") if ep.suffix == ".gz" else ep.open(errors="replace")) as fh:
            session_rec = safe_json(fh.readline()) or {}
    cfg = session_rec.get("config") or {}
    npc = session_rec.get("npc", NPC)

    budget = cfg.get("llm_context_window")
    est = session_estimate(npc)
    sys_chars = len(session_rec.get("system_prompt") or "")
    if est.get("tokens") is not None:
        est["tokens"] += sys_chars // 4
        est["includes"] = "system prompt + persisted history"
        est["excludes"] = "tool specs and this turn's recall snippets"

    serve = api_health().get("vllm", {})
    guard = int(budget * WINDOW_GUARD_PCT / 100) if budget else None
    comp = scan_compression(ep) if ep else {}

    # The last observed REAL prompt size. Deliberately not divided by the
    # current estimate: they are from different moments, and the resulting
    # "ratio" would be noise. It is reported as its own fact — the estimate
    # covers system + history, the real prompt also carries tool specs and that
    # turn's recall snippets, which is where the gap comes from.
    real = (comp.get("last") or {}).get("overruns")

    return {
        "episode": ep.name.split(".jsonl")[0] if ep else None,
        "window": {
            "agent_budget": budget,                     # LLM_CONTEXT_WINDOW
            "guard_pct": WINDOW_GUARD_PCT,              # compress above this much of it
            "guard_tokens": guard,
            "max_output": cfg.get("llm_max_tokens"),
            "serve_max_model_len": serve.get("max_model_len"),
        },
        "estimate": est,
        "fill_pct": round(100 * est["tokens"] / budget, 1) if budget and est.get("tokens") else None,
        "last_real_prompt": real,
        "compression": comp,
    }


# ---------------------------------------------------------------- camera
#
# The one place this service is not read-only. Its entire power is: start or
# stop the systemd user unit named below — nothing else. The client sends no
# arguments (the action comes from the URL path, matched against two literals),
# so there is no value a caller can influence. The unit itself is what holds
# the docker reach, and it self-terminates via RuntimeMaxSec.
CAM_UNIT = "emil-cam"
CAM_DIR = Path(os.environ.get("CAM_DIR", f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/emil-cam"))


def systemctl(*args: str) -> tuple[int, str]:
    p = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=20)
    return p.returncode, (p.stdout + p.stderr).strip()


def cam_status() -> dict:
    rc, active = systemctl("is-active", CAM_UNIT)
    frame = CAM_DIR / "frame.jpg"
    st = {}
    try:
        st = json.loads((CAM_DIR / "status.json").read_text())
    except Exception:
        pass
    # RuntimeMaxSec is the deadline; surface it so the toggle is honest about
    # switching itself off rather than appearing to die on its own.
    remaining = None
    if active == "active":
        rc2, since = systemctl("show", "-p", "ActiveEnterTimestampMonotonic", "--value", CAM_UNIT)
        try:
            up = time.clock_gettime(time.CLOCK_MONOTONIC) - int(since) / 1e6
            remaining = max(0, int(CAM_MAX_S - up))
        except Exception:
            pass
    return {
        "unit": active,
        "state": st.get("state", "off" if active != "active" else "starting"),
        "frames": st.get("frames", 0),
        "target": st.get("target"),
        "pos": st.get("pos"),
        "error": st.get("error"),
        "frame_age_s": round(time.time() - frame.stat().st_mtime, 1) if frame.exists() else None,
        "auto_stop_in_s": remaining,
    }


CAM_MAX_S = 900  # keep in step with RuntimeMaxSec in emil-cam.service


def api_episodes() -> dict:
    out = []
    for p in episode_files():
        st = p.stat()
        out.append(
            {
                "id": p.name.split(".jsonl")[0],
                "bytes": st.st_size,
                "mtime": st.st_mtime,
                "archived": p.suffix == ".gz",
                "live": p.suffix != ".gz" and time.time() - st.st_mtime < LIVE_WINDOW_S,
            }
        )
    return {"npc": NPC, "episodes": out}


# ---------------------------------------------------------------- http


class Handler(BaseHTTPRequestHandler):
    server_version = "emil-dash"

    def log_message(self, fmt, *args):  # quieter than the default
        if os.environ.get("DASH_VERBOSE"):
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        if not path.is_file():
            return self.send_json({"error": "not found"}, 404)
        ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}.get(
            path.suffix, "application/octet-stream"
        )
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        """The camera toggle — the only non-GET on this service.

        Two literal paths, no request body is read, no parameter reaches any
        command. The X-Emil-Dash header is a CSRF guard: a cross-origin form
        post cannot set a custom header without a CORS preflight, and this
        server answers no preflight, so only the dashboard's own fetch works.
        """
        u = urlparse(self.path)
        if self.headers.get("X-Emil-Dash") != "1":
            return self.send_json({"error": "missing X-Emil-Dash header"}, 403)

        if u.path in ("/api/train/flag", "/api/train/unflag"):
            # The only endpoint that reads a request body. Every field is
            # validated against something the server already knows: the file
            # against a directory listing, the index against the row count, the
            # reason against a fixed set. The note is the sole free text and is
            # length-capped and never interpreted.
            length = min(int(self.headers.get("Content-Length") or 0), 64 * 1024)
            body = safe_json(self.rfile.read(length).decode("utf-8", "replace")) or {}
            path = resolve_train(str(body.get("file", "")))
            if not path:
                return self.send_json({"error": "unknown file"}, 404)
            try:
                i = int(body.get("i"))
            except (TypeError, ValueError):
                return self.send_json({"error": "i must be an integer"}, 400)
            if not 0 <= i < len(line_offsets(path)):
                return self.send_json({"error": "row index out of range"}, 400)
            unflagging = u.path.endswith("unflag")
            reason = str(body.get("reason", "other"))
            if not unflagging and reason not in FLAG_REASONS:
                return self.send_json({"error": f"reason must be one of {sorted(FLAG_REASONS)}"}, 400)
            rec = add_flag(path, i, reason, str(body.get("note", "")), "unflag" if unflagging else "flag")
            return self.send_json({"ok": True, "record": rec, **api_flags()})

        if u.path == "/api/cam/start":
            rc, out = systemctl("start", CAM_UNIT)
        elif u.path == "/api/cam/stop":
            rc, out = systemctl("stop", CAM_UNIT)
        else:
            return self.send_json({"error": "not found"}, 404)
        if rc != 0:
            return self.send_json({"error": out or "systemctl failed", "rc": rc}, 500)
        time.sleep(0.4)  # let the unit settle so the reply carries a real state
        return self.send_json(cam_status())

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        pos = int(q.get("pos", ["0"])[0] or 0)
        try:
            # Pages and assets: a fixed allowlist. Client input is matched
            # against these literals and never joined onto STATIC.
            PAGES = {"/": "index.html", "/index.html": "index.html",
                     "/training": "training.html", "/memory": "memory.html"}
            ASSETS = {"/app.js", "/style.css", "/training.js", "/memory.js", "/nav.js"}
            if u.path in PAGES:
                return self.send_file(STATIC / PAGES[u.path])
            if u.path in ASSETS:
                return self.send_file(STATIC / u.path.lstrip("/"))

            if u.path == "/api/train":
                return self.send_json(train_files())
            if u.path == "/api/train/rows":
                path = resolve_train(q.get("file", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown file"}, 404)
                needle = q.get("q", [""])[0]
                limit = min(200, int(q.get("limit", ["25"])[0] or 25))
                if needle:
                    rows = search_rows(path, needle, limit)
                    return self.send_json({"rows": rows, "capped": len(rows) >= limit,
                                           "total": len(line_offsets(path)), "query": needle})
                off = int(q.get("offset", ["0"])[0] or 0)
                return self.send_json({"rows": read_rows(path, off, limit),
                                       "total": len(line_offsets(path)), "offset": off})
            if u.path == "/api/train/flags":
                return self.send_json(api_flags())
            if u.path == "/api/train/stats":
                path = resolve_train(q.get("file", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown file"}, 404)
                return self.send_json(train_stats(path))
            if u.path == "/api/memory/knowledge":
                return self.send_json(api_memory_knowledge())
            if u.path == "/api/memory/doc":
                path = resolve_knowledge(q.get("name", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown doc"}, 404)
                return self.send_json({"name": path.name, "text": path.read_text(errors="replace")})
            if u.path == "/api/memory/diary":
                return self.send_json(api_memory_diary(
                    NPC, q.get("q", [""])[0], min(500, int(q.get("limit", ["100"])[0] or 100))))
            if u.path == "/api/status":
                return self.send_json(api_status())
            if u.path == "/api/health":
                return self.send_json(api_health())
            if u.path == "/api/bench":
                return self.send_json(api_bench())
            if u.path == "/api/episodes":
                return self.send_json(api_episodes())
            if u.path == "/api/context":
                return self.send_json(api_context())
            if u.path == "/api/cam":
                return self.send_json(cam_status())
            if u.path == "/cam/frame.jpg":
                frame = CAM_DIR / "frame.jpg"
                if not frame.is_file():
                    return self.send_json({"error": "camera off"}, 404)
                body = frame.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(body)
            if u.path == "/api/tail":
                path = live_episode()
                if not path:
                    return self.send_json({"pos": 0, "records": []})
                return self.send_json({"episode": path.name.split(".jsonl")[0], **read_since(path, pos)})
            if u.path.startswith("/api/episode/"):
                path = resolve_episode(u.path[len("/api/episode/") :])
                if not path:
                    return self.send_json({"error": "unknown episode"}, 404)
                return self.send_json({"episode": path.name.split(".jsonl")[0], **read_since(path, pos)})
            return self.send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as e:  # never take the server down for one bad request
            return self.send_json({"error": type(e).__name__, "detail": str(e)[:200]}, 500)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("DASH_HOST", "127.0.0.1"),
                    help="bind address — keep this on loopback; the tunnel is the only front door")
    ap.add_argument("--port", type=int, default=int(os.environ.get("DASH_PORT", 8787)))
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"!! binding {args.host} exposes the dashboard beyond loopback — "
              f"only do this if you know why", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"emil-dash on http://{args.host}:{args.port}  (npc={NPC}, root={ROOT})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
