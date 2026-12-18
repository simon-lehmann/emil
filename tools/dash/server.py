#!/usr/bin/env python3
"""emil-dash — a read-only dashboard for the live NPC, served on loopback.

Binds 127.0.0.1 by default and is meant to be reached ONLY through a Cloudflare
tunnel with an Access policy in front (see tools/dash/README.md). The security
model rests on three things, in order of importance:

  1. Almost every endpoint is a GET that reads files, runs a fixed read-only
     probe (nvidia-smi, docker ps, free, df), or curls the local vLLM
     /v1/models. There is no command endpoint, no path traversal (episode ids
     are regex-validated against the episode directory), no shell interpolation
     of anything a client sends. The five POSTs — camera on, camera off, camera
     view, chat to Emil, dataset review flag — are enumerated at do_POST and
     each is bounded to one named effect; see the camera section for why the
     view is a name and not an angle, and the chat section for why the one
     free-form string in this service never reaches a command.
  2. It listens on loopback. Nothing on the LAN reaches it either; cloudflared
     is the only client, and cloudflared's ingress maps exactly one hostname to
     exactly this port. vLLM (:8000) and the Minecraft server (:25565) are NOT
     reachable through the tunnel.
  3. Cloudflare Access authenticates at the edge, so an unauthenticated request
     never reaches this box at all.

Endpoints:
    GET /                        the dashboard page: the live harness turn by turn
                                 (/clef is the same page)
    GET /api/status              Emil right now: pos, health, plan, last turn
    GET /api/health              box + serve: GPU, RAM, disk, vLLM, containers
    GET /api/bench               bench ladder history + latest run
    GET /api/context             window budget, fill, and the compression ladder
    GET /api/cam                 camera state;  POST /api/cam/start|stop toggles,
                                 POST /api/cam/view {action} orbits/zooms it
    GET /api/chat                what we've said to him;  POST /api/chat/send {text}
    GET /api/episodes            every episode, newest first
    GET /api/train               dataset files + MANIFEST + the training gate
                                 (train/episode_gate.py: which episodes would
                                 train); /api/train/rows?eligible=1 pages only
                                 the rows a rebuild would pick up;  /stats
    GET /api/train/flags         current review flags;  POST /api/train/flag|unflag
    GET /api/obsaudit            facts-audit state (LOOP_PLAN P1): ratings so far;
                                 /current = the live episode's newest observation;
                                 /turns?ep= + /row?ep=&i= walk any warm episode;
                                 row payloads carry "followup" — the turn's
                                 action/result/event rows, the judge's evidence;
                                 /queue = the machine auditor's findings
                                 (eval/audit_obs.py) joined with rated state;
                                 POST /api/obsaudit/rate|unrate {episode,i,sha1,verdict,note,src}
    GET /api/dojo                the drill registry (train/stages/stages.json)
                                 with per-stage rollout tallies + dataset
                                 selection, operator comments, scenario ideas;
                                 POST /api/dojo/comment|uncomment {stage,note|id},
                                 /api/dojo/idea {title,note},
                                 /api/dojo/idea/status|delete {id[,status]}
    GET /api/memory/knowledge    the RAG corpus;  /api/memory/doc, /api/memory/memories
    GET /api/clef/episodes       episodes driven by the decision model (EMIL_DRIVER=clef)
    GET /api/clef?ep=&pos=&before=  that episode's rows, every kind (decisions with
                                 state, question, all probabilities, outcome; wheel,
                                 said, goal, events, session); pos = follow,
                                 before = page older
    GET /api/clef/frame?ep=&name=  the exact picture Clef was shown for one decision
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
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
EPISODES = ROOT / "data" / "episodes"
MEMORIES = ROOT / "data" / "memories"
RESULTS = ROOT / "eval" / "results"
NPC = os.environ.get("MC_USERNAME", "Emil")
# Episode files are ep-<ts>-<npc>.jsonl[.gz], or ep-<ts>-<npc>_<tag>.jsonl[.gz]
# for tagged runs (stage-runner lanes, side letters a/b/c/d). The bot enforces
# tag = [A-Za-z0-9]{1,8} and the whole <npc>_<tag> component ≤ 32 chars; the
# lookahead mirrors that cap. Anchoring on THIS npc's name is what lets the
# glob below stay broad: a different npc whose name merely extends ours
# (Emilia vs Emil) matches the glob but not this regex.
EPISODE_RE = re.compile(
    rf"^ep-\d+-(?=[A-Za-z0-9_]{{1,32}}$){re.escape(NPC)}(?:_[A-Za-z0-9]{{1,8}})?$")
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
    # The glob is deliberately loose (it must catch ep-<ts>-<npc>_<tag> too);
    # the anchored EPISODE_RE is what keeps other npcs' episodes out.
    files = [p for p in EPISODES.glob(f"ep-*-{NPC}*.jsonl*") if EPISODE_RE.match(p.name.split(".jsonl")[0])]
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


def episode_session(path: Path) -> dict:
    """An episode's `session` header — the first record, and the only one any gate
    needs. Read as a handful of lines rather than a whole file: the live episode
    runs to tens of MB and this is called for every episode on every page load."""
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", errors="replace") as fh:
            for _, line in zip(range(20), fh):
                rec = safe_json(line)
                if isinstance(rec, dict) and rec.get("kind") == "session":
                    return rec
    except (OSError, EOFError):
        pass
    return {}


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
            # Current-era obs keys ONLY — the panels must show exactly the
            # information channels Emil actually receives (Simon, 2026-08-10).
            # progression/craftable_now/players_nearby/hostile_mobs are dead
            # channels from culled eras and rendering them claimed sight and
            # hints he does not have.
            extra = {
                k: o.get(k)
                for k in ("plan", "chat", "see", "sounds", "body", "death")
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
# corpus (markdown, chunked by heading) and Emil's own memories.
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


def rows_at(path: Path, indices) -> list:
    """The given row indices, in the order asked for."""
    offsets = line_offsets(path)
    out = []
    with path.open("rb") as fh:
        for i in indices:
            if not 0 <= i < len(offsets):
                continue
            fh.seek(offsets[i])
            raw = fh.readline().decode("utf-8", "replace")
            rec = safe_json(raw)
            out.append({"i": i, "row": rec if rec is not None else {"_unparsed": raw[:500]}})
    return out


def read_rows(path: Path, offset: int, limit: int) -> list:
    return rows_at(path, range(offset, offset + limit))


def search_rows(path: Path, needle: str, limit: int, keep=None) -> list:
    """Substring scan. Cheap enough on these files, and honest about the cap.
    `keep` (a set of row indices) applies the eligibility filter mid-scan, so the
    cap counts matches the caller will actually see."""
    needle_l = needle.lower()
    out = []
    with path.open("r", errors="replace") as fh:
        for i, line in enumerate(fh):
            if keep is not None and i not in keep:
                continue
            if needle_l in line.lower():
                rec = safe_json(line)
                out.append({"i": i, "row": rec if rec is not None else {"_unparsed": line[:500]}})
                if len(out) >= limit:
                    break
    return out


# --- the training gate ------------------------------------------------------
#
# What this page is FOR is seeing the corpus that trains. That makes showing rows
# a rebuild would drop actively misleading, so the same gate the builder applies
# is applied here — imported, never restated, from train/episode_gate.py. If the
# import fails (a checkout without train/), the page degrades to showing
# everything and says so rather than inventing a rule of its own.
sys.path.append(str(ROOT / "train"))  # appended, never prepended: train/ must not shadow stdlib
try:
    import episode_gate  # type: ignore
except Exception as _gate_err:  # pragma: no cover — only on a partial checkout
    episode_gate = None
    GATE_IMPORT_ERROR = f"{type(_gate_err).__name__}: {_gate_err}"
else:
    GATE_IMPORT_ERROR = None

# The builder resolves this from the live tool dump; the dash has no reason to
# differ, and a mismatch would show the wrong corpus.
GATE_TOOL_SURFACE = os.environ.get("TOOL_SURFACE", "controls-1")


def gate_state() -> dict:
    """Every episode on disk with the builder's verdict on it. Cached briefly: a
    real-server run appends to its episode constantly, but its session header — the only
    thing read here — never changes."""
    def compute() -> dict:
        if episode_gate is None:
            return {"available": False, "error": GATE_IMPORT_ERROR, "episodes": [],
                    "eligible": 0, "total": 0}
        cfg = episode_gate.GateConfig.from_env(GATE_TOOL_SURFACE)
        eps = []
        for p in episode_files():
            ep_id = p.name.split(".jsonl")[0]
            session = episode_session(p)
            reason = episode_gate.episode_drop(ep_id, session, cfg)
            eps.append({
                "id": ep_id,
                "eligible": reason is None,
                "reason": reason,
                "why": episode_gate.DROP_REASONS.get(reason) if reason else None,
                "bot_built": episode_gate.harness_build(session),
                "mtime": p.stat().st_mtime,
            })
        return {
            "available": True,
            "error": None,
            "tool_surface": cfg.tool_surface,
            "harness_min_built": cfg.harness_min_built,
            "episode_min_epoch": cfg.min_epoch,
            "episodes": eps,
            "eligible": sum(1 for e in eps if e["eligible"]),
            "total": len(eps),
        }

    return cached("gate_state", 30, compute)


def row_provenance(path: Path) -> list[tuple[str, str]]:
    """(source, episode id) per row. Parsing a whole dataset file is the expensive
    part of deciding eligibility, so it is cached on mtime and the verdict itself
    is recomputed per request against the current gate."""
    def compute() -> list[tuple[str, str]]:
        out = []
        with path.open(errors="replace") as fh:
            for line in fh:
                rec = safe_json(line)
                meta = (rec or {}).get("meta")
                if isinstance(meta, str):
                    meta = safe_json(meta) or {}
                meta = meta or {}
                out.append((str(meta.get("source") or ""), str(meta.get("id") or "")))
        return out

    return cached(f"row_prov:{path}:{path.stat().st_mtime}", 3600, compute)


def row_verdicts(path: Path) -> list[dict]:
    """Per-row: would a rebuild today still pick this row up?

    Only episode-sourced rows are re-judged — they are the ones the harness floor
    moves under. Synthetic sources (scenarios, QA, converted corpora) carry their
    own surface stamps, checked when they were built, and nothing here can
    re-derive that from the emitted row; they are reported as `unjudged` rather
    than quietly counted as fine. An episode-sourced row whose episode is no
    longer on disk is NOT eligible: a rebuild cannot include a file that is gone.
    """
    state = gate_state()
    if not state.get("available"):
        return [{"eligible": True, "reason": None, "unjudged": True}
                for _ in row_provenance(path)]
    verdict = {e["id"]: e for e in state["episodes"]}
    out = []
    for source, ep_id in row_provenance(path):
        if source != "episodes":
            out.append({"eligible": True, "reason": None, "unjudged": True})
            continue
        ep = verdict.get(ep_id)
        if ep is None:
            out.append({"eligible": False, "reason": "episode_gone",
                        "why": "source episode is no longer in data/episodes",
                        "unjudged": False})
        else:
            out.append({"eligible": ep["eligible"], "reason": ep["reason"],
                        "why": ep["why"], "unjudged": False})
    return out


def eligible_indices(path: Path) -> list[int]:
    return [i for i, v in enumerate(row_verdicts(path)) if v["eligible"]]


def train_files() -> dict:
    manifest = safe_json((TRAIN_DIR / "MANIFEST.json").read_text()) if (TRAIN_DIR / "MANIFEST.json").is_file() else None
    # A dataset file is one the MANIFEST claims as a split. Everything else in the
    # directory is an intermediate or a stale experiment (thinks sidecars, spike
    # subsets, the curation log) — real files, but not what trains.
    splits = {f"{name}.jsonl" for name in ((manifest or {}).get("files") or {})}
    files = []
    for p in sorted(TRAIN_DIR.glob("*.jsonl")):
        st = p.stat()
        rows = len(line_offsets(p))
        entry = {"name": p.name, "bytes": st.st_size, "rows": rows, "mtime": st.st_mtime,
                 "dataset": p.name in splits}
        # Counting eligibility means parsing the file; do it for the splits only,
        # which is what the page defaults to showing.
        entry["eligible_rows"] = len(eligible_indices(p)) if entry["dataset"] else None
        files.append(entry)
    return {"files": files, "manifest": manifest, "gate": gate_state()}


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
    for _key, rec in state.items():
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


# ------------------------------------------------- observation facts audit
# LOOP_PLAN.md P1 leg 1: ~50 rendered observations judged by a human — is
# anything stated false, missing, or misleading? Rated live against the
# camera (src:"live") or walked through a past episode's turns (src:"walk").
# Same shape as dataset review flags: an append-only log keyed to
# (episode, row, sha1), folded into current state on read. The observation
# being rated is identified by row identity and re-read server-side — the
# client never supplies observation content.

OBS_AUDIT_FILE = ROOT / "data" / "review" / "obs_audit.jsonl"
OBS_VERDICTS = {"faithful", "false", "missing", "misleading"}
OBS_SOURCES = {"live", "walk"}
OBS_AUDIT_TARGET = 50


def turn_indices(path: Path) -> list[dict]:
    """Row index + ts of every kind:"turn" record — the rows that carry the
    rendered observation, i.e. the walkable spine of the audit."""
    st = path.stat()

    def compute() -> list[dict]:
        out = []
        with path.open("rb") as fh:
            for i, raw in enumerate(fh):
                if b'"turn"' not in raw:
                    continue
                rec = safe_json(raw.decode("utf-8", "replace"))
                if rec and rec.get("kind") == "turn" and "obs" in rec:
                    out.append({"i": i, "ts": rec.get("ts")})
        return out

    return cached(f"turns:{path}:{st.st_size}", 300, compute)


def obs_turn_row(path: Path, i: int) -> dict | None:
    rows = rows_at(path, [i])
    rec = rows[0]["row"] if rows else None
    if not rec or rec.get("kind") != "turn" or "obs" not in rec:
        return None
    return rec


def turn_followup(path: Path, i: int) -> list[dict]:
    """What the world did after this observation: the action/result/event rows
    between this turn and the next. An observation alone is hard to judge from
    a transcript — the strongest evidence of "false" or "missing" is the
    outcome (an obs claiming a reachable tree next to a result saying
    unreachable IS the finding). Compacted and capped: the judge needs the
    gist, not a second transcript pane."""
    turns = turn_indices(path)
    nxt = next((t["i"] for t in turns if t["i"] > i), None)
    # Cap the raw read too: a turn that never yields (the old reflex-spam
    # pattern) can put hundreds of rows between two turn rows.
    stop = min(nxt if nxt is not None else len(line_offsets(path)), i + 1 + 200)
    out: list[dict] = []
    for r in rows_at(path, range(i + 1, stop)):
        rec = r["row"]
        kind = rec.get("kind")
        if kind not in ("action", "result", "event"):
            continue
        if kind == "event":
            # event rows have no name/content fields; event id + detail are the story
            name, content = rec.get("event"), rec.get("detail")
        elif kind == "action":
            name, content = rec.get("name"), rec.get("arguments")
        else:
            name, content = rec.get("name"), rec.get("content")
        item: dict = {"kind": kind}
        if name:
            item["name"] = str(name)
        if content is not None:
            s = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            item["content"] = s[:300]
        if kind == "result" and rec.get("is_error"):
            item["err"] = True
        out.append(item)
        if len(out) >= 30:
            break
    return out


def read_obs_audit() -> dict:
    """Fold the append-only log into current state, keyed 'episode:index'."""
    state: dict[str, dict] = {}
    if not OBS_AUDIT_FILE.is_file():
        return state
    for line in OBS_AUDIT_FILE.read_text(errors="replace").splitlines():
        rec = safe_json(line)
        if not rec or "episode" not in rec or "i" not in rec:
            continue
        key = f"{rec['episode']}:{rec['i']}"
        if rec.get("action") == "unrate":
            state.pop(key, None)
        else:
            state[key] = rec
    return state


def obs_rate(path: Path, i: int, verdict: str, note: str, src: str, action: str) -> dict:
    rec = {
        "ts": int(time.time()),
        "action": action,
        "episode": path.name.split(".jsonl")[0],
        "i": i,
        "sha1": row_sha1(path, i),
        "verdict": verdict,
        "note": note[:MAX_NOTE],
        "src": src,
    }
    OBS_AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OBS_AUDIT_FILE.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def api_obs_audit() -> dict:
    state = read_obs_audit()
    by_verdict: dict[str, int] = {}
    for rec in state.values():
        v = rec.get("verdict", "?")
        by_verdict[v] = by_verdict.get(v, 0) + 1
    return {
        "ratings": sorted(state.values(), key=lambda r: -r["ts"]),
        "by_verdict": by_verdict,
        "total": len(state),
        "target": OBS_AUDIT_TARGET,
        "verdicts": sorted(OBS_VERDICTS),
        "path": str(OBS_AUDIT_FILE.relative_to(ROOT)),
    }


def obs_payload(path: Path, i: int) -> dict:
    """One auditable observation, with everything the client needs to rate it."""
    rec = obs_turn_row(path, i)
    if rec is None:
        return {}
    ep = path.name.split(".jsonl")[0]
    rated = read_obs_audit().get(f"{ep}:{i}")
    return {
        "episode": ep,
        "i": i,
        "sha1": row_sha1(path, i),
        "ts": rec.get("ts"),
        "obs": rec.get("obs", ""),
        "followup": turn_followup(path, i),
        "rated": ({"verdict": rated.get("verdict"), "note": rated.get("note", "")}
                  if rated else None),
    }


OBS_FINDINGS_FILE = ROOT / "data" / "review" / "obs_findings.jsonl"


def api_obs_queue() -> dict:
    """The machine auditor's findings (eval/audit_obs.py --write) joined with
    the human's adjudication state — the audit inverted: the machine reads
    episodes in bulk and emits claims, the human only confirms or rejects
    them. sha1 is re-derived from the episode file at read time; a finding
    whose episode rotated away (sweep results, archived, deleted) is listed
    with sha1:null + stale:true so the page shows it as unratable instead of
    silently dropping it."""
    if not OBS_FINDINGS_FILE.is_file():
        return {"generated_at": None, "sources_n": 0, "findings": []}
    lines = OBS_FINDINGS_FILE.read_text(errors="replace").splitlines()
    header = safe_json(lines[0]) if lines else None
    if not isinstance(header, dict):
        header = {}
    state = read_obs_audit()
    findings = []
    for line in lines[1:]:
        rec = safe_json(line)
        if not rec or "episode" not in rec or "i" not in rec:
            continue
        path = resolve_episode(str(rec["episode"]))
        sha = None
        if path is not None and path.suffix != ".gz":
            try:
                sha = row_sha1(path, int(rec["i"]))
            except (TypeError, ValueError):
                sha = None
        rated = state.get(f"{rec['episode']}:{rec['i']}")
        findings.append({
            **rec,
            "sha1": sha,
            "stale": sha is None,
            "rated": ({"verdict": rated.get("verdict"), "note": rated.get("note", "")}
                      if rated else None),
        })
    return {"generated_at": header.get("generated_at"),
            "sources_n": len(header.get("sources") or []),
            "findings": findings}


def api_obs_current() -> dict:
    """The newest observation of the live episode — what the camera is looking
    at right now, which is the only thing "live" rating is honest about."""
    path = live_episode()
    if path is None or path.suffix == ".gz":
        return {"live": False}
    turns = turn_indices(path)
    if not turns:
        return {"live": False, "episode": path.name.split(".jsonl")[0]}
    live = time.time() - path.stat().st_mtime < LIVE_WINDOW_S
    return {"live": live, "n_turns": len(turns), **obs_payload(path, turns[-1]["i"])}


# ------------------------------------------------- dojo (training drills)
# The drill registry (train/stages/stages.json — the scenarios that MANUFACTURE
# training trajectories) rendered for review, joined with what actually
# happened: rollout tallies folded from train/stages/results/ and the selection
# block of the current dataset MANIFEST. Two operator stores ride along, in the
# same append-only discipline as dataset flags: per-stage comments and a
# free-standing scenario-idea list. Both live under data/review/ — the one repo
# directory this service may write (emil-dash.service ReadWritePaths).

STAGES_FILE = ROOT / "train" / "stages" / "stages.json"
TAXONOMY_FILE = ROOT / "train" / "stages" / "taxonomy.json"
STAGE_RESULTS_DIR = ROOT / "train" / "stages" / "results"
TRAIN_MANIFEST = ROOT / "train" / "data" / "MANIFEST.json"
DOJO_COMMENTS_FILE = ROOT / "data" / "review" / "dojo_comments.jsonl"
DOJO_IDEAS_FILE = ROOT / "data" / "review" / "dojo_ideas.jsonl"
IDEA_STATUSES = {"open", "built", "dropped"}
MAX_TITLE = 200


def stage_registry() -> dict:
    def load():
        try:
            return json.loads(STAGES_FILE.read_text())
        except (OSError, ValueError):
            return {}
    return cached("dojo:registry", 5, load)


def stage_ids() -> set:
    return {s["id"] for s in stage_registry().get("stages", []) if s.get("id")}


def taxonomy_families() -> dict:
    """Family vocabulary straight from taxonomy.json — the one authority
    (its own header rule), so the dashboard never carries a second, staling
    copy of the family list or its definitions. The 2026-08-07 state of that
    drift: the dojo page knew 6 of 23 families and dumped the other 17 at
    the end as bare keys."""
    def load():
        try:
            t = json.loads(TAXONOMY_FILE.read_text())
        except (OSError, ValueError):
            return {}
        fams = (t.get("families") or {}).get("entries") or {}
        return {
            "taxonomy_version": t.get("taxonomy_version"),
            "entries": {k: {"def": v.get("def", ""),
                            "present": v.get("present"),
                            "gate": v.get("gate") or []}
                        for k, v in fams.items() if isinstance(v, dict)},
        }
    return cached("dojo:taxonomy", 5, load)


def stage_results() -> dict:
    """Per-stage rollout tallies folded from every results.jsonl on disk,
    grouped by `spec_hash` — the same population boundary
    `select_drills()` enforces (train/build_dataset.py: a stage's result
    rows spanning more than one spec_hash raise DrillSelectionError, because
    a changed spec is a changed drill and turns-to-outcome is not comparable
    across it; `registry_version` is informational only, since a global
    version bump leaves spec_hash untouched — BREADTH_PLAN B5).

    Folding across spec_hash — the old behaviour — produced a number the
    selector could never build a batch from: `combat_zombie_1v1` reads as
    one row over 95 rollouts spanning 4 specs and 6 registry_versions, while
    the selector sees four separate populations (and would raise if a build
    ever spanned two of them). So this returns
    `{stage_id: [population, population, ...]}`, each population keyed by
    its own spec_hash and carrying the registry_versions SET it spans,
    newest `last_run` first — a reader can always see which population a
    number describes, and a stage with one spec still renders as a
    one-element list, not a special case."""
    def load():
        by_spec: dict[str, dict[str, dict]] = {}
        if not STAGE_RESULTS_DIR.is_dir():
            return {}
        for rf in sorted(STAGE_RESULTS_DIR.glob("stages-*/results.jsonl")):
            run = rf.parent.name
            for line in rf.read_text(errors="replace").splitlines():
                rec = safe_json(line)
                if not rec or "stage_id" not in rec:
                    continue
                sid = rec["stage_id"]
                # A missing spec_hash still gets its own bucket rather than
                # silently joining a real one — an unhashed row is not proof
                # it shares a population with a hashed one.
                spec = rec.get("spec_hash") or "?"
                pop = by_spec.setdefault(sid, {}).setdefault(spec, {
                    "spec_hash": spec, "runs": set(), "rollouts": 0,
                    "completions": 0, "clean": 0, "guard_trips": 0,
                    "last_run": "", "registry_versions": set()})
                pop["runs"].add(run)
                pop["rollouts"] += 1
                if rec.get("completion"):
                    pop["completions"] += 1
                    if rec.get("guards_ok"):
                        # completion with guards intact — the only kind of
                        # rollout selection may admit
                        pop["clean"] += 1
                if not rec.get("guards_ok", True):
                    pop["guard_trips"] += 1
                pop["last_run"] = max(pop["last_run"], run)
                pop["registry_versions"].add(rec.get("registry_version") or 0)
        out: dict[str, list] = {}
        for sid, pops in by_spec.items():
            rows = []
            for pop in pops.values():
                pop["runs"] = len(pop["runs"])
                pop["registry_versions"] = sorted(pop["registry_versions"])
                rows.append(pop)
            rows.sort(key=lambda p: p["last_run"], reverse=True)
            out[sid] = rows
        return out
    return cached("dojo:results", 10, load)


def manifest_drills() -> dict:
    """The drills block of the current dataset MANIFEST: which stages fed the
    built dataset and how selection treated their rollouts."""
    def load():
        try:
            m = json.loads(TRAIN_MANIFEST.read_text())
        except (OSError, ValueError):
            return {}
        d = m.get("drills") or {}
        return {"dataset_id": m.get("dataset_id"),
                "stages": {s["stage_id"]: s for s in d.get("stages", [])
                           if isinstance(s, dict) and s.get("stage_id")}}
    return cached("dojo:manifest", 10, load)


def dojo_append(path: Path, rec: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


_dojo_id_lock = threading.Lock()
_dojo_id_count = 0


def dojo_new_id() -> int:
    """A server-issued id: epoch ms shifted up three digits plus a process-wide
    counter, because ThreadingHTTPServer runs POSTs concurrently and a bare ms
    stamp let a double-click mint the same id twice (one idea silently folded
    over the other; one comment tombstone deleted both). Still an integer, so
    the bare-ms ids already in the JSONL parse and fold unchanged — and being
    strictly smaller, they keep sorting older. Stays well under 2^53, so the
    id survives a round-trip through the page's JSON."""
    global _dojo_id_count
    with _dojo_id_lock:
        _dojo_id_count = (_dojo_id_count + 1) % 1000
        return int(time.time() * 1000) * 1000 + _dojo_id_count


def read_dojo_comments() -> dict:
    """Fold the append-only comment log into per-stage lists. A comment's
    identity is its server-issued id (dojo_new_id); a delete is a tombstone,
    so the file stays a history rather than a state blob."""
    by_stage: dict[str, list] = {}
    if not DOJO_COMMENTS_FILE.is_file():
        return by_stage
    for line in DOJO_COMMENTS_FILE.read_text(errors="replace").splitlines():
        rec = safe_json(line)
        if not rec or "stage" not in rec or "id" not in rec:
            continue
        lst = by_stage.setdefault(rec["stage"], [])
        if rec.get("action") == "delete":
            by_stage[rec["stage"]] = [c for c in lst if c["id"] != rec["id"]]
        else:
            lst.append({"id": rec["id"], "ts": rec.get("ts"),
                        "note": rec.get("note", "")})
    return by_stage


def read_dojo_ideas() -> list:
    """Fold the idea log: add, status change, delete — newest first."""
    ideas: dict[int, dict] = {}
    if DOJO_IDEAS_FILE.is_file():
        for line in DOJO_IDEAS_FILE.read_text(errors="replace").splitlines():
            rec = safe_json(line)
            if not rec or "id" not in rec:
                continue
            action = rec.get("action")
            if action == "idea":
                ideas[rec["id"]] = {"id": rec["id"], "ts": rec.get("ts"),
                                    "title": rec.get("title", ""),
                                    "note": rec.get("note", ""),
                                    "status": "open"}
            elif action == "status" and rec["id"] in ideas:
                ideas[rec["id"]]["status"] = rec.get("status", "open")
            elif action == "delete":
                ideas.pop(rec["id"], None)
    return sorted(ideas.values(), key=lambda r: -r["id"])


def api_dojo() -> dict:
    reg = stage_registry()
    results = stage_results()
    man = manifest_drills()
    comments = read_dojo_comments()
    stages = [{**s,
               "results": results.get(s.get("id")),
               "dataset": man.get("stages", {}).get(s.get("id")),
               "comments": comments.get(s.get("id"), [])}
              for s in reg.get("stages", [])]
    tax = taxonomy_families()
    return {
        "registry_version": reg.get("registry_version"),
        "registry_path": str(STAGES_FILE.relative_to(ROOT)),
        "taxonomy_version": tax.get("taxonomy_version"),
        "families": tax.get("entries", {}),
        "stages": stages,
        "dataset_id": man.get("dataset_id"),
        "ideas": read_dojo_ideas(),
        "idea_statuses": sorted(IDEA_STATUSES),
        "comments_path": str(DOJO_COMMENTS_FILE.relative_to(ROOT)),
        "ideas_path": str(DOJO_IDEAS_FILE.relative_to(ROOT)),
    }


def api_memory_knowledge() -> dict:
    # Deliberately non-recursive, mirroring lc_rag::KnowledgeStore::open, which
    # walks the directory with a flat read_dir and skips anything that is not a
    # top-level *.md. Files in subdirectories are NOT in the RAG, so listing
    # them as if they were would misrepresent what Emil can recall — they are
    # reported separately as unloaded instead. archive/ is exempt: sheets are
    # retired INTO it precisely because subdirectories are unretrievable (see
    # the corpus INDEX.md), and its copies shadow same-named live sheets — a
    # "move them up to include them" nudge there would undo a deliberate cut.
    unloaded = sorted(
        str(p.relative_to(KNOWLEDGE_DIR))
        for p in KNOWLEDGE_DIR.rglob("*.md")
        if p.parent != KNOWLEDGE_DIR
        and p.relative_to(KNOWLEDGE_DIR).parts[0] != "archive"
    )
    docs = []
    for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = p.read_text(errors="replace")
        # KnowledgeStore chunks on markdown headings; count them so the doc list
        # reflects retrievable units, not just files.
        headings = re.findall(r"^#{1,6} +(.+)$", text, re.MULTILINE)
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


def api_memory_memories(npc: str, q: str, limit: int) -> dict:
    path = MEMORIES / f"{npc}.jsonl"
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
                        r"contains at least (\d+) input tokens", re.DOTALL)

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
# stop the systemd user unit named below, and write a small JSON file of camera
# angles into the runtime dir — nothing else. The toggle takes no arguments at
# all (the action is the URL path, matched against two literals). The view
# controls take one, and it is a NAME, not a value: matched against a literal
# set of actions, with every number written to disk computed here from fixed
# stops. No caller-supplied string or number reaches the file, the unit, or a
# command line. The unit itself is what holds the docker reach, and it
# self-terminates via RuntimeMaxSec.
CAM_UNIT = "emil-cam"
CAM_DIR = Path(os.environ.get("CAM_DIR", f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/emil-cam"))


def systemctl(*args: str) -> tuple[int, str]:
    p = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=20)
    return p.returncode, (p.stdout + p.stderr).strip()


def cam_raw_status() -> dict:
    """What livecam.js last wrote. A torn read is treated as no status at all."""
    try:
        st = json.loads((CAM_DIR / "status.json").read_text())
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


def cam_status() -> dict:
    rc, active = systemctl("is-active", CAM_UNIT)
    frame = CAM_DIR / "frame.jpg"
    st = cam_raw_status()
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
        # What the camera is doing, or — while it catches up, or while it is off
        # entirely — what it will do. The dashboard renders the readout from this.
        "view": cam_view_now() if active == "active" else {**CAM_VIEW, "applied": False},
    }


CAM_MAX_S = 900  # keep in step with RuntimeMaxSec in emil-cam.service

# ------------------------------------------------------------- camera view
#
# An orbit around Emil, driven the way a CAD viewcube is: named quick-selects
# plus nudges, never a free-form angle. Azimuth is the compass BEARING of the
# camera relative to him (0 = the cam stands north of him and looks south), so
# the shot holds still while he turns. livecam.js reads control.json and does
# the placement; this side only ever picks from the stops below.
CAM_DIST = [3, 5, 8, 12, 18, 26]  # zoom stops, blocks from his head
CAM_EL = [0, 15, 30, 50, 75, 89]  # elevation stops, degrees above eye level
CAM_COMPASS = {"n": 0.0, "e": 90.0, "s": 180.0, "w": 270.0}
CAM_ACTIONS = set(CAM_COMPASS) | {
    "auto",      # hand the framing back to livecam's line-of-sight search
    "behind",    # one-shot snap to over-the-shoulder, then world-anchored again
    "top",       # straight down
    "orbit_l", "orbit_r",  # 45 degrees around
    "up", "down",          # one elevation stop
    "in", "out",           # one zoom stop
    "xray",      # see-through terrain: a render setting, not a view
    "reset",
}
CAM_VIEW_DEFAULT = {"mode": "auto", "az": 180.0, "el": 30.0, "dist": 8.0, "anchor": "world", "xray": True}
CAM_VIEW = dict(CAM_VIEW_DEFAULT)
CAM_REV = 0
CAM_LOCK = threading.Lock()


def _cam_load_control() -> None:
    """Adopt the view already on disk, so restarting the dashboard doesn't jerk
    a running camera back to the default the moment someone presses a button."""
    global CAM_REV
    try:
        c = json.loads((CAM_DIR / "control.json").read_text())
        CAM_REV = int(c.get("rev", 0))
        CAM_VIEW.update(_cam_sane(c) or {})
    except Exception:
        pass


def _cam_sane(v: object) -> dict | None:
    """Coerce a view dict (from disk, ours or livecam's) into our own vocabulary
    or reject it. Nothing from outside this function is trusted to be a number."""
    if not isinstance(v, dict):
        return None
    try:
        return {
            "mode": "orbit" if v.get("mode") == "orbit" else "auto",
            "az": float(v["az"]) % 360,
            "el": max(-30.0, min(89.0, float(v["el"]))),
            "dist": max(1.5, min(48.0, float(v["dist"]))),
            "anchor": "behind" if v.get("anchor") == "behind" else "world",
            # A dict without the key predates the wallhack; on is its default,
            # in livecam too.
            "xray": bool(v.get("xray", True)),
        }
    except (KeyError, TypeError, ValueError):
        return None


def cam_view_now() -> dict:
    """The view to report and to nudge from.

    livecam echoes the rev it actually placed the camera for. While it is behind
    us — the ~0.3s between the click and the teleport — the truthful answer is
    what we just asked for, not the frame still on screen: reporting the applied
    view there would make the buttons render one click behind, and would make
    two quick clicks both nudge from the same starting angle. `applied` says
    which of the two the caller is looking at, because after a `behind` snap the
    bearing is only real once livecam has resolved it.
    """
    raw = cam_raw_status().get("view")
    if isinstance(raw, dict) and raw.get("rev") == CAM_REV:
        eff = _cam_sane(raw)
        if eff:
            return {**eff, "applied": True}
    return {**CAM_VIEW, "applied": False}


def _cam_step(stops: list[int], cur: float, d: int) -> float:
    """Move one stop from wherever the camera actually is — after a `behind`
    snap it sits between stops, and a nudge should still land on the next one."""
    i = min(range(len(stops)), key=lambda k: abs(stops[k] - cur))
    if stops[i] == cur or (d > 0 and stops[i] < cur) or (d < 0 and stops[i] > cur):
        i += d
    return float(stops[max(0, min(len(stops) - 1, i))])


def cam_apply(action: str) -> dict:
    """Apply one named action and publish the result. Called only with a string
    already matched against CAM_ACTIONS."""
    global CAM_REV
    with CAM_LOCK:
        # Nudge from where the camera actually is, so orbiting on from a
        # `behind` snap continues from the bearing livecam resolved rather than
        # from the placeholder we sent it. That bearing only exists once livecam
        # has placed the shot, so for the one gesture where it matters —
        # "behind", then orbit round from there — wait briefly for it. Every
        # other action either sets the angle outright or moves a stop we already
        # know the value of, so none of them ever wait.
        if CAM_VIEW["anchor"] == "behind" and action in ("orbit_l", "orbit_r"):
            deadline = time.monotonic() + 1.5
            while not cam_view_now()["applied"] and time.monotonic() < deadline:
                time.sleep(0.1)
        eff = cam_view_now()
        v = dict(CAM_VIEW)
        if eff["applied"] and eff["mode"] == "orbit" and v["mode"] == "orbit":
            v |= {k: eff[k] for k in ("az", "el", "dist")}
        # The wallhack is not an orientation and must change none of it — not
        # even a `behind` snap that has been asked for but not yet placed, which
        # dropping the anchor here would silently cancel.
        if not (action == "xray" and not eff["applied"]):
            v["anchor"] = "world"

        if action == "reset":
            v = dict(CAM_VIEW_DEFAULT)
        elif action == "auto":
            v["mode"] = "auto"
        elif action == "xray":
            v["xray"] = not v["xray"]
        else:
            v["mode"] = "orbit"
            if action in CAM_COMPASS:
                v["az"] = CAM_COMPASS[action]
            elif action == "behind":
                v["anchor"] = "behind"  # livecam resolves it from his yaw
            elif action == "top":
                v["el"] = float(CAM_EL[-1])
            elif action == "orbit_l":
                v["az"] = (v["az"] - 45) % 360
            elif action == "orbit_r":
                v["az"] = (v["az"] + 45) % 360
            elif action == "up":
                v["el"] = _cam_step(CAM_EL, v["el"], +1)
            elif action == "down":
                v["el"] = _cam_step(CAM_EL, v["el"], -1)
            elif action == "in":
                v["dist"] = _cam_step(CAM_DIST, v["dist"], -1)
            elif action == "out":
                v["dist"] = _cam_step(CAM_DIST, v["dist"], +1)

        CAM_VIEW.clear()
        CAM_VIEW.update(v)
        CAM_REV += 1
        # Atomic swap: livecam polls this file and must never read half of it.
        # It also survives the camera being off — a view chosen now applies when
        # the camera is next switched on.
        CAM_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CAM_DIR / ".control.tmp.json"
        tmp.write_text(json.dumps({"rev": CAM_REV, **v}))
        tmp.replace(CAM_DIR / "control.json")
        return dict(v)


# ---------------------------------------------------------------- chat
#
# Talking to Emil from the dashboard. Same split as the camera, for the same
# reason: this process cannot reach docker, so it writes the message into a
# file in the runtime dir and asks systemd to start emil-chat, which holds the
# rcon reach and turns it into ordinary in-game chat (see chatctl.py).
#
# The message text is the only free-form thing a client can put anywhere in
# this service. It is never run, never interpolated into a command, and never
# reaches rcon from here — it is sanitized into a single chat line, written as
# a JSON string, and sanitized again on the far side.
CHAT_UNIT = "emil-chat"
CHAT_DIR = Path(os.environ.get("CHAT_DIR", f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/emil-chat"))
CHAT_MAX_LEN = 256  # vanilla's own chat limit
NAME_RE = re.compile(r"^\w{1,16}$")
CHAT_LOCK = threading.Lock()  # two sends at once must not interleave in the outbox


def _operator() -> str:
    """Who the message is from. Not client-settable — a name from the client
    would let the dashboard impersonate any player on the server. It also must
    not be Emil: the bot drops chat from itself (the self-chat loop guard), so
    a message sent under his own name would vanish without a trace."""
    who = os.environ.get("DASH_OPERATOR", "Simon")
    return who if NAME_RE.match(who) and who != NPC else "Simon"


CHAT_FROM = _operator()


def clean_chat(text: str) -> str:
    """One chat line: no control characters, no section-sign formatting codes,
    no whitespace runs, length-capped. Kept in step with chatctl.py."""
    text = "".join(" " if (ord(c) < 0x20 or ord(c) == 0x7F) else c for c in text)
    return " ".join(text.replace("§", "").split())[:CHAT_MAX_LEN]


def api_chat() -> dict:
    """What we have sent and how it went. His side of the conversation is not
    here — it arrives in the transcript as a `chat` action, and the page merges
    the two."""
    sent = []
    try:
        for line in (CHAT_DIR / "sent.jsonl").read_text().splitlines()[-50:]:
            try:
                sent.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    # The same liveness signal api_status reports, taken straight from the
    # episode's mtime rather than by calling it: this endpoint polls alongside
    # /api/status and only needs the one boolean, not a 400-record tail parse.
    ep = live_episode()
    return {
        "from": CHAT_FROM,
        "max_len": CHAT_MAX_LEN,
        "sent": sent,
        # Chat goes to the server, not to the bot process: it is delivered
        # whether or not Emil is running, and if he is not, nobody answers.
        # Say so rather than letting a message look accepted and ignored.
        "npc_running": bool(ep) and (time.time() - ep.stat().st_mtime) < 120,
        "queued": (CHAT_DIR / "outbox.jsonl").exists(),
    }


def chat_send(text: str) -> dict:
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    outbox = CHAT_DIR / "outbox.jsonl"
    line = json.dumps({"ts": time.time(), "from": CHAT_FROM, "text": text}) + "\n"
    with CHAT_LOCK:
        with outbox.open("a") as f:
            f.write(line)
        rc, out = systemctl("start", "--no-block", CHAT_UNIT)
        if rc != 0:
            # Take it back out. The caller is told the send failed and will
            # retype it; leaving it queued means the next successful send
            # delivers both, and Emil hears the same thing twice.
            try:
                body = outbox.read_text()
                if body.endswith(line):
                    outbox.write_text(body[: -len(line)])
            except OSError:
                pass
    return {"ok": rc == 0, "error": None if rc == 0 else (out or "systemctl failed")}


# ---------------------------------------------------------------- clef (decision model)
# Any NPC name: the decision-model runs are test bots (EmilC) as often as Emil,
# so these episodes are found by content (a clef_menu row in the head), not by
# the NPC anchor the rest of the dashboard uses.
CLEF_EP_RE = re.compile(r"^ep-\d+-[A-Za-z0-9_]{1,40}$")
CLEF_FRAME_RE = re.compile(r"^\d{6}(-t\d{2})?$")
CLEF_CHUNK = 600_000


def clef_episodes() -> list[Path]:
    def compute() -> list[Path]:
        out = []
        for p in sorted(EPISODES.glob("ep-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:200]:
            if not CLEF_EP_RE.match(p.stem):
                continue
            try:
                with p.open("rb") as fh:
                    head = fh.read(256 * 1024)
            except OSError:
                continue
            if b'"kind":"clef_menu"' in head or b'"kind":"clef"' in head:
                out.append(p)
        return out
    return cached("clef_episodes", 10, compute)


def resolve_clef_episode(ep_id: str) -> Path | None:
    if not CLEF_EP_RE.match(ep_id):
        return None
    for p in clef_episodes():
        if p.stem == ep_id:
            return p
    return None


def api_clef_episodes() -> dict:
    now = time.time()
    out = []
    for p in clef_episodes():
        st = p.stat()
        out.append({"id": p.stem, "npc": p.stem.split("-", 2)[-1], "mtime": int(st.st_mtime),
                    "bytes": st.st_size, "live": now - st.st_mtime < 60})
    return {"episodes": out}


def _clef_rows(blob: bytes) -> list[dict]:
    """Every row, whatever its kind: the page is also the full debug log."""
    out = []
    for line in blob.decode("utf-8", "replace").splitlines():
        r = safe_json(line)
        if isinstance(r, dict):
            out.append(r)
    return out


def api_clef(path: Path, pos: int | None, before: int | None) -> dict:
    """Follow (pos), first load (neither: the newest chunk), or page back (before)."""
    size = path.stat().st_size
    menu = None
    with path.open("rb") as fh:
        head = fh.read(256 * 1024)
        for line in head.splitlines():
            if b'"kind":"clef_menu"' in line:
                menu = safe_json(line.decode("utf-8", "replace"))
                break
        if pos is not None:
            pos = 0 if pos > size else pos
            fh.seek(pos)
            blob = fh.read()
            cut = blob.rfind(b"\n") + 1
            return {"pos": pos + cut, "records": _clef_rows(blob[:cut]), "menu": menu}
        end = size if before is None else max(0, min(before, size))
        start = max(0, end - CLEF_CHUNK)
        fh.seek(start)
        blob = fh.read(end - start)
        if start > 0:  # drop the partial first line
            nl = blob.find(b"\n") + 1
            start += nl
            blob = blob[nl:]
        cut = blob.rfind(b"\n") + 1
        return {"pos": start + cut if before is None else None, "start": start,
                "records": _clef_rows(blob[:cut]), "menu": menu}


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

    def read_body(self, limit: int) -> str:
        """The request body, or empty. Content-Length is client-supplied and is
        not to be trusted as a number: a non-integer would otherwise raise out
        of do_POST (which, unlike do_GET, has no catch-all), and a negative one
        would become read(-1) — a read to EOF that pins this worker thread for
        as long as the client cares to hold the connection open."""
        try:
            length = max(0, min(int(self.headers.get("Content-Length") or 0), limit))
        except ValueError:
            return ""
        return self.rfile.read(length).decode("utf-8", "replace")

    def do_POST(self):
        """The camera toggle, the camera view, dataset review flags,
        observation-audit ratings, and dojo comments/ideas — the only non-GETs
        on this service.

        Literal paths; no parameter reaches any command line. Bodies are read
        for exactly two of them, and both validate every field against something
        this server already knows (a directory listing, a row count, a fixed set
        of names). The X-Emil-Dash header is a CSRF guard: a cross-origin form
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
            body = safe_json(self.read_body(64 * 1024)) or {}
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

        if u.path in ("/api/obsaudit/rate", "/api/obsaudit/unrate"):
            # Same discipline as dataset flags: every field is checked against
            # something this server already knows. The observation is
            # identified by (episode, row, sha1) and re-read here — the client
            # never supplies observation content — and the sha1 must still
            # match, so a rating cannot silently attach to a row that changed
            # under it. The note is the sole free text: length-capped, stored
            # as a JSON string, never interpreted.
            body = safe_json(self.read_body(16 * 1024)) or {}
            path = resolve_episode(str(body.get("episode", "")))
            if not path or path.suffix == ".gz":
                return self.send_json({"error": "unknown or archived episode"}, 404)
            try:
                i = int(body.get("i"))
            except (TypeError, ValueError):
                return self.send_json({"error": "i must be an integer"}, 400)
            if obs_turn_row(path, i) is None:
                return self.send_json({"error": "not an observation (turn) row"}, 400)
            if str(body.get("sha1", "")) != row_sha1(path, i):
                return self.send_json(
                    {"error": "row changed since it was served — reload and re-rate"}, 409)
            unrating = u.path.endswith("unrate")
            verdict = str(body.get("verdict", ""))
            if not unrating and verdict not in OBS_VERDICTS:
                return self.send_json(
                    {"error": f"verdict must be one of {sorted(OBS_VERDICTS)}"}, 400)
            src = str(body.get("src", "live"))
            if src not in OBS_SOURCES:
                return self.send_json(
                    {"error": f"src must be one of {sorted(OBS_SOURCES)}"}, 400)
            rec = obs_rate(path, i, "" if unrating else verdict,
                           str(body.get("note", "")), src,
                           "unrate" if unrating else "rate")
            return self.send_json({"ok": True, "record": rec, **api_obs_audit()})

        if u.path in ("/api/dojo/comment", "/api/dojo/uncomment"):
            # Same discipline as dataset flags: on create the stage id is
            # validated against the registry this server itself reads, the
            # note is the sole free text (length-capped, stored as a JSON
            # string, never interpreted), and a delete only tombstones a
            # server-issued id (and skips the registry check, so a comment
            # outlives its stage without becoming undeletable).
            body = safe_json(self.read_body(16 * 1024)) or {}
            stage = str(body.get("stage", ""))
            if u.path.endswith("uncomment"):
                # No registry check on delete: a comment on a stage that has
                # since been removed or renamed must stay deletable, and the
                # tombstone only echoes a stage string back into a JSON log —
                # it is never interpreted. Creation below still validates.
                if not stage:
                    return self.send_json({"error": "empty stage"}, 400)
                try:
                    cid = int(body.get("id"))
                except (TypeError, ValueError):
                    return self.send_json({"error": "id must be an integer"}, 400)
                dojo_append(DOJO_COMMENTS_FILE,
                            {"ts": int(time.time()), "action": "delete",
                             "stage": stage[:MAX_TITLE], "id": cid})
            else:
                if stage not in stage_ids():
                    return self.send_json({"error": "unknown stage"}, 404)
                note = str(body.get("note", "")).strip()
                if not note:
                    return self.send_json({"error": "empty comment"}, 400)
                dojo_append(DOJO_COMMENTS_FILE,
                            {"ts": int(time.time()), "action": "comment",
                             "stage": stage, "id": dojo_new_id(),
                             "note": note[:MAX_NOTE]})
            return self.send_json({"ok": True, **api_dojo()})

        if u.path in ("/api/dojo/idea", "/api/dojo/idea/status", "/api/dojo/idea/delete"):
            # Scenario ideas are free-standing (they describe stages that do
            # not exist yet, so there is nothing to validate them against);
            # title and note are length-capped and never interpreted, status
            # comes from a fixed set, and ids are server-issued.
            body = safe_json(self.read_body(16 * 1024)) or {}
            if u.path.endswith("/idea"):
                title = str(body.get("title", "")).strip()
                if not title:
                    return self.send_json({"error": "empty title"}, 400)
                dojo_append(DOJO_IDEAS_FILE,
                            {"ts": int(time.time()), "action": "idea",
                             "id": dojo_new_id(),
                             "title": title[:MAX_TITLE],
                             "note": str(body.get("note", "")).strip()[:MAX_NOTE]})
            else:
                try:
                    iid = int(body.get("id"))
                except (TypeError, ValueError):
                    return self.send_json({"error": "id must be an integer"}, 400)
                if u.path.endswith("delete"):
                    dojo_append(DOJO_IDEAS_FILE,
                                {"ts": int(time.time()), "action": "delete", "id": iid})
                else:
                    status = str(body.get("status", ""))
                    if status not in IDEA_STATUSES:
                        return self.send_json(
                            {"error": f"status must be one of {sorted(IDEA_STATUSES)}"}, 400)
                    dojo_append(DOJO_IDEAS_FILE,
                                {"ts": int(time.time()), "action": "status",
                                 "id": iid, "status": status})
            return self.send_json({"ok": True, **api_dojo()})

        if u.path == "/api/chat/send":
            body = safe_json(self.read_body(8 * 1024)) or {}
            text = clean_chat(str(body.get("text", "")))
            if not text:
                return self.send_json({"error": "empty message"}, 400)
            r = chat_send(text)
            if not r["ok"]:
                return self.send_json({"error": r["error"]}, 500)
            time.sleep(0.5)  # let the oneshot land so the reply carries the outcome
            return self.send_json(api_chat())

        if u.path == "/api/cam/view":
            # The camera call that does carry a parameter. It is a name, not a
            # value: rejected unless it is one of a fixed set of actions, and
            # every number that reaches control.json is computed by cam_apply
            # from CAM_DIST / CAM_EL. Nothing here is interpolated anywhere.
            body = safe_json(self.read_body(1024)) or {}
            action = str(body.get("action", ""))
            if action not in CAM_ACTIONS:
                return self.send_json({"error": f"action must be one of {sorted(CAM_ACTIONS)}"}, 400)
            cam_apply(action)
            return self.send_json(cam_status())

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

    # Parameterless JSON endpoints: path -> the function whose value is the body.
    JSON_GETS = {
        "/api/train": train_files,
        "/api/train/flags": api_flags,
        "/api/obsaudit": api_obs_audit,
        "/api/obsaudit/current": api_obs_current,
        "/api/obsaudit/queue": api_obs_queue,
        "/api/dojo": api_dojo,
        "/api/memory/knowledge": api_memory_knowledge,
        "/api/status": api_status,
        "/api/health": api_health,
        "/api/bench": api_bench,
        "/api/episodes": api_episodes,
        "/api/context": api_context,
        "/api/cam": cam_status,
        "/api/chat": api_chat,
        "/api/clef/episodes": api_clef_episodes,
    }

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        pos = int(q.get("pos", ["0"])[0] or 0)
        try:
            # Pages and assets: a fixed allowlist. Client input is matched
            # against these literals and never joined onto STATIC.
            PAGES = {"/": "index.html", "/index.html": "index.html",
                     "/training": "training.html", "/memory": "memory.html",
                     "/obsaudit": "obsaudit.html", "/dojo": "dojo.html",
                     "/clef": "index.html"}
            ASSETS = {"/app.js", "/style.css", "/training.js", "/memory.js", "/nav.js",
                      "/obsaudit.js", "/dojo.js"}
            if u.path in PAGES:
                return self.send_file(STATIC / PAGES[u.path])
            if u.path in ASSETS:
                return self.send_file(STATIC / u.path.lstrip("/"))
            if u.path in self.JSON_GETS:
                return self.send_json(self.JSON_GETS[u.path]())

            if u.path == "/api/train/rows":
                path = resolve_train(q.get("file", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown file"}, 404)
                needle = q.get("q", [""])[0]
                limit = min(200, int(q.get("limit", ["25"])[0] or 25))
                # eligible=1 pages over the rows a rebuild would still pick up,
                # so offsets and totals describe THAT set — a client-side filter
                # would leave the page counts describing a corpus you can't see.
                rows_all = len(line_offsets(path))
                keep = eligible_indices(path) if q.get("eligible", ["0"])[0] == "1" else None
                all_verdicts = row_verdicts(path)
                total = rows_all if keep is None else len(keep)
                # Only the returned rows' verdicts ride along; the whole list is
                # a quarter-megabyte on a real dataset file.
                def with_verdicts(rows: list) -> dict:
                    return {"verdicts": {str(r["i"]): all_verdicts[r["i"]]
                                         for r in rows if r["i"] < len(all_verdicts)}}
                if needle:
                    rows = search_rows(path, needle, limit,
                                       keep=None if keep is None else set(keep))
                    return self.send_json({"rows": rows, "capped": len(rows) >= limit,
                                           "total": total, "rows_all": rows_all,
                                           "query": needle, **with_verdicts(rows)})
                off = int(q.get("offset", ["0"])[0] or 0)
                page = (read_rows(path, off, limit) if keep is None
                        else rows_at(path, keep[off:off + limit]))
                return self.send_json({"rows": page, "total": total,
                                       "rows_all": rows_all, "offset": off,
                                       **with_verdicts(page)})
            if u.path == "/api/obsaudit/turns":
                path = resolve_episode(q.get("ep", [""])[0])
                if not path or path.suffix == ".gz":
                    return self.send_json({"error": "unknown or archived episode"}, 404)
                return self.send_json({"episode": path.name.split(".jsonl")[0],
                                       "turns": turn_indices(path)})
            if u.path == "/api/obsaudit/row":
                path = resolve_episode(q.get("ep", [""])[0])
                if not path or path.suffix == ".gz":
                    return self.send_json({"error": "unknown or archived episode"}, 404)
                try:
                    i = int(q.get("i", [""])[0])
                except ValueError:
                    return self.send_json({"error": "i must be an integer"}, 400)
                payload = obs_payload(path, i)
                if not payload:
                    return self.send_json({"error": "not an observation (turn) row"}, 404)
                return self.send_json(payload)
            if u.path == "/api/train/stats":
                path = resolve_train(q.get("file", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown file"}, 404)
                return self.send_json(train_stats(path))
            if u.path == "/api/memory/doc":
                path = resolve_knowledge(q.get("name", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown doc"}, 404)
                return self.send_json({"name": path.name, "text": path.read_text(errors="replace")})
            if u.path == "/api/memory/memories":
                return self.send_json(api_memory_memories(
                    NPC, q.get("q", [""])[0], min(500, int(q.get("limit", ["100"])[0] or 100))))
            if u.path == "/api/clef":
                path = resolve_clef_episode(q.get("ep", [""])[0])
                if not path:
                    return self.send_json({"error": "unknown episode"}, 404)
                p_ = q.get("pos", [None])[0]
                b_ = q.get("before", [None])[0]
                return self.send_json({"episode": path.stem, **api_clef(
                    path, int(p_) if p_ not in (None, "") else None,
                    int(b_) if b_ not in (None, "") else None)})
            if u.path == "/api/clef/frame":
                path = resolve_clef_episode(q.get("ep", [""])[0])
                name = q.get("name", [""])[0]
                if not path or not CLEF_FRAME_RE.match(name):
                    return self.send_json({"error": "unknown frame"}, 404)
                frame = path.with_suffix(".frames") / f"{name}.png"
                if not frame.is_file():
                    return self.send_json({"error": "frame not kept"}, 404)
                body = frame.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "max-age=86400, immutable")
                self.end_headers()
                return self.wfile.write(body)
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
    _cam_load_control()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"!! binding {args.host} exposes the dashboard beyond loopback — "
              f"only do this if you know why", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"emil-dash on http://{args.host}:{args.port}  (npc={NPC}, root={ROOT})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
