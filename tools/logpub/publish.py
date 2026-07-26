#!/usr/bin/env python3
"""publish.py — push Emil's live episode transcripts to the website, one way.

The Spark never listens. This exporter reads the episode files that the live
run already writes (data/episodes/ep-<epoch>-<npc>.jsonl, gzipped in place once
cold by scripts/rotate_logs.sh), renders them into static, chunked, gzipped
files under the site's public/ directory, and pushes them with git. Every
network flow is outbound: nothing on this box is reachable from the internet,
and no credential beyond the existing git remote is involved.

Shape on disk (SITE/public/emil-logs-data/):

    index.json              manifest: every episode, newest first
    ep-<epoch>-<npc>/
        meta.json           session record, config, system prompt, chunk list
        c0000.jsonl.gz      records [0, CHUNK)      — immutable once full
        c0001.jsonl.gz      records [CHUNK, 2*CHUNK)
        ...

One episode file = one bot lifetime, so a restart automatically opens a fresh
batch and the previous one is archived by simply never changing again. Chunks
are fixed-size and immutable once full, so git stores each blob exactly once
and the repo grows by roughly the compressed log volume (~13x compression on
real transcripts: ~7 MB of raw jsonl per 4h becomes ~500 KB).

Publication lags the world by --delay-min minutes (default 10): records newer
than the cutoff are held back until the next cycle. Nothing here is live in the
"someone can watch me type" sense, which is the point.

Usage:

    tools/logpub/publish.py                     # one pass, dry (no git push)
    tools/logpub/publish.py --push              # one pass, commit + push
    run/logpub.sh                               # supervised loop (see there)

The site checkout used for pushing is a DEDICATED git worktree pinned to
--branch (default master), created on demand at --worktree. Your normal
fictional-waffle checkout is never touched, so this can run while you work on a
feature branch.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SITE = Path.home() / "repo" / "fictional-waffle"
DEFAULT_WORKTREE = Path.home() / "repo" / ".fictional-waffle-logs"
EPISODE_RE = re.compile(r"^ep-(\d+)-(.+?)\.jsonl(\.gz)?$")

# A source file whose mtime is within this window is treated as still being
# appended to, i.e. the currently-running bot's episode.
LIVE_WINDOW_S = 20 * 60


def log(msg: str) -> None:
    print(f"[logpub] {msg}", flush=True)


def open_episode(path: Path) -> io.TextIOBase:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def gzip_bytes(text: str) -> bytes:
    """Deterministic gzip: no mtime, no filename — same input, same blob."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(text.encode("utf-8"))
    return buf.getvalue()


def write_if_changed(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def redact_players(rec: dict, npc: str) -> dict:
    """Replace other players' names with stable initials. Off by default."""
    text = json.dumps(rec)

    def sub(m: re.Match) -> str:
        name = m.group(0)
        return name if name == npc else f"{name[0]}***"

    # Conservative: only touch <Name> chat prefixes and "player: Name" shapes.
    text = re.sub(r"(?<=<)[A-Za-z0-9_]{3,16}(?=>)", sub, text)
    return json.loads(text)


def load_records(path: Path, cutoff_ts: float, npc: str, do_redact: bool):
    """Return (records, session, last_ts). Records at or before cutoff only.

    Not every record carries a `ts` (turn/recall/session don't), so the last
    seen timestamp is carried forward — the file is append-ordered, so that is
    the correct clock for an untimestamped record.
    """
    records: list[dict] = []
    session: dict | None = None
    last_ts = 0.0
    with open_episode(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A torn final line: the bot is mid-write. Stop here; the next
                # pass picks it up complete.
                break
            ts = rec.get("ts")
            if isinstance(ts, (int, float)):
                last_ts = float(ts)
            if last_ts and last_ts > cutoff_ts:
                break
            if rec.get("kind") == "session":
                session = rec
            if do_redact:
                rec = redact_players(rec, npc)
            records.append(rec)
    return records, session, last_ts


def first_ts(records: list[dict]) -> float:
    for rec in records:
        ts = rec.get("ts")
        if isinstance(ts, (int, float)):
            return float(ts)
    return 0.0


def publish_episode(src: Path, out_root: Path, args) -> dict | None:
    m = EPISODE_RE.match(src.name)
    if not m:
        return None
    epoch, npc = int(m.group(1)), m.group(2)
    ep_id = f"ep-{epoch}-{npc}"

    cutoff = time.time() - args.delay_min * 60
    records, session, last_ts = load_records(src, cutoff, npc, args.redact_players)
    if not records:
        return None

    out_dir = out_root / ep_id
    chunks = []
    changed = 0
    for i in range(0, len(records), args.chunk):
        part = records[i : i + args.chunk]
        name = f"c{i // args.chunk:04d}.jsonl.gz"
        blob = gzip_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in part))
        if write_if_changed(out_dir / name, blob):
            changed += 1
        chunks.append({"name": name, "records": len(part), "bytes": len(blob)})

    # Sweep chunks left over from a shorter previous publish (only reachable if
    # an episode file was truncated or rebuilt).
    for stale in sorted(out_dir.glob("c*.jsonl.gz")):
        if stale.name not in {c["name"] for c in chunks}:
            stale.unlink()
            changed += 1

    live = src.suffix != ".gz" and (time.time() - src.stat().st_mtime) < LIVE_WINDOW_S
    meta = {
        "id": ep_id,
        "npc": npc,
        "started": first_ts(records) or epoch,
        "updated": last_ts,
        "records": len(records),
        "chunk_size": args.chunk,
        "chunks": chunks,
        "live": live,
        "model": (session or {}).get("model"),
        "mc_port": (session or {}).get("mc_port"),
        "sandboxed": (session or {}).get("sandboxed"),
        "config": (session or {}).get("config"),
        "system_prompt": (session or {}).get("system_prompt"),
        "redacted": args.redact_players,
    }
    if write_if_changed(out_dir / "meta.json", json.dumps(meta, indent=1).encode()):
        changed += 1

    summary = {k: meta[k] for k in ("id", "npc", "started", "updated", "records", "live", "model")}
    summary["chunks"] = len(chunks)
    summary["bytes"] = sum(c["bytes"] for c in chunks)
    summary["_changed"] = changed
    return summary


def git(worktree: Path, *cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(worktree), *cmd],
        check=check,
        capture_output=True,
        text=True,
    )


def ensure_worktree(site: Path, worktree: Path, branch: str) -> None:
    """A dedicated checkout of <branch> so the user's own tree is never touched."""
    if not (worktree / ".git").exists():
        log(f"creating publish worktree {worktree} on {branch}")
        subprocess.run(
            ["git", "-C", str(site), "worktree", "add", "--force", str(worktree), branch],
            check=True,
        )
    git(worktree, "fetch", "origin", branch)
    # The publish worktree holds no work of its own: hard-reset onto the remote
    # so a push can never conflict with anything the user did on the branch.
    git(worktree, "checkout", branch)
    git(worktree, "reset", "--hard", f"origin/{branch}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=ROOT / "data" / "episodes")
    ap.add_argument("--npc", default=os.environ.get("MC_USERNAME", "Emil"))
    ap.add_argument("--site", type=Path, default=Path(os.environ.get("EMIL_SITE_REPO", DEFAULT_SITE)))
    ap.add_argument("--worktree", type=Path, default=Path(os.environ.get("EMIL_SITE_WORKTREE", DEFAULT_WORKTREE)))
    ap.add_argument("--branch", default=os.environ.get("EMIL_SITE_BRANCH", "master"))
    ap.add_argument("--subdir", default="public/emil-logs-data")
    ap.add_argument("--delay-min", type=float, default=float(os.environ.get("EMIL_LOG_DELAY_MIN", 10)),
                    help="hold back records newer than this many minutes (default 10)")
    ap.add_argument("--chunk", type=int, default=2000, help="records per immutable chunk file")
    ap.add_argument("--keep", type=int, default=int(os.environ.get("EMIL_LOG_KEEP", 0)),
                    help="publish only the N newest episodes (0 = all; already-published "
                         "older ones are removed from the site, not from data/episodes)")
    ap.add_argument("--redact-players", action="store_true",
                    help="mask other players' names in chat lines")
    ap.add_argument("--push", action="store_true", help="commit and push to the site repo")
    ap.add_argument("--out", type=Path, default=None,
                    help="write to this directory instead of the git worktree (implies no push)")
    args = ap.parse_args()

    if args.out is not None:
        out_root = args.out
    elif args.push:
        ensure_worktree(args.site, args.worktree, args.branch)
        out_root = args.worktree / args.subdir
    else:
        # A dry pass must never write into a git checkout — render to a local
        # scratch dir so you can eyeball the output before wiring up --push.
        out_root = ROOT / "run" / "logpub-out"
    out_root.mkdir(parents=True, exist_ok=True)

    sources = sorted(
        (p for p in args.episodes.glob(f"ep-*-{args.npc}.jsonl*") if EPISODE_RE.match(p.name)),
        key=lambda p: int(EPISODE_RE.match(p.name).group(1)),
        reverse=True,
    )
    if args.keep > 0:
        keep_set = set(sources[: args.keep])
        for stale in sources[args.keep :]:
            ep_id = stale.name.split(".jsonl")[0]
            old = out_root / ep_id
            if old.exists():
                log(f"pruning published episode {ep_id} (--keep {args.keep})")
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()
        sources = [p for p in sources if p in keep_set]

    episodes = []
    changed = 0
    for src in sources:
        summary = publish_episode(src, out_root, args)
        if summary:
            changed += summary.pop("_changed")
            episodes.append(summary)

    index = {
        "generated": int(time.time()),
        "npc": args.npc,
        "delay_minutes": args.delay_min,
        "episodes": sorted(episodes, key=lambda e: e["started"], reverse=True),
    }
    if write_if_changed(out_root / "index.json", json.dumps(index, indent=1).encode()):
        changed += 1

    total = sum(e["records"] for e in episodes)
    log(f"{len(episodes)} episodes, {total} records, {changed} files changed -> {out_root}")

    if args.push and args.out is None:
        rel = args.subdir
        git(args.worktree, "add", "-A", rel)
        staged = git(args.worktree, "diff", "--cached", "--quiet", check=False)
        if staged.returncode == 0:
            log("nothing to push")
            return 0
        newest = episodes[0]["id"] if episodes else "?"
        msg = f"emil logs: {newest} @ {total} records ({len(episodes)} episodes)"
        git(args.worktree, "commit", "-m", msg)
        push = git(args.worktree, "push", "origin", f"HEAD:{args.branch}", check=False)
        if push.returncode != 0:
            log(f"push failed: {push.stderr.strip()}")
            return 1
        log(f"pushed: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
