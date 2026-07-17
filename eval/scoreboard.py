#!/usr/bin/env python3
"""Score one eval run of the emil NPC.

Reads three sources for a single run and emits a machine scoreboard.json plus a
compact human scoreboard.md:

  1. the episode log (data/episodes/ep-<epoch>-<Name>.jsonl) — turns, tool calls,
     tool errors, damage events, respawns, agent notices, and token usage if the
     log ever carries it (it does not today; handled gracefully when absent);
  2. the world player-data (advancements + stats) — advancements earned during
     the run window and cumulative combat/movement stats. With a FRESH world the
     stats file reflects only this run, so its counters are run totals;
  3. the agent session file — final size / line count (growth vs a baseline the
     runner snapshots before launch, if provided).

Player data lives under the offline (cracked) UUID, derived exactly as
server/migrate-offline.py does. stdlib only.

Usage:
  scoreboard.py --run-dir eval/results/<id> --world-dir server/data/world \
      --player Emil --start-epoch 1700000000 --end-epoch 1700001800 \
      [--episode-dir data/episodes] [--episode <path>] \
      [--session-dir data/sessions] [--session-baseline-bytes N]
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path


# ---- offline UUID (identical to server/migrate-offline.py) -------------------
def offline_uuid(name: str) -> str:
    h = bytearray(hashlib.md5(("OfflinePlayer:" + name).encode("utf-8")).digest())
    h[6] = (h[6] & 0x0F) | 0x30  # version 3
    h[8] = (h[8] & 0x3F) | 0x80  # RFC-4122 variant
    return str(uuid.UUID(bytes=bytes(h)))


# ---- helpers -----------------------------------------------------------------
def parse_adv_ts(s: str) -> int | None:
    """Advancement criteria timestamps look like '2026-07-16 19:34:37 +0000'.
    Return epoch seconds, or None if unparseable."""
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M:%S"):
        try:
            d = dt.datetime.strptime(s, fmt)
            if d.tzinfo is None:
                d = d.replace(tzinfo=dt.timezone.utc)
            return int(d.timestamp())
        except ValueError:
            continue
    return None


def find_one(base: Path, rels: list[str]) -> Path | None:
    for rel in rels:
        p = base / rel
        if p.exists():
            return p
    return None


def iso(epoch: int | None) -> str | None:
    if epoch is None:
        return None
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


# ---- episode parsing ---------------------------------------------------------
def load_episode(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def normalize_rows(rows: list[dict]) -> list[dict]:
    """Two on-disk episode shapes exist. The current bot (episode.rs) writes one
    line per event: session / turn / action / result / text / event. An older
    shape packed a whole turn into a single 'step' line (obs + action + result +
    is_error + text). Flatten both to a common list of typed records."""
    out = []
    for o in rows:
        kind = o.get("kind")
        if kind == "step":
            ts = o.get("ts", 0)
            out.append({"t": "turn", "ts": ts, "obs": o.get("obs", "")})
            act = o.get("action")
            if act:
                name = act if isinstance(act, str) else act.get("name", "?")
                out.append({"t": "action", "ts": ts, "name": name})
                out.append(
                    {
                        "t": "result",
                        "ts": ts,
                        "name": name,
                        "is_error": bool(o.get("is_error", False)),
                        "content": o.get("result", ""),
                    }
                )
            if o.get("text"):
                out.append({"t": "text", "ts": ts, "text": o["text"]})
        elif kind in ("turn", "action", "result", "text", "event", "session"):
            r = {"t": kind, "ts": o.get("ts", 0)}
            r.update({k: v for k, v in o.items() if k not in ("kind", "ts")})
            out.append(r)
    return out


def scan_episode(path: Path | None, start: int, end: int) -> dict:
    ep: dict = {
        "episode_file": str(path) if path else None,
        "turns": 0,
        "tool_calls_total": 0,
        "tool_calls_by_name": {},
        "tool_errors_total": 0,
        "tool_errors_by_name": {},
        "damage_events": 0,
        "respawns": 0,
        "agent_notices": 0,
        "model_errors": 0,
        "usage": None,  # populated only if a log ever carries token usage
    }
    if not path or not path.exists():
        return ep
    rows = normalize_rows(load_episode(path))
    spawn_seen = 0
    usage_totals: dict[str, int] = {}
    spawn_ts: list[int] = []
    for r in rows:
        t = r["t"]
        if t == "turn":
            ep["turns"] += 1
            obs = r.get("obs", "")
            # obs is a JSON string; fall back to substring scan if it won't parse
            events = []
            try:
                events = json.loads(obs).get("events", []) if obs else []
            except (json.JSONDecodeError, AttributeError):
                events = []
            joined = " ".join(events) if events else obs
            if "you took damage" in joined:
                ep["damage_events"] += 1
            if "you spawned into the world" in joined:
                spawn_seen += 1
                spawn_ts.append(r.get("ts", 0))
        elif t == "action":
            ep["tool_calls_total"] += 1
            n = r.get("name", "?")
            ep["tool_calls_by_name"][n] = ep["tool_calls_by_name"].get(n, 0) + 1
        elif t == "result":
            if r.get("is_error"):
                ep["tool_errors_total"] += 1
                n = r.get("name", "?")
                ep["tool_errors_by_name"][n] = ep["tool_errors_by_name"].get(n, 0) + 1
        elif t == "event":
            if r.get("event") == "notice":
                ep["agent_notices"] += 1
            elif r.get("event") == "model_error":
                ep["model_errors"] += 1
        # token usage: not emitted today, but harvest it if a future log adds it
        u = r.get("usage")
        if isinstance(u, dict):
            for k, v in u.items():
                if isinstance(v, (int, float)):
                    usage_totals[k] = usage_totals.get(k, 0) + int(v)
    # first spawn is the join, not a death; extra spawns are respawns (deaths)
    ep["respawns"] = max(0, spawn_seen - 1)
    ep["spawn_ts"] = spawn_ts
    if usage_totals:
        ep["usage"] = usage_totals
    return ep


def longest_survival(spawn_ts: list[int], start: int, end: int) -> int:
    """Longest uninterrupted stretch (seconds) between run start, each respawn,
    and run end. spawn_ts includes the initial join; treat every spawn after the
    first as a death boundary."""
    boundaries = [start]
    for ts in sorted(spawn_ts):
        if ts and start <= ts <= end:
            boundaries.append(ts)
    boundaries.append(end)
    boundaries = sorted(set(boundaries))
    longest = 0
    for a, b in zip(boundaries, boundaries[1:]):
        longest = max(longest, b - a)
    return longest


# ---- advancements ------------------------------------------------------------
def scan_advancements(world: Path, uid: str, start: int, end: int) -> dict:
    adv_file = find_one(world, [f"advancements/{uid}.json", f"players/advancements/{uid}.json"])
    result: dict = {
        "advancements_file": str(adv_file) if adv_file else None,
        "earned_during_run": [],  # real advancements completed in the window
        "recipes_during_run": [],  # minecraft:recipes/* unlocked in the window
        "earned_total_done": 0,  # real advancements marked done (whole file)
        "recipes_total_done": 0,
    }
    if not adv_file:
        return result
    try:
        data = json.loads(adv_file.read_text())
    except (json.JSONDecodeError, OSError):
        return result
    for key, val in data.items():
        if key == "DataVersion" or not isinstance(val, dict):
            continue
        is_recipe = key.startswith("minecraft:recipes/")
        done = bool(val.get("done"))
        crit = val.get("criteria", {}) or {}
        stamps = [parse_adv_ts(v) for v in crit.values() if isinstance(v, str)]
        stamps = [s for s in stamps if s is not None]
        latest = max(stamps) if stamps else None
        if done:
            if is_recipe:
                result["recipes_total_done"] += 1
            else:
                result["earned_total_done"] += 1
        in_window = latest is not None and start <= latest <= end
        if done and in_window:
            entry = {"key": key, "at": iso(latest), "at_epoch": latest}
            if is_recipe:
                result["recipes_during_run"].append(entry)
            else:
                result["earned_during_run"].append(entry)
    result["earned_during_run"].sort(key=lambda e: e["at_epoch"])
    result["recipes_during_run"].sort(key=lambda e: e["at_epoch"])
    return result


# ---- stats -------------------------------------------------------------------
def scan_stats(world: Path, uid: str) -> dict:
    stats_file = find_one(world, [f"stats/{uid}.json", f"players/stats/{uid}.json"])
    out: dict = {"stats_file": str(stats_file) if stats_file else None, "custom": {}}
    if not stats_file:
        return out
    try:
        data = json.loads(stats_file.read_text())
    except (json.JSONDecodeError, OSError):
        return out
    custom = (data.get("stats", {}) or {}).get("minecraft:custom", {}) or {}
    # keep the run-relevant counters; with a fresh world these are run totals
    keys = [
        "minecraft:deaths",
        "minecraft:player_kills",
        "minecraft:mob_kills",
        "minecraft:damage_dealt",
        "minecraft:damage_taken",
        "minecraft:play_time",
        "minecraft:walk_one_cm",
        "minecraft:sprint_one_cm",
        "minecraft:jump",
        "minecraft:time_since_death",
    ]
    for k in keys:
        if k in custom:
            out["custom"][k] = custom[k]
    out["deaths"] = custom.get("minecraft:deaths", 0)
    return out


# ---- markdown ----------------------------------------------------------------
def render_md(sb: dict) -> str:
    L = []
    m = sb["meta"]
    L.append(f"# Eval scoreboard — {m['run_id']}")
    L.append("")
    L.append(f"- player: **{m['player']}**  (offline uuid `{m['offline_uuid']}`)")
    L.append(f"- window: {m['start_iso']} → {m['end_iso']}  ({m['duration_minutes']} min)")
    if sb["episode"] == "MISSING":
        L.append("- episode: **MISSING** — no episode file found; episode-derived counts unavailable")
    else:
        L.append(f"- episode: `{sb['episode']['episode_file']}`")
    L.append("")

    adv = sb["advancements"]
    L.append("## Advancements earned during run")
    if adv["earned_during_run"]:
        for e in adv["earned_during_run"]:
            L.append(f"- `{e['key']}` — {e['at']}")
    else:
        L.append("- (none)")
    L.append("")
    L.append(
        f"_recipes unlocked during run: {len(adv['recipes_during_run'])} "
        f"(real advancements done in file: {adv['earned_total_done']}, "
        f"recipes done: {adv['recipes_total_done']})_"
    )
    L.append("")

    ep = sb["episode"]
    st = sb["stats"]
    ep_missing = ep == "MISSING"

    def E(key: str):
        # episode-derived value, or "MISSING" when the episode file was absent
        return "MISSING" if ep_missing else ep[key]

    L.append("## Counts")
    L.append("")
    L.append("| metric | value |")
    L.append("| --- | --- |")
    L.append(f"| turns | {E('turns')} |")
    L.append(f"| tool calls | {E('tool_calls_total')} |")
    L.append(f"| tool errors | {E('tool_errors_total')} |")
    L.append(f"| damage events (episode) | {E('damage_events')} |")
    L.append(f"| respawns (episode) | {E('respawns')} |")
    L.append(f"| deaths (stats) | {st.get('deaths', 0)} |")
    L.append(f"| player kills (stats) | {st['custom'].get('minecraft:player_kills', 0)} |")
    L.append(f"| damage dealt (stats) | {st['custom'].get('minecraft:damage_dealt', 0)} |")
    L.append(f"| damage taken (stats) | {st['custom'].get('minecraft:damage_taken', 0)} |")
    L.append(f"| agent notices | {E('agent_notices')} |")
    L.append(f"| model errors | {E('model_errors')} |")
    survival = "MISSING" if ep_missing else sb["derived"]["longest_survival_s"]
    L.append(f"| longest survival stretch (s) | {survival} |")
    L.append(f"| session file growth (bytes) | {sb['session']['growth_bytes']} |")
    L.append("")

    L.append("## Tool calls by name")
    if ep_missing:
        L.append("- (episode MISSING)")
    elif ep["tool_calls_by_name"]:
        for n, c in sorted(ep["tool_calls_by_name"].items(), key=lambda x: -x[1]):
            errs = ep["tool_errors_by_name"].get(n, 0)
            suffix = f"  ({errs} err)" if errs else ""
            L.append(f"- {n}: {c}{suffix}")
    else:
        L.append("- (none)")
    L.append("")

    usage = None if ep_missing else ep.get("usage")
    L.append("## Tokens / usage")
    L.append(f"- {usage if usage else 'not recorded by episode log'}")
    L.append("")
    return "\n".join(L)


# ---- main --------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Score one emil eval run.")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--world-dir", required=True, type=Path)
    ap.add_argument("--player", required=True)
    ap.add_argument("--start-epoch", required=True, type=int)
    ap.add_argument("--end-epoch", required=True, type=int)
    ap.add_argument("--episode-dir", type=Path, default=None,
                    help="where ep-*.jsonl live (to auto-find this run's episode)")
    ap.add_argument("--episode", type=Path, default=None,
                    help="explicit episode file (overrides --episode-dir search)")
    ap.add_argument("--session-dir", type=Path, default=None)
    ap.add_argument("--session-baseline-bytes", type=int, default=0)
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    world: Path = args.world_dir
    start, end = args.start_epoch, args.end_epoch
    uid = offline_uuid(args.player)

    # locate the episode for this run. The runner normally passes --episode
    # directly; this window search is only a fallback for manual invocations.
    ep_path = args.episode
    if ep_path is None and args.episode_dir is not None:
        cands = []
        for p in glob.glob(str(args.episode_dir / f"ep-*-{args.player}.jsonl")):
            base = os.path.basename(p)
            try:
                epoch = int(base.split("-")[1])
            except (IndexError, ValueError):
                continue
            # The episode file is named at bot *process* start, which precedes
            # start-epoch (captured only after a possibly-slow cargo build + the
            # server join). Widen the lower bound generously so a slow build can't
            # push it out of range; the newest match within the window wins.
            if start - 3600 <= epoch <= end + 30:
                cands.append((epoch, p))
        if cands:
            ep_path = Path(sorted(cands)[-1][1])
    if ep_path is not None and not ep_path.exists():
        ep_path = None

    if ep_path is None:
        sys.stderr.write(
            "\n" + "=" * 72 + "\n"
            "WARNING: no episode file found for this run.\n"
            f"  player={args.player}  episode-dir={args.episode_dir}\n"
            "  Episode-derived stats (turns, tool calls, damage, respawns,\n"
            "  survival) are UNAVAILABLE and are marked MISSING, not zero.\n"
            + "=" * 72 + "\n\n"
        )
        episode: dict | str = "MISSING"
        spawn_ts: list[int] = []
    else:
        episode = scan_episode(ep_path, start, end)
        spawn_ts = episode.get("spawn_ts", [])

    advancements = scan_advancements(world, uid, start, end)
    stats = scan_stats(world, uid)

    # session file growth
    session_final = 0
    session_lines = 0
    session_file = None
    if args.session_dir is not None:
        sf = args.session_dir / f"{args.player}.jsonl"
        if sf.exists():
            session_file = str(sf)
            session_final = sf.stat().st_size
            with sf.open() as f:
                session_lines = sum(1 for _ in f)
    session = {
        "session_file": session_file,
        "final_bytes": session_final,
        "baseline_bytes": args.session_baseline_bytes,
        "growth_bytes": max(0, session_final - args.session_baseline_bytes),
        "final_lines": session_lines,
    }

    derived = {
        "longest_survival_s": longest_survival(spawn_ts, start, end),
    }

    scoreboard = {
        "meta": {
            "run_id": run_dir.name,
            "player": args.player,
            "offline_uuid": uid,
            "start_epoch": start,
            "end_epoch": end,
            "start_iso": iso(start),
            "end_iso": iso(end),
            "duration_minutes": round((end - start) / 60, 1),
            "world_dir": str(world),
        },
        "advancements": advancements,
        "episode": episode,
        "stats": stats,
        "session": session,
        "derived": derived,
    }

    (run_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2))
    md = render_md(scoreboard)
    (run_dir / "scoreboard.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
