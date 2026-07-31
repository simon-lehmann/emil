#!/usr/bin/env python3
"""audit_obs.py — the machine half of the P1 facts audit (eval/OBS_V2_MEMO.md).

Reads episodes in bulk and applies falsifiable transition checks to every
consecutive pair of turn observations: does the observation update honestly,
given what the body reported doing in between? A human should adjudicate
FINDINGS, not read fifty walls of rendered terrain — this produces the
findings; the dash /obsaudit queue shows them one at a time for a
confirm/reject click that lands in data/review/obs_audit.jsonl.

    ./eval/audit_obs.py data/episodes/ep-1785510820-Emil.jsonl
    ./eval/audit_obs.py --glob 'eval/results/sweep-20260731-1*-t1/s*/episodes/*.jsonl'
    ./eval/audit_obs.py --write ...     # rewrite data/review/obs_findings.jsonl

Checks are CONSERVATIVE: each fires only on evidence readable from the rows
themselves, and where a result's content cannot be parsed the check stays
silent — a fabricated warning would poison the queue with noise, which is
the exact failure mode this replaces. Every finding carries the evidence
rows verbatim (compacted) so the human never has to open the transcript.

Findings are keyed like ratings — (episode, i) of the CURRENT turn row — so
a confirmed finding becomes a defect rating of that observation via the
existing /api/obsaudit/rate path.
"""
from __future__ import annotations

import argparse
import glob as globlib
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
FINDINGS_FILE = ROOT / "data" / "review" / "obs_findings.jsonl"

# result/action rows between two turns, compacted for evidence display
MAX_EVIDENCE = 12
MAX_CONTENT = 240


def read_rows(path: pathlib.Path) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def parse_json(s):
    if not isinstance(s, str):
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def compact(row: dict) -> dict:
    out = {"kind": row.get("kind")}
    for k in ("name", "arguments", "content", "event", "detail"):
        if k in row:
            v = row[k]
            v = v if isinstance(v, str) else json.dumps(v)
            out[k] = v[:MAX_CONTENT]
    return out


def inv_counts(obs: dict) -> dict[str, int]:
    """you.inventory as {item: count}, durability stripped — the same
    normalization the dash diff uses, so the two never disagree."""
    inv = (obs.get("you") or {}).get("inventory")
    counts: dict[str, int] = {}
    if not isinstance(inv, list):
        return counts
    for entry in inv:
        if not isinstance(entry, str):
            continue
        entry = re.sub(r"\s*\[dur[^\]]*\]", "", entry)
        m = re.match(r"^(.*?)\s*x(\d+)$", entry)
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + int(m.group(2))
        else:
            counts[entry] = counts.get(entry, 0) + 1
    return counts


def pos_of(obs: dict):
    p = (obs.get("you") or {}).get("pos")
    if isinstance(p, list) and len(p) == 3 and all(isinstance(v, (int, float)) for v in p):
        return tuple(p)
    return None


def entity_names(obs: dict) -> set[str]:
    """Every display name the obs offers as an addressable-looking string —
    the boats-unaddressable trap surface. `vehicles` is where the boats
    actually render (found by this auditor's own first false-negative)."""
    names: set[str] = set()
    for key in ("objects", "hostile_mobs", "animals", "players_nearby", "items",
                "objects_more", "vehicles"):
        v = obs.get(key)
        if isinstance(v, list):
            for e in v:
                if isinstance(e, str):
                    names.add(e)
    return names


def paired_results(between: list[dict]):
    """(action_args, result_content, result_row) triples, pairing each result
    with the nearest PRECEDING action of the same tool name — the first
    version paired every result with the LAST same-named action in the span,
    which mis-attributed targets whenever a tool ran twice in one gap."""
    last_action: dict[str, dict] = {}
    for r in between:
        if r.get("kind") == "action":
            raw = r.get("arguments")
            args = raw if isinstance(raw, dict) else parse_json(raw)
            last_action[r.get("name")] = args or {}
        elif r.get("kind") == "result":
            c = parse_json(r.get("content"))
            if isinstance(c, dict):
                yield last_action.get(r.get("name")) or {}, c, r


# ------------------------------------------------------------------ checks
# Each check(prev_obs, between, cur_obs) -> list of (check_id, claim) —
# `between` is the raw rows recorded after prev turn and before cur turn.


def check_got_vs_inventory(prev, between, cur):
    got = 0
    evidence_ok = False
    for r in between:
        if r.get("kind") != "result":
            continue
        c = parse_json(r.get("content"))
        if not isinstance(c, dict):
            continue
        if c.get("ok") is True and isinstance(c.get("got"), int):
            got += c["got"]
            evidence_ok = True
    if not evidence_ok or got < 3:
        return []
    pi, ci = inv_counts(prev), inv_counts(cur)
    if pi and pi == ci:
        return [("got_but_inventory_frozen",
                 f"results reported {got} item(s) collected between these turns, "
                 f"but you.inventory is identical")]
    return []


def check_frozen_obs(prev_raw, between, cur_raw):
    oks = sum(1 for r in between
              if r.get("kind") == "result"
              and isinstance(parse_json(r.get("content")), dict)
              and parse_json(r.get("content")).get("ok") is True
              and "turn ended" not in str(r.get("content")))
    if oks >= 2 and prev_raw == cur_raw:
        return [("frozen_observation",
                 f"{oks} ok:true results between these turns, yet the rendered "
                 f"observation is byte-identical to the previous one")]
    return []


COORD_RX = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$")
WALKING_RX = re.compile(r"already walking to \((-?\d+), (-?\d+), (-?\d+)\)")


def check_arrived_but_elsewhere(prev, between, cur):
    """'arrived' is a completion claim and only counts when it is checkable:
    a coordinate target, compared against where the NEXT observation says he
    stands. Queued/'already walking' acks honestly say nothing happened yet
    and are excluded — v1 of this check counted them and produced 77 false
    positives in one run."""
    cp = pos_of(cur)
    if cp is None:
        return []
    out = []
    for args, c, r in paired_results(between):
        if r.get("name") not in ("goto", "follow") or c.get("ok") is not True:
            continue
        if "arrived" not in str(c.get("note", "")):
            continue
        m = COORD_RX.match(str(args.get("target", "")))
        if not m:
            continue  # entity/#N target — no ground truth to compare, stay silent
        tx, ty, tz = (int(g) for g in m.groups())
        dist = max(abs(cp[0] - tx), abs(cp[1] - ty), abs(cp[2] - tz))
        if dist > 2.5:
            out.append(("arrived_but_elsewhere",
                        f"goto said 'arrived' at ({tx},{ty},{tz}) but the next "
                        f"observation stands {dist:.0f} blocks away at {cp}"))
    return out


def stuck_walking_runs(turns, rows):
    """Episode-level check: N consecutive turn-gaps all reporting 'already
    walking to (X,Y,Z)' toward the SAME target while you.pos never moves is a
    body stall rendered as endless progress — the observation isn't lying
    turn-by-turn (each ack is honest), but the SEQUENCE misleads: nothing in
    it says 'you have not moved in five minutes'. Finding lands on the run's
    last turn."""
    findings = []
    run_target, run_len, run_start_pos = None, 0, None
    for (pi, prow), (ci, crow) in zip(turns, turns[1:]):
        between = rows[pi + 1:ci]
        prev, cur = parse_json(prow["obs"]), parse_json(crow["obs"])
        if not (isinstance(prev, dict) and isinstance(cur, dict)):
            continue
        targets = {m.group(0) for r in between if r.get("kind") == "result"
                   for m in [WALKING_RX.search(str(r.get("content", "")))] if m}
        pp, cp = pos_of(prev), pos_of(cur)
        frozen = pp is not None and pp == cp
        if len(targets) == 1 and frozen:
            t = next(iter(targets))
            if t == run_target:
                run_len += 1
            else:
                run_target, run_len, run_start_pos = t, 1, pp
            if run_len == 3:  # fire once per run, at the third repeat
                findings.append((ci, "stuck_walking",
                                 f"3+ consecutive turns report '{t}' while "
                                 f"you.pos stays {run_start_pos} — a stall the "
                                 f"observation never surfaces as one"))
        else:
            run_target, run_len, run_start_pos = None, 0, None
    return findings


def check_craftable_lied(prev, between, cur):
    craftable = prev.get("craftable_now")
    if not isinstance(craftable, list):
        return []
    plain = {c for c in craftable if isinstance(c, str) and "(" not in c}
    out = []
    for r in between:
        if r.get("kind") != "result" or r.get("name") != "craft":
            continue
        c = parse_json(r.get("content"))
        if not isinstance(c, dict) or c.get("ok") is not False:
            continue
        item = c.get("item") or ""
        # "X (needs a crafting table nearby)" bouncing missing_station is
        # CONSISTENT — only an unqualified claim that then bounces on
        # materials is a lie.
        if any(isinstance(p, str) and p.split(" (")[0] == item for p in plain) \
                and c.get("cause") != "missing_station" and ("need" in c or "cause" in c):
            out.append(("craftable_now_lied",
                        f"craftable_now listed {item!r} without qualification, "
                        f"but craft bounced: {json.dumps(c)[:160]}"))
    return out


def check_unaddressable_name(prev, between, cur):
    names = entity_names(prev)
    if not names:
        return []
    out = []
    for args, c, r in paired_results(between):
        if c.get("cause") != "no_target":
            continue
        tgt = args.get("target")
        if isinstance(tgt, str) and any(tgt == n or (len(tgt) > 3 and tgt in n)
                                        for n in names):
            out.append(("obs_name_unaddressable",
                        f"the observation offered {tgt!r} in an entity list, but "
                        f"targeting it bounced no_target — a display string the "
                        f"harness itself refuses (boats-unaddressable family)"))
    return out


CHECKS_PARSED = (check_got_vs_inventory, check_arrived_but_elsewhere,
                 check_craftable_lied, check_unaddressable_name)


def audit_episode(path: pathlib.Path) -> list[dict]:
    rows = read_rows(path)
    turns = [(i, r) for i, r in enumerate(rows)
             if r.get("kind") == "turn" and isinstance(r.get("obs"), str)]
    findings = []
    ep = path.name.split(".jsonl")[0]
    for ci, check_id, claim in stuck_walking_runs(turns, rows):
        crow = rows[ci]
        findings.append({
            "episode": ep, "i": ci, "i_prev": None,
            "ts": crow.get("ts"), "check": check_id, "claim": claim,
            "evidence": [], "file": str(path),
        })
    for (pi, prow), (ci, crow) in zip(turns, turns[1:]):
        between = [r for r in rows[pi + 1:ci]
                   if r.get("kind") in ("action", "result", "event")]
        prev, cur = parse_json(prow["obs"]), parse_json(crow["obs"])
        hits = list(check_frozen_obs(prow["obs"], between, crow["obs"]))
        if isinstance(prev, dict) and isinstance(cur, dict):
            for check in CHECKS_PARSED:
                hits.extend(check(prev, between, cur))
        for check_id, claim in hits:
            findings.append({
                "episode": ep, "i": ci, "i_prev": pi,
                "ts": crow.get("ts"), "check": check_id, "claim": claim,
                "evidence": [compact(r) for r in between][:MAX_EVIDENCE],
                "file": str(path),
            })
    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="episode .jsonl files")
    ap.add_argument("--glob", action="append", default=[],
                    help="glob(s) of episode files (repeatable)")
    ap.add_argument("--write", action="store_true",
                    help=f"rewrite {FINDINGS_FILE.relative_to(ROOT)} (full regeneration, "
                         "not append — findings are derived data)")
    args = ap.parse_args()

    paths = [pathlib.Path(p) for p in args.paths]
    for g in args.glob:
        paths.extend(pathlib.Path(p) for p in sorted(globlib.glob(g)))
    paths = [p for p in paths if p.is_file() and p.suffix != ".gz"]
    if not paths:
        ap.error("no episode files")

    findings = []
    for p in paths:
        findings.extend(audit_episode(p))

    by_check: dict[str, int] = {}
    for f in findings:
        by_check[f["check"]] = by_check.get(f["check"], 0) + 1
    print(f"audited {len(paths)} episode(s): {len(findings)} finding(s)  "
          + "  ".join(f"{k}:{n}" for k, n in sorted(by_check.items())))
    for f in findings[:30]:
        print(f"  {f['episode']}:{f['i']}  [{f['check']}]  {f['claim'][:140]}")

    if args.write:
        FINDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with FINDINGS_FILE.open("w") as fh:
            fh.write(json.dumps({"generated_at": int(time.time()),
                                 "sources": [str(p) for p in paths],
                                 "n": len(findings)}) + "\n")
            for f in findings:
                fh.write(json.dumps(f) + "\n")
        print(f"wrote {FINDINGS_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
