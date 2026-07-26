#!/usr/bin/env python3
"""Verify every scoreboard criterion AND inventory item id in
bench_scenarios.json against the server.

A name the server rejects does not fail loudly at bench time. A rejected
criterion means the objective is simply never created and the milestone reads
0 for the rest of the suite's life; a typo'd inventory item id means the
`clear <player> <item> 0` probe errors on every poll and the milestone reads
0 the same way — both look exactly like an agent that never got there. This
checker closes both holes: it registers each criterion on the disposable
training server (and parses each item id through a `clear` against a player
that is never online), records whether the server accepted the name, and
removes any probe objective again. bench.sh runs it at suite start and
refuses to launch a run that would be blind.

Run it after every edit to the scenario file, and after any server upgrade —
names track the game version, so a Minecraft update can retire one without
any change on our side.

    ./eval/check_criteria.py                 # checks the default scenario file
    ./eval/check_criteria.py --json          # machine-readable, for CI

Exit code is non-zero if any name is rejected.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

CONTAINER = "mc-training"
PROBE = "bench_probe"
# Item probe target. Brigadier parses the ITEM argument before resolving the
# player, so a name that is never online distinguishes the two failures:
# "No player was found" = the item id parsed; anything else names the typo.
PROBE_PLAYER = "bench_probe_item"


def rcon(cmd: str) -> str:
    """One rcon command against the disposable training server.

    Hardcoded to `mc-training` on purpose: this registers and removes
    scoreboard objectives, and nothing in eval/ may ever do that to the live
    server.
    """
    p = subprocess.run(
        ["docker", "exec", CONTAINER, "rcon-cli", cmd],
        capture_output=True, text=True)
    return (p.stdout or "") + (p.stderr or "")


def collect_criteria(spec: dict) -> dict[str, list[str]]:
    """Map every criterion to the places that reference it.

    Reporting the referrers matters more than the list: when a name goes bad
    after a server upgrade, the question is always "which stages just went
    blind", and that answer should not require grepping.
    """
    sets = {k: v for k, v in spec.get("criteria_sets", {}).items()
            if isinstance(v, list)}
    used: dict[str, list[str]] = {}

    def note(crit: str, where: str) -> None:
        used.setdefault(crit, []).append(where)

    for name, crits in sets.items():
        for c in crits:
            note(c, f"criteria_sets.{name}")

    for scen in spec.get("scenarios", []):
        for ms in scen.get("milestones", []):
            where = f"{scen['id']}.{ms['id']}"
            if ms.get("type") != "stat":
                continue
            if "criteria_set" in ms:
                key = ms["criteria_set"]
                if key not in sets:
                    note(f"<undefined criteria_set: {key}>", where)
                else:
                    for c in sets[key]:
                        note(c, where)
            for c in ms.get("criteria", []):
                note(c, where)
    return used


def collect_items(spec: dict) -> dict[str, list[str]]:
    """Map every inventory-milestone item id to the milestones that probe it."""
    used: dict[str, list[str]] = {}
    for scen in spec.get("scenarios", []):
        for ms in scen.get("milestones", []):
            if ms.get("type") == "inventory" and ms.get("item"):
                used.setdefault(ms["item"], []).append(
                    f"{scen['id']}.{ms['id']}")
    return used


def probe_criteria(used: dict[str, list[str]], rcon_fn) -> list[dict]:
    results = []
    for crit, refs in sorted(used.items()):
        if crit.startswith("<undefined"):
            results.append({"criterion": crit, "ok": False,
                            "detail": "referenced but not defined", "refs": refs})
            continue
        rcon_fn(f"scoreboard objectives remove {PROBE}")
        out = rcon_fn(f"scoreboard objectives add {PROBE} {crit}").strip()
        ok = "Created new objective" in out
        rcon_fn(f"scoreboard objectives remove {PROBE}")
        results.append({"criterion": crit, "ok": ok,
                        "detail": "" if ok else out.splitlines()[0][:120],
                        "refs": refs})
    return results


def probe_items(used: dict[str, list[str]], rcon_fn) -> list[dict]:
    """One `clear <never-online-player> <item> 0` per item id.

    The exact same command shape ms_value() polls with at bench time, so what
    passes here is what works there.
    """
    results = []
    for item, refs in sorted(used.items()):
        out = rcon_fn(f"clear {PROBE_PLAYER} {item} 0").strip()
        ok = ("No player was found" in out
              or re.search(r"\b(?:Found|Removed) \d+", out) is not None)
        detail = "" if ok else (out.splitlines()[0][:120] if out else "<no reply>")
        results.append({"item": item, "ok": ok, "detail": detail, "refs": refs})
    return results


def main() -> int:
    here = pathlib.Path(__file__).parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", default=str(here / "bench_scenarios.json"))
    ap.add_argument("--json", action="store_true", help="emit JSON, not a table")
    args = ap.parse_args()

    spec = json.loads(pathlib.Path(args.scenarios).read_text())
    used = collect_criteria(spec)

    # Reachability first. A server that is down, or still coming up after a
    # fresh-world restart, refuses rcon — and every criterion then "fails",
    # which reads as 48 rejections rather than as one unreachable server. That
    # is a far more misleading output than an honest error, so bail loudly.
    probe = rcon("list")
    if ("players online" not in probe) or ("Failed to connect" in probe):
        print(f"[check] cannot reach rcon on '{CONTAINER}' — is it up and past "
              f"world generation?\n        got: {probe.strip()[:200]}", file=sys.stderr)
        return 2

    results = probe_criteria(used, rcon)
    item_results = probe_items(collect_items(spec), rcon)

    bad = [r for r in results if not r["ok"]] \
        + [r for r in item_results if not r["ok"]]

    if args.json:
        print(json.dumps({"checked": len(results) + len(item_results),
                          "bad": len(bad), "results": results,
                          "items": item_results}, indent=2))
    else:
        print(f"checked {len(results)} criteria + {len(item_results)} item ids "
              f"from {args.scenarios}")
        for r in bad:
            name = r.get("criterion") or r.get("item")
            print(f"  REJECTED {name}\n"
                  f"           {r['detail']}\n"
                  f"           used by: {', '.join(sorted(set(r['refs'])))}")
        # Milestones with no criteria at all are the other way to score zero
        # forever, so surface them here rather than in a separate tool.
        for scen in spec.get("scenarios", []):
            for ms in scen.get("milestones", []):
                if ms.get("type") == "stat" and not (
                        ms.get("criteria") or ms.get("criteria_set")):
                    print(f"  EMPTY    {scen['id']}.{ms['id']} — stat milestone "
                          f"with no criteria")
                if ms.get("type") == "inventory" and not ms.get("item"):
                    print(f"  EMPTY    {scen['id']}.{ms['id']} — inventory "
                          f"milestone with no item")
        print("all criteria and item ids accepted by the server" if not bad
              else f"{len(bad)} name(s) REJECTED")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
