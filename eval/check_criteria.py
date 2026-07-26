#!/usr/bin/env python3
"""Verify every scoreboard criterion in bench_scenarios.json against the server.

A criterion the server rejects does not fail loudly at bench time — the
objective is simply never created and the milestone reads 0 for the rest of
the suite's life, which looks exactly like an agent that never got there. The
same goes for a criterion that is spelled validly but for a block that does
not drop what we assume. This checker closes the first hole: it registers each
criterion on the disposable training server, records whether it was accepted,
and removes it again.

Run it after every edit to the scenario file, and after any server upgrade —
criterion names track the game version, so a Minecraft update can retire one
without any change on our side.

    ./eval/check_criteria.py                 # checks the default scenario file
    ./eval/check_criteria.py --json          # machine-readable, for CI

Exit code is non-zero if any criterion is rejected.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

CONTAINER = "mc-training"
PROBE = "bench_probe"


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

    results = []
    for crit, refs in sorted(used.items()):
        if crit.startswith("<undefined"):
            results.append({"criterion": crit, "ok": False,
                            "detail": "referenced but not defined", "refs": refs})
            continue
        rcon(f"scoreboard objectives remove {PROBE}")
        out = rcon(f"scoreboard objectives add {PROBE} {crit}").strip()
        ok = "Created new objective" in out
        rcon(f"scoreboard objectives remove {PROBE}")
        results.append({"criterion": crit, "ok": ok,
                        "detail": "" if ok else out.splitlines()[0][:120],
                        "refs": refs})

    bad = [r for r in results if not r["ok"]]

    if args.json:
        print(json.dumps({"checked": len(results), "bad": len(bad),
                          "results": results}, indent=2))
    else:
        print(f"checked {len(results)} criteria from {args.scenarios}")
        for r in bad:
            print(f"  REJECTED {r['criterion']}\n"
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
        print("all criteria accepted by the server" if not bad
              else f"{len(bad)} criteria REJECTED")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
