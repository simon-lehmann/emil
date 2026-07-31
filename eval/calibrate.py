#!/usr/bin/env python3
"""Turn oracle + floor calibration runs into a verdict, and record `par_s`.

Calibration answers two questions per stage that a model run cannot:

  * **task validity** — can a competent agent finish it inside the timeout?
    Answered by the ORACLE run. If not, the stage is mis-specified and every
    model score on it is noise.
  * **outcome validity** — can the kit alone satisfy it? Answered by the FLOOR
    run (an agent that only ends its turn). A milestone the floor reaches
    measures nothing; a *completion* the floor reaches invalidates the stage.

Produce the two runs first (neither needs a GPU):

    BENCH_SCRIPT_DIR=eval/oracle_scripts ./eval/bench.sh
    BENCH_SCRIPT_DIR=eval/floor_scripts  ./eval/bench.sh

then:

    ./eval/calibrate.py --oracle eval/results/<oracle-run> \\
                        --floor  eval/results/<floor-run>
    ./eval/calibrate.py --oracle ... --floor ... --write-par

`--write-par` records each stage's oracle completion time as `par_s` in the
scenario file, so later model runs read against a known-achievable pace
instead of against the timeout. It refuses to write par for a stage the
oracle did not actually finish — an unproven par is worse than none.

**Never run this while a bench is in flight**: `--write-par` edits
`bench_scenarios.json`, which `bench.sh` re-reads per stage.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


def load_run(path: str) -> dict:
    run = pathlib.Path(path)
    bench = run / "bench.json"
    if not bench.exists():
        raise SystemExit(f"{bench} not found — was the run scored?")
    return json.loads(bench.read_text())


def stages(bench: dict) -> dict[str, dict]:
    return {s["id"]: s for s in bench.get("scenarios", [])}


def main() -> int:
    here = pathlib.Path(__file__).parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle", required=True, help="run dir of the ORACLE calibration")
    ap.add_argument("--floor", help="run dir of the FLOOR calibration")
    ap.add_argument("--scenarios", default=str(here / "bench_scenarios.json"))
    ap.add_argument("--write-par", action="store_true",
                    help="record oracle completion times as par_s (edits the scenario file)")
    args = ap.parse_args()

    oracle = load_run(args.oracle)
    o_st = stages(oracle)
    floor = load_run(args.floor) if args.floor else None
    # Runs stamped with a mode (bench.sh 2026-07-30+) can refuse a swap: a
    # floor run passed as --oracle would write do-nothing times as par. Older
    # runs carry no mode and are trusted as before.
    for run, flag, want in ((oracle, "--oracle", "oracle"), (floor, "--floor", "floor")):
        mode = (run or {}).get("meta", {}).get("mode")
        if mode is not None and mode != want:
            raise SystemExit(
                f"{flag} run is stamped mode:{mode!r} — refusing to treat it "
                f"as the {want.upper()} run")
    if floor is not None and (floor["meta"]["suite_version"]
                              != oracle["meta"]["suite_version"]):
        # Comparing runs across an era cut is not calibration — refuse.
        raise SystemExit(
            f"oracle run is suite v{oracle['meta']['suite_version']} but the "
            f"floor run is v{floor['meta']['suite_version']} — runs from "
            f"different suite versions cannot calibrate one another")
    f_st = stages(floor) if floor else {}

    spec = json.loads(pathlib.Path(args.scenarios).read_text())
    version_mismatch = oracle["meta"]["suite_version"] != spec.get("suite_version")
    if version_mismatch:
        print(f"WARNING: oracle run is suite v{oracle['meta']['suite_version']} but the "
              f"scenario file is v{spec.get('suite_version')} — not comparable.",
              file=sys.stderr)

    verdicts, par_updates = [], {}
    for scen in spec.get("scenarios", []):
        sid = scen["id"]
        o = o_st.get(sid)
        f = f_st.get(sid)
        problems = []

        if o is None:
            problems.append("no oracle result")
        elif not o["pass"]:
            hit = f"{o['milestones_hit']}/{o['milestones_total']}"
            problems.append(
                f"ORACLE FAILED ({hit} milestones, stalled {o['stall_s']}s) — "
                f"stage is mis-specified or the harness cannot do it; "
                f"model scores here are not capability measurements")
        else:
            par_updates[sid] = o["seconds"]

        if f is not None:
            floor_hits = [m["id"] for m in f["milestones"] if m["hit"]]
            if f["pass"]:
                problems.append("FLOOR PASSED — the kit alone satisfies the "
                                "objective; this stage measures nothing")
            elif floor_hits:
                problems.append(f"floor already reaches {', '.join(floor_hits)} — "
                                f"those milestones measure nothing")

        verdicts.append((sid, o, f, problems))

    print(f"scenario file: {args.scenarios}  (suite v{spec.get('suite_version')})")
    print(f"oracle run:    {oracle['meta']['run_id']}")
    if floor is not None:
        print(f"floor run:     {floor['meta']['run_id']}")
    print()
    ok = True
    for sid, o, f, problems in verdicts:
        if problems:
            ok = False
            print(f"  ✗ {sid}")
            for p in problems:
                print(f"      {p}")
        else:
            print(f"  ✓ {sid} — oracle {o['seconds']}s of {o['timeout_s']}s budget"
                  f"{' (no floor run)' if f is None else ''}")
    print()

    if args.write_par:
        if version_mismatch:
            # A par measured under another era's harness is not a reference
            # for this one — worse than no par, because it looks like one.
            raise SystemExit(
                f"refusing --write-par: oracle run is suite "
                f"v{oracle['meta']['suite_version']} but the scenario file is "
                f"v{spec.get('suite_version')} — re-run the oracle on the "
                f"current suite first")
        if not par_updates:
            print("nothing to write — the oracle completed no stage.", file=sys.stderr)
            return 1
        for scen in spec["scenarios"]:
            if scen["id"] in par_updates:
                scen["par_s"] = par_updates[scen["id"]]
        pathlib.Path(args.scenarios).write_text(json.dumps(spec, indent=2) + "\n")
        print(f"wrote par_s for {len(par_updates)} stage(s): "
              + ", ".join(f"{k}={v}s" for k, v in par_updates.items()))
        skipped = [sid for sid, o, _, _ in verdicts if o is not None and not o["pass"]]
        if skipped:
            print(f"no par written for {', '.join(skipped)} — the oracle never "
                  f"finished them, and an unproven par is worse than none.")
    elif par_updates:
        print("par times available (re-run with --write-par to record them): "
              + ", ".join(f"{k}={v}s" for k, v in par_updates.items()))

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
