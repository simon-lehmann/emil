#!/usr/bin/env python3
"""Layer 4 — closed-loop drills, scored by world truth.

Runs a fixed suite of stages from train/stages/stages.json through the stage
runner (fresh sandbox world per rollout, scaffolding hidden from Emil, rcon
predicates), with Clef driving and the thought lane thinking — the whole
stack, end to end. Results land under eval/results/drills-<ts>/, never in the
training results tree, so eval rollouts can't leak into a dataset.

Per stage: completion rate (env_fail rollouts excluded — a scaffolding
failure is never his), guards_ok rate, median seconds to completion, median
Clef steps, plus the layer-1 behaviour metrics over the rollouts' episodes.

    eval/clef_drills.py                      # the suite, 4 rollouts per stage
    eval/clef_drills.py --suite motor --rollouts 8
    eval/clef_drills.py --stages motor_dig_down_t0 --rollouts 2
    eval/clef_drills.py --summarize eval/results/drills-20261003-0200

Both models must be serving (serve/clef.sh, serve/qwen.sh). Clef serves one
decision at a time: a drill beside a live Emil halves both their step rates.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_common import RESULTS, ROOT, clef_health  # noqa: E402
from clef_metrics import analyse  # noqa: E402

RUNNER = ROOT / "train" / "stages" / "run_stages.sh"

# motor: one body link each, a player line names the goal (family `motor`).
# task:  existing stages whose predicates need no tool-call surface and no
#        companion — the bigger closed loops above the motor floor.
SUITES = {
    "motor": ["motor_break_post_t0", "motor_walk_to_t0", "motor_dig_down_t0", "motor_pillar_up_t0"],
    "task": ["hut_door_t0", "combat_zombie_1v1", "shelter_seal_dig_t0"],
}
SUITES["all"] = SUITES["motor"] + SUITES["task"]


def run_stage(stage: str, rollouts: int, sides: str, root: Path) -> int:
    env = dict(os.environ, STAGE_RESULTS_ROOT=str(root))
    cmd = ["bash", str(RUNNER), "--stage", stage, "--rollouts", str(rollouts), "--sides", sides]
    log = root / f"{stage}.log"
    print(f"[drills] {stage}: {rollouts} rollout(s) on sides {sides} (log {log})", flush=True)
    with log.open("w") as fh:
        return subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT).returncode


def summarize(root: Path) -> dict:
    rows = []
    for rj in sorted(root.glob("stages-*/results.jsonl")):
        for line in rj.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            r["_dir"] = rj.parent
            rows.append(r)
    out = {}
    for stage in sorted({r["stage_id"] for r in rows}):
        rs = [r for r in rows if r["stage_id"] == stage]
        valid = [r for r in rs if not r.get("env_fail")]
        done = [r for r in valid if r.get("completion")]
        clean = [r for r in done if r.get("guards_ok")]
        eps = []
        for r in valid:
            ep = r.get("episode")
            if ep and Path(ep).is_file():
                eps.append(Path(ep))
            elif ep:
                eps += list(r["_dir"].glob(f"rollout-*/episodes/{Path(ep).name}*"))
        beh = [m for m in (analyse(p) for p in eps) if m]
        def med(xs):
            return round(statistics.median(xs), 1) if xs else None
        out[stage] = {
            "rollouts": len(rs), "env_fail": len(rs) - len(valid),
            "completion": round(len(done) / len(valid), 3) if valid else None,
            "clean_completion": round(len(clean) / len(valid), 3) if valid else None,
            "wall_s_p50": med([r["wall_s"] for r in done]),
            "steps_p50": med([r["turns"] for r in done]),
            "waste_rate": med([m["waste_rate"] for m in beh if m.get("waste_rate") is not None]),
            "stuck_runs": med([m["stuck_runs"] for m in beh]),
            "dither_rate": med([m["dither_rate"] for m in beh]),
        }
    return out


def print_table(summary: dict) -> None:
    cols = ["rollouts", "env_fail", "completion", "clean_completion", "wall_s_p50", "steps_p50",
            "waste_rate", "stuck_runs", "dither_rate"]
    print("stage | " + " | ".join(cols))
    print("--- | " + " | ".join("---" for _ in cols))
    for stage, s in summary.items():
        print(stage + " | " + " | ".join("" if s[c] is None else str(s[c]) for c in cols))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(SUITES), default="all")
    ap.add_argument("--stages", nargs="*", help="explicit stage ids (overrides --suite)")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--sides", default="a,b")
    ap.add_argument("--summarize", type=Path, help="only aggregate an existing drills-* directory")
    args = ap.parse_args()

    if args.summarize:
        s = summarize(args.summarize)
        print_table(s)
        return 0
    if not clef_health().get("ok"):
        print("Clef is not serving (serve/clef.sh)", file=sys.stderr)
        return 1
    root = RESULTS / f"drills-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True, exist_ok=True)
    stages = args.stages or SUITES[args.suite]
    for st in stages:
        rc = run_stage(st, args.rollouts, args.sides, root)
        if rc != 0:
            print(f"[drills] {st}: runner exited {rc} — see {root / (st + '.log')}", flush=True)
    s = summarize(root)
    (root / "summary.json").write_text(json.dumps(s, indent=1))
    print_table(s)
    print(f"wrote {root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
