#!/usr/bin/env python3
"""
validate_scenarios.py — exercise staged scenarios through the REAL build_dataset.py gates
without touching the live training set.

build_dataset.py refuses to emit if any assembled tool call violates bot/TOOLS.md, or if any
scenario `situation` can't render into a served-faithful observation (null you.pos/health).
Running it here — against a scratch out-dir and an EMPTY episodes dir so only scenarios are
assembled — proves each staged build/scenario line is trainable before it's promoted into the
next SFT cycle. It never writes train/data/*.jsonl.

Usage:
    python data/ingest/validate_scenarios.py            # validates scenarios/staged
    python data/ingest/validate_scenarios.py --scenarios-dir <dir>
Exit 0 = all gates pass.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios-dir",
                    default=os.path.join(REPO_ROOT, "data", "datasets", "scenarios",
                                         "staged"))
    args = ap.parse_args()

    if not os.path.isdir(args.scenarios_dir):
        sys.exit(f"no scenarios dir at {args.scenarios_dir}")

    build = os.path.join(REPO_ROOT, "train", "build_dataset.py")
    with tempfile.TemporaryDirectory(prefix="emil-scn-validate-") as tmp:
        empty_eps = os.path.join(tmp, "no-episodes")
        out_dir = os.path.join(tmp, "out")
        os.makedirs(empty_eps)
        os.makedirs(out_dir)
        cmd = [sys.executable, build,
               "--scenarios-dir", args.scenarios_dir,
               "--episodes-dir", empty_eps,   # isolate: scenarios only
               "--replays-dir", os.path.join(tmp, "no-replays"),
               "--out-dir", out_dir]           # scratch — NEVER train/data
        print(f"$ {' '.join(cmd)}\n", file=sys.stderr)
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        if proc.returncode == 0:
            print("\n✅ all staged scenarios pass the tool-call + obs-schema gates "
                  "(scratch build only; train/data untouched)", file=sys.stderr)
        else:
            print(f"\n❌ build_dataset.py exited {proc.returncode} — a staged scenario "
                  "failed a gate (see errors above)", file=sys.stderr)
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
