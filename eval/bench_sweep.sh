#!/usr/bin/env bash
# N back-to-back bench.sh trials + a bootstrap CI over them (bench_ci.py).
#
# Exists because the measured NO-MODEL noise floor is ~10% (BENCH_PLAN §6C:
# two identical oracle runs, 187s vs 206s first_log) and every v3-era
# model-vs-model comparison was a single point estimate below it. One trial
# is an anecdote; the sweep is the unit that supports a verdict, and
# bench_ci.py is where the verdict rule lives (CI excludes zero — never a
# point delta).
#
#   ./eval/bench_sweep.sh                                  # 3 trials, full ladder
#   BENCH_TRIALS=5 ./eval/bench_sweep.sh
#   BENCH_SCRIPT_DIR=eval/oracle_scripts ./eval/bench_sweep.sh   # calibration sweep
#
# All bench.sh env knobs pass straight through (same seed, same suite for
# every trial — that is the point; vary NOTHING across the sweep's members).
# A trial that dies aborts the sweep: a 2-of-3 sweep quietly aggregated would
# be exactly the silent-denominator lie the bench refuses elsewhere.
set -euo pipefail

TRIALS="${BENCH_TRIALS:-3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[ "$TRIALS" -ge 2 ] 2>/dev/null || {
  echo "[sweep ABORT] BENCH_TRIALS must be an integer >= 2 (got '$TRIALS')" >&2
  exit 1
}

SWEEP_ID="sweep-$(date +%Y%m%d-%H%M%S)"
RUNS=()
for i in $(seq 1 "$TRIALS"); do
  echo "[sweep] trial $i/$TRIALS — run-id ${SWEEP_ID}-t${i}"
  BENCH_RUN_ID="${SWEEP_ID}-t${i}" "$SCRIPT_DIR/bench.sh"
  RUNS+=("$SCRIPT_DIR/results/${SWEEP_ID}-t${i}")
done

python3 "$SCRIPT_DIR/bench_ci.py" --sweep-id "$SWEEP_ID" --runs "${RUNS[@]}"
