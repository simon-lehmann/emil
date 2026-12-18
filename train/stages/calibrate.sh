#!/usr/bin/env bash
# calibrate.sh — the durable calibration driver: run every enabled stage to a
# full batch, N stages at a time, and SURVIVE the terminal that started it.
#
# Why this file exists (2026-08-07/08): the first three attempts at a
# full-registry calibration were session-backgrounded shell loops, and all
# three died with their session — twice mid-batch, losing the in-flight
# rollouts. A calibration sweep is hours of wall clock and the box is
# supposed to grind it unattended, so the driver belongs in a systemd user
# unit (emil-calibrate.service, beside this file) and not in a terminal.
#
# It is RESUMABLE BY CONSTRUCTION: a stage with a full batch of result rows
# inside the RESUME_DAYS window is skipped, so re-running after any interruption continues where
# it stopped. That is also why it is safe as Restart=on-failure.
#
# THERMAL DISCIPLINE, measured on this box the hard way (a 5k EUR DGX Spark
# hitting 92C):
#   * every stage server is capped in server/compose.yml
#     (deploy.resources.limits.cpus — compose v5 IGNORES a bare `cpus:` key);
#   * no batch launches while the hottest ACPI zone is above GATE_MC, because
#     the world-gen burst of a batch launch is the hottest moment there is;
#   * LANES is deliberately small. 8 lanes = 16 Paper JVMs generating at once
#     and the box goes to 90C+ regardless of governor.
# The GPU clock cap (`sudo nvidia-smi --lock-gpu-clocks=300,1400`) is NOT set
# here: it needs root and it is the operator's call. With it, 3 lanes sit in
# the low 50s; without it, prefer LANES=1.
#
#   LANES=3 ROLLOUTS=8 ./train/stages/calibrate.sh
#   systemctl --user start emil-calibrate      # the way it is meant to run
#
# Knobs (env): LANES (default 3), ROLLOUTS (8), GATE_MC (65000 = 65C),
# ONLY (comma-separated stage ids; default = every enabled stage),
# RESUME_DAYS (3 — how far back a banked batch still counts as done),
# SKIP_FAMILIES (comma-separated registry families never launched; e.g.
# `farm`, flat at 3/56 in W4 §9 — a 5% family burns a lane for nothing),
# PASSES (1 — farming: pass p tops every stage up to ROLLOUTS*p rows within
# the RESUME_DAYS window, so a week of dojo is `PASSES=5 RESUME_DAYS=10`
# and a crash-restart still resumes mid-pass because only the DEFICIT is
# launched, never a fresh batch. 2026-09-02, the first farming week.)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 2

LANES="${LANES:-3}"
ROLLOUTS="${ROLLOUTS:-8}"
GATE_MC="${GATE_MC:-65000}"
ONLY="${ONLY:-}"
RESUME_DAYS="${RESUME_DAYS:-3}"
SKIP_FAMILIES="${SKIP_FAMILIES:-}"
PASSES="${PASSES:-1}"
STAMP="$(date +%Y%m%d)"
LOG_DIR="$SCRIPT_DIR/results/calibrate-$STAMP"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/driver.log"

say() { echo "[calibrate $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
hottest() { sort -n /sys/class/thermal/thermal_zone*/temp | tail -1; }

# Rows already collected for a stage RECENTLY, across every run dir (this
# driver's and any hand-run lane's) — the resume key.
#
# The window is RESUME_DAYS wide and not "today", because a sweep is longer
# than a day. Measured 2026-08-09 on the first overnight run: run_stages.sh
# stamps its results dir with the date at ROLLOUT time, while $STAMP is fixed
# when this driver starts, so every rollout after midnight landed in a
# stages-20260809-* dir that a "today" key could not see. Nothing was lost
# while the process stayed up, but a restart would have re-run those stages
# and a fresh start would have re-run all 52.
#
# Rows only count for the spec they were taken against. A stage whose
# spec_key moved is a DIFFERENT DRILL (drill-design: "a changed spec is a
# changed drill, and ranking turns-to-outcome across it compares two
# different tasks"), so its old rows are not a banked batch and the stage is
# pending again. That is what makes an authoring wave re-runnable without
# hand-listing the stages in ONLY: edit specs, start the unit, and exactly
# the stages you changed run. Measured 2026-08-09 on the v47 seeding wave —
# without this every stage looked banked and the sweep finished instantly.
rows_recent() {
  local d f files=() key n
  key="$(jq -cS --arg id "$1" -f "$SCRIPT_DIR/spec_key.jq" "$SCRIPT_DIR/stages.json" \
         2>/dev/null | sha256sum | awk '{print $1}')"
  for d in $(seq 0 $((RESUME_DAYS - 1))); do
    for f in "$SCRIPT_DIR"/results/stages-"$(date -d "-$d day" +%Y%m%d)"-*/results.jsonl; do
      [ -f "$f" ] && files+=("$f")
    done
  done
  # Only files that exist go to cat: under `pipefail` an unmatched glob made
  # cat fail, so jq's "0" was followed by the `|| echo 0` fallback and the
  # caller compared "0\n0" (measured 2026-09-02, the first farming start —
  # harmless while the count only fed `-ge`, fatal once it fed arithmetic).
  n="$(cat /dev/null "${files[@]}" 2>/dev/null \
    | jq -rs --arg id "$1" --arg key "$key" \
        '[.[] | select(.stage_id == $id and .spec_key == $key)] | length' 2>/dev/null)"
  [[ "$n" =~ ^[0-9]+$ ]] || n=0
  echo "$n"
}

# Anything already running owns its sides; never race it.
while pgrep -f "run_parallel.sh|run_stages.sh --stage" >/dev/null 2>&1; do
  say "waiting for a running lane to finish before starting"
  sleep 60
done

mapfile -t ALL < <(python3 -c "
import json, os
reg = json.load(open('stages.json'))
skip = set(f for f in os.environ.get('SKIP_FAMILIES', '').split(',') if f)
ss = [s for s in reg['stages'] if s.get('enabled', True) and s.get('family') not in skip]
ss.sort(key=lambda s: (s['budgets']['timeout_s'], s['id']))
print('\n'.join(s['id'] for s in ss))
")
if [ -n "$ONLY" ]; then
  IFS=',' read -ra WANT <<<"$ONLY"
  FILTERED=()
  for s in "${ALL[@]}"; do
    for w in "${WANT[@]}"; do [ "$s" = "$w" ] && FILTERED+=("$s"); done
  done
  ALL=("${FILTERED[@]}")
fi

pass=1
while [ "$pass" -le "$PASSES" ]; do
TARGET=$(( ROLLOUTS * pass ))
PENDING=(); DEFICIT=()
for sid in "${ALL[@]}"; do
  have="$(rows_recent "$sid")"
  if [ "${have:-0}" -ge "$TARGET" ]; then
    say "skip $sid ($have rows in window, pass $pass target $TARGET)"
  else
    PENDING+=("$sid"); DEFICIT+=($(( TARGET - ${have:-0} )))
  fi
done
say "registry $(jq -r .registry_version stages.json) — pass $pass/$PASSES: ${#PENDING[@]} stage(s) to run, $LANES lane(s), gate ${GATE_MC}mC"

i=0
while [ "$i" -lt "${#PENDING[@]}" ]; do
  while [ "$(hottest)" -ge "$GATE_MC" ]; do
    say "thermal gate: $(hottest)mC >= ${GATE_MC}mC — waiting"
    sleep 60
  done
  plan=""
  for j in $(seq 0 $((LANES - 1))); do
    idx=$((i + j))
    [ "$idx" -lt "${#PENDING[@]}" ] || break
    plan="$plan${plan:+,}${PENDING[$idx]}=${DEFICIT[$idx]}"
  done
  i=$((i + LANES))
  say "launch (hottest $(hottest)mC): $plan"
  t0="$(date +%s)"
  ./run_parallel.sh --plan "$plan" >"$LOG_DIR/lanes-p$pass-$i.log" 2>&1
  rc=$?
  took=$(( $(date +%s) - t0 ))
  say "done (exit $rc, ${took}s, hottest $(hottest)mC)"
  # A launch that fails in seconds is a SETUP failure (missing cargo on a
  # systemd PATH, a dead endpoint, no free side) — not a drill result. Left
  # unchecked the loop "runs" the whole registry in one second and reports
  # ALL STAGES DONE having produced nothing, which is exactly what happened
  # on 2026-08-08. Stop on the first one and let the tail of the lane log say
  # why; the sweep is resumable, so stopping costs nothing.
  if [ "$rc" -ne 0 ] && [ "$took" -lt 60 ]; then
    say "ABORT: the lanes failed in ${took}s — a setup failure, not a batch result:"
    tail -5 "$LOG_DIR/lanes-p$pass-$i.log" | while IFS= read -r l; do say "  | $l"; done
    exit 1
  fi
done
say "pass $pass done"
pass=$((pass + 1))
done
say "ALL STAGES DONE"
