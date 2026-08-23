#!/usr/bin/env bash
# Parallel-lane driver for run_stages.sh: multiple drill rollouts genuinely at
# once. Each lane is one ordinary run_stages.sh invocation that OWNS a disjoint
# pair of stage sides (a,b / c,d), a distinct --run-tag (rides in run ids,
# seeds, and episode filenames so nothing can collide across lanes), and a
# disjoint rollout-number range. The lanes share exactly one thing: the vLLM
# endpoint, which batches concurrent sequences (serve/qwen.sh --max-num-seqs 4).
#
# Box reality check, MEASURED 2026-08-01: completion wall times are flat from
# 2 to 4 concurrent bots (avg 23s vs 24s on combat_zombie_1v1) — the drill
# workload's LLM rounds are sparse enough that batching doesn't stretch them,
# so lane count is bounded by stage sides and vLLM --max-num-seqs, not by
# per-stream tok/s. Sides a-h support up to four double-buffered lanes.
#
# Two modes:
#   Split one stage across lanes — width comes from the stage's `lanes_max`
#   in the registry (v13): fast stages cap at 4 lanes, wall-clock-bound
#   stages (shelter/respawn/build) spread over 8:
#     ./train/stages/run_parallel.sh --stage shelter_nightfall --rollouts 16
#     (8 lanes x 2; combat_zombie_1v1 --rollouts 16 would run 4 lanes x 4)
#   One lane per stage (different drills at once):
#     ./train/stages/run_parallel.sh --plan follow_leader=6,shelter_nightfall=8
#
# Lanes write their own results/<run-id>/ dirs; nothing is merged here —
# build_dataset's DRILL_RESULTS accepts multiple results.jsonl paths.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNNER="$SCRIPT_DIR/run_stages.sh"

log() { echo "[parallel $(date +%H:%M:%S)] $*"; }
die() { echo "[parallel ABORT] $*" >&2; exit 1; }

LANE_SIDES=("a,b" "c,d" "e,f" "g,h" "i,j" "k,l" "m,n" "o,p")   # each lane double-buffers its own pair

STAGE_ID=""
ROLLOUTS=0
PLAN=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stage)    STAGE_ID="${2:-}"; shift 2 ;;
    --rollouts) ROLLOUTS="${2:-}"; shift 2 ;;
    --plan)     PLAN="${2:-}"; shift 2 ;;
    -h|--help)  sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

# Resolve both modes into parallel arrays: one entry per lane.
L_STAGE=(); L_ROLLOUTS=(); L_START=()
if [ -n "$PLAN" ]; then
  [ -z "$STAGE_ID" ] || die "--plan and --stage are mutually exclusive"
  IFS=',' read -ra ENTRIES <<<"$PLAN"
  [ "${#ENTRIES[@]}" -ge 1 ] && [ "${#ENTRIES[@]}" -le "${#LANE_SIDES[@]}" ] \
    || die "--plan needs 1-${#LANE_SIDES[@]} stage=n entries (one lane each)"
  for e in "${ENTRIES[@]}"; do
    # n >= 1 in the regex: a stage=0 lane would be skipped at launch, shifting
    # every later lane's index so failure messages name the wrong lane.
    [[ "$e" =~ ^([a-z0-9_]+)=([1-9][0-9]*)$ ]] || die "bad --plan entry '$e' (want stage_id=n, n >= 1)"
    L_STAGE+=("${BASH_REMATCH[1]}"); L_ROLLOUTS+=("${BASH_REMATCH[2]}"); L_START+=(1)
  done
else
  [ -n "$STAGE_ID" ] || die "usage: run_parallel.sh --stage <id> --rollouts <n> | --plan a=4,b=4"
  [[ "$ROLLOUTS" =~ ^[0-9]+$ ]] && [ "$ROLLOUTS" -ge 2 ] \
    || die "--rollouts must be >= 2 to be worth two lanes (use run_stages.sh for one)"
  # Width comes from the registry: `lanes_max` (v13) is the widest lane count
  # this stage measurably profits from — fast stages plateau at 4, wall-clock-
  # bound stages carry 8 (see lanes_comment). Absent field or unknown stage
  # falls back to 4, the measured fast-stage optimum; a truly unknown stage id
  # still dies properly inside run_stages.sh.
  REGISTRY="${STAGE_REGISTRY:-$SCRIPT_DIR/stages.json}"
  STAGE_LANES="$(jq -r --arg id "$STAGE_ID" \
    '(.stages[] | select(.id == $id) | .lanes_max) // 4' "$REGISTRY" 2>/dev/null || echo 4)"
  [[ "$STAGE_LANES" =~ ^[0-9]+$ ]] && [ "$STAGE_LANES" -ge 1 ] || STAGE_LANES=4
  N_USE=$(( STAGE_LANES < ${#LANE_SIDES[@]} ? STAGE_LANES : ${#LANE_SIDES[@]} ))
  # Split as evenly as possible over the lanes in use; each lane's rollout
  # numbers continue the previous lane's so seeds and variant round-robin
  # cover the same set a sequential run would. A lane dealt zero rollouts is
  # skipped by the launch loop below.
  BASE=$(( ROLLOUTS / N_USE ))
  REM=$(( ROLLOUTS % N_USE ))
  NEXT_START=1
  for i in $(seq 0 $(( N_USE - 1 ))); do
    CNT=$(( BASE + (i < REM ? 1 : 0) ))
    L_STAGE+=("$STAGE_ID"); L_ROLLOUTS+=("$CNT"); L_START+=("$NEXT_START")
    NEXT_START=$(( NEXT_START + CNT ))
  done
  log "stage '$STAGE_ID': lanes_max $STAGE_LANES -> using $N_USE lane(s)"
fi
N_LANES="${#L_STAGE[@]}"

# One cargo build up front: run/npc.sh rebuilds on launch, and two cold lanes
# would serialize on the cargo target-dir lock at the worst moment (mid-join).
log "pre-building emil-bot once (lanes would serialize on the cargo lock)"
( cd "$REPO_DIR/bot" && cargo build --quiet --profile "${EMIL_CARGO_PROFILE:-release}" ) || die "cargo build failed"

LANE_PIDS=(); LANE_LABELS=()
cleanup() {
  for pid in "${LANE_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

FAIL=0
for i in $(seq 0 $(( N_LANES - 1 ))); do
  lane=$(( i + 1 ))
  tag="l$lane"
  sides="${LANE_SIDES[$i]}"
  [ "${L_ROLLOUTS[$i]}" -ge 1 ] || continue
  log "lane $lane: stage '${L_STAGE[$i]}' rollouts ${L_START[$i]}..$(( L_START[$i] + L_ROLLOUTS[$i] - 1 )) on sides $sides (tag $tag)"
  "$RUNNER" --stage "${L_STAGE[$i]}" --rollouts "${L_ROLLOUTS[$i]}" \
    --rollout-start "${L_START[$i]}" --sides "$sides" --run-tag "$tag" \
    > >(sed "s/^/[$tag] /") 2>&1 &
  # Label recorded NEXT TO the pid: a skipped lane must never shift which
  # lane a failure message names.
  LANE_PIDS+=($!); LANE_LABELS+=("$lane ('${L_STAGE[$i]}', tag $tag)")
  # Stagger lane starts: not for the game servers (disjoint), but so the two
  # bots' cold prefills don't land on vLLM in the same instant.
  [ "$i" -lt $(( N_LANES - 1 )) ] && sleep 8
done

for i in "${!LANE_PIDS[@]}"; do
  if ! wait "${LANE_PIDS[$i]}"; then
    log "lane ${LANE_LABELS[$i]} FAILED"
    FAIL=1
  fi
done
LANE_PIDS=()

[ "$FAIL" = 0 ] || die "one or more lanes failed — see the [l*] output above"
log "all $N_LANES lane(s) done. Results under $SCRIPT_DIR/results/ (one run dir per lane)."
