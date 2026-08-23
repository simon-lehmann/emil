#!/usr/bin/env bash
# Phase-2 probe: MEASURE the six new predicate mechanisms before they are wired
# into run_stages.sh (BREADTH_PLAN §2). Nothing here writes to the registry; it
# answers the questions the runner cannot be written honestly without:
#
#   1. `execute if block` polarity + the exact reply strings (block_at).
#   2. Does rcon-cli take MANY commands in ONE invocation, and does it answer
#      one line per command in order? This is the whole cost model for a
#      box scan: a per-cell `docker exec` is ~50 ms and unaffordable in a 5 s
#      poll loop; a batched one pays the container round trip once.
#   3. `fill … replace` self-count — the mechanism BREADTH_PLAN sketches for
#      block_count. Measure whether it reports N or 0, because Level.setBlock
#      returns false for an identical state and FillCommand only counts placed
#      blocks. If it reports 0 it is not a counter, and Clearable.tryClear runs
#      on the block entity BEFORE the place is attempted, so a chest in the box
#      is emptied by the probe either way.
#   4. Cost of a batched N-cell scan at several N, so the cell cap the runner
#      enforces is a measured number and not a guess.
#   5. `data get entity <p> Dimension` reply grammar (dimension_is).
#   6. `execute … if entity @e[type=…,dx=…]` counting zero (entity_absent).
#   7. `advancement query` reply grammar for both answers — rcon-cli exits 0
#      either way, so the TEXT is the only signal there is.
#
# Owns side g and nothing else.
#
#   ./train/stages/probe_probes.sh [--side g] [--keep]
set -euo pipefail

SIDE="g"; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"

declare -A LEGAL_CTR=(  [g]=mc-stage-g )
declare -A LEGAL_PORT=( [g]=25574 )
CTR="${LEGAL_CTR[$SIDE]:-}"; PORT="${LEGAL_PORT[$SIDE]:-}"
[ -n "$CTR" ] || { echo "side '$SIDE' is not this probe's to touch (owns: g / mc-stage-g :25574)" >&2; exit 2; }
case "$CTR" in minecraft|mc-training) echo "REFUSING '$CTR' — live/bench server" >&2; exit 2 ;; esac
case "$PORT" in 25565|25566) echo "REFUSING :$PORT — live/bench port" >&2; exit 2 ;; esac

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_probes since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/probes-$STAMP"
mkdir -p "$OUT"
LOG="$OUT/replies.txt"
: > "$LOG"
FAILS=0

say() { echo "probe: $*"; }
verdict() {
  case "$2" in
    1) echo "PASS  $1  $3" ;;
    0) echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)) ;;
    *) echo "INFO  $1  $3" ;;
  esac
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
rcon_log() {
  local out; out="$(rcon "$@" || true)"
  printf '$ %s\n  %s\n' "$*" "${out:-<no reply>}" >> "$LOG"
  printf '%s' "$out"
}

cleanup() {
  rcon "forceload remove all" >/dev/null 2>&1 || true
  [ "$KEEP" = 1 ] || docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

say "starting $CTR (:$PORT), results -> $OUT"
docker compose -f "$COMPOSE" up -d "$CTR" >/dev/null
for _ in $(seq 1 150); do
  rcon list 2>/dev/null | grep -q "players online" && break
  sleep 2
done
rcon list | grep -q "players online" || { echo "FAIL  server  $CTR never became ready"; exit 1; }
MAPPED="$(docker port "$CTR" 25565/tcp 2>/dev/null | head -1 || true)"
case "$MAPPED" in
  *:25565|*:25566) echo "REFUSING: $CTR is published on $MAPPED — that is the live/bench port" >&2; exit 2 ;; esac

# A fixed, forceloaded work box well away from spawn structures.
BX=800; BY=80; BZ=800
rcon_log "forceload add $((BX - 32)) $((BZ - 32)) $((BX + 32)) $((BZ + 32))" >/dev/null
sleep 2

# ---- 1. block_at polarity ----------------------------------------------------
rcon_log "fill $BX $BY $BZ $((BX + 9)) $((BY + 4)) $((BZ + 9)) minecraft:air" >/dev/null
rcon_log "setblock $BX $BY $BZ minecraft:obsidian" >/dev/null
hit="$(rcon_log "execute if block $BX $BY $BZ minecraft:obsidian")"
miss="$(rcon_log "execute if block $((BX + 1)) $BY $BZ minecraft:obsidian")"
tag_hit="$(rcon_log "execute if block $BX $BY $BZ #minecraft:mineable/pickaxe")"
cold="$(rcon_log "execute if block 4000000 80 4000000 minecraft:obsidian")"
case "$hit" in *"Test passed"*) verdict block-at-hit 1 "present -> '$hit'" ;;
  *) verdict block-at-hit 0 "present answered '$hit'" ;; esac
case "$miss" in *"Test failed"*) verdict block-at-miss 1 "absent -> '$miss'" ;;
  *) verdict block-at-miss 0 "absent answered '$miss'" ;; esac
case "$tag_hit" in *"Test passed"*) verdict block-at-tag 1 "#tag -> '$tag_hit'" ;;
  *) verdict block-at-tag 0 "#tag answered '$tag_hit'" ;; esac
verdict block-at-unloaded - "out of range -> '${cold:-<no reply>}' (must NOT read as present)"

# ---- 2. batched rcon-cli -----------------------------------------------------
# One docker exec, three commands. If rcon-cli runs them in order and prints
# each reply, a box scan costs one container round trip instead of N.
batch="$(rcon_log "execute if block $BX $BY $BZ minecraft:obsidian" \
                  "execute if block $((BX + 1)) $BY $BZ minecraft:obsidian" \
                  "execute if block $BX $BY $BZ minecraft:obsidian")"
n_pass="$(grep -c "Test passed" <<<"$batch" || true)"
n_fail="$(grep -c "Test failed" <<<"$batch" || true)"
if [ "$n_pass" = "2" ] && [ "$n_fail" = "1" ]; then
  verdict rcon-batch 1 "3 commands in 1 invocation -> 2 passed / 1 failed, in order"
else
  verdict rcon-batch 0 "3 commands in 1 invocation -> passed=$n_pass failed=$n_fail; raw: $(tr '\n' '|' <<<"$batch")"
fi

# ---- 3. fill … replace self-count -------------------------------------------
rcon_log "fill $((BX + 2)) $BY $((BZ + 2)) $((BX + 4)) $BY $((BZ + 4)) minecraft:obsidian" >/dev/null
self="$(rcon_log "fill $((BX + 2)) $BY $((BZ + 2)) $((BX + 4)) $BY $((BZ + 4)) minecraft:obsidian replace minecraft:obsidian")"
verdict fill-self-count - "9 obsidian, filled with obsidian replace obsidian -> '$self'"
other="$(rcon_log "fill $((BX + 2)) $BY $((BZ + 2)) $((BX + 4)) $BY $((BZ + 4)) minecraft:netherrack replace minecraft:obsidian")"
verdict fill-other-count - "same 9, filled with netherrack replace obsidian -> '$other'"

# ---- 4. batched scan cost at several sizes ----------------------------------
scan_cost() {  # n_cells -> ms
  local n="$1" i cmds=() t0 t1
  for i in $(seq 0 $((n - 1))); do
    cmds+=("execute if block $((BX + i % 16)) $((BY + (i / 16) % 5)) $((BZ + i / 80)) minecraft:air")
  done
  t0=$(date +%s%N); rcon "${cmds[@]}" >/dev/null 2>&1 || true; t1=$(date +%s%N)
  echo $(( (t1 - t0) / 1000000 ))
}
for n in 1 8 27 64 125 216 512; do
  ms="$(scan_cost "$n")"
  verdict "scan-$n" - "${n} cells in one rcon-cli invocation: ${ms} ms"
  printf 'scan %s cells: %s ms\n' "$n" "$ms" >> "$LOG"
done

# ---- 5. dimension_is ---------------------------------------------------------
# No body is online in this probe, so only the grammar of the FAILURE is
# reachable here; the working form is the one probe_dimensions.sh measured
# ("<name> has the following entity data: \"minecraft:the_nether\"").
nodim="$(rcon_log "data get entity NotAPlayer Dimension")"
verdict dimension-nobody - "no such player -> '${nodim:-<no reply>}'"

# ---- 6. entity_absent --------------------------------------------------------
rcon_log "scoreboard objectives add sbox dummy" >/dev/null
rcon_log "summon minecraft:zombie $((BX + 6)) $BY $((BZ + 6))" >/dev/null
sleep 1
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
one="$(rcon_log "scoreboard players get #box sbox")"
rcon_log "kill @e[type=minecraft:zombie,distance=..2000]" >/dev/null
sleep 1
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
zero="$(rcon_log "scoreboard players get #box sbox")"
n_one="$(grep -oE 'has [0-9]+' <<<"$one" | grep -oE '[0-9]+' || echo -)"
n_zero="$(grep -oE 'has [0-9]+' <<<"$zero" | grep -oE '[0-9]+' || echo -)"
if [ "$n_one" = "1" ]; then verdict entity-count-one 1 "one zombie in the box -> score $n_one"
else verdict entity-count-one 0 "one zombie in the box -> score '$n_one' (reply '$one')"; fi
# The zero case is the one that matters: `execute store result` on a condition
# that MATCHES NOTHING does not run the store at all, so the objective keeps
# its previous value. If that is what happens here, the runner MUST reset the
# scratch score before every count or entity_absent can never read 0.
if [ "$n_zero" = "0" ]; then
  verdict entity-count-zero 1 "no zombie -> score $n_zero (store runs on a failed condition)"
else
  verdict entity-count-zero 0 "no zombie -> score '$n_zero' — the store did NOT run; the scratch score must be reset first (reply '$zero')"
fi
rcon_log "scoreboard players set #box sbox 0" >/dev/null
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
zero2="$(rcon_log "scoreboard players get #box sbox")"
n_zero2="$(grep -oE 'has [0-9]+' <<<"$zero2" | grep -oE '[0-9]+' || echo -)"
if [ "$n_zero2" = "0" ]; then verdict entity-count-zero-reset 1 "reset-then-count -> score 0"
else verdict entity-count-zero-reset 0 "reset-then-count -> '$n_zero2' (reply '$zero2')"; fi

# ---- 7. advancement query ----------------------------------------------------
# rcon-cli exits 0 on every reply, so the TEXT is the only signal. Both
# answers, plus the unknown-advancement answer, must be distinguishable.
adv_no="$(rcon_log "advancement query NotAPlayer only minecraft:story/mine_stone")"
verdict adv-no-player - "no such player -> '${adv_no:-<no reply>}'"
adv_bad="$(rcon_log "advancement query @a only minecraft:not/an_advancement")"
verdict adv-unknown - "unknown advancement -> '${adv_bad:-<no reply>}'"

printf '\n%s failure(s). Replies: %s\n' "$FAILS" "$LOG"
exit 0
