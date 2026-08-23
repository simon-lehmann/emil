#!/usr/bin/env bash
# probe_dimensions.sh — what can run_stages.sh actually DO with dimensions?
# (BREADTH_PLAN.md blocker B2: "the runner has no dimension concept". Every
# nether stage and every end stage in the plan sits behind this file.)
#
# Nothing here designs a drill. It establishes, by experiment on one stage
# side, the six facts a nether/end site builder has to be correct about, and
# prints the VERBATIM rcon reply for each so the registry comment of the
# stages this unblocks can quote evidence instead of folklore:
#
#   layout    which dimension folders land on disk, and whether the runner's
#             own world teardown (mv world -> world-backups, delete) takes the
#             nether with it — a "fresh" world whose nether is last rollout's
#             is a drill scored against a world nobody reset
#   tp        `execute in <dim> run tp <player> …`: reply shape, whether an
#             already-joined azalea body actually changes dimension, and what
#             the runner's settle/JOIN_X anchor reads afterwards
#   probes    do `execute positioned … if entity`, `execute if block`,
#             `execute at <player> run fill`, and the scoreboard objectives
#             still answer once the player is somewhere else? Coordinates are
#             PER-DIMENSION; this is where a silently-overworld probe hides
#   dim_is    is there an honest "he is standing in the nether" predicate —
#             the completion a portal drill needs
#   clock     `time set` / `weather` inside `execute in <dim>`: rejected,
#             ignored, or applied to the overworld anyway (the evidence for
#             the linter rule that `dawn` milestones are overworld-only)
#   join      is there a safe join point at all? Vanilla drops you inside
#             whatever block is there — or above nothing at all. What is the
#             MINIMUM purge-and-carve the runner must do before the bot
#             exists in that dimension?
#   the_end   the same questions one dimension over, where the hazard is the
#             void rather than lava
#
# The bot is launched BRAIN-HELD (probe_tick.sh's trick: the go-file is never
# created), so no LLM endpoint is needed and no decision is ever taken — this
# measures the runner's plumbing, not a policy.
#
# Usage: ./train/stages/probe_dimensions.sh [--side o] [--keep] [--no-reset]
# PASS/FAIL per probe on stdout with the verbatim reply underneath; every
# reply also lands in results/dimensions-<stamp>/replies.json.
# This script writes NO stamp that another script obeys — its output is
# evidence, not a permission slip.

set -euo pipefail

SIDE="o"; KEEP=0; DO_RESET=1
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --no-reset) DO_RESET=0; shift ;;   # skip the teardown half (probe 1 degrades to a disk survey)
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
SERVER_DIR="$REPO_DIR/server"
COMPOSE="$SERVER_DIR/compose.yml"
command -v jq >/dev/null || { echo "jq not found on PATH" >&2; exit 2; }

declare -A ALL_CTR=(  [a]=mc-stage-a [b]=mc-stage-b [c]=mc-stage-c [d]=mc-stage-d
                      [e]=mc-stage-e [f]=mc-stage-f [g]=mc-stage-g [h]=mc-stage-h
                      [i]=mc-stage-i [j]=mc-stage-j [k]=mc-stage-k [l]=mc-stage-l
                      [m]=mc-stage-m [n]=mc-stage-n [o]=mc-stage-o [p]=mc-stage-p )
declare -A ALL_PORT=( [a]=25567 [b]=25568 [c]=25569 [d]=25571
                      [e]=25572 [f]=25573 [g]=25574 [h]=25575
                      [i]=25576 [j]=25577 [k]=25578 [l]=25579
                      [m]=25580 [n]=25581 [o]=25582 [p]=25583 )
declare -A ALL_PFX=(  [a]=STAGE_A [b]=STAGE_B [c]=STAGE_C [d]=STAGE_D
                      [e]=STAGE_E [f]=STAGE_F [g]=STAGE_G [h]=STAGE_H
                      [i]=STAGE_I [j]=STAGE_J [k]=STAGE_K [l]=STAGE_L
                      [m]=STAGE_M [n]=STAGE_N [o]=STAGE_O [p]=STAGE_P )

CTR="${ALL_CTR[$SIDE]:-}"; PORT="${ALL_PORT[$SIDE]:-}"; PFX="${ALL_PFX[$SIDE]:-}"
[ -n "$CTR" ] || { echo "unknown side '$SIDE' (a-p)" >&2; exit 2; }
DATA="$SERVER_DIR/stage-$SIDE-data"

# ---- hard refusals (run_stages.sh's, by NAME and by PORT) --------------------
# The real server and the bench server are not stage sides and never become
# one by a typo. Checked on the RESOLVED container/port, so a compose edit
# that repointed a side cannot smuggle either of them in.
case "$CTR" in
  minecraft|mc-training) echo "REFUSED: '$CTR' is the live/bench server" >&2; exit 1 ;;
esac
case "$CTR" in
  mc-stage-[a-p]) ;;
  *) echo "REFUSED: '$CTR' is not a stage container" >&2; exit 1 ;;
esac
case "$PORT" in
  25565|25566) echo "REFUSED: port $PORT is the live/bench server" >&2; exit 1 ;;
esac
[ -d "$DATA" ] || { echo "REFUSED: '$DATA' is not a stage sandbox data dir" >&2; exit 1; }

# Every docker/rcon call in this file goes through $CTR. Nothing else is ever
# named: the side this run was given is the only side it may touch.
ONLY_CTR="$CTR"

# ---- side ownership lock (run_stages.sh / probe_tick.sh's) -------------------
LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_dimensions since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

PROBE_USER="ProbeDim"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/dimensions-$STAMP"
mkdir -p "$OUT"
SEED="emil-probe-dimensions-fixed"      # same seed both generations: a marker
                                        # that survives can only be stale data
FAILS=0
: > "$OUT/replies.tsv"

say()  { echo "probe: $*"; }
verdict() { # name ok detail
  if [ "$2" = 1 ]; then echo "PASS  $1  $3"; else echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)); fi
}
rcon() { docker exec "$ONLY_CTR" rcon-cli "$@" 2>/dev/null; }

# cap KEY CMD — run it, print it, keep the VERBATIM reply. An empty reply is
# recorded as the literal <no reply>: silence is a finding, not a blank.
declare -A REPLY=()
cap() {
  local key="$1" cmd="$2" out
  out="$(rcon "$cmd" || true)"
  [ -n "$out" ] || out="<no reply>"
  REPLY["$key"]="$out"
  printf '  $ %s\n  > %s\n' "$cmd" "$out"
  printf '%s\t%s\t%s\n' "$key" "$cmd" "$(tr '\n' '\036' <<<"$out")" >> "$OUT/replies.tsv"
}
passed() { case "${REPLY[$1]:-}" in *"Test passed"*) return 0 ;; *) return 1 ;; esac; }
floor_i() { awk -v v="$1" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}'; }

cleanup() {
  [ -n "${BOT_PID:-}" ] && kill -TERM "-$BOT_PID" 2>/dev/null || true
  # replies.json is written even on an early death — a probe that dies halfway
  # still knows more than one that never ran.
  if [ -s "$OUT/replies.tsv" ]; then
    awk -F'\t' '{gsub(/\036/, "\n", $3); printf "%s\t%s\t%s\n", $1, $2, $3}' "$OUT/replies.tsv" \
      | jq -Rs 'split("\n") | map(select(length > 0))' > "$OUT/replies.json" 2>/dev/null || true
  fi
  [ "$KEEP" = 1 ] || docker compose -f "$COMPOSE" stop "$ONLY_CTR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

start_side() {  # bring THIS side up with the fixed seed and wait for rcon
  env "${PFX}_SEED=$SEED" "${PFX}_DIFFICULTY=peaceful" \
      "${PFX}_SPAWN_MONSTERS=false" "${PFX}_SPAWN_ANIMALS=false" \
      "${PFX}_GENERATE_STRUCTURES=true" \
      docker compose -f "$COMPOSE" up -d "$ONLY_CTR" >/dev/null 2>&1
  local ok=0
  for _ in $(seq 1 150); do
    rcon list 2>/dev/null | grep -q "players online" && { ok=1; break; }
    sleep 2
  done
  [ "$ok" = 1 ] || { echo "FAIL  server  $ONLY_CTR never became ready"; exit 1; }
}

reset_world() {  # EXACTLY run_stages.sh prepare_server's teardown, same guard
  local tag="stages-probedim-$STAMP-$1"
  docker compose -f "$COMPOSE" stop "$ONLY_CTR" >/dev/null 2>&1 || true
  if [ -d "$DATA/world" ]; then
    mkdir -p "$DATA/world-backups"
    mv "$DATA/world" "$DATA/world-backups/$tag"
    case "$DATA/world-backups/$tag" in
      "$SERVER_DIR"/stage-[a-p]-data/world-backups/stages-*)
        rm -rf "${DATA:?}/world-backups/${tag:?}" ;;
      *) echo "refusing to delete '$DATA/world-backups/$tag'" >&2; exit 1 ;;
    esac
  fi
}

# Absence is the normal answer for both of these, and `ls` exits 2 on a
# missing path — under `set -e` + pipefail that would kill the probe at its
# first honest "no, that directory does not exist". Both swallow it.
dim_dirs() {  # what dimension storage exists on disk right now
  { ls -d "$DATA"/world/dimensions/minecraft/* 2>/dev/null || true; } \
    | xargs -r -n1 basename | tr '\n' ' '
}
sibling_dirs() {  # the Bukkit-style layout, if this generation still uses it
  { ls -d "$DATA"/world_nether "$DATA"/world_the_end 2>/dev/null || true; } \
    | xargs -r -n1 basename | tr '\n' ' '
}

echo "=== probe_dimensions on side $SIDE ($ONLY_CTR :$PORT) -> $OUT"
echo

# ============================================================================
# 1. LAYOUT + RESET — does a fresh stage world have a nether, and does the
#    runner's teardown actually take it with it?
# ============================================================================
echo "--- 1. layout + reset ---"
# Generation A is itself a fresh world at the FIXED seed, so generation B is
# the same seed again: a marker that reappears in B can only be storage the
# teardown failed to take, never terrain that happened to differ.
if [ "$DO_RESET" = 1 ]; then
  say "teardown, then generation A at seed '$SEED'"
  reset_world pre
fi
start_side

DIMS_A="$(dim_dirs)"; SIB_A="$(sibling_dirs)"
say "world/dimensions/minecraft/: ${DIMS_A:-<none>}"
say "sibling world_nether/world_the_end dirs: ${SIB_A:-<none>}"

# A marker in the nether. Try it COLD first: an unloaded chunk is the normal
# state of a nether nobody has visited, and whether the runner must forceload
# before it can scaffold is exactly the thing to find out.
MK_X=200; MK_Y=80; MK_Z=200
cap layout_setblock_cold  "execute in minecraft:the_nether run setblock $MK_X $MK_Y $MK_Z minecraft:gold_block"
cap layout_forceload      "execute in minecraft:the_nether run forceload add $MK_X $MK_Z"
cap layout_setblock_warm  "execute in minecraft:the_nether run setblock $MK_X $MK_Y $MK_Z minecraft:gold_block"
cap layout_marker_before  "execute in minecraft:the_nether if block $MK_X $MK_Y $MK_Z minecraft:gold_block"

MARKER_OK=0; passed layout_marker_before && MARKER_OK=1
if [ "$MARKER_OK" = 1 ]; then
  verdict "nether-writable" 1 "a marker block can be placed and read back in the_nether from rcon"
else
  verdict "nether-writable" 0 "could not place/read a marker in the_nether — probes 1's reset half is unprovable"
fi

if [ "$DO_RESET" = 1 ]; then
  say "running run_stages.sh's own world teardown, then regenerating with the SAME seed"
  reset_world gen-a
  start_side
  DIMS_B="$(dim_dirs)"; SIB_B="$(sibling_dirs)"
  say "after reset, world/dimensions/minecraft/: ${DIMS_B:-<none>}"
  say "after reset, sibling dirs: ${SIB_B:-<none>}"
  cap layout_forceload2    "execute in minecraft:the_nether run forceload add $MK_X $MK_Z"
  cap layout_marker_after  "execute in minecraft:the_nether if block $MK_X $MK_Y $MK_Z minecraft:gold_block"
  if [ "$MARKER_OK" = 1 ]; then
    if passed layout_marker_after; then
      verdict "nether-reset" 0 "the marker SURVIVED the world reset — a 'fresh' nether is the last rollout's"
    else
      verdict "nether-reset" 1 "the marker is gone after the reset — nether storage regenerates with world/"
    fi
  else
    verdict "nether-reset" 0 "inconclusive: no marker was ever planted (see nether-writable)"
  fi
  case " $DIMS_B " in
    *" the_nether "*) case " $DIMS_B " in
        *" the_end "*) verdict "dims-on-disk" 1 "fresh world carries dimensions/minecraft/{$DIMS_B}; no sibling world_nether/world_the_end (${SIB_B:-none})" ;;
        *) verdict "dims-on-disk" 0 "the_end missing from a fresh world: '$DIMS_B'" ;;
      esac ;;
    *) verdict "dims-on-disk" 0 "the_nether missing from a fresh world: '$DIMS_B'" ;;
  esac
else
  say "--no-reset: skipping the teardown half"
fi
echo

# ============================================================================
# bot join — brain-held, no LLM, no decision ever taken
# ============================================================================
echo "--- bot join (brain-held) ---"
GO="$(mktemp -d)/go"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$PROBE_USER" \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/bot.log" 2>&1 &
BOT_PID=$!
JOINED=0
for _ in $(seq 1 90); do rcon list | grep -q "$PROBE_USER" && { JOINED=1; break; }; sleep 2; done
verdict "join" "$JOINED" "brain-held bot '$PROBE_USER' on :$PORT"
[ "$JOINED" = 1 ] || { echo; echo "cannot continue without a body — see $OUT/bot.log"; exit 1; }
sleep 6

cap join_pos_overworld  "data get entity $PROBE_USER Pos"
cap join_dim_overworld  "data get entity $PROBE_USER Dimension"
read -r OFX OFY OFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${REPLY[join_pos_overworld]}" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
[ -n "${OFZ:-}" ] || { echo "FAIL  anchor  could not parse the overworld Pos"; exit 1; }
OX="$(floor_i "$OFX")"; OY="$(floor_i "$OFY")"; OZ="$(floor_i "$OFZ")"
say "overworld anchor: $OX $OY $OZ"
# The naive nether target: the 8:1 link every player knows, at the same Y.
NX="$(awk -v v="$OX" 'BEGIN{printf "%d", (v>=0?int(v/8):int(v/8)-((v%8)!=0))}')"
NZ="$(awk -v v="$OZ" 'BEGIN{printf "%d", (v>=0?int(v/8):int(v/8)-((v%8)!=0))}')"
NY="$OY"
say "naive nether target: $NX $NY $NZ"
cap join_forceload "execute in minecraft:the_nether run forceload add $((NX-16)) $((NZ-16)) $((NX+16)) $((NZ+16))"
echo

# ============================================================================
# 2. TP — does `execute in <dim> run tp` move an already-joined body?
# ============================================================================
echo "--- 2. tp into the nether (naive, no carve) ---"
# What is actually AT the naive landing block? This is probe 6's evidence.
for b in air lava netherrack basalt blackstone soul_sand nether_bricks nether_wart_block; do
  cap "land_$b" "execute in minecraft:the_nether if block $NX $NY $NZ minecraft:$b"
done
LAND="unidentified"
for b in air lava netherrack basalt blackstone soul_sand nether_bricks nether_wart_block; do
  passed "land_$b" && { LAND="$b"; break; }
done
say "naive landing block reads as: $LAND"

# Health BEFORE the tp. Sampling only after it was the first version's bug:
# the body fell 14 blocks on landing and arrived at 10/20 hp, then peaceful
# regeneration put it back to 20 inside the 12 s window, so "health held" was
# read off a wound that had already closed. A landing is judged against the
# body that stepped in, not against the body a few seconds later.
cap tp_health0 "data get entity $PROBE_USER Health"
cap tp_naive   "execute in minecraft:the_nether run tp $PROBE_USER $NX $NY $NZ"
sleep 2
cap tp_dim     "data get entity $PROBE_USER Dimension"
cap tp_pos     "data get entity $PROBE_USER Pos"
cap tp_health1 "data get entity $PROBE_USER Health"
sleep 12
cap tp_dim2     "data get entity $PROBE_USER Dimension"
cap tp_health2  "data get entity $PROBE_USER Health"
cap tp_online   "list"

IN_NETHER=0
case "${REPLY[tp_dim]}" in *the_nether*) IN_NETHER=1 ;; esac
if [ "$IN_NETHER" = 1 ]; then
  verdict "tp-moves-body" 1 "the joined azalea body is in minecraft:the_nether after 'execute in … run tp'"
else
  verdict "tp-moves-body" 0 "the body did not change dimension: ${REPLY[tp_dim]}"
fi
H0="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[tp_health0]}" | tr -d 'f' | head -1 || echo '')"
H1="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[tp_health1]}" | tr -d 'f' | head -1 || echo '')"
H2="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[tp_health2]}" | tr -d 'f' | head -1 || echo '')"
# Where did he actually END UP? A tp to a coordinate with nothing under it
# succeeds and then the body falls; the requested Y and the resting Y are two
# different facts and only the second one describes the join point.
LAND_Y="$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${REPLY[tp_pos]}" | tr -d 'd' | sed -n 2p || echo '')"
DROP="$(awk -v a="$NY" -v b="${LAND_Y:-$NY}" 'BEGIN{d=a-b; printf "%d", (d<0?-d:d)}')"
say "health across the tp: ${H0:-?} -> ${H1:-?} (2s) -> ${H2:-?} (14s); asked for y=$NY, came to rest at y=${LAND_Y:-?} (drop ${DROP})"
if [ -n "$H1" ] && [ "$DROP" -le 1 ] \
   && awk -v a="${H0:-0}" -v b="${H1:-0}" 'BEGIN{exit !(b >= a && b > 0)}'; then
  verdict "naive-landing-safe" 1 "raw tp into '$LAND' cost nothing (${H0} -> ${H1} hp) and landed on the requested block — AT THIS SPOT ONLY (one seed, one column: not a general licence)"
else
  verdict "naive-landing-safe" 0 "raw tp into '$LAND': ${H0:-?} -> ${H1:-?} hp, fell ${DROP} block(s) below the requested y=$NY — the runner MUST build a floor and carve before the body exists there"
fi

# The runner's settle probe + JOIN_X anchor, re-run in the nether: does the
# thing that anchors every site fill and every in_box box still work here?
say "re-running the runner's settle probe / join anchor in the nether"
SETTLED=0
for _ in $(seq 1 10); do
  G="$(rcon "data get entity $PROBE_USER OnGround" || true)"
  PA="$(rcon "data get entity $PROBE_USER Pos" || true)"
  sleep 1
  PB="$(rcon "data get entity $PROBE_USER Pos" || true)"
  case "$G" in *": 1b"*) [ -n "$PA" ] && [ "$PA" = "$PB" ] && { SETTLED=1; break; } ;; esac
done
REPLY[settle_onground]="${G:-<no reply>}"; REPLY[settle_pos]="${PB:-<no reply>}"
printf '%s\t%s\t%s\n' settle_onground "data get entity $PROBE_USER OnGround" "${G:-<no reply>}" >> "$OUT/replies.tsv"
printf '%s\t%s\t%s\n' settle_pos "data get entity $PROBE_USER Pos" "${PB:-<no reply>}" >> "$OUT/replies.tsv"
read -r JFX JFY JFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${PB:-}" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
if [ "$SETTLED" = 1 ] && [ -n "${JFZ:-}" ]; then
  JX="$(floor_i "$JFX")"; JY="$(floor_i "$JFY")"; JZ="$(floor_i "$JFZ")"
  verdict "join-anchor" 1 "settle probe passed in the nether; anchor floors to $JX $JY $JZ (NETHER coords — every join-relative box is now in that frame)"
else
  JX="$NX"; JY="$NY"; JZ="$NZ"
  verdict "join-anchor" 0 "the runner's settle probe never passed in the nether (OnGround='${G:-<no reply>}') — an unmodified runner would die 'bot never settled before go'"
fi
echo

# ============================================================================
# 6. SAFE JOIN POINT — the minimum purge-and-carve
# ============================================================================
echo "--- 6. purge-and-carve, then land again ---"
# mine:*'s pattern, in-dimension: purge the hazard, purge AGAIN and require the
# second pass to match nothing, then carve a pocket with a floor under it.
CARVE_OK=1
for kind in lava water; do
  rcon "execute in minecraft:the_nether run fill $((NX-6)) $((NY-2)) $((NZ-6)) $((NX+6)) $((NY+4)) $((NZ+6)) minecraft:netherrack replace minecraft:$kind" >/dev/null 2>&1 || true
  cap "carve_purge_$kind" "execute in minecraft:the_nether run fill $((NX-6)) $((NY-2)) $((NZ-6)) $((NX+6)) $((NY+4)) $((NZ+6)) minecraft:netherrack replace minecraft:$kind"
  # "Successfully filled N block(s)" means the hazard was STILL there on the
  # second pass. Do not match on "filled" alone: the clean answer on this
  # generation is "No blocks were filled", which contains it — the first
  # version of this check read every clean purge as a failure. run_stages.sh's
  # mine:* purge carries the same `*"filled"*` pattern and the same hazard.
  case "${REPLY[carve_purge_$kind]}" in *"Successfully filled"*) CARVE_OK=0 ;; esac
done
cap carve_floor  "execute in minecraft:the_nether run fill $((NX-1)) $((NY-1)) $((NZ-1)) $((NX+1)) $((NY-1)) $((NZ+1)) minecraft:netherrack"
cap carve_pocket "execute in minecraft:the_nether run fill $((NX-1)) $NY $((NZ-1)) $((NX+1)) $((NY+2)) $((NZ+1)) minecraft:air"
cap carve_tp     "execute in minecraft:the_nether run tp $PROBE_USER $NX $NY $NZ"
sleep 2
cap carve_health1 "data get entity $PROBE_USER Health"
sleep 15
cap carve_health2 "data get entity $PROBE_USER Health"
cap carve_dim     "data get entity $PROBE_USER Dimension"
C1="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[carve_health1]}" | tr -d 'f' | head -1 || echo '')"
C2="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[carve_health2]}" | tr -d 'f' | head -1 || echo '')"
if [ "$CARVE_OK" = 1 ] && [ -n "$C2" ] && awk -v a="${C1:-0}" -v b="${C2:-0}" 'BEGIN{exit !(b >= a && b > 0)}' \
   && case "${REPLY[carve_dim]}" in *the_nether*) true ;; *) false ;; esac; then
  verdict "carve-join" 1 "purge(lava,water, doubled)+floor+3x3x3 carve holds him at ${C2} hp for 15s in the nether"
else
  verdict "carve-join" 0 "carve did not produce a safe stand: purge_clean=$CARVE_OK hp ${C1:-?}->${C2:-?} dim=${REPLY[carve_dim]}"
fi

# Re-anchor on where he ACTUALLY is now. If the naive landing killed him he
# respawned in the overworld, and probe 3 would otherwise test nether-frame
# coordinates against an overworld body and report nonsense.
cap carve_pos "data get entity $PROBE_USER Pos"
read -r CFX CFY CFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${REPLY[carve_pos]}" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
if [ -n "${CFZ:-}" ]; then
  JX="$(floor_i "$CFX")"; JY="$(floor_i "$CFY")"; JZ="$(floor_i "$CFZ")"
fi
say "probe-3 anchor: $JX $JY $JZ (dimension per ${REPLY[carve_dim]})"
echo

# ============================================================================
# 3. CROSS-DIMENSION PROBE READS
# ============================================================================
echo "--- 3. do the runner's probes still read? ---"
# in_box's exact mechanism, unprefixed: the rcon console executes in the
# OVERWORLD, so this positions in the overworld at nether coordinates.
cap probe_inbox_bare "execute positioned $((JX-1)) $((JY-1)) $((JZ-1)) if entity @a[name=$PROBE_USER,dx=2,dy=3,dz=2]"
cap probe_inbox_in   "execute in minecraft:the_nether positioned $((JX-1)) $((JY-1)) $((JZ-1)) if entity @a[name=$PROBE_USER,dx=2,dy=3,dz=2]"
# blocks_clear's exact mechanism, unprefixed and prefixed.
cap probe_block_bare "execute if block $JX $((JY-1)) $JZ minecraft:netherrack"
cap probe_block_in   "execute in minecraft:the_nether if block $JX $((JY-1)) $JZ minecraft:netherrack"
# near_probe's mechanism: `at <entity>` carries the ENTITY's dimension.
cap probe_at_entity  "execute at $PROBE_USER if entity @a[name=$PROBE_USER,distance=..2]"
# build_site's mechanism: does `execute at <player> run fill` follow him?
cap probe_at_fill    "execute at $PROBE_USER run setblock ~ ~4 ~ minecraft:gold_block"
cap probe_at_fill_nether "execute in minecraft:the_nether if block $JX $((JY+4)) $JZ minecraft:gold_block"
cap probe_at_fill_over   "execute if block $JX $((JY+4)) $JZ minecraft:gold_block"

if passed probe_inbox_in && ! passed probe_inbox_bare; then
  verdict "in_box-needs-in" 1 "the in_box/entity_in_box mechanism reads FALSE unprefixed and TRUE with 'in minecraft:the_nether' — 'execute positioned' MUST be prefixed"
elif passed probe_inbox_in && passed probe_inbox_bare; then
  verdict "in_box-needs-in" 0 "both forms passed — the unprefixed probe is matching something it should not; investigate before trusting either"
else
  verdict "in_box-needs-in" 0 "the prefixed form did not pass: ${REPLY[probe_inbox_in]}"
fi

if passed probe_block_in && ! passed probe_block_bare; then
  verdict "if_block-needs-in" 1 "blocks_clear's 'execute if block' reads the OVERWORLD unprefixed; 'in <dim>' fixes it"
else
  verdict "if_block-needs-in" 0 "bare='${REPLY[probe_block_bare]}' in='${REPLY[probe_block_in]}' — not the clean per-dimension split"
fi

passed probe_at_entity \
  && verdict "at-entity-follows" 1 "'execute at <player>' carries his dimension — near_probe needs no change" \
  || verdict "at-entity-follows" 0 "'execute at <player>' did not find him: ${REPLY[probe_at_entity]}"

if passed probe_at_fill_nether && ! passed probe_at_fill_over; then
  verdict "at-fill-follows" 1 "'execute at <player> run setblock ~ ~4 ~' landed in the NETHER — every existing build_site fill follows him across dimensions unchanged"
else
  verdict "at-fill-follows" 0 "nether='${REPLY[probe_at_fill_nether]}' overworld='${REPLY[probe_at_fill_over]}' — the site builder's anchor does NOT follow"
fi

# Scoreboard: stat criteria are per-player counters, not per-dimension. If
# they froze in the nether, every `stat` milestone and guard would be blind.
rcon "scoreboard objectives remove pd_play" >/dev/null 2>&1 || true
cap sb_add "scoreboard objectives add pd_play minecraft.custom:minecraft.play_time"
sleep 1
cap sb_get1 "scoreboard players get $PROBE_USER pd_play"
sleep 8
cap sb_get2 "scoreboard players get $PROBE_USER pd_play"
S1="$(grep -oE 'has [0-9]+' <<<"${REPLY[sb_get1]}" | grep -oE '[0-9]+' | head -1 || echo 0)"
S2="$(grep -oE 'has [0-9]+' <<<"${REPLY[sb_get2]}" | grep -oE '[0-9]+' | head -1 || echo 0)"
if [ "${S2:-0}" -gt "${S1:-0}" ]; then
  verdict "scoreboard-in-nether" 1 "play_time advanced $S1 -> $S2 with the player in the nether — stat milestones/guards are dimension-blind and need no change"
else
  verdict "scoreboard-in-nether" 0 "play_time did not advance ($S1 -> $S2) — stat probes may be dimension-sensitive"
fi
echo

# ============================================================================
# 4. dimension_is — is there an honest "he is standing in the nether"?
# ============================================================================
echo "--- 4. a dimension_is predicate ---"
cap dim_selector   "execute if entity @a[name=$PROBE_USER,dimension=minecraft:the_nether]"
cap dim_in_nopos   "execute in minecraft:the_nether if entity @a[name=$PROBE_USER]"
cap dim_in_overwld "execute in minecraft:overworld if entity @a[name=$PROBE_USER]"
cap dim_in_dist    "execute in minecraft:the_nether positioned $JX $JY $JZ if entity @a[name=$PROBE_USER,distance=..8]"
cap dim_in_dist_ow "execute in minecraft:overworld positioned $JX $JY $JZ if entity @a[name=$PROBE_USER,distance=..8]"
cap dim_nbt        "data get entity $PROBE_USER Dimension"

if passed dim_selector; then
  verdict "dimension-selector" 1 "@a[dimension=…] is accepted on this server generation"
else
  verdict "dimension-selector" 0 "@a[dimension=…] is NOT usable: ${REPLY[dim_selector]}"
fi
if passed dim_in_nopos && passed dim_in_overwld; then
  verdict "in-without-position" 0 "TRAP: 'execute in <dim> if entity @a[name=…]' passes in BOTH dimensions — an unpositioned selector is not dimension-scoped and would make dimension_is always true"
elif passed dim_in_nopos && ! passed dim_in_overwld; then
  verdict "in-without-position" 1 "'execute in <dim> if entity @a[name=…]' is dimension-scoped on its own"
else
  verdict "in-without-position" 0 "inconclusive: nether='${REPLY[dim_in_nopos]}' overworld='${REPLY[dim_in_overwld]}'"
fi
if passed dim_in_dist && ! passed dim_in_dist_ow; then
  verdict "dimension_is-candidate" 1 "'execute in <dim> positioned <x y z> if entity @a[name=…,distance=..N]' is TRUE in the nether and FALSE in the overworld — a usable dimension_is"
else
  verdict "dimension_is-candidate" 0 "nether='${REPLY[dim_in_dist]}' overworld='${REPLY[dim_in_dist_ow]}'"
fi
case "${REPLY[dim_nbt]}" in
  *the_nether*) verdict "dimension-nbt" 1 "'data get entity <p> Dimension' names the dimension outright — the cheapest dimension_is, one rcon, no coordinates" ;;
  *) verdict "dimension-nbt" 0 "Dimension NBT did not name the nether: ${REPLY[dim_nbt]}" ;;
esac
echo

# ============================================================================
# 5. CLOCK — time / weather while the player is in the nether
# ============================================================================
echo "--- 5. time and weather in another dimension ---"
# `time query day` is the runner's own dawn probe (day_tick()); `time query
# daytime` is NOT a thing on this generation ("Can't find element
# 'minecraft:daytime' of type 'minecraft:timeline'"), which the first version
# of this probe asked for and then read as an inconclusive result.
cap clock_before   "time query day"
cap clock_set_in   "execute in minecraft:the_nether run time set 18000"
cap clock_after    "time query day"
cap clock_query_in "execute in minecraft:the_nether run time query day"
cap wx_set_in      "execute in minecraft:the_nether run weather thunder"
cap wx_set_bare    "weather clear"
T_BEFORE="$(grep -oE '[0-9]+ tick' <<<"${REPLY[clock_before]}" | grep -oE '[0-9]+' | head -1 || echo '')"
T_AFTER="$(grep -oE '[0-9]+ tick' <<<"${REPLY[clock_after]}" | grep -oE '[0-9]+' | head -1 || echo '')"
say "overworld day tick: ${T_BEFORE:-?} -> ${T_AFTER:-?} across an in-the_nether 'time set 18000'"
# "There is no default clock in dimension minecraft:the_nether" is a rejection
# that contains none of the usual error words — match it by name.
if grep -qiE 'unknown|incorrect|incomplete|error|cannot|no default clock' <<<"${REPLY[clock_set_in]}"; then
  verdict "time-in-nether" 1 "REJECTED in the nether: '${REPLY[clock_set_in]}' — while the BARE 'time query day' still answers '${REPLY[clock_before]}'. So a dawn milestone on a nether stage is not an error, it is the OVERWORLD sun read from a dimension that has none: the linter must reject dawn outside the overworld, because the runner cannot"
elif [ "${T_AFTER:-x}" = "18000" ] || [ "${T_AFTER:-x}" != "${T_BEFORE:-y}" ]; then
  verdict "time-in-nether" 1 "ACCEPTED but applied to the OVERWORLD clock (${T_BEFORE:-?} -> ${T_AFTER:-?}) — the nether has no daylight cycle, so a dawn milestone there measures the overworld and must be linter-rejected"
else
  verdict "time-in-nether" 0 "inconclusive: reply '${REPLY[clock_set_in]}', daytime unchanged ${T_BEFORE:-?} -> ${T_AFTER:-?}"
fi
if grep -qiE 'unknown|incorrect|incomplete|error|cannot' <<<"${REPLY[wx_set_in]}"; then
  verdict "weather-in-nether" 1 "REJECTED in the nether: ${REPLY[wx_set_in]}"
else
  verdict "weather-in-nether" 1 "ACCEPTED (reply: ${REPLY[wx_set_in]}) — weather is an overworld property; a nether site must not depend on it"
fi
echo

# ============================================================================
# 7. THE END — the same six questions, one dimension over. The end's hazard is
#    not lava, it is the VOID: a tp to a coordinate off the central island is
#    a fall with no floor at the bottom of it.
# ============================================================================
echo "--- 7. the_end ---"
EX=0; EY=80; EZ=0
cap end_forceload "execute in minecraft:the_end run forceload add $((EX-16)) $((EZ-16)) $((EX+16)) $((EZ+16))"
cap end_air       "execute in minecraft:the_end if block $EX $EY $EZ minecraft:air"
cap end_floor     "execute in minecraft:the_end run fill $((EX-1)) $((EY-1)) $((EZ-1)) $((EX+1)) $((EY-1)) $((EZ+1)) minecraft:end_stone"
cap end_pocket    "execute in minecraft:the_end run fill $((EX-1)) $EY $((EZ-1)) $((EX+1)) $((EY+2)) $((EZ+1)) minecraft:air"
cap end_tp        "execute in minecraft:the_end run tp $PROBE_USER $EX $EY $EZ"
sleep 2
cap end_dim       "data get entity $PROBE_USER Dimension"
cap end_pos       "data get entity $PROBE_USER Pos"
cap end_health1   "data get entity $PROBE_USER Health"
sleep 15
cap end_health2   "data get entity $PROBE_USER Health"
cap end_dim2      "data get entity $PROBE_USER Dimension"
cap end_inbox     "execute in minecraft:the_end positioned $((EX-1)) $((EY-1)) $((EZ-1)) if entity @a[name=$PROBE_USER,dx=2,dy=3,dz=2]"
E1="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[end_health1]}" | tr -d 'f' | head -1 || echo '')"
E2="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[end_health2]}" | tr -d 'f' | head -1 || echo '')"
if case "${REPLY[end_dim2]}" in *the_end*) true ;; *) false ;; esac \
   && [ -n "$E2" ] && awk -v b="${E2:-0}" 'BEGIN{exit !(b > 0)}'; then
  verdict "end-join" 1 "floor+carve+tp puts him in minecraft:the_end at ${E2} hp for 15s — the end takes exactly the nether's treatment with end_stone for netherrack"
else
  verdict "end-join" 0 "end join did not hold: dim='${REPLY[end_dim2]}' hp ${E1:-?}->${E2:-?}"
fi
passed end_inbox \
  && verdict "end-probes" 1 "'execute in minecraft:the_end positioned … if entity' reads him — the in_box mechanism is per-dimension in the end too" \
  || verdict "end-probes" 0 "the in_box mechanism did not read him in the end: ${REPLY[end_inbox]}"
echo

# ---- teardown of the probe's own edits (idempotency) -------------------------
rcon "execute in minecraft:the_nether run forceload remove all" >/dev/null 2>&1 || true
rcon "execute in minecraft:the_end run forceload remove all" >/dev/null 2>&1 || true
rcon "scoreboard objectives remove pd_play" >/dev/null 2>&1 || true

echo "verbatim replies: $OUT/replies.tsv"
echo
if [ "$FAILS" = 0 ]; then
  echo "ALL PASS — B2 is plumbing, not a blocker: dimension work can start."
else
  echo "$FAILS FAILURE(S). Read the verbatim replies: a FAIL here is either a"
  echo "thing run_stages.sh must learn before a nether/end stage can be authored,"
  echo "or a CANDIDATE MECHANISM that does not exist on this server generation"
  echo "(dimension-selector, in-without-position) — those two are negative"
  echo "results, and the passing candidate next to them is the answer."
fi
