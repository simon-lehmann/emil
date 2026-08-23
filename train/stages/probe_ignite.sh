#!/usr/bin/env bash
# probe_ignite.sh — PRE-3: portal ignition wiring, measured (PROBE-IGNITE,
# runner-debt wave 2026-08-07). The portal family's four held rungs
# (portal_ignite_t1, portal_build_t2, portal_cast_t0, portal_cast_t1) all gate
# on questions no rollout has ever asked the server, and a failed 900 s rollout
# is the expensive way to ask them. This probe asks them with a scripted mock
# brain (eval/mock_llm.py — GPU-free) in four arms, per ladders/portal.json
# predecessors[2]:
#
#   IGNITION-SUNKEN  the canonical sunken frame (bottom row flush at y-1),
#                    unlit; use{hand,FlintAndSteel,<x+5,y-1,z+0>} from FIVE
#                    stances — standing IN the interior cell, and 1/2/3/5
#                    blocks west of the plane. After each, read the six
#                    interior cells for minecraft:nether_portal. RECORD WHICH
#                    LIT. Prediction: all five (the flush bottom row exposes
#                    only its top face; a miss gets azalea's fabricated
#                    Direction::Up, same interior cell either way).
#   IGNITION-RAISED  the same five stances against a frame whose bottom row
#                    sits ON the footing (interior y+1..y+3). Prediction: the
#                    inside stance lights, the far stand-offs do not (the ray
#                    hits the west face; fire lands on the platform).
#                    portal_build_t2 permits BOTH registers, so both must be
#                    measured or its batch is unreadable.
#   POUR             portal_cast_t0's shelled-flush lava pool, verbatim; a
#                    real bot use{hand,water_bucket,<pool cell>} — never a
#                    setblock — then count obsidian over the pool box.
#   FILL             an empty bucket issued at a scaffolded water source;
#                    the arm portal_cast_t1's FIRST body call rests on. Reads
#                    the inventory for the WaterBucket.
#
# Pass condition (ladders/portal.json:64): portal_through rungs 1-2 are
# authorable iff the sunken register lights from the inside stance AND from at
# least one stand-off; the cast rungs are enabled iff POUR converts the pool
# and FILL returns a WaterBucket. If the sunken register lights ONLY from
# inside, that is a second predecessor of PRE-1's shape — say so (this probe
# says it in its summary), never author around it.
#
# Mechanics note: stances are entered by rcon tp, not goto — the measurement
# is the USE CALL's ignition geometry, and pathfinding noise would blur which
# stance a strike came from. The use itself is always a real bot call. Each
# stance runs its own one-call mock script on the same port (the brain POSTs
# per request, so swapping the server between stances is invisible to it);
# the frame resets to unlit between stances.
#
# Usage: ./train/stages/probe_ignite.sh [--side a] [--stance-s 30] [--keep]
# PASS/FAIL per arm on stdout; evidence lands in results/ignite-<stamp>/.
# Nothing here writes a stamp another script obeys — the output is evidence
# for taxonomy.json's PRE-3 probe gate and the portal needs_human rows.

set -euo pipefail

SIDE="a"; STANCE_S=30; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --stance-s) STANCE_S="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"
command -v jq >/dev/null || { echo "jq not found on PATH" >&2; exit 2; }

# Same side table as run_stages.sh (a-p, :25570 skipped = speccam ViaProxy).
declare -A ALL_CTR=(  [a]=mc-stage-a [b]=mc-stage-b [c]=mc-stage-c [d]=mc-stage-d
                      [e]=mc-stage-e [f]=mc-stage-f [g]=mc-stage-g [h]=mc-stage-h
                      [i]=mc-stage-i [j]=mc-stage-j [k]=mc-stage-k [l]=mc-stage-l
                      [m]=mc-stage-m [n]=mc-stage-n [o]=mc-stage-o [p]=mc-stage-p )
declare -A ALL_PORT=( [a]=25567 [b]=25568 [c]=25569 [d]=25571
                      [e]=25572 [f]=25573 [g]=25574 [h]=25575
                      [i]=25576 [j]=25577 [k]=25578 [l]=25579
                      [m]=25580 [n]=25581 [o]=25582 [p]=25583 )
CTR="${ALL_CTR[$SIDE]:-}"; PORT="${ALL_PORT[$SIDE]:-}"
[ -n "$CTR" ] || { echo "unknown side '$SIDE' (a-p)" >&2; exit 2; }

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_ignite since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

USER_NAME="ProbeIgnite"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/ignite-$STAMP"
mkdir -p "$OUT"
MOCK_PORT=$(( PORT - 17400 ))
FAILS=0

say()  { echo "probe: $*"; }
ctr_of() { # block coordinate -> its center ("-4" -> "-3.5"; ".5"-appending is wrong for negatives)
  awk -v v="$1" 'BEGIN{printf "%.1f", v + 0.5}'
}
verdict() { # name ok detail
  if [ "$2" = 1 ]; then echo "PASS  $1  $3"; else echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)); fi
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
rcon_ok() { # cmd expect what — a scaffold step that silently failed is a lying probe
  local out; out="$(rcon "$1" || true)"
  case "$out" in *"$2"*) return 0 ;; esac
  echo "scaffold failed ($3): '$1' -> '${out:-<no reply>}'" >&2
  exit 1
}

cleanup() {
  [ -n "${BOT_PID:-}" ] && kill -TERM "-$BOT_PID" 2>/dev/null || true
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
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

rcon_ok "gamerule send_command_feedback false" "false" "send_command_feedback"
rcon_ok "gamerule log_admin_commands false" "false" "log_admin_commands"
rcon_ok "difficulty peaceful" "ifficulty" "difficulty"
rcon_ok "time set 1000" "tick(s)" "time"
rcon_ok "weather clear" "Set the weather" "weather"

# ---- the bot joins first: every coordinate below is anchored on where it lands
GO="$(mktemp -d)/go"
say "launching brain-held bot '$USER_NAME' (mock brain per stance on :$MOCK_PORT)"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$USER_NAME" \
  LLM_BASE_URL="http://127.0.0.1:$MOCK_PORT/v1" LLM_MODEL=mock-oracle \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/bot.log" 2>&1 &
BOT_PID=$!
JOINED=0
for _ in $(seq 1 90); do rcon list | grep -q "$USER_NAME" && { JOINED=1; break; }; sleep 2; done
[ "$JOINED" = 1 ] || { echo "FAIL  join  bot never joined — see $OUT/bot.log"; exit 1; }

sleep 6
POS="$(rcon "data get entity $USER_NAME Pos")"
read -r FX FY FZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$POS" | tr -d 'd' | head -3 | tr '\n' ' ')"
[ -n "${FZ:-}" ] || { echo "FAIL  anchor  could not parse position from '$POS'"; exit 1; }
X="$(awk -v v="$FX" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
Y="$(awk -v v="$FY" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
Z="$(awk -v v="$FZ" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
say "anchor: $X $Y $Z"

# One flat working pad under everything (the ignition question is geometry,
# not terrain), releasing the brain onto it once; each stance then swaps the
# mock script it answers to.
rcon_ok "fill $((X-12)) $((Y-3)) $((Z-8)) $((X+10)) $((Y-1)) $((Z+8)) minecraft:stone" "block" "pad"
rcon_ok "fill $((X-12)) $Y $((Z-8)) $((X+10)) $((Y+6)) $((Z+8)) minecraft:air" "block" "pad air"
: > "$GO"

# ---- per-stance machinery ----------------------------------------------------
# The mock serves exactly one use call then idles; we kill it and mount the
# next stance's script on the same port. The bot just POSTs per turn, so the
# swap is invisible to it. STANCE_S bounds each stance's wall clock.
run_stance() { # script-json-body label
  [ -n "${MOCK_PID:-}" ] && { kill "$MOCK_PID" 2>/dev/null || true; wait "$MOCK_PID" 2>/dev/null || true; }
  printf '%s' "$1" > "$OUT/script-$2.json"
  python3 "$REPO_DIR/eval/mock_llm.py" --script "$OUT/script-$2.json" --port "$MOCK_PORT" \
    --trace "$OUT/mock-trace-$2.jsonl" >>"$OUT/mock.log" 2>&1 &
  MOCK_PID=$!
  local up=0
  for _ in $(seq 1 15); do
    kill -0 "$MOCK_PID" 2>/dev/null || break
    ss -ltn 2>/dev/null | grep -q ":$MOCK_PORT " && { up=1; break; }
    sleep 1
  done
  [ "$up" = 1 ] || { echo "FAIL  mock  never bound :$MOCK_PORT for $2 — see $OUT/mock.log"; exit 1; }
  sleep "$STANCE_S"
}

portal_cells() { # -> how many of the six interior cells hold nether_portal
  # Interior column x+5, y..y+dy over z..z+1; caller sets IY0 (y offset of the
  # interior's bottom row: 0 sunken, 1 raised).
  local n=0 dy dz
  for dy in 0 1 2; do
    for dz in 0 1; do
      case "$(rcon "execute if block $((X+5)) $((Y+IY0+dy)) $((Z+dz)) minecraft:nether_portal" || true)" in
        *"Test passed"*|*passed*) n=$((n+1)) ;;
      esac
    done
  done
  echo "$n"
}

# Frame builders. Both registers share the 5x5 footing; the sunken frame's
# bottom row REPLACES the footing row at y-1 (flush), the raised one sits on
# it at y+0. Interior carved to air = unlit.
build_sunken() {
  rcon_ok "fill $((X+3)) $((Y-1)) $((Z-2)) $((X+7)) $((Y-1)) $((Z+2)) minecraft:obsidian" "block" "footing"
  rcon_ok "fill $((X+5)) $((Y-1)) $((Z-1)) $((X+5)) $((Y+3)) $((Z+2)) minecraft:obsidian" "block" "sunken frame"
  rcon_ok "fill $((X+5)) $Y $Z $((X+5)) $((Y+2)) $((Z+1)) minecraft:air" "block" "sunken interior"
}
build_raised() {
  rcon_ok "fill $((X+3)) $((Y-1)) $((Z-2)) $((X+7)) $((Y-1)) $((Z+2)) minecraft:obsidian" "block" "footing"
  rcon_ok "fill $((X+5)) $Y $((Z-1)) $((X+5)) $((Y+4)) $((Z+2)) minecraft:obsidian" "block" "raised frame"
  rcon_ok "fill $((X+5)) $((Y+1)) $Z $((X+5)) $((Y+3)) $((Z+1)) minecraft:air" "block" "raised interior"
}
clear_frames() {
  rcon "fill $((X+3)) $((Y-1)) $((Z-2)) $((X+7)) $((Y+5)) $((Z+2)) minecraft:air" >/dev/null 2>&1 || true
  rcon_ok "fill $((X+3)) $((Y-1)) $((Z-2)) $((X+7)) $((Y-1)) $((Z+2)) minecraft:stone" "block" "pad restore"
}

ignition_arm() { # register-label build-fn strike-y iy0 stand-y
  local label="$1" build="$2" strike_y="$3" stand_y="$5"
  IY0="$4"
  local -a stance_x=( "$((X+5))" "$((X+4))" "$((X+3))" "$((X+2))" "$X" )
  local -a stance_nm=( inside west1 west2 west3 west5 )
  local lit=""
  local i sx
  for i in 0 1 2 3 4; do
    sx="${stance_x[$i]}"
    "$build"
    # The inside stance stands in the interior bottom cell; stand-offs on the pad.
    if [ "$i" = 0 ]; then
      rcon_ok "tp $USER_NAME $(ctr_of $((X+5))) $((Y+IY0)) $(ctr_of $Z)" "Teleported" "tp ${stance_nm[$i]}"
    else
      rcon_ok "tp $USER_NAME $(ctr_of $sx) $stand_y $(ctr_of $Z)" "Teleported" "tp ${stance_nm[$i]}"
    fi
    rcon_ok "clear $USER_NAME" "" "clear inv"
    rcon_ok "give $USER_NAME minecraft:flint_and_steel 1" "to $USER_NAME" "give flint"
    run_stance "$(jq -nc --arg t "$((X+5)),$strike_y,$Z" \
      '{comment: "ignite stance", default_hold_s: 0, steps: [
         {tool: "use", args: {intent: "hand", item: "FlintAndSteel", target: $t}, hold_s: 8},
         {tool: "end_turn", args: {}, hold_s: 600}]}')" "$label-${stance_nm[$i]}"
    local cells; cells="$(portal_cells)"
    say "$label ${stance_nm[$i]}: $cells/6 interior cells are nether_portal"
    [ "$cells" -gt 0 ] && lit="$lit ${stance_nm[$i]}"
    clear_frames
  done
  echo "$lit"
}

# ---- IGNITION-SUNKEN ---------------------------------------------------------
say "arm 1/4: IGNITION-SUNKEN (strike target $((X+5)),$((Y-1)),$Z)"
SUNKEN_LIT="$(ignition_arm sunken build_sunken "$((Y-1))" 0 "$Y")"
case "$SUNKEN_LIT" in
  *inside*west*)
    verdict "ignite-sunken" 1 "lit from:$SUNKEN_LIT — portal_through rungs 1-2 authorable (inside + >=1 stand-off)" ;;
  *inside*)
    verdict "ignite-sunken" 0 "lit ONLY from inside ($SUNKEN_LIT) — a second PRE-1-shaped predecessor; both portal_through rungs gate on it. Say so, never author around it." ;;
  *)
    verdict "ignite-sunken" 0 "lit from:${SUNKEN_LIT:-<nowhere>} — the canonical frame cannot be lit as designed" ;;
esac

# ---- IGNITION-RAISED ---------------------------------------------------------
# Measured for portal_build_t2's readability, not gated on a prediction: both
# registers' stance sets are evidence either way. The strike aims at the top
# face of the bottom row (y+0), the raised mirror of the sunken target.
say "arm 2/4: IGNITION-RAISED (strike target $((X+5)),$Y,$Z)"
RAISED_LIT="$(ignition_arm raised build_raised "$Y" 1 "$Y")"
verdict "ignite-raised" 1 "measured; lit from:${RAISED_LIT:-<nowhere>} (prediction was inside-only — whatever this line says is what portal_build_t2's comment must price)"

# ---- POUR --------------------------------------------------------------------
say "arm 3/4: POUR (portal_cast_t0's shelled-flush pool)"
rcon_ok "fill $((X+3)) $((Y-2)) $((Z-3)) $((X+8)) $((Y-1)) $((Z+3)) minecraft:stone" "block" "pool shell"
rcon_ok "fill $((X+4)) $((Y-1)) $((Z-2)) $((X+7)) $((Y-1)) $((Z+2)) minecraft:lava" "block" "pool lava"
rcon_ok "tp $USER_NAME $(ctr_of $((X+2))) $Y $(ctr_of $Z)" "Teleported" "tp pour"
rcon_ok "clear $USER_NAME" "" "clear inv"
rcon_ok "give $USER_NAME minecraft:water_bucket 1" "to $USER_NAME" "give water_bucket"
run_stance "$(jq -nc --arg t "$((X+4)),$((Y-1)),$Z" \
  '{comment: "pour", default_hold_s: 0, steps: [
     {tool: "use", args: {intent: "hand", item: "WaterBucket", target: $t}, hold_s: 10},
     {tool: "end_turn", args: {}, hold_s: 600}]}')" "pour"
OBS_N=0
for dx in 0 1 2 3; do for dz in -2 -1 0 1 2; do
  case "$(rcon "execute if block $((X+4+dx)) $((Y-1)) $((Z+dz)) minecraft:obsidian" || true)" in
    *"Test passed"*|*passed*) OBS_N=$((OBS_N+1)) ;;
  esac
done; done
[ "$OBS_N" -ge 1 ] \
  && verdict "pour" 1 "bot-issued pour converted the pool: $OBS_N/20 cells are obsidian (cast_t0's target is 8 — calibrate off this number)" \
  || verdict "pour" 0 "no obsidian in the pool box after the pour — the cast mechanic does not fire from a bot call"

# ---- FILL --------------------------------------------------------------------
say "arm 4/4: FILL (empty bucket at a scaffolded water source)"
rcon_ok "fill $((X-10)) $((Y-3)) $((Z-5)) $((X-6)) $((Y-1)) $((Z+5)) minecraft:stone" "block" "water shell"
rcon_ok "fill $((X-9)) $((Y-1)) $((Z-4)) $((X-7)) $((Y-1)) $((Z-2)) minecraft:water" "block" "water"
rcon_ok "tp $USER_NAME $(ctr_of $((X-6))) $Y $(ctr_of $((Z-3)))" "Teleported" "tp fill"
rcon_ok "clear $USER_NAME" "" "clear inv"
rcon_ok "give $USER_NAME minecraft:bucket 1" "to $USER_NAME" "give bucket"
run_stance "$(jq -nc --arg t "$((X-8)),$((Y-1)),$((Z-3))" \
  '{comment: "fill", default_hold_s: 0, steps: [
     {tool: "use", args: {intent: "hand", item: "Bucket", target: $t}, hold_s: 10},
     {tool: "end_turn", args: {}, hold_s: 600}]}')" "fill"
INV="$(rcon "data get entity $USER_NAME Inventory" || true)"
echo "$INV" > "$OUT/inventory.txt"
grep -q '"minecraft:water_bucket"' <<<"$INV" \
  && verdict "fill" 1 "you.holding came back a WaterBucket — portal_cast_t1's first body call works" \
  || verdict "fill" 0 "no water_bucket in the inventory after the fill call"

echo
say "summary: sunken lit from [${SUNKEN_LIT:-none}], raised lit from [${RAISED_LIT:-none}], pour=$OBS_N/20, evidence in $OUT"
say "next: paste the four verdict lines into taxonomy.json's PRE-3 probe gate (evidence + state) and the portal needs_human rows"
exit $([ "$FAILS" = 0 ] && echo 0 || echo 1)
