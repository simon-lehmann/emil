#!/usr/bin/env bash
# probe_portal.sh — does an already-joined azalea body survive a REAL nether
# portal transition? (BREADTH_PLAN portal family; the open risk named in
# portal_step_t0's own registry comment: "whether azalea survives a real
# portal transition is UNTESTED".)
#
# probe_dimensions.sh answered a DIFFERENT question. `execute in <dim> run tp`
# is a server-side move: the server relocates the entity and sends the client a
# respawn. A portal is the vanilla mechanic — PortalProcessor, the portal wait
# timer, destination search or destination CREATION, the platform build, the
# post-teleport cooldown — and only then the respawn packet, the chunk reload
# and the entity re-registration. Four W1 portal candidates and the shipped
# portal_step_t0 all complete on `dimension_is: the_nether`, i.e. on that exact
# code path. Nothing had ever run it.
#
# What this file does NOT test: azalea WALKING into the portal. That is the
# pathfinder's business and it is a capability question, not a mechanism one.
# The body is teleported ONTO the portal block and pinned there while the
# vanilla wait timer runs, so everything downstream of "an entity is inside a
# nether_portal block" is the real thing.
#
#   1. frame      the stage kit's own scaffold (4x5 obsidian, 2x3 carve, fire)
#                 — does it light, and do the interior cells read nether_portal
#   2. transit    pin the body in the portal; does Dimension flip to the_nether,
#                 and how long does the vanilla wait timer take
#   3. survive    after the flip: still connected, process alive, no panic in
#                 the log, body not frozen (Pos moves / OnGround reads), health
#   4. client     does AZALEA's own view follow? The obs the brain sees carries
#                 `you.dimension` straight off the WorldName component — a
#                 server that says the_nether while the client still says
#                 overworld is the entity-registry desync this probe exists for
#   5. landing    where did vanilla put him — did it CREATE a destination
#                 portal, and is the ground under him solid
#   6. return     the same trip backwards, because a one-way survival is not a
#                 family: pin him in the destination portal and come home
#
# The brain RUNS here (unlike probe_dimensions.sh / probe_tick.sh) because
# probe 4 has no other channel: `you.dimension` only exists inside an
# observation, and observations only exist when the brain is taking turns. So
# this probe DOES need the LLM endpoint. It never starts, stops or restarts it.
#
# Usage: ./train/stages/probe_portal.sh [--side a] [--keep]
# PASS/FAIL per probe on stdout with the verbatim reply underneath; every reply
# also lands in results/portal-<stamp>/replies.tsv, and the episode the brain
# wrote stays in results/portal-<stamp>/episodes/.
# This script writes NO stamp that another script obeys — its output is
# evidence, not a permission slip.

set -euo pipefail

SIDE="a"; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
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
ONLY_CTR="$CTR"

# ---- side ownership lock ----------------------------------------------------
LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_portal since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

# The stage user, because the episode this writes is read like a rollout's.
PROBE_USER="${MC_USERNAME:-Emil}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/portal-$STAMP"
mkdir -p "$OUT"
SEED="emil-probe-portal-fixed"
FAILS=0
: > "$OUT/replies.tsv"

. "$REPO_DIR/run/model_env.sh"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-emil-base}"

say()  { echo "probe: $*"; }
die_pin() { echo "FAIL  pin-target  $*"; exit 1; }
verdict() { # name ok detail
  if [ "$2" = 1 ]; then echo "PASS  $1  $3"; else echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)); fi
}
rcon() { docker exec "$ONLY_CTR" rcon-cli "$@" 2>/dev/null; }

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
# Centre of block N is N+0.5 — INCLUDING for negatives, where block -834 spans
# [-834, -833). Written as awk and not as "${n}.5" because string concatenation
# gives "-834.5", which is half a block the WRONG way and lands in block -835.
# That exact bug made the first run of this probe report `transit FAIL` after
# 60 s of pinning a body that was never inside the portal at all.
centre() { awk -v v="$1" 'BEGIN{printf "%.1f", v + 0.5}'; }
pos_of()  { rcon "data get entity $PROBE_USER Pos" || true; }
dim_of()  { rcon "data get entity $PROBE_USER Dimension" || true; }

cleanup() {
  [ -n "${BOT_PID:-}" ] && kill -TERM "-$BOT_PID" 2>/dev/null || true
  [ "$KEEP" = 1 ] || docker compose -f "$COMPOSE" stop "$ONLY_CTR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

start_side() {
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

reset_world() {  # run_stages.sh prepare_server's teardown, same guard
  local tag="stages-probeportal-$STAMP-$1"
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

echo "=== probe_portal on side $SIDE ($ONLY_CTR :$PORT) -> $OUT"
echo

curl -sf -m 10 "$LLM_BASE_URL/models" >/dev/null \
  || { echo "FAIL  llm  $LLM_BASE_URL is not answering — probe 4 needs the brain. Not starting anything."; exit 1; }
say "LLM endpoint OK ($LLM_BASE_URL, model $LLM_MODEL)"

say "teardown + fresh world at seed '$SEED'"
reset_world pre
start_side
rcon "gamerule send_command_feedback false" >/dev/null 2>&1 || true
rcon "gamerule log_admin_commands false" >/dev/null 2>&1 || true
rcon "difficulty peaceful" >/dev/null 2>&1 || true
rcon "time set 1000" >/dev/null 2>&1 || true
rcon "weather clear" >/dev/null 2>&1 || true

# ============================================================================
# bot join — brain HELD while the frame is built, released before the pin
# ============================================================================
echo "--- bot join (brain held for the build, then released) ---"
GO_DIR="$(mktemp -d)"; GO="$GO_DIR/go"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$PROBE_USER" \
  LLM_BASE_URL="$LLM_BASE_URL" LLM_MODEL="$LLM_MODEL" \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  EMIL_EPISODE_TAG="portalpr" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/bot.log" 2>&1 &
BOT_PID=$!
JOINED=0
# run_stages.sh's join loop, including the liveness check: a bot that refused
# to start (config.rs rejects a bad EMIL_EPISODE_TAG outright, measured) would
# otherwise burn the full 300 s before saying so.
for _ in $(seq 1 150); do
  rcon list | grep -q "$PROBE_USER" && { JOINED=1; break; }
  kill -0 "$BOT_PID" 2>/dev/null || { echo "probe: bot process exited before joining"; break; }
  sleep 2
done
verdict "join" "$JOINED" "bot '$PROBE_USER' on :$PORT (brain held)"
[ "$JOINED" = 1 ] || { echo; echo "cannot continue without a body — see $OUT/bot.log"; exit 1; }
sleep 6

cap start_pos "data get entity $PROBE_USER Pos"
cap start_dim "data get entity $PROBE_USER Dimension"
read -r SFX SFY SFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${REPLY[start_pos]}" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
[ -n "${SFZ:-}" ] || { echo "FAIL  anchor  could not parse the start Pos"; exit 1; }
SX="$(floor_i "$SFX")"; SY="$(floor_i "$SFY")"; SZ="$(floor_i "$SFZ")"
say "overworld anchor: $SX $SY $SZ"
echo

# ============================================================================
# 1. FRAME — portal_step_t0's kit scaffold, verbatim
# ============================================================================
echo "--- 1. build + light the frame (portal_step_t0's kit, verbatim) ---"
cap frame_fill  "execute at $PROBE_USER run fill ~5 ~ ~-1 ~5 ~4 ~2 minecraft:obsidian"
cap frame_carve "execute at $PROBE_USER run fill ~5 ~1 ~ ~5 ~3 ~1 minecraft:air"
cap frame_fire  "execute at $PROBE_USER run setblock ~5 ~1 ~ minecraft:fire"
sleep 2
# Portal cells, in the anchor's own frame: x = SX+5, y = SY+1..SY+3, z = SZ..SZ+1
PX=$((SX + 5)); PY=$((SY + 1)); PZ="$SZ"
LIT=0
for yy in 1 2 3; do
  for zz in 0 1; do
    cap "portal_cell_${yy}_${zz}" "execute if block $((SX + 5)) $((SY + yy)) $((SZ + zz)) minecraft:nether_portal"
    passed "portal_cell_${yy}_${zz}" && LIT=$((LIT + 1))
  done
done
if [ "$LIT" -ge 6 ]; then
  verdict "frame-lights" 1 "all $LIT/6 interior cells read minecraft:nether_portal — the kit scaffold lights the frame"
else
  verdict "frame-lights" 0 "only $LIT/6 interior cells read nether_portal — nothing below this line is a statement about portals"
fi
echo

# ============================================================================
# 2b. TRANSIT — pin the body inside the portal and let the vanilla timer run
# ============================================================================
echo "--- 2. transit: placed in the portal, BRAIN STILL HELD ---"
# THIS SECTION RUNS BEFORE THE GO SIGNAL, ON PURPOSE. Two earlier versions of
# it measured nothing and both failures were the probe's, not the game's:
#
#  (1) re-teleporting ~2x/s to stop the live brain from walking him out. The
#      vanilla portal wait timer needs ~80 UNINTERRUPTED ticks inside the
#      block and a teleport restarts the entity's portal processor, so a body
#      that was verifiably standing in a verifiably lit cell for 60 s never
#      transitioned. The episode shows three consecutive turns at pos
#      [-828,65,-136] — a nether_portal cell by this probe's own `execute if
#      block` — with dimension still `overworld`.
#  (2) placing once and re-placing only when he had left. With the brain live
#      he left on EVERY 2 s poll: 61 placements in 120 s, no transition. He
#      was never in there long enough for the counter to run.
#
# Both are recorded here so nobody reads either as a mechanism result. The fix
# is to take the decision-maker out of the experiment entirely: with
# EMIL_HOLD_BRAIN and no go-file the body idles under reflexes only, so one
# teleport puts him in the cell and NOTHING walks him out. That is the
# cleanest possible statement of "an entity is standing inside a lit nether
# portal" — the exact precondition every portal candidate's completion needs.
PIN_X="$(centre "$PX")"; PIN_Z="$(centre "$PZ")"
say "placing once at $PIN_X $PY $PIN_Z (block $PX $PY $PZ), brain held; up to 120s"
# Belt and braces: assert the block we are about to place him in really is a
# portal cell, so a coordinate slip can never masquerade as a mechanism result.
cap pin_target_is_portal "execute if block $PX $PY $PZ minecraft:nether_portal"
passed pin_target_is_portal \
  || die_pin "the pin target $PX $PY $PZ is not a nether_portal — refusing to call the result a transition test"
T0="$(date +%s)"
FLIPPED=0; FLIP_S=""; PLACEMENTS=0
rcon "tp $PROBE_USER $PIN_X $PY $PIN_Z" >/dev/null 2>&1 || true; PLACEMENTS=1
for i in $(seq 1 60); do
  sleep 2
  D="$(dim_of)"
  REPLY[transit_dim]="$D"
  case "$D" in
    *the_nether*) FLIPPED=1; FLIP_S=$(( $(date +%s) - T0 ))
                  # The ARRIVAL position, read at the instant of the flip. The
                  # first working run of this probe read it 25 s later instead
                  # and by then he had walked six blocks off the destination
                  # portal — which made section 5 report "no nether_portal at
                  # the resting position" and section 6 pin the return trip at
                  # a patch of netherrack. Both were probe artifacts; the
                  # destination portal was there (verified afterwards at
                  # -104 69..71 -16..-15). Where he LANDED and where he is
                  # STANDING are two different facts and only the first one
                  # describes the link.
                  cap arrival_pos "data get entity $PROBE_USER Pos"
                  break ;;
  esac
  # Still in the overworld — is he still standing in a portal cell? `execute
  # at <player> if block ~ ~ ~` reads the block his feet are in.
  INSIDE="$(rcon "execute at $PROBE_USER if block ~ ~ ~ minecraft:nether_portal" || true)"
  case "$INSIDE" in
    *"Test passed"*) ;;   # leave him be, the counter is running
    *) rcon "tp $PROBE_USER $PIN_X $PY $PIN_Z" >/dev/null 2>&1 || true
       PLACEMENTS=$(( PLACEMENTS + 1 )) ;;
  esac
done
printf '%s\t%s\t%s\n' transit_dim "data get entity $PROBE_USER Dimension (${PLACEMENTS} placement(s), ${FLIP_S:-timeout}s)" \
  "$(tr '\n' '\036' <<<"${REPLY[transit_dim]}")" >> "$OUT/replies.tsv"
if [ "$FLIPPED" = 1 ]; then
  verdict "transit" 1 "the body is in minecraft:the_nether ${FLIP_S}s after being placed in the portal (${PLACEMENTS} placement(s), brain held) — a REAL portal transition (the vanilla portal mechanic), not a server-side 'execute in <dim> run tp'"
else
  verdict "transit" 0 "120s and ${PLACEMENTS} placement(s) in a verified lit cell, brain held so nothing moved him, and Dimension never left the overworld: ${REPLY[transit_dim]}"
fi
echo

# ============================================================================
# brain release — probe 4 needs observations, and observations need turns
# ============================================================================
echo "--- brain release ---"
touch "$GO"
say "go signal given; letting the brain take a few overworld turns before the pin"
sleep 45
OBS_BEFORE="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
if [ -n "$OBS_BEFORE" ]; then
  N_TURNS0="$(jq -r 'select(.kind == "turn")' "$OBS_BEFORE" 2>/dev/null | jq -s length 2>/dev/null || echo 0)"
  say "episode: $OBS_BEFORE ($N_TURNS0 turn(s) so far)"
else
  say "no episode file yet"
fi
echo

if [ "$FLIPPED" = 1 ]; then
  echo "--- walk-in: skipped, the transit already moved him out of the overworld ---"
else
# ============================================================================
# 2a. WALK-IN — can the BODY get there on its own legs?
# ============================================================================
# Two things are being measured and they are not the same thing: whether
# azalea's pathfinder treats a nether_portal cell as somewhere it can stand
# (`is_block_state_passable` says yes on paper — empty collision shape, not
# water/lava/fire/powder-snow/berry — and the floor under the cell is
# obsidian, which is solid, so the pair should be standable), and whether the
# model aims at the portal cell at all. The first batch of portal_step_t0 is
# the reason this section exists: r1 issued `goto (-459,64,-403)` eleven times
# — the frame's OBSIDIAN corner, which answers `unreachable / solid_ground` —
# and never once named a cell `ping` had already handed him at (-459,65,-402).
#
# The nudge is a character speaking a GOAL and no steps (drill-design:
# "Instruction is diegetic, goal-only"). It is here to remove "he never
# decided to" as an explanation of a pathfinder failure, not to make the probe
# pass. If he walks through on this, that is the whole family answered at once
# and the pin below never runs.
#
# Stated plainly because it matters when reading the result: the line names a
# portal, and his PASSIVE observation does not — NetherPortal is absent from
# `activity.rs::NOTABLE_STATES`, so `objects` renders the obsidian ring and
# never the lit cells, and only an explicit `ping` reports them. So a `walk-in`
# PASS is evidence about the pathfinder and about the body, and it is NOT
# evidence that he would have found the portal on his own.
echo "--- 2a. walk-in under a diegetic nudge (goto into a lit portal cell) ---"
walk_watch() {  # seconds — poll Dimension; sets WALKED/WALK_S
  local n="$1" d
  for _ in $(seq 1 "$n"); do
    sleep 3
    d="$(dim_of)"
    case "$d" in
      *the_nether*) WALKED=1; WALK_S=$(( $(date +%s) - T_W )); REPLY[walkin_dim]="$d"; return ;;
    esac
  done
}
WALKED=0; WALK_S=""
T_W="$(date +%s)"

NUDGE1='<Mira> emil, that portal over there — i really want to know what is on the other side.'
rcon "tellraw @a $(jq -nc --arg t "$NUDGE1" '{text: $t}')" >/dev/null 2>&1 || true
say "chat injected: $NUDGE1"
walk_watch 30

# Second nudge, deliberately NOT goal-only: it hands him the portal cell's
# coordinate outright. That is illegal in a drill and fine here, because the
# thing being measured is what the HARNESS answers when a goto names a
# nether_portal cell — not whether he can find one. `activity.rs:865` gates
# every goto on a hand-written passable whitelist (air, Water, ShortGrass,
# TallGrass, Fern, LargeFern, Seagrass, Snow, DeadBush) and NetherPortal is
# not on it, so the prediction under test is that the call is refused
# `unreachable / blocked_by: solid_ground` before the pathfinder ever starts,
# even though azalea's own `is_block_state_passable` would route there.
if [ "$WALKED" = 0 ]; then
  NUDGE2="<Mira> stand right in the middle of it for me — the block at $PX $((PY + 1)) $PZ."
  rcon "tellraw @a $(jq -nc --arg t "$NUDGE2" '{text: $t}')" >/dev/null 2>&1 || true
  say "chat injected: $NUDGE2"
  walk_watch 30
fi

EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
GOTOS=""; PORTAL_GOTO=""; PORTAL_ANSWER=""
if [ -n "$EP" ]; then
  GOTOS="$(jq -rc 'select(.kind == "action" and .name == "goto") | .arguments.target' "$EP" 2>/dev/null \
           | sort | uniq -c | sort -rn | head -8 | tr '\n' '|' || true)"
  # Any goto naming one of the six portal cells, and the answer it drew.
  for yy in 1 2 3; do
    for zz in 0 1; do
      C="$((SX + 5)),$((SY + yy)),$((SZ + zz))"
      case "$GOTOS" in *"$C"*) PORTAL_GOTO="$C" ;; esac
    done
  done
  PORTAL_ANSWER="$(jq -rc 'select(.kind == "result" and .name == "goto") | (.content | tostring)' "$EP" 2>/dev/null \
                   | grep -m1 "solid_ground" || true)"
fi
printf '%s\t%s\t%s\n' walkin_gotos "episode goto targets (count target)" "$GOTOS" >> "$OUT/replies.tsv"
printf '%s\t%s\t%s\n' walkin_portal_goto "goto naming a portal cell" "${PORTAL_GOTO:-<none>}" >> "$OUT/replies.tsv"
printf '%s\t%s\t%s\n' walkin_solid_ground "first goto answer containing solid_ground" "${PORTAL_ANSWER:-<none>}" >> "$OUT/replies.tsv"
say "goto targets so far: ${GOTOS:-<none>}"
say "goto naming a portal cell: ${PORTAL_GOTO:-<none>}"
say "first solid_ground refusal: ${PORTAL_ANSWER:-<none>}"
if [ "$WALKED" = 1 ]; then
  verdict "walk-in" 1 "he walked in himself and the body is in the_nether after ${WALK_S}s — the pathfinder routes into a nether_portal cell AND the model aims at one"
elif [ -n "$PORTAL_GOTO" ]; then
  verdict "walk-in" 0 "a goto NAMED the portal cell $PORTAL_GOTO and the body never got there — the harness answer to look at is: ${PORTAL_ANSWER:-<none>}"
else
  verdict "walk-in" 0 "180s and two nudges later the body is still in the overworld and no goto ever named a portal cell — this says nothing about the pathfinder"
fi
echo
fi
echo
# ============================================================================
# 3. SURVIVE — connection, process, log, body
# ============================================================================
echo "--- 3. did azalea survive it? ---"
# Sections 3-6 are statements ABOUT a transition. Reporting them when none
# happened is how the first run of this probe printed "the server says
# the_nether" off a hardcoded verdict string while every reading in the file
# said overworld. If there was no transition there is nothing here to say.
if [ "$FLIPPED" != 1 ]; then
  say "skipped: there was no transition, so 3-6 have nothing to describe"
  echo
  echo "obs dimension timeline (one line per turn):"
  EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  [ -z "$EP" ] || jq -r 'select(.kind == "turn") | (.obs | fromjson)
         | "      \(.you.dimension)\t\(.you.pos | tostring)\t\(.you.biome)"' "$EP" 2>/dev/null || true
  echo
  echo "=== $FAILS failure(s); replies in $OUT/replies.tsv, episode in $OUT/episodes/"
  exit 1
fi
sleep 5
cap surv_list    "list"
cap surv_pos1    "data get entity $PROBE_USER Pos"
cap surv_health  "data get entity $PROBE_USER Health"
cap surv_onground "data get entity $PROBE_USER OnGround"
sleep 20
cap surv_list2   "list"
cap surv_pos2    "data get entity $PROBE_USER Pos"
cap surv_dim2    "data get entity $PROBE_USER Dimension"
cap surv_health2 "data get entity $PROBE_USER Health"

ALIVE=0; kill -0 "$BOT_PID" 2>/dev/null && ALIVE=1
CONNECTED=0; case "${REPLY[surv_list2]}" in *"$PROBE_USER"*) CONNECTED=1 ;; esac
# Anchored on the tracing LEVEL, not on the word. A bare `ERROR` match reports
# two things that are not findings: `bevy_log: Could not set global logger…`,
# which every bot process on this tree emits at startup (it is in all three
# portal_step_t0 rollout logs too), and any INFO line whose payload happens to
# quote a tool result containing the word "error". Both were reported as
# `survive-log FAIL` by the first working run of this probe and neither had
# anything to do with a portal.
PANIC="$(grep -nE "panicked at|thread '.*' panicked|Disconnect|connection reset|was kicked|\[31mERROR" "$OUT/bot.log" \
         | grep -v "bevy_log" | head -20 || true)"
if [ "$ALIVE" = 1 ] && [ "$CONNECTED" = 1 ]; then
  verdict "survive-connection" 1 "process alive and still on the player list 25s after the transition"
else
  verdict "survive-connection" 0 "process_alive=$ALIVE on_list=$CONNECTED — ${REPLY[surv_list2]}"
fi
if [ -z "$PANIC" ]; then
  verdict "survive-log" 1 "no panic / disconnect / ERROR line in the bot log"
else
  verdict "survive-log" 0 "the bot log carries lines the transition should not have produced:"
  printf '      %s\n' "$PANIC"
fi
echo

# ============================================================================
# 4. CLIENT VIEW — does azalea's own world follow the server's?
# ============================================================================
echo "--- 4. the client's own view (obs you.dimension) ---"
say "waiting for the brain to take a turn on the far side"
CLIENT_DIM=""; CLIENT_POS=""
for _ in $(seq 1 40); do
  EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  if [ -n "$EP" ]; then
    # `.obs` is a JSON-encoded STRING in the episode row, not an object — every
    # read of it goes through fromjson. Reading it as an object answers
    # "Cannot index string with string" on every turn, which under `|| true`
    # would have silently reported the desync this probe exists to detect.
    CLIENT_DIM="$(jq -r 'select(.kind == "turn") | (.obs | fromjson | .you.dimension)' "$EP" 2>/dev/null | tail -1 || true)"
    CLIENT_POS="$(jq -rc 'select(.kind == "turn") | (.obs | fromjson | .you.pos)' "$EP" 2>/dev/null | tail -1 || true)"
    [ "$CLIENT_DIM" = "the_nether" ] && break
  fi
  sleep 5
done
printf '%s\t%s\t%s\n' client_dim "episode obs .you.dimension (last turn)" "${CLIENT_DIM:-<none>}" >> "$OUT/replies.tsv"
if [ "$CLIENT_DIM" = "the_nether" ]; then
  verdict "client-follows" 1 "azalea's own WorldName reads the_nether in the observation (pos $CLIENT_POS) — no entity-registry desync"
else
  verdict "client-follows" 0 "the server says the_nether but the client's observation says '${CLIENT_DIM:-<no turn>}' (pos $CLIENT_POS) — DESYNC"
fi
echo

# ============================================================================
# 5. LANDING — what did vanilla build on the far side?
# ============================================================================
echo "--- 5. the landing ---"
# The ARRIVAL position (captured at the instant of the flip), not the resting
# position 25 s later — see the note in section 2.
read -r NFX NFY NFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"${REPLY[arrival_pos]:-}" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
if [ -n "${NFZ:-}" ]; then
  NX="$(floor_i "$NFX")"; NY="$(floor_i "$NFY")"; NZ="$(floor_i "$NFZ")"
  say "nether ARRIVAL position: $NX $NY $NZ (resting position 25s later: ${REPLY[surv_pos2]})"
  cap land_below   "execute in minecraft:the_nether if block $NX $((NY - 1)) $NZ #minecraft:base_stone_nether"
  cap land_obsid   "execute in minecraft:the_nether if block $NX $((NY - 1)) $NZ minecraft:obsidian"
  cap land_portal  "execute in minecraft:the_nether if block $NX $NY $NZ minecraft:nether_portal"
  H2="$(grep -oE '[0-9]+\.?[0-9]*f' <<<"${REPLY[surv_health2]}" | tr -d 'f' | head -1 || echo '')"
  if awk -v h="${H2:-0}" 'BEGIN{exit !(h > 0)}'; then
    verdict "landing-survivable" 1 "alive at ${H2} hp 25s after arrival at $NX $NY $NZ (ONE seed, ONE link — not a general licence)"
  else
    verdict "landing-survivable" 0 "health reads '${H2:-?}' after arrival — the landing killed or nearly killed him"
  fi
  passed land_portal \
    && verdict "destination-portal" 1 "vanilla CREATED a destination portal at the arrival cell $NX $NY $NZ — the return trip has a door" \
    || verdict "destination-portal" 0 "no nether_portal block at the ARRIVAL cell $NX $NY $NZ: ${REPLY[land_portal]}"
else
  verdict "landing-survivable" 0 "could not parse the nether arrival Pos: ${REPLY[arrival_pos]:-<not captured>}"
fi
echo

# ============================================================================
# 6. RETURN — the same transition backwards
# ============================================================================
echo "--- 6. the return trip ---"
if [ "$FLIPPED" = 1 ] && [ -n "${NZ:-}" ]; then
  # Same shape as section 2's pin, at the ARRIVAL cell, and with the same rule:
  # place him once, re-place only when he has actually left, never re-teleport
  # a body that is already standing in the portal. The brain is live by now, so
  # this may need several placements before one of them gets an uninterrupted
  # run at the counter; a `return-transit` FAIL under a live brain therefore
  # says LESS than section 2's PASS said, and must be read as "not shown", not
  # as "does not work".
  say "cooldown, then placing at the arrival cell $NX $NY $NZ"
  sleep 15
  BACK=0; BACK_S=""; RET_PLACEMENTS=0
  RET_X="$(centre "$NX")"; RET_Z="$(centre "$NZ")"
  T1="$(date +%s)"
  rcon "execute in minecraft:the_nether run tp $PROBE_USER $RET_X $NY $RET_Z" >/dev/null 2>&1 || true
  RET_PLACEMENTS=1
  for i in $(seq 1 60); do
    sleep 2
    D="$(dim_of)"
    REPLY[return_dim]="$D"
    case "$D" in
      *overworld*) BACK=1; BACK_S=$(( $(date +%s) - T1 )); break ;;
    esac
    INSIDE="$(rcon "execute at $PROBE_USER if block ~ ~ ~ minecraft:nether_portal" || true)"
    case "$INSIDE" in
      *"Test passed"*) ;;
      *) rcon "execute in minecraft:the_nether run tp $PROBE_USER $RET_X $NY $RET_Z" >/dev/null 2>&1 || true
         RET_PLACEMENTS=$(( RET_PLACEMENTS + 1 )) ;;
    esac
  done
  printf '%s\t%s\t%s\n' return_dim "data get entity $PROBE_USER Dimension (return pin)" \
    "$(tr '\n' '\036' <<<"${REPLY[return_dim]:-<none>}")" >> "$OUT/replies.tsv"
  sleep 10
  cap ret_list "list"
  cap ret_pos  "data get entity $PROBE_USER Pos"
  RET_CLIENT=""
  for _ in $(seq 1 24); do
    EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
    [ -n "$EP" ] && RET_CLIENT="$(jq -r 'select(.kind == "turn") | (.obs | fromjson | .you.dimension)' "$EP" 2>/dev/null | tail -1 || true)"
    [ "$RET_CLIENT" = "overworld" ] && break
    sleep 5
  done
  if [ "$BACK" = 1 ]; then
    verdict "return-transit" 1 "back in the overworld ${BACK_S}s after being placed in the destination portal (${RET_PLACEMENTS} placement(s), brain LIVE)"
  else
    verdict "return-transit" 0 "120s and ${RET_PLACEMENTS} placement(s) at the arrival cell with the brain live and he never came back — NOT SHOWN, not disproven: ${REPLY[return_dim]:-<none>}"
  fi
  if [ "$RET_CLIENT" = "overworld" ]; then
    verdict "return-client" 1 "the client's observation follows back to overworld — two transitions, no desync"
  else
    verdict "return-client" 0 "the client's observation reads '${RET_CLIENT:-<no turn>}' after the return"
  fi
else
  say "skipped: there was no outward transition to return from"
fi
echo

# ============================================================================
# summary
# ============================================================================
PANIC2="$(grep -niE "panic|thread .* panicked|disconnect|connection reset|kicked" "$OUT/bot.log" | head -20 || true)"
[ -z "$PANIC2" ] || { echo "bot.log lines worth reading:"; printf '      %s\n' "$PANIC2"; }
EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
if [ -n "$EP" ]; then
  echo "obs dimension timeline (one line per turn):"
  jq -r 'select(.kind == "turn") | (.obs | fromjson)
         | "      \(.you.dimension)\t\(.you.pos | tostring)\t\(.you.biome)"' "$EP" 2>/dev/null || true
fi
echo
echo "=== $((FAILS == 0 ? 0 : FAILS)) failure(s); replies in $OUT/replies.tsv, episode in $OUT/episodes/"
[ "$FAILS" = 0 ]
