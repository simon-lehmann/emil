#!/usr/bin/env bash
# probe_pre_e1.sh — the ONE rcon smoke that ladders/enemies.json's gate PRE-E1
# and ladders/combat.json's GATE 4 both name as the same probe ("run it once
# and both shards read the answer"). No LLM. rcon summons against a
# brain-held body for the reflex/reach questions, then a scripted mock brain
# (eval/mock_llm.py) for the two questions that need a deliberate `use` call.
#
# Questions answered, numbered as the two shards number them (they overlap on
# 1-3 and diverge on 4):
#   enemies PRE-E1 (1) reach/path/damage on a 2-,3-,4-block cobblestone pillar,
#     4-6 zombies at the base, 60s, brain held
#   combat GATE 4  (1) the same, on a 1-,2-,3-block pillar
#     -> this probe sweeps h=1..4 so both bands are covered by one run.
#   both (2) can he place into his own feet cell with a mob ADJACENT — is the
#     jump interrupted, does knockback move him off the column
#   both (3) how long does the contact-to-two-placements sequence take
#   enemies (4) does HIS OWN swing still land from each height (defensive_swing)
#   combat  (4) what pack size N makes a GROUND trade (no pillar) unwinnable
#     with EMIL_COMBAT_ENGINE=1 — health < 6 (RETREAT_HEALTH) before the last
#     zombie dies
#
# defensive_swing (reflexes.rs:572) fires whenever !combat::engaged, which is
# always true here (the brain never issues an engage order), so it runs
# IDENTICALLY whether EMIL_COMBAT_ENGINE is 0 or 1 — the two shards' runtimes
# agree on the mechanism this probe measures even though their registry
# stages differ in that env var. This probe sets EMIL_COMBAT_ENGINE=1 for the
# whole run anyway (combat.json's literal runtime, cheap to satisfy, and
# provably a no-op for everything that isn't question 4).
#
# Usage: ./train/stages/probe_pre_e1.sh [--side a] [--keep]
# PASS/FAIL-style verdicts on stdout; full rcon evidence in
# results/pre-e1-<stamp>/replies.tsv, mock-llm trace and bot episode alongside.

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
COMPOSE="$REPO_DIR/server/compose.yml"
command -v jq >/dev/null || { echo "jq not found on PATH" >&2; exit 2; }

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
case "$CTR" in minecraft|mc-training) echo "REFUSING '$CTR' — live/bench server" >&2; exit 2 ;; esac
case "$PORT" in 25565|25566) echo "REFUSING :$PORT — live/bench port" >&2; exit 2 ;; esac

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_pre_e1 since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

PROBE_USER="ProbeE1"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/pre-e1-$STAMP"
mkdir -p "$OUT"
MOCK_PORT=$(( PORT - 17400 ))
FAILS=0
: > "$OUT/replies.tsv"

say()  { echo "probe: $*"; }
verdict() { # name ok(1/0/-) detail
  case "$2" in
    1) echo "PASS  $1  $3" ;;
    0) echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)) ;;
    *) echo "INFO  $1  $3" ;;
  esac
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
declare -A REPLY=()
cap() { # key cmd -> stdout the reply, records it in replies.tsv
  local key="$1" cmd="$2" out
  out="$(rcon "$cmd" || true)"
  [ -n "$out" ] || out="<no reply>"
  REPLY["$key"]="$out"
  printf '  $ %s\n  > %s\n' "$cmd" "$out"
  printf '%s\t%s\t%s\n' "$key" "$cmd" "$(tr '\n' '\036' <<<"$out")" >> "$OUT/replies.tsv"
  printf '%s' "$out"
}
rcon_ok() { # cmd expect what
  local out; out="$(rcon "$1")"
  case "$out" in *"$2"*) ;; *) echo "scaffold failed ($3): '$1' -> '${out:-<no reply>}'" >&2; exit 1 ;; esac
}

cleanup() {
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
  [ -n "${BOT_PID:-}" ] && kill -TERM "-$BOT_PID" 2>/dev/null || true
  [ -n "${MOCK2_PID:-}" ] && kill "$MOCK2_PID" 2>/dev/null || true
  [ -n "${BOT2_PID:-}" ] && kill -TERM "-$BOT2_PID" 2>/dev/null || true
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
rcon_ok "difficulty normal" "ifficulty" "difficulty"
rcon_ok "time set 18000" "tick(s)" "time (deep night — sidesteps zombie sunburn, orthogonal to reach)"
rcon_ok "weather clear" "Set the weather" "weather"
# BUG FOUND LIVE (second run, 2026-08-06): with time locked at night and
# difficulty normal across the whole world, a body that flees off the tiny
# prepared platform (low_health_retreat, activity.rs:276-299, fires on ANY
# damage that drops health below 6) can run into WILD natural zombie spawns —
# a confound this probe must not have. `summon` bypasses doMobSpawning
# entirely, so this only removes the wild-spawn contamination, never our
# deliberately placed pack.
rcon_ok "gamerule doMobSpawning false" "false" "doMobSpawning (only the deliberately summoned pack may hit him)"

# ---- the bot joins, brain held, engine on, go-file never touched until phase 2
say "launching brain-held bot '$PROBE_USER' (EMIL_COMBAT_ENGINE=1, no LLM traffic yet)"
GO="$(mktemp -d)/go"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$PROBE_USER" \
  LLM_BASE_URL="http://127.0.0.1:$MOCK_PORT/v1" LLM_MODEL=mock-oracle \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_COMBAT_ENGINE=1 EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/bot.log" 2>&1 &
BOT_PID=$!
JOINED=0
for _ in $(seq 1 90); do rcon list | grep -q "$PROBE_USER" && { JOINED=1; break; }; sleep 2; done
verdict join "$JOINED" "bot joined on :$PORT"
[ "$JOINED" = 1 ] || { echo "cannot continue without a body — see $OUT/bot.log"; exit 1; }
sleep 6

POS="$(cap anchor_pos "data get entity $PROBE_USER Pos")"
read -r FX FY FZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$POS" | tr -d 'd' | head -3 | tr '\n' ' ')"
[ -n "${FZ:-}" ] || { echo "FAIL  anchor  could not parse position from '$POS'"; exit 1; }
floor_i() { awk -v v="$1" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}'; }
X="$(floor_i "$FX")"; Y="$(floor_i "$FY")"; Z="$(floor_i "$FZ")"
say "anchor: $X $Y $Z"

# The score criteria this whole probe reads. Created ONCE — re-adding an
# objective re-seeds it to the player's CURRENT cumulative stat, so a
# before/after DELTA around each iteration is the only honest read, never a
# remove-and-recreate "reset".
rcon "scoreboard objectives remove e1_kill" >/dev/null 2>&1 || true
rcon "scoreboard objectives remove e1_dmg" >/dev/null 2>&1 || true
rcon_ok "scoreboard objectives add e1_kill minecraft.killed:minecraft.zombie" "Created" "kill objective"
rcon_ok "scoreboard objectives add e1_dmg minecraft.custom:minecraft.damage_taken" "Created" "damage objective"
score() { # objective -> current value (0 if unset)
  grep -oE 'has [0-9]+' <<<"$(rcon "scoreboard players get $PROBE_USER $1")" | grep -oE '[0-9]+' || echo 0
}

heal() { # full health via rcon, no brain call needed
  rcon "effect clear $PROBE_USER" >/dev/null 2>&1 || true
  rcon "effect give $PROBE_USER minecraft:instant_health 1 200" >/dev/null 2>&1 || true
}
# BUG FOUND LIVE (first run, 2026-08-06): `item replace entity <p> weapon.mainhand
# with X` overwrites hotbar SLOT 0 — the exact slot `give` fills first on an
# empty inventory. A give-cobblestone-then-arm-sword sequence was silently
# destroying the cobblestone stack every phase-2 iteration ("you don't have
# any Cobblestone" on every `use` call, confirmed against the mock trace).
# arm_sword() is for phase 1/3 (reflex-only, no cobblestone in play — the
# passive `defensive_swing` reflex swings the actually-SELECTED slot, so the
# sword must be forced there). give_kit() is for phase 2 (needs cobblestone to
# actually be findable in inventory by name; `use_held`'s item resolver looks
# the item up by NAME wherever it sits, per skills.rs:2600-2635 resolve_use_item
# — it does not require a specific hotbar slot) and never touches weapon.mainhand.
arm_sword() {
  rcon "item replace entity $PROBE_USER weapon.mainhand with minecraft:stone_sword" >/dev/null 2>&1 || true
}
give_kit() {
  rcon "clear $PROBE_USER" >/dev/null 2>&1 || true
  rcon "give $PROBE_USER minecraft:stone_sword 1" >/dev/null 2>&1 || true
  rcon "give $PROBE_USER minecraft:cobblestone 32" >/dev/null 2>&1 || true
}
heal_and_arm() { heal; arm_sword; }
rcon "clear $PROBE_USER" >/dev/null 2>&1 || true
rcon "give $PROBE_USER minecraft:stone_sword 1" >/dev/null 2>&1 || true

echo
echo "=== PHASE 1 — reach/damage/own-swing across pillar heights 1..4, brain held, N=6 ==="
echo "(enemies PRE-E1 q1 wants h=2,3,4; combat GATE4 q1 wants h=1,2,3 — union is 1..4)"
declare -A H_REACHED H_SWUNG H_HELD_COLUMN H_MAXDMG
for h in 1 2 3 4; do
  LX=$((X + h * 24)); LZ=$Z
  echo "--- height $h (feet at y+$h), lane x=$LX ---"
  rcon "fill $((LX-4)) $((Y-1)) $((LZ-4)) $((LX+4)) $((Y-1)) $((LZ+4)) minecraft:grass_block" >/dev/null
  rcon "fill $((LX-4)) $Y $((LZ-4)) $((LX+4)) $((Y+h+6)) $((LZ+4)) minecraft:air" >/dev/null
  rcon "fill $LX $Y $LZ $LX $((Y+h-1)) $LZ minecraft:cobblestone" >/dev/null
  heal_and_arm
  TPR="$(rcon "tp $PROBE_USER $LX.5 $((Y+h)) $LZ.5")"
  case "$TPR" in *"Teleported"*) ;; *) echo "FAIL  h${h}-tp  '$TPR' — aborting this height, position would be untrustworthy" >&2; FAILS=$((FAILS+1)); continue ;; esac
  sleep 2
  KB="$(score e1_kill)"; DB="$(score e1_dmg)"
  for k in 1 2 3 4 5 6; do
    dx=$(( (k%3)-1 )); dz=$(( ((k/3)%3)-1 ))
    [ "$dx" = 0 ] && [ "$dz" = 0 ] && dz=1
    rcon "summon minecraft:zombie $((LX+dx)) $Y $((LZ+dz))" >/dev/null 2>&1 || true
  done
  START_POS="$(rcon "data get entity $PROBE_USER Pos")"
  say "60s hold, polling every 2s for the FIRST hit (coarse aggregates after a flee are contaminated by fall damage, not melee reach) ..."
  # BUG FOUND LIVE (this pass, 2026-08-06, run pre-e1-20260806-161754): the old
  # extractor `grep -oE '[0-9]+\.?[0-9]*' <<<"$HPR" | head -1` matched the "1"
  # inside the username "ProbeE1" itself -- "ProbeE1 has the following entity
  # data: 20.0f" -- because that digit run appears BEFORE the real value and
  # the trailing `.?[0-9]*` is optional, so a bare "1" is a complete match.
  # Every poll in that run logged health=1 for all 30 ticks at all 4 heights,
  # which would have forced T_FIRST_HIT=2s (REACHED=1) unconditionally --
  # confirmed wrong against h3's un-filtered final read of 20.0 (cap(), which
  # does not pass through this regex and was never affected). Fixed by
  # anchoring the match to the "data: " prefix the reply always carries.
  T_FIRST_HIT=""; POS_AT_FIRST_HIT=""; HP_PREV=20.0
  : > "$OUT/h${h}_poll.tsv"
  for i in $(seq 1 30); do
    sleep 2
    HPR="$(rcon "data get entity $PROBE_USER Health" || true)"
    HP="$(grep -oE 'data: -?[0-9]+\.?[0-9]*' <<<"$HPR" | grep -oE -- '-?[0-9]+\.?[0-9]*$' || echo 20.0)"
    [ -n "$HP" ] || HP=20.0
    POSR="$(rcon "data get entity $PROBE_USER Pos" || true)"
    read -r PPX PPY PPZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$POSR" | tr -d 'd' | head -3 | tr '\n' ' ')"
    XZDRIFT="n/a"
    if [ -n "${PPZ:-}" ]; then
      XZDRIFT="$(awk -v a="$LX" -v b="$PPX" -v c="$LZ" -v d="$PPZ" 'BEGIN{dx=a-b;dz=c-d; if(dx<0)dx=-dx; if(dz<0)dz=-dz; printf "%.2f", (dx>dz?dx:dz)}')"
    fi
    printf 't=%s\thealth=%s\txz_drift_from_lane=%s\tpos=%s,%s,%s\n' "$((i*2))" "$HP" "$XZDRIFT" "${PPX:-?}" "${PPY:-?}" "${PPZ:-?}" >> "$OUT/h${h}_poll.tsv"
    if [ -z "$T_FIRST_HIT" ] && awk -v h="$HP" -v p="$HP_PREV" 'BEGIN{exit !(h<p)}'; then
      T_FIRST_HIT="$((i*2))"
      POS_AT_FIRST_HIT="$POSR"
    fi
    HP_PREV="$HP"
  done
  HP_FINAL="$(cap "h${h}_health" "data get entity $PROBE_USER Health")"
  POS_FINAL="$(cap "h${h}_pos" "data get entity $PROBE_USER Pos")"
  ADJ="$(cap "h${h}_adjacent_zombie" "execute positioned $LX $((Y+h)) $LZ run execute if entity @e[type=zombie,dx=1.6,dy=1.6,dz=1.6]")"
  KA="$(score e1_kill)"; DA="$(score e1_dmg)"
  KD=$((KA-KB)); DD=$((DA-DB))
  H_MAXDMG[$h]=$DD
  read -r PFX PFY PFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$START_POS" | tr -d 'd' | head -3 | tr '\n' ' ')"
  DRIFT_AT_HIT="n/a"
  if [ -n "$POS_AT_FIRST_HIT" ]; then
    read -r HFX HFY HFZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$POS_AT_FIRST_HIT" | tr -d 'd' | head -3 | tr '\n' ' ')"
    DRIFT_AT_HIT="$(awk -v a="$PFX" -v b="$HFX" -v c="$PFZ" -v d="$HFZ" 'BEGIN{dx=a-b;dz=c-d; if(dx<0)dx=-dx; if(dz<0)dz=-dz; printf "%.2f", (dx>dz?dx:dz)}')"
  fi
  REACHED=0
  [ -n "$T_FIRST_HIT" ] && REACHED=1
  H_REACHED[$h]=$REACHED
  H_HELD_COLUMN[$h]="$([ "$DRIFT_AT_HIT" != "n/a" ] && awk -v d="$DRIFT_AT_HIT" 'BEGIN{print (d<=0.6)?1:0}' || echo "-")"
  SWUNG=0; [ "$KD" -gt 0 ] && SWUNG=1
  H_SWUNG[$h]=$SWUNG
  verdict "h${h}-reach" $((1-REACHED)) "first health drop at t=${T_FIRST_HIT:-none}s (xz drift at that instant: ${DRIFT_AT_HIT} blocks — still on the column if <=0.6), total damage_taken delta over 60s=$DD (includes any post-hit flee/fall), health after 60s=$HP_FINAL — reached=$REACHED (PASS means DID NOT reach, i.e. the height held for the full 60s)"
  verdict "h${h}-swing-lands" "-" "killed:zombie delta=$KD over 60s — own swing landed=$SWUNG"
  echo "  per-2s poll: $OUT/h${h}_poll.tsv"
  rcon "kill @e[type=zombie]" >/dev/null 2>&1 || true
  echo
done

echo "=== PHASE 2 — placement under pressure (q2: adjacent-mob interruption; q3: contact-to-2-placements timing) ==="
say "starting mock brain on :$MOCK_PORT"
PLACE_LANE_A_X=$((X - 40)); PLACE_LANE_A_Z=$Z
PLACE_LANE_B_X=$((X - 90)); PLACE_LANE_B_Z=$Z
cat > "$OUT/place_script.json" <<JSON
{
  "comment": "PRE-E1 q2/q3 — 4 pillar placements at lane A (mob already adjacent), then 4 more at lane B (mob approaching from 12m) after the probe teleports/re-supplies between blocks",
  "default_hold_s": 8,
  "steps": [
    {"tool": "use", "args": {"intent": "hand", "item": "Cobblestone", "target": "\$rel:0,0,0"}, "repeat": 4, "hold_s": 8},
    {"tool": "use", "args": {"intent": "hand", "item": "Cobblestone", "target": "\$rel:0,0,0"}, "repeat": 4, "hold_s": 8}
  ]
}
JSON
python3 "$REPO_DIR/eval/mock_llm.py" --script "$OUT/place_script.json" --port "$MOCK_PORT" \
  --trace "$OUT/mock-trace.jsonl" >"$OUT/mock.log" 2>&1 &
MOCK_PID=$!
MOCK_UP=0
for _ in $(seq 1 15); do
  kill -0 "$MOCK_PID" 2>/dev/null || break
  ss -ltn 2>/dev/null | grep -q ":$MOCK_PORT " && { MOCK_UP=1; break; }
  sleep 1
done
verdict mock-up "$MOCK_UP" "mock_llm bound :$MOCK_PORT"
[ "$MOCK_UP" = 1 ] || { echo "cannot run phase 2 — see $OUT/mock.log"; }

if [ "$MOCK_UP" = 1 ]; then
  echo "--- 2a. ADJACENT: mob already touching before the first placement ---"
  rcon "fill $((PLACE_LANE_A_X-4)) $((Y-1)) $((PLACE_LANE_A_Z-4)) $((PLACE_LANE_A_X+4)) $((Y-1)) $((PLACE_LANE_A_Z+4)) minecraft:grass_block" >/dev/null
  rcon "fill $((PLACE_LANE_A_X-4)) $Y $((PLACE_LANE_A_Z-4)) $((PLACE_LANE_A_X+4)) $((Y+8)) $((PLACE_LANE_A_Z+4)) minecraft:air" >/dev/null
  give_kit
  heal
  TPR="$(rcon "tp $PROBE_USER $PLACE_LANE_A_X.5 $Y $PLACE_LANE_A_Z.5")"
  case "$TPR" in *"Teleported"*) ;; *) echo "FAIL  2a-tp  '$TPR'" >&2; FAILS=$((FAILS+1)) ;; esac
  sleep 1
  H_BEFORE_A="$(rcon "data get entity $PROBE_USER Health")"
  rcon "summon minecraft:zombie $((PLACE_LANE_A_X+1)) $Y $PLACE_LANE_A_Z" >/dev/null 2>&1
  touch "$GO"
  say "go given — waiting for step 4/8 to land (adjacent placements)"
  DONE_A=0
  for _ in $(seq 1 24); do
    sleep 5
    CURSOR="$(tail -1 "$OUT/mock-trace.jsonl" 2>/dev/null | jq -r '.cursor // 0' 2>/dev/null || echo 0)"
    say "  mock cursor=$CURSOR"
    [ "${CURSOR:-0}" -ge 4 ] && { DONE_A=1; break; }
  done
  H_AFTER_A="$(cap "2a_health_after" "data get entity $PROBE_USER Health")"
  POS_AFTER_A="$(cap "2a_pos_after" "data get entity $PROBE_USER Pos")"
  N_PLACED_A=0
  for i in 0 1 2 3; do
    B="$(rcon "execute if block $PLACE_LANE_A_X $((Y+i)) $PLACE_LANE_A_Z minecraft:cobblestone")"
    case "$B" in *"Test passed"*) N_PLACED_A=$((N_PLACED_A+1)) ;; esac
  done
  cap 2a_placed_count "scoreboard players get $PROBE_USER e1_kill" >/dev/null
  verdict "2a-placement-with-adjacent-mob" "$([ "$N_PLACED_A" -ge 1 ] && echo 1 || echo 0)" \
    "$N_PLACED_A/4 pillar cells confirmed cobblestone with a zombie adjacent from the start (cursor reached $CURSOR/8); health $H_BEFORE_A -> $H_AFTER_A; pos after: $POS_AFTER_A"
  rcon "kill @e[type=zombie]" >/dev/null 2>&1 || true
  echo

  echo "--- 2b. TIMED CONTACT: mob starts 12m out, poll for contact vs placement timing ---"
  rcon "fill $((PLACE_LANE_B_X-4)) $((Y-1)) $((PLACE_LANE_B_Z-14)) $((PLACE_LANE_B_X+4)) $((Y-1)) $((PLACE_LANE_B_Z+4)) minecraft:grass_block" >/dev/null
  rcon "fill $((PLACE_LANE_B_X-4)) $Y $((PLACE_LANE_B_Z-14)) $((PLACE_LANE_B_X+4)) $((Y+8)) $((PLACE_LANE_B_Z+4)) minecraft:air" >/dev/null
  give_kit
  heal
  TPR="$(rcon "tp $PROBE_USER $PLACE_LANE_B_X.5 $Y $PLACE_LANE_B_Z.5")"
  case "$TPR" in *"Teleported"*) ;; *) echo "FAIL  2b-tp  '$TPR'" >&2; FAILS=$((FAILS+1)) ;; esac
  sleep 1
  rcon "summon minecraft:zombie $PLACE_LANE_B_X $Y $((PLACE_LANE_B_Z-12))" >/dev/null 2>&1
  T0=$(date +%s)
  : > "$OUT/2b_poll.tsv"
  T_CONTACT=""; T_TWO_PLACED=""
  for _ in $(seq 1 40); do
    sleep 1
    TS=$(( $(date +%s) - T0 ))
    HP="$(rcon "data get entity $PROBE_USER Health" | grep -oE '[0-9]+\.[0-9]+' | head -1 || echo "")"
    N=0
    for i in 0 1; do
      B="$(rcon "execute if block $PLACE_LANE_B_X $((Y+i)) $PLACE_LANE_B_Z minecraft:cobblestone")"
      case "$B" in *"Test passed"*) N=$((N+1)) ;; esac
    done
    printf '%s\thealth=%s\tplaced=%s\n' "$TS" "${HP:-?}" "$N" >> "$OUT/2b_poll.tsv"
    if [ -z "$T_CONTACT" ] && [ -n "$HP" ] && awk -v h="$HP" 'BEGIN{exit !(h<20.0)}'; then T_CONTACT="$TS"; fi
    if [ -z "$T_TWO_PLACED" ] && [ "$N" -ge 2 ]; then T_TWO_PLACED="$TS"; fi
    [ -n "$T_CONTACT" ] && [ -n "$T_TWO_PLACED" ] && break
  done
  verdict "2b-contact-time" "-" "first health drop at t=${T_CONTACT:-never}s (zombie closing 12m)"
  verdict "2b-two-placements-time" "-" "2 pillar cells confirmed cobblestone by t=${T_TWO_PLACED:-never}s"
  if [ -n "$T_CONTACT" ] && [ -n "$T_TWO_PLACED" ]; then
    DELTA=$(( T_TWO_PLACED - T_CONTACT ))
    verdict "2b-sequence-vs-contact" "-" "2-placement sequence finished ${DELTA}s AFTER first contact (negative would mean placements finished before contact)"
  fi
  echo "  full poll trace: $OUT/2b_poll.tsv"
  rcon "kill @e[type=zombie]" >/dev/null 2>&1 || true
  echo
fi

echo "=== PHASE 3 — combat GATE4 q4: pack size N that makes a GROUND trade (no pillar) unwinnable, engine ON ==="
PACK_LANE_X=$((X - 140)); PACK_LANE_Z=$Z
declare -A N_MINHP N_KILLDELTA N_BROKE
for n in 3 4 5 6; do
  LX=$((PACK_LANE_X + n * 20)); LZ=$PACK_LANE_Z
  echo "--- N=$n zombies, ground level, engine ON ---"
  rcon "fill $((LX-5)) $((Y-1)) $((LZ-5)) $((LX+5)) $((Y-1)) $((LZ+5)) minecraft:grass_block" >/dev/null
  rcon "fill $((LX-5)) $Y $((LZ-5)) $((LX+5)) $((Y+6)) $((LZ+5)) minecraft:air" >/dev/null
  heal_and_arm
  TPR="$(rcon "tp $PROBE_USER $LX.5 $Y $LZ.5")"
  case "$TPR" in *"Teleported"*) ;; *) echo "FAIL  n${n}-tp  '$TPR'" >&2; FAILS=$((FAILS+1)); continue ;; esac
  sleep 1
  KB="$(score e1_kill)"
  i=0
  while [ $i -lt "$n" ]; do
    ang="$(awk -v i="$i" -v n="$n" 'BEGIN{pi=3.14159265; printf "%.3f %.3f", cos(2*pi*i/n), sin(2*pi*i/n)}')"
    read -r cx cz <<<"$ang"
    dx="$(awk -v c="$cx" 'BEGIN{printf "%d", (c>=0?1:-1)*( (c<0?-c:c) < 0.5 ? 1 : 2)}')"
    dz="$(awk -v c="$cz" 'BEGIN{printf "%d", (c>=0?1:-1)*( (c<0?-c:c) < 0.5 ? 1 : 2)}')"
    rcon "summon minecraft:zombie $((LX+dx)) $Y $((LZ+dz))" >/dev/null 2>&1 || true
    i=$((i+1))
  done
  MINHP=20.0; BROKE=0
  for _ in $(seq 1 45); do
    sleep 1
    HP="$(rcon "data get entity $PROBE_USER Health" | grep -oE '[0-9]+\.[0-9]+' | head -1 || echo 20.0)"
    awk -v h="$HP" -v m="$MINHP" 'BEGIN{exit !(h<m)}' && MINHP="$HP"
    awk -v h="$HP" 'BEGIN{exit !(h<6.0)}' && { BROKE=1; }
    ALIVE="$(rcon "execute positioned $LX $Y $LZ run execute if entity @e[type=zombie,distance=..12]" || true)"
    case "$ALIVE" in *"Test passed"*) ;; *) break ;; esac
  done
  KA="$(score e1_kill)"; KD=$((KA-KB))
  N_MINHP[$n]=$MINHP; N_KILLDELTA[$n]=$KD; N_BROKE[$n]=$BROKE
  LAST="$(rcon "data get entity $PROBE_USER Health")"
  verdict "n${n}-ground-trade" "-" "min health seen=$MINHP, final=$LAST, killed:zombie delta=$KD/$n, dropped-below-6=$BROKE"
  rcon "kill @e[type=zombie]" >/dev/null 2>&1 || true
  echo
done

echo "=== PHASE 4 — PRE-E2: spawner NBT questions (enemies.json cave_spider_spawner_t0 gate) ==="
echo "(1) is a bare 'setblock minecraft:spawner' empty (no SpawnData, no spawns)?"
echo "(2) does a cave_spider SpawnData spawner actually spawn under the runner's conditions, and is it light-gated?"
echo "(3) does the L-shaped bore geometry (7m arm, solid corner, 4m arm) keep the spawner OUT of the first observation's objects list?"
# BUG FOUND LIVE (this pass, run pre-e1-20260806-174640): X-220 put every Phase 4
# room outside the server's loaded/view-distance radius -- every rcon command
# there replied "That position is not loaded" (setblock, data get, fill, all
# silently no-op'd), which produced worthless PASS/FAIL rows (e.g. "no SpawnData"
# trivially true when the read itself failed). Phase 1/3 lanes out to X+96 and
# X-140 (relative to anchor) DID work with no loaded-chunk errors, so the boundary
# sits somewhere under 220; moved inside 140 and off the X axis entirely (a Z
# offset) so this phase cannot overlap any pillar/lane fill from phases 1-3.
SPX=$((X + 20)); SPZ=$((Z + 110)); SPY=$Y
rcon "gamerule doMobSpawning true" >/dev/null 2>&1 || true
say "doMobSpawning re-enabled for this phase only (spawners are gated by it too, per the runner comment on line ~130) — PRE-E1/GATE4 above already finished and did not need it."
rcon "tp $PROBE_USER $SPX $SPY $SPZ" >/dev/null 2>&1 || true
sleep 3
CHUNK_CHECK="$(rcon "data get block $SPX $SPY $SPZ")"
case "$CHUNK_CHECK" in
  *"not loaded"*) echo "FAIL  e2-chunk-loaded  Phase 4's area ($SPX,$SPY,$SPZ) is still outside the loaded radius even after a teleport there: '$CHUNK_CHECK' — every result below this line is an environment error, not a game answer" >&2; FAILS=$((FAILS+1)) ;;
  *) say "Phase 4 area confirmed loaded: '$CHUNK_CHECK'" ;;
esac

echo "--- 4.1 bare setblock spawner: empty or not? ---"
BARE_X=$((SPX)); BARE_Y=$SPY; BARE_Z=$((SPZ-6))
rcon "fill $((BARE_X-4)) $((BARE_Y-1)) $((BARE_Z-4)) $((BARE_X+4)) $((BARE_Y+5)) $((BARE_Z+4)) minecraft:stone" >/dev/null
rcon "fill $((BARE_X-3)) $BARE_Y $((BARE_Z-3)) $((BARE_X+3)) $((BARE_Y+3)) $((BARE_Z+3)) minecraft:air" >/dev/null
BARE_SET="$(cap bare_spawner_set "setblock $BARE_X $BARE_Y $BARE_Z minecraft:spawner")"
BARE_NBT="$(cap bare_spawner_nbt "data get block $BARE_X $BARE_Y $BARE_Z")"
case "$BARE_NBT" in
  *"not loaded"*) echo "FAIL  e2q1-bare-empty  ENVIRONMENT ERROR, not a game answer: '$BARE_NBT' — this coordinate is outside the loaded-chunk radius, refusing to score it" >&2; FAILS=$((FAILS+1)) ;;
  *SpawnData*) verdict "e2q1-bare-empty" 0 "bare setblock DOES carry a SpawnData tag: $BARE_NBT" ;;
  *minecraft:spawner*) verdict "e2q1-bare-empty" 1 "bare setblock's readback has no SpawnData tag: $BARE_NBT" ;;
  *) echo "FAIL  e2q1-bare-empty  readback does not even confirm a spawner block landed: '$BARE_NBT'" >&2; FAILS=$((FAILS+1)) ;;
esac
rcon "tp $PROBE_USER $((BARE_X)).5 $BARE_Y $((BARE_Z+2)).5" >/dev/null 2>&1 || true
heal
say "watching the bare spawner for up to 50s (activation range 16, vanilla cycle 10-40s) for ANY non-player spawn within 8 blocks ..."
BARE_SPAWNED=0
for _ in $(seq 1 25); do
  sleep 2
  R="$(rcon "execute positioned $BARE_X $BARE_Y $BARE_Z run execute if entity @e[distance=..8,type=!player]")"
  case "$R" in *"Test passed"*) BARE_SPAWNED=1; break ;; esac
done
verdict "e2q1-bare-silent" $((1-BARE_SPAWNED)) "any non-player entity within 8 blocks of the bare spawner after up to 50s: spawned=$BARE_SPAWNED (PASS means nothing spawned — bare setblock is inert)"
rcon "kill @e[distance=..8,type=!player,x=$BARE_X,y=$BARE_Y,z=$BARE_Z]" >/dev/null 2>&1 || true
echo

echo "--- 4.2 cave_spider SpawnData spawner: exact working NBT syntax + does it actually spawn ---"
CS_X=$SPX; CS_Y=$SPY; CS_Z=$SPZ
rcon "fill $((CS_X-4)) $((CS_Y-1)) $((CS_Z-4)) $((CS_X+4)) $((CS_Y+5)) $((CS_Z+4)) minecraft:stone" >/dev/null
rcon "fill $((CS_X-3)) $CS_Y $((CS_Z-3)) $((CS_X+3)) $((CS_Y+3)) $((CS_Z+3)) minecraft:air" >/dev/null
CS_SET="$(cap cs_spawner_set "setblock $CS_X $CS_Y $CS_Z minecraft:spawner{SpawnData:{entity:{id:\"minecraft:cave_spider\"}}}")"
CS_NBT="$(cap cs_spawner_nbt "data get block $CS_X $CS_Y $CS_Z")"
case "$CS_SET" in *"Changed the block"*) SET_OK=1 ;; *) SET_OK=0 ;; esac
case "$CS_NBT" in *cave_spider*) NBT_OK=1 ;; *) NBT_OK=0 ;; esac
verdict "e2q1-cs-syntax" "$([ "$SET_OK" = 1 ] && [ "$NBT_OK" = 1 ] && echo 1 || echo 0)" \
  "setblock reply: '$CS_SET' ; readback: '$CS_NBT' — this is the exact working syntax, and the readback is the expect string"
rcon "tp $PROBE_USER $((CS_X)).5 $CS_Y $((CS_Z+2)).5" >/dev/null 2>&1 || true
heal
say "watching the cave_spider spawner for up to 50s ..."
CS_SPAWNED=0; CS_T=""; T0=$(date +%s)
for _ in $(seq 1 25); do
  sleep 2
  R="$(rcon "execute positioned $CS_X $CS_Y $CS_Z run execute if entity @e[type=cave_spider,distance=..8]")"
  case "$R" in *"Test passed"*) CS_SPAWNED=1; CS_T=$(( $(date +%s) - T0 )); break ;; esac
done
verdict "e2q2-cs-spawns" "$CS_SPAWNED" "cave_spider within 8 blocks of the SpawnData spawner: spawned=$CS_SPAWNED at t=${CS_T:-never}s (dark stone room)"
echo

echo "--- 4.2b light gating: same NBT, a FULLY LIT room (glowstone ceiling) ---"
rcon "kill @e[type=cave_spider,distance=..8,x=$CS_X,y=$CS_Y,z=$CS_Z]" >/dev/null 2>&1 || true
LIT_X=$SPX; LIT_Y=$SPY; LIT_Z=$((SPZ+10))
rcon "fill $((LIT_X-4)) $((LIT_Y-1)) $((LIT_Z-4)) $((LIT_X+4)) $((LIT_Y+5)) $((LIT_Z+4)) minecraft:stone" >/dev/null
rcon "fill $((LIT_X-3)) $LIT_Y $((LIT_Z-3)) $((LIT_X+3)) $((LIT_Y+3)) $((LIT_Z+3)) minecraft:air" >/dev/null
rcon "fill $((LIT_X-3)) $((LIT_Y+4)) $((LIT_Z-3)) $((LIT_X+3)) $((LIT_Y+4)) $((LIT_Z+3)) minecraft:glowstone" >/dev/null
rcon "setblock $LIT_X $LIT_Y $LIT_Z minecraft:spawner{SpawnData:{entity:{id:\"minecraft:cave_spider\"}}}" >/dev/null
rcon "tp $PROBE_USER $((LIT_X)).5 $LIT_Y $((LIT_Z+2)).5" >/dev/null 2>&1 || true
heal
LIT_SPAWNED=0; LIT_T=""; T0=$(date +%s)
for _ in $(seq 1 25); do
  sleep 2
  R="$(rcon "execute positioned $LIT_X $LIT_Y $LIT_Z run execute if entity @e[type=cave_spider,distance=..8]")"
  case "$R" in *"Test passed"*) LIT_SPAWNED=1; LIT_T=$(( $(date +%s) - T0 )); break ;; esac
done
verdict "e2q2-light-gated" "-" "same NBT spawner under a glowstone ceiling: spawned=$LIT_SPAWNED at t=${LIT_T:-never}s (0 would mean light-gated; 1 means spawner spawns bypass the light check the sheet assumes)"
rcon "kill @e[type=cave_spider,distance=..8,x=$LIT_X,y=$LIT_Y,z=$LIT_Z]" >/dev/null 2>&1 || true
echo

echo "--- 4.3 occlusion: does the L-bore keep the spawner out of a fresh join's first 'objects' list? ---"
JX=$((SPX-15)); JY=$SPY; JZ=$((SPZ+15))
ARM1_LEN=7; ARM2_LEN=4
rcon "fill $((JX-2)) $((JY-1)) $((JZ-2)) $((JX+ARM1_LEN+2)) $((JY+3)) $((JZ+ARM2_LEN+2)) minecraft:stone" >/dev/null
# join pocket (a small open cell so the bot has room to stand before the corridor mouth)
rcon "fill $((JX-1)) $JY $JZ $JX $((JY+1)) $JZ minecraft:air" >/dev/null
# arm 1: +x, ~7m, 2-high, ends in a SOLID wall (forces the turn, blocks the forward ray)
rcon "fill $((JX+1)) $JY $JZ $((JX+ARM1_LEN)) $((JY+1)) $JZ minecraft:air" >/dev/null
# arm 2: turns +z at x=JX+ARM1_LEN, ~4m, 2-high — the corner cell (JX+ARM1_LEN, JZ) is shared
# and the wall at (JX+ARM1_LEN, JZ-1) / (JX+ARM1_LEN+1, JZ) stays solid, so no straight ray from
# the join (looking down +x at z=JZ) ever reaches the z>JZ cells.
rcon "fill $((JX+ARM1_LEN)) $JY $((JZ+1)) $((JX+ARM1_LEN)) $((JY+1)) $((JZ+ARM2_LEN)) minecraft:air" >/dev/null
SPAWNER_X=$((JX+ARM1_LEN)); SPAWNER_Y=$JY; SPAWNER_Z=$((JZ+ARM2_LEN))
rcon "setblock $SPAWNER_X $SPAWNER_Y $SPAWNER_Z minecraft:spawner{SpawnData:{entity:{id:\"minecraft:cave_spider\"}}}" >/dev/null
say "bore: join ($JX,$JY,$JZ) -> arm1 +${ARM1_LEN}x -> corner -> arm2 +${ARM2_LEN}z -> spawner ($SPAWNER_X,$SPAWNER_Y,$SPAWNER_Z), ${ARM1_LEN}+${ARM2_LEN}=$((ARM1_LEN+ARM2_LEN))m carved"

OCC_USER="ProbeSpawn"
cat > "$OUT/occlusion_script.json" <<JSON
{"comment": "PRE-E2 q3 — one turn, just to force the first observation through", "default_hold_s": 3,
 "steps": [{"tool": "end_turn", "args": {}}]}
JSON
MOCK2_PORT=$((MOCK_PORT + 1))
python3 "$REPO_DIR/eval/mock_llm.py" --script "$OUT/occlusion_script.json" --port "$MOCK2_PORT" \
  --trace "$OUT/occlusion-mock-trace.jsonl" >"$OUT/occlusion-mock.log" 2>&1 &
MOCK2_PID=$!
MOCK2_UP=0
for _ in $(seq 1 15); do
  kill -0 "$MOCK2_PID" 2>/dev/null || break
  ss -ltn 2>/dev/null | grep -q ":$MOCK2_PORT " && { MOCK2_UP=1; break; }
  sleep 1
done
verdict occlusion-mock-up "$MOCK2_UP" "mock_llm bound :$MOCK2_PORT"

if [ "$MOCK2_UP" = 1 ]; then
  GO2="$(mktemp -d)/go"
  env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$OCC_USER" \
    LLM_BASE_URL="http://127.0.0.1:$MOCK2_PORT/v1" LLM_MODEL=mock-oracle \
    EPISODE_DIR="$OUT/occlusion-episodes" SESSION_DIR="$OUT/occlusion-session" EMIL_DIARY_DIR="$OUT/occlusion-diary" \
    EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO2" \
    setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/occlusion-bot.log" 2>&1 &
  BOT2_PID=$!
  JOINED2=0
  for _ in $(seq 1 90); do rcon list | grep -q "$OCC_USER" && { JOINED2=1; break; }; sleep 2; done
  verdict occlusion-join "$JOINED2" "bot '$OCC_USER' joined on :$PORT (brain held)"
  if [ "$JOINED2" = 1 ]; then
    rcon "tp $OCC_USER $((JX)).5 $JY $JZ.5" >/dev/null 2>&1 || true
    sleep 3
    touch "$GO2"
    say "go given — waiting for the first observation to land in session log"
    FIRST_OBS=""
    for _ in $(seq 1 20); do
      sleep 1
      [ -s "$OUT/occlusion-session/$OCC_USER.jsonl" ] && { FIRST_OBS="$(head -1 "$OUT/occlusion-session/$OCC_USER.jsonl")"; break; }
    done
    if [ -n "$FIRST_OBS" ]; then
      printf '%s\n' "$FIRST_OBS" > "$OUT/occlusion_first_obs.json"
      case "$FIRST_OBS" in
        *[Ss]pawner*) verdict "e2q3-occluded" 0 "the first observation's 'objects'/rendered layers DO mention Spawner — occlusion geometry FAILED. Full obs: $OUT/occlusion_first_obs.json" ;;
        *) verdict "e2q3-occluded" 1 "the first observation contains no 'Spawner' substring anywhere — occluded as designed. Full obs: $OUT/occlusion_first_obs.json" ;;
      esac
      cap occlusion_spawner_block_check "execute if block $SPAWNER_X $SPAWNER_Y $SPAWNER_Z minecraft:spawner"
    else
      echo "FAIL  e2q3-occluded  no first observation landed in $OUT/occlusion-session/$OCC_USER.jsonl — see $OUT/occlusion-bot.log" >&2
      FAILS=$((FAILS+1))
    fi
  fi
  kill "$MOCK2_PID" 2>/dev/null || true
  [ -n "${BOT2_PID:-}" ] && kill -TERM "-$BOT2_PID" 2>/dev/null || true
fi
rcon "kill @e[type=cave_spider]" >/dev/null 2>&1 || true
rcon "gamerule doMobSpawning false" >/dev/null 2>&1 || true
echo

echo
echo "=== SUMMARY ==="
for h in 1 2 3 4; do
  echo "height +$h : reached=${H_REACHED[$h]:-?} own_swing_landed=${H_SWUNG[$h]:-?} held_column=${H_HELD_COLUMN[$h]:-?} damage_taken_delta=${H_MAXDMG[$h]:-?}"
done
for n in 3 4 5 6; do
  echo "pack N=$n : min_health=${N_MINHP[$n]:-?} killed_delta=${N_KILLDELTA[$n]:-?}/${n} dropped_below_6=${N_BROKE[$n]:-?}"
done
echo
echo "Full evidence: $OUT/replies.tsv, $OUT/2b_poll.tsv, $OUT/mock-trace.jsonl, $OUT/bot.log"
echo "$FAILS informational FAIL-labeled row(s) above (see verdict text — several are intentionally worded so PASS means 'height held')."
