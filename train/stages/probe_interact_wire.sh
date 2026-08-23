#!/usr/bin/env bash
# probe_interact_wire.sh — B1, one layer below probe_mechanics.sh.
#
# probe_mechanics.sh answers "did the world move?". It cannot answer "what did
# we put on the wire, and did the server see it?", so every B1 hypothesis so far
# has been argued from source rather than measured. This probe measures it:
#
#   * azalea logs every outbound packet at TRACE (`azalea_protocol::write`) —
#     both the Debug of the struct and the serialised bytes INCLUDING the
#     packet-id varint. RUST_LOG is set so only that target is verbose.
#   * the script fires, at the SAME entity: an item-at-creature interact
#     (`use{hand,Shears,"Sheep"}`), a focus interact (`use{focus,"Sheep"}`)
#     and an ATTACK (`hit{"Sheep"}`). Attack is the control: ServerboundAttack
#     carries the same `entity_id` from the same client-side index and is
#     resolved by the same server-side `ServerLevel.getEntityOrPart(int)`.
#   * world truth after: `Sheared` on the sheep (interact landed) and `Health`
#     on the sheep (attack landed).
#
# So the four outcomes are separable:
#   attack lands + interact does not, ids equal  -> not the id, not the lookup
#   attack lands + interact does not, ids differ -> the id we send is wrong
#   neither lands                                -> reach / gating / the socket
#   no ServerboundInteract in the log at all     -> the packet is never sent
#
# Usage: ./train/stages/probe_interact_wire.sh [--side n] [--run-s 150] [--keep]
# Evidence lands in results/interact-wire-<stamp>/ (packets.txt is the point).

set -euo pipefail

SIDE="n"; RUN_S=150; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --run-s) RUN_S="$2"; shift 2 ;;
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
case "$PORT" in 25565|25566) echo "refusing: :$PORT is live/bench" >&2; exit 1 ;; esac

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_interact_wire since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

USER_NAME="ProbeWire"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/interact-wire-$STAMP"
mkdir -p "$OUT"
MOCK_PORT=$(( PORT - 17300 ))

say()  { echo "probe: $*"; }
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
rcon_ok() {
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
rcon_ok "difficulty peaceful" "ifficulty" "difficulty"
rcon_ok "time set 1000" "tick(s)" "time"
rcon_ok "weather clear" "Set the weather" "weather"

GO="$(mktemp -d)/go"
say "launching brain-held bot '$USER_NAME' (mock brain on :$MOCK_PORT), packet TRACE on"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$USER_NAME" \
  LLM_BASE_URL="http://127.0.0.1:$MOCK_PORT/v1" LLM_MODEL=mock-oracle \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  RUST_LOG="info,azalea=warn,azalea_protocol::write=trace" \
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

rcon_ok "fill $((X-8)) $((Y-1)) $((Z-8)) $((X+8)) $((Y-1)) $((Z+8)) minecraft:grass_block" "filled" "platform"
rcon_ok "fill $((X-8)) $Y $((Z-8)) $((X+8)) $((Y+6)) $((Z+8)) minecraft:air" "filled" "clearance"

# A --keep run leaves its livestock behind, and a stale SHEARED sheep would read
# as this run's success before the bot has done anything. Purge first: on a
# stage side there is nothing here that isn't ours.
for c in "kill @e[type=minecraft:sheep]" "kill @e[type=minecraft:cow]" "kill @e[type=minecraft:item]" "kill @e[type=minecraft:oak_boat]"; do
  rcon "$c" >/dev/null 2>&1 || true
done
sleep 1

# NoAI so the target cannot wander out of ENTITY_REACH mid-probe: this measures
# the packet, not the pathfinder. Tag them so the checks below name the exact
# animal the script aimed at.
rcon_ok "summon minecraft:sheep $((X+2)) $Y $Z {NoAI:1b,Tags:[\"wireTarget\"]}" "Summoned" "sheep"
rcon_ok "summon minecraft:cow $((X-2)) $Y $Z {NoAI:1b,Tags:[\"wireCow\"]}" "Summoned" "cow"
# The vehicle half of B1: mounting is the same ServerboundInteract, and a boat
# is the cheapest rideable that needs no taming or saddle.
rcon_ok "summon minecraft:oak_boat $X $Y $((Z+3)) {Tags:[\"wireBoat\"]}" "Summoned" "boat"
sleep 2
case "$(rcon "execute if entity @e[tag=wireTarget]" || true)" in *passed*) ;; *) echo "scaffold failed: sheep not present" >&2; exit 1 ;; esac

rcon "clear $USER_NAME" >/dev/null 2>&1 || true
for it in shears:1 wheat:8 bucket:1 wooden_sword:1; do
  rcon "give $USER_NAME minecraft:${it%:*} ${it##*:}" >/dev/null 2>&1 || true
done
sleep 1

# One mechanic per step, each with its own world-truth column, and the FOCUS
# step aimed at the boat — `use{intent:"focus"}` is azalea's own
# `Client::entity_interact` (location: None, i.e. the entity's ABSOLUTE world
# position in the offset field), where `intent:"hand"` is emil's
# `interact_at_entity` (a relative offset). The vehicle must be addressed by its
# concrete species (`OakBoat`): `named_entity_in` matches the rendered kind, and
# a bare "Boat" resolves against nothing.
cat > "$OUT/script.json" <<JSON
{
  "comment": "interact wire probe $STAMP — anchored at $X $Y $Z",
  "default_hold_s": 0,
  "steps": [
    {"tool": "use", "args": {"intent": "hand", "item": "Shears", "target": "Sheep"}, "hold_s": 12},
    {"tool": "use", "args": {"intent": "hand", "item": "Bucket", "target": "Cow"}, "hold_s": 12},
    {"tool": "use", "args": {"intent": "focus", "target": "OakBoat"}, "hold_s": 12},
    {"tool": "use", "args": {"intent": "hand", "item": "Wheat", "target": "Cow"}, "hold_s": 12},
    {"tool": "hit", "args": {"target": "Sheep", "count": 1}, "hold_s": 12}
  ]
}
JSON

python3 "$REPO_DIR/eval/mock_llm.py" --script "$OUT/script.json" --port "$MOCK_PORT" \
  --trace "$OUT/mock-trace.jsonl" >"$OUT/mock.log" 2>&1 &
MOCK_PID=$!
MOCK_UP=0
for _ in $(seq 1 15); do
  kill -0 "$MOCK_PID" 2>/dev/null || break
  ss -ltn 2>/dev/null | grep -q ":$MOCK_PORT " && { MOCK_UP=1; break; }
  sleep 1
done
[ "$MOCK_UP" = 1 ] || { echo "FAIL  mock  never bound :$MOCK_PORT — see $OUT/mock.log"; exit 1; }

say "go — polling world truth every 5s for ${RUN_S}s"
: > "$GO"
# Poll instead of checking once at the end: each mechanic's FIRST true reading
# timestamps itself, so it can be attributed to the packet that preceded it
# rather than to "something in the last two minutes". A whole-compound
# `data get entity` is truncated by rcon, so every field is read by PATH.
echo "elapsed_s sheared sheep_health cow_inlove milk riding" > "$OUT/timeline.txt"
T0=$(date +%s)
while :; do
  EL=$(( $(date +%s) - T0 ))
  [ "$EL" -ge "$RUN_S" ] && break
  SH="$(rcon "data get entity @e[tag=wireTarget,limit=1] Sheared" 2>/dev/null | grep -oE '[01]b$' || echo '?')"
  HP="$(rcon "data get entity @e[tag=wireTarget,limit=1] Health" 2>/dev/null | grep -oE '[0-9.]+f$' || echo '?')"
  IL="$(rcon "data get entity @e[tag=wireCow,limit=1] InLove" 2>/dev/null | grep -oE '[0-9]+$' || echo '?')"
  MK="$(rcon "clear $USER_NAME minecraft:milk_bucket 0" 2>/dev/null | grep -oE 'Found [0-9]+' | grep -oE '[0-9]+' || echo '?')"
  RV=no; case "$(rcon "data get entity $USER_NAME RootVehicle" 2>/dev/null || true)" in *Attach*) RV=YES ;; esac
  echo "$EL $SH $HP $IL $MK $RV" >> "$OUT/timeline.txt"
  sleep 5
done

echo
say "world truth timeline (first change is the evidence)"
awk 'NR==1 || $0 != prev {print} {prev=$0}' "$OUT/timeline.txt"
printf '%s\n' "$(rcon "data get entity @e[tag=wireTarget,limit=1]" || true)" > "$OUT/sheep.txt"
printf '%s\n' "$(rcon "data get entity @e[tag=wireCow,limit=1]" || true)" > "$OUT/cow.txt"
printf '%s\n' "$(rcon "data get entity $USER_NAME Inventory" || true)" > "$OUT/inventory.txt"

echo
say "wire: every outbound Interact/Attack, struct then bytes"
grep -nE "Sending packet:.*(Interact|Attack)|Writing raw packet: \[(1|26)," "$OUT/bot.log" \
  > "$OUT/packets.txt" 2>/dev/null || true
echo "  ServerboundInteract sent: $(grep -cE 'Sending packet:.*Interact' "$OUT/bot.log" || true)"
echo "  ServerboundAttack   sent: $(grep -cE 'Sending packet:.*Attack'   "$OUT/bot.log" || true)"
head -40 "$OUT/packets.txt" || true

echo
say "episode call/result trace"
EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
if [ -n "$EP" ]; then
  python3 - "$EP" > "$OUT/trace.txt" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
pend = None
for r in rows:
    if r.get("kind") == "action":
        pend = f'{r.get("name")}({json.dumps(r.get("arguments"), separators=(",", ":"))})'
    elif r.get("kind") == "result" and pend:
        body = r.get("content") or r.get("text") or json.dumps(r)
        print(f'{pend}\n  -> {str(body)[:400]}\n')
        pend = None
PY
  cat "$OUT/trace.txt"
fi
say "evidence in $OUT"
