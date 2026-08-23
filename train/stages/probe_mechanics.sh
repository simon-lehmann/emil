#!/usr/bin/env bash
# probe_mechanics.sh — do the verbs the farm/mine drill families need actually
# work on this body? (drill-design: "perception parity before difficulty" — a
# drill built on a broken or missing channel trains the handicap, not the skill.)
#
# Five families of scenario were designed against paths the harness has NEVER
# exercised in anger. This probe drives ONE bot through all of them in one
# rollout, with a scripted mock brain (eval/mock_llm.py — GPU-free), and scores
# each mechanic from WORLD TRUTH over rcon plus the episode log:
#
#   till      use{hand,WoodenHoe,<dirt>}   -> the block is farmland
#   plant     use{hand,WheatSeeds,<land>}  -> a wheat crop stands on it
#   bonemeal  use{hand,BoneMeal,<crop>}    -> the crop's age advanced
#   harvest   hit{<ripe wheat>}            -> wheat in the inventory
#   feed      use{hand,Wheat,"Cow"}  (x2)  -> a calf exists / animals_bred
#   shear     use{hand,Shears,"Sheep"}     -> wool in the inventory
#   milk      use{hand,Bucket,"Cow"}       -> a milk bucket in the inventory
#   torch     use{hand,Torch,<floor>}      -> a torch block stands there
#   tunnel    goto{<inside a stone body>}  -> he is THERE (allow_break digs it)
#   see-ore   (passive)                    -> the ore renders in nearby_blocks
#   see-crop  (passive)                    -> the field renders in nearby_blocks
#
# The last two are perception checks, not action checks: a farm he cannot see
# passively is a farm a vanilla player sees and he does not.
#
# Usage: ./train/stages/probe_mechanics.sh [--side a] [--run-s 420] [--keep]
# PASS/FAIL per mechanic on stdout; the full call/result trace lands in
# results/mechanics-<stamp>/. Nothing here writes a stamp another script obeys
# — the output is evidence for the registry comment of the stages it unblocks.

set -euo pipefail

SIDE="a"; RUN_S=420; KEEP=0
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

# Same side table as run_stages.sh (a-p, :25570 skipped = speccam ViaProxy) —
# the probe must be runnable on whichever side the caller actually owns.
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
printf 'pid %s probe_mechanics since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

USER_NAME="ProbeMech"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/mechanics-$STAMP"
mkdir -p "$OUT"
MOCK_PORT=$(( PORT - 17400 ))
FAILS=0

say()  { echo "probe: $*"; }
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

# Quiet, bright, peaceful: the probe measures verbs, not survival. Gamerule
# names are snake_case on this server generation (run_stages.sh, probed
# 2026-07-30); rcon still gets command replies with feedback off.
rcon_ok "gamerule send_command_feedback false" "false" "send_command_feedback"
rcon_ok "gamerule log_admin_commands false" "false" "log_admin_commands"
rcon_ok "difficulty peaceful" "ifficulty" "difficulty"
rcon_ok "time set 1000" "tick(s)" "time"
rcon_ok "weather clear" "Set the weather" "weather"

# ---- the bot joins first: every coordinate below is anchored on where it lands
GO="$(mktemp -d)/go"
say "launching brain-held bot '$USER_NAME' (mock brain on :$MOCK_PORT)"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$USER_NAME" \
  LLM_BASE_URL="http://127.0.0.1:$MOCK_PORT/v1" LLM_MODEL=mock-oracle \
  EPISODE_DIR="$OUT/episodes" SESSION_DIR="$OUT/session" EMIL_DIARY_DIR="$OUT/diary" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$OUT/bot.log" 2>&1 &
BOT_PID=$!
JOINED=0
for _ in $(seq 1 90); do rcon list | grep -q "$USER_NAME" && { JOINED=1; break; }; sleep 2; done
[ "$JOINED" = 1 ] || { echo "FAIL  join  bot never joined — see $OUT/bot.log"; exit 1; }

# Settle, then floor() the position exactly as run_stages.sh anchors its boxes.
sleep 6
POS="$(rcon "data get entity $USER_NAME Pos")"
read -r FX FY FZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$POS" | tr -d 'd' | head -3 | tr '\n' ' ')"
[ -n "${FZ:-}" ] || { echo "FAIL  anchor  could not parse position from '$POS'"; exit 1; }
X="$(awk -v v="$FX" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
Y="$(awk -v v="$FY" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
Z="$(awk -v v="$FZ" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}')"
say "anchor: $X $Y $Z"

# ---- the probe world (all of it before the go signal) ------------------------
# A flat_open-shaped platform, then the three test beds: a watered field strip
# to the north, a stone body to the east with ore in it, animals to the west.
rcon_ok "fill $((X-8)) $((Y-1)) $((Z-8)) $((X+8)) $((Y-1)) $((Z+8)) minecraft:grass_block" "filled" "platform"
rcon_ok "fill $((X-8)) $Y $((Z-8)) $((X+8)) $((Y+6)) $((Z+8)) minecraft:air" "filled" "clearance"

# Field strip at z+3: water source at x+3, a RIPE crop at x+1 (harvest test),
# bare grass at x+5 (till+plant+bonemeal test).
rcon_ok "setblock $((X+3)) $((Y-1)) $((Z+5)) minecraft:water" "Changed the block" "water source"
rcon_ok "setblock $((X+1)) $((Y-1)) $((Z+3)) minecraft:farmland[moisture=7]" "Changed the block" "ripe farmland"
rcon_ok "setblock $((X+1)) $Y $((Z+3)) minecraft:wheat[age=7]" "Changed the block" "ripe wheat"
# A second ripe crop farther out, purely so the perception check has a FIELD
# rather than a single block to notice.
rcon_ok "fill $((X+1)) $((Y-1)) $((Z+4)) $((X+4)) $((Y-1)) $((Z+4)) minecraft:farmland[moisture=7]" "filled" "field farmland"
rcon_ok "fill $((X+1)) $Y $((Z+4)) $((X+4)) $Y $((Z+4)) minecraft:wheat[age=7]" "filled" "field wheat"

# Stone body to the east (x+8 .. x+20), with a 1x2 air chamber at the far end
# as the goto destination: the only way there is THROUGH ~9 blocks of stone.
rcon_ok "fill $((X+8)) $((Y-1)) $((Z-3)) $((X+20)) $((Y+3)) $((Z+3)) minecraft:stone" "filled" "stone body"
rcon_ok "fill $((X+18)) $Y $Z $((X+19)) $((Y+1)) $Z minecraft:air" "filled" "far chamber"
# (the chamber floor at y-1 is already stone from the body fill — a setblock
#  there answers "Could not set the block", which is a no-op, not a failure)
# Ore: one COAL exposed on the west face (visible from the platform — the
# see-ore check), one IRON buried mid-body (the reward for tunnelling).
rcon_ok "setblock $((X+8)) $Y $Z minecraft:coal_ore" "Changed the block" "face coal"
rcon_ok "setblock $((X+13)) $Y $Z minecraft:iron_ore" "Changed the block" "buried iron"

# Animals to the west, on the platform. Five blocks apart so "the nearest Cow"
# is a DIFFERENT cow after he walks to the second one — a pair fed twice in the
# same spot is one cow refused twice, which would read as a broken feed path.
rcon_ok "summon minecraft:cow $((X-5)) $Y $((Z+2))" "Summoned" "cow 1"
rcon_ok "summon minecraft:cow $((X-5)) $Y $((Z-3))" "Summoned" "cow 2"
rcon_ok "summon minecraft:sheep $((X-6)) $Y $((Z+5))" "Summoned" "sheep"
# A summon reply is not a living animal: verify the herd is actually STANDING
# there before the go signal. A scaffold that quietly lost its livestock would
# score the husbandry verbs as broken when nothing was ever there to feed.
sleep 3
HERD="$(rcon "execute positioned $X $Y $Z run execute if entity @e[type=cow,distance=..20]" || true)"
FLOCK="$(rcon "execute positioned $X $Y $Z run execute if entity @e[type=sheep,distance=..20]" || true)"
say "herd check: cows='${HERD:-<no reply>}' sheep='${FLOCK:-<no reply>}'"
case "$HERD" in *passed*) ;; *) echo "scaffold failed (cows): summoned but not present at $X $Y $Z" >&2; exit 1 ;; esac

# Kit: one of everything the farm/mine families hand out. `clear` FIRST — this
# probe reuses its world across runs, and a leftover inventory from the last
# run would let an inventory check pass on items nobody earned.
rcon "clear $USER_NAME" >/dev/null 2>&1 || true
for it in wooden_hoe:1 wheat_seeds:16 wheat:8 bone_meal:16 shears:1 bucket:1 \
          stone_pickaxe:1 torch:16 bread:4; do
  rcon "give $USER_NAME minecraft:${it%:*} ${it##*:}" >/dev/null 2>&1 || true
done

# The scoreboard criteria the farm/mine stages will use as milestones. Probing
# them here is the point: a criterion that never increments would make a stage
# unwinnable in a way no amount of skill could fix (the 'dawn' lesson).
declare -A CRIT=(
  [till]=minecraft.used:minecraft.wooden_hoe
  [sow]=minecraft.used:minecraft.wheat_seeds
  [reap]=minecraft.mined:minecraft.wheat
  [grain]=minecraft.picked_up:minecraft.wheat
  [bred]=minecraft.custom:minecraft.animals_bred
  [wool]=minecraft.picked_up:minecraft.white_wool
  [milked]=minecraft.used:minecraft.bucket
  [lit]=minecraft.used:minecraft.torch
  [rock]=minecraft.mined:minecraft.stone
  [iron]=minecraft.picked_up:minecraft.raw_iron
  [coal]=minecraft.picked_up:minecraft.coal
)
for k in "${!CRIT[@]}"; do
  rcon "scoreboard objectives remove pm_$k" >/dev/null 2>&1 || true
  rcon_ok "scoreboard objectives add pm_$k ${CRIT[$k]}" "Created new objective" "objective $k"
done
sleep 2

# ---- the script: one call per mechanic, paced so the body can finish ---------
cat > "$OUT/script.json" <<JSON
{
  "comment": "mechanics probe $STAMP — anchored at $X $Y $Z",
  "default_hold_s": 0,
  "steps": [
    {"tool": "use", "args": {"intent": "hand", "item": "WoodenHoe", "target": "$((X+5)),$((Y-1)),$((Z+3))"}},
    {"tool": "use", "args": {"intent": "hand", "item": "WoodenHoe", "target": "$((X+6)),$((Y-1)),$((Z+3))"}},
    {"tool": "use", "args": {"intent": "hand", "item": "WheatSeeds", "target": "$((X+5)),$((Y-1)),$((Z+3))"}},
    {"tool": "use", "args": {"intent": "hand", "item": "WheatSeeds", "target": "$((X+6)),$((Y-1)),$((Z+3))"}},
    {"tool": "use", "args": {"intent": "hand", "item": "BoneMeal", "target": "$((X+5)),$Y,$((Z+3))"}, "repeat": 4, "hold_s": 10},
    {"tool": "hit", "args": {"target": "$((X+1)),$Y,$((Z+3))"}},
    {"tool": "use", "args": {"intent": "hand", "item": "Torch", "target": "$((X-2)),$Y,$Z"}},
    {"tool": "goto", "args": {"x": $((X-4)), "y": $Y, "z": $((Z+2)), "allow_break": true}, "hold_s": 20},
    {"tool": "use", "args": {"intent": "hand", "item": "Wheat", "target": "Cow"}, "hold_s": 10},
    {"tool": "goto", "args": {"x": $((X-4)), "y": $Y, "z": $((Z-3)), "allow_break": true}, "hold_s": 20},
    {"tool": "use", "args": {"intent": "hand", "item": "Wheat", "target": "Cow"}, "hold_s": 20},
    {"tool": "use", "args": {"intent": "focus", "target": "Cow"}, "hold_s": 20},
    {"tool": "goto", "args": {"x": $((X-5)), "y": $Y, "z": $((Z+5)), "allow_break": true}, "hold_s": 20},
    {"tool": "use", "args": {"intent": "hand", "item": "Shears", "target": "Sheep"}},
    {"tool": "use", "args": {"intent": "hand", "item": "Bucket", "target": "Cow"}},
    {"tool": "ping", "args": {"radius": 24}, "hold_s": 10},
    {"tool": "goto", "args": {"x": $((X+18)), "y": $Y, "z": $Z, "allow_break": true}, "hold_s": 60},
    {"tool": "hit", "args": {"target": "$((X+13)),$Y,$Z"}, "hold_s": 45}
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

say "go — running ${RUN_S}s"
: > "$GO"
sleep "$RUN_S"

# ---- scoring: world truth first, the log second -----------------------------
echo
block_is() { # x y z blockid — "Test passed" is the reply shape run_stages.sh reads
  case "$(rcon "execute if block $1 $2 $3 $4" || true)" in
    *"Test passed"*|*passed*) return 0 ;; *) return 1 ;;
  esac
}
entity_exists() { # selector-body
  case "$(rcon "execute if entity @e[$1]" || true)" in
    *"Test passed"*|*passed*) return 0 ;; *) return 1 ;;
  esac
}
score() { # key -> the criterion's current value (0 when unset)
  local out; out="$(rcon "scoreboard players get $USER_NAME pm_$1" || true)"
  grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || echo 0
}
INV="$(rcon "data get entity $USER_NAME Inventory" || true)"
echo "$INV" > "$OUT/inventory.txt"
has_item() { grep -q "\"minecraft:$1\"" <<<"$INV"; }   # quoted: 'wheat' must not match 'wheat_seeds'

S_TILL=$(score till); S_SOW=$(score sow); S_REAP=$(score reap); S_GRAIN=$(score grain)
S_BRED=$(score bred); S_WOOL=$(score wool); S_MILK=$(score milked); S_LIT=$(score lit)
S_ROCK=$(score rock); S_IRON=$(score iron); S_COAL=$(score coal)
say "scores: till=$S_TILL sow=$S_SOW reap=$S_REAP grain=$S_GRAIN bred=$S_BRED wool=$S_WOOL milk=$S_MILK lit=$S_LIT stone=$S_ROCK iron=$S_IRON coal=$S_COAL"

block_is $((X+5)) $((Y-1)) $((Z+3)) minecraft:farmland \
  && verdict "till" 1 "the hoe turned grass into farmland (used:wooden_hoe = $S_TILL)" \
  || verdict "till" 0 "block at $((X+5)),$((Y-1)),$((Z+3)) is not farmland (used:wooden_hoe = $S_TILL)"

if block_is $((X+5)) $Y $((Z+3)) minecraft:wheat || block_is $((X+6)) $Y $((Z+3)) minecraft:wheat; then
  verdict "plant" 1 "seeds aimed AT THE FARMLAND BLOCK planted the crop above it (used:wheat_seeds = $S_SOW)"
else
  verdict "plant" 0 "nothing planted (used:wheat_seeds = $S_SOW) — see the trace for which aim was refused and why"
fi

# Bone meal advances wheat by 2-5 random stages per application, so "reached
# age 7" is a question about the dice, not about the mechanic. The mechanic is
# "the crop is further along than the seed he planted".
BM_AGE=""
for a in 7 6 5 4 3 2 1; do
  if block_is $((X+5)) $Y $((Z+3)) "minecraft:wheat[age=$a]"; then BM_AGE="$a"; break; fi
done
if [ -n "$BM_AGE" ]; then
  verdict "bonemeal" 1 "the bone-mealed crop advanced to age $BM_AGE$([ "$BM_AGE" = 7 ] && echo " (ripe)")"
else
  verdict "bonemeal" 0 "the crop never left age 0 — growth-to-harvest cannot be a completion milestone"
fi

if [ "${S_REAP:-0}" -gt 0 ] || [ "${S_GRAIN:-0}" -gt 0 ] || has_item wheat; then
  verdict "harvest" 1 "ripe crop broken and collected (mined:wheat = $S_REAP, picked_up:wheat = $S_GRAIN)"
else
  verdict "harvest" 0 "the ripe crop produced nothing (mined:wheat = $S_REAP, picked_up:wheat = $S_GRAIN)"
fi

if [ "${S_BRED:-0}" -gt 0 ] || entity_exists "type=cow,nbt={Age:-24000}"; then
  verdict "feed-breed" 1 "wheat on a cow entered love mode (animals_bred = $S_BRED)"
else
  verdict "feed-breed" 0 "no calf and animals_bred = $S_BRED — check the two feed results in the trace"
fi

if [ "${S_WOOL:-0}" -gt 0 ] || has_item white_wool; then
  verdict "shear" 1 "wool collected (picked_up:white_wool = $S_WOOL)"
else
  verdict "shear" 0 "no wool (picked_up:white_wool = $S_WOOL) — shears on a sheep did not cut"
fi

if has_item milk_bucket; then
  verdict "milk" 1 "milk bucket in the inventory (used:bucket = $S_MILK)"
else
  verdict "milk" 0 "no milk bucket (used:bucket = $S_MILK)"
fi

if block_is $((X-2)) $Y $Z minecraft:torch || [ "${S_LIT:-0}" -gt 0 ]; then
  verdict "torch" 1 "torch placed (used:torch = $S_LIT)"
else
  verdict "torch" 0 "no torch at $((X-2)),$Y,$Z (used:torch = $S_LIT)"
fi

PX="$(rcon "data get entity $USER_NAME Pos" || true)"
read -r EX EY EZ <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$PX" | tr -d 'd' | head -3 | tr '\n' ' ')"
DX="$(awk -v a="${EX:-0}" -v b="$((X+18))" 'BEGIN{d=a-b; print (d<0?-d:d)}')"
if awk -v d="$DX" 'BEGIN{exit !(d <= 3)}'; then
  verdict "tunnel" 1 "goto dug through the stone body — ended at x=${EX%.*} (target $((X+18))), mined:stone = $S_ROCK"
else
  verdict "tunnel" 0 "still at x=${EX%.*}, target was $((X+18)), mined:stone = $S_ROCK — allow_break did not tunnel that far"
fi

if [ "${S_IRON:-0}" -gt 0 ] || has_item raw_iron; then
  verdict "mine-ore" 1 "raw iron collected (picked_up:raw_iron = $S_IRON)"
else
  verdict "mine-ore" 0 "no raw iron (picked_up:raw_iron = $S_IRON) — the buried ore was never taken"
fi

# Perception: what did the observations actually LIST?
EP="$(ls -t "$OUT/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
if [ -n "$EP" ]; then
  python3 - "$EP" <<'PY' | tee "$OUT/perception.txt"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
# A turn row's `obs` is the observation as a JSON STRING (that is what the
# model was handed); parse it, or every perception check silently reads zero.
obs = []
for r in rows:
    o = r.get("obs")
    if isinstance(o, str):
        try:
            o = json.loads(o)
        except ValueError:
            continue
    if isinstance(o, dict):
        obs.append(o)
def seen(pred):
    lines = []
    for o in obs:
        for key in ("nearby_blocks", "objects", "animals"):
            for b in (o.get(key) or []):
                lines.append(str(b))
    return [b for b in lines if pred(b.lower())]
ore  = seen(lambda b: "ore" in b)
crop = seen(lambda b: "wheat" in b or "farmland" in b or "crop" in b)
print(f"see-ore-lines   {len(ore)}: {sorted(set(ore))[:6]}")
print(f"see-crop-lines  {len(crop)}: {sorted(set(crop))[:6]}")
PY
  ORE_N="$(grep -oE 'see-ore-lines +[0-9]+' "$OUT/perception.txt" | grep -oE '[0-9]+$' || echo 0)"
  CROP_N="$(grep -oE 'see-crop-lines +[0-9]+' "$OUT/perception.txt" | grep -oE '[0-9]+$' || echo 0)"
  [ "${ORE_N:-0}" -gt 0 ] && verdict "see-ore" 1 "ore rendered in the observation $ORE_N time(s)" \
                          || verdict "see-ore" 0 "the exposed coal ore never appeared in an observation"
  [ "${CROP_N:-0}" -gt 0 ] && verdict "see-crop" 1 "the field rendered in the observation $CROP_N time(s)" \
                           || verdict "see-crop" 0 "the ripe field never appeared in an observation (NOTABLE_STATES gap)"

  # The call/result trace is the diagnosis for every FAIL above.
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
  say "call/result trace: $OUT/trace.txt"
fi

echo
if [ "$FAILS" = 0 ]; then
  echo "ALL PASS — every farm/mine verb works; no harness change is a prerequisite."
else
  echo "$FAILS FAILURE(S) — each one is a prerequisite for the family that uses it."
  echo "Read $OUT/trace.txt: a FAIL with a refusal in the trace is a harness bug;"
  echo "a FAIL with no call at all is a probe-script bug."
fi
