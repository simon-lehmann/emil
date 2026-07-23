#!/usr/bin/env bash
# Staged capability bench for the emil NPC — the "is the model getting better
# at Minecraft in OUR harness" measuring stick.
#
# Where run_eval.sh free-plays for a wall-clock window and counts what happened,
# this runs a LADDER of scoped scenarios (eval/bench_scenarios.json): each one
# starts the bot with a fresh session + diary, hands it a stage kit over rcon,
# and polls a world-truth objective (crafted-stat scoreboard / live inventory)
# until it passes or times out. The headline number — stages passed, and
# seconds-to-objective per stage — is comparable across checkpoints as long as
# the seed and suite_version match.
#
# Same safety contract as run_eval.sh: touches ONLY mc-training (:25566),
# never the live server, never a GPU container, never deletes a world.
#
#   ./eval/bench.sh                       # full ladder, fresh world
#   BENCH_ONLY=s2_wooden_pickaxe ./eval/bench.sh   # one scenario (plumbing check)
#   BENCH_SEED=emil-bench-2 ./eval/bench.sh
set -euo pipefail

BENCH_SEED="${BENCH_SEED:-emil-bench-1}"
BENCH_LEVEL_TYPE="${BENCH_LEVEL_TYPE:-minecraft:normal}"
# Peaceful by default: the ladder measures tool-use + progression capability;
# mobs add variance without adding signal. Combat gets its own scenario when
# we write one.
BENCH_DIFFICULTY="${BENCH_DIFFICULTY:-peaceful}"
BENCH_FRESH_WORLD="${BENCH_FRESH_WORLD:-1}"
BENCH_ONLY="${BENCH_ONLY:-}"
MC_USERNAME="${MC_USERNAME:-Emil}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-nemotron-nano}"

MC_HOST="127.0.0.1"
MC_PORT="25566"
MC_AUTH="offline"
CONTAINER="mc-training"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"
SERVER_DATA="$REPO_DIR/server/data"
WORLD_DIR="$SERVER_DATA/world"
BACKUP_ROOT="$SERVER_DATA/world-backups"
SCENARIOS="$SCRIPT_DIR/bench_scenarios.json"

RUN_ID="bench-$(date +%Y%m%d-%H%M%S)"
RESULTS_DIR="$SCRIPT_DIR/results/$RUN_ID"

log() { echo "[bench $(date +%H:%M:%S)] $*"; }
die() { echo "[bench ABORT] $*" >&2; exit 1; }
rcon() { docker exec "$CONTAINER" rcon-cli "$@" 2>/dev/null; }

# ---- hard safety guards ------------------------------------------------------
[ "$MC_PORT" = "25565" ] && die "MC_PORT is 25565 (the LIVE server). Refusing."
[ "$CONTAINER" = "minecraft" ] && die "Refusing to touch the live 'minecraft' container."
[ -f "$SCENARIOS" ] || die "scenario file missing: $SCENARIOS"
command -v jq >/dev/null || die "jq not found on PATH."
command -v docker >/dev/null || die "docker not found on PATH."
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"

# ---- preflight ---------------------------------------------------------------
log "run-id: $RUN_ID"
curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null \
  || die "LLM endpoint $LLM_BASE_URL/models did not answer. Start the model server first."
log "preflight: LLM endpoint OK"

export LEVEL_TYPE="$BENCH_LEVEL_TYPE"
export DIFFICULTY="$BENCH_DIFFICULTY"
export SEED="$BENCH_SEED"
export SPAWN_MONSTERS="${SPAWN_MONSTERS:-true}"
export SPAWN_ANIMALS="${SPAWN_ANIMALS:-true}"
export GENERATE_STRUCTURES="${GENERATE_STRUCTURES:-true}"

# ---- fresh world -------------------------------------------------------------
if [ "$BENCH_FRESH_WORLD" = "1" ]; then
  log "fresh world: stopping $CONTAINER"
  docker compose -f "$COMPOSE" stop "$CONTAINER" >/dev/null
  if [ -d "$WORLD_DIR" ]; then
    mkdir -p "$BACKUP_ROOT"
    log "fresh world: moving current world aside -> $BACKUP_ROOT/$RUN_ID"
    mv "$WORLD_DIR" "$BACKUP_ROOT/$RUN_ID"
  fi
  log "fresh world: starting with seed='$BENCH_SEED' difficulty='$BENCH_DIFFICULTY'"
fi
docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null

log "waiting for server readiness"
READY=0
for _ in $(seq 1 120); do
  rcon list | grep -q "players online" && { READY=1; break; }
  sleep 2
done
[ "$READY" = "1" ] || die "server did not become ready."
rcon "difficulty $BENCH_DIFFICULTY" >/dev/null || true

mkdir -p "$RESULTS_DIR"

# Record run conditions — a bench score without its conditions is a rumor.
BOT_REV="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BOT_DIRTY="$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
jq -n \
  --arg run_id "$RUN_ID" --arg seed "$BENCH_SEED" --arg difficulty "$BENCH_DIFFICULTY" \
  --arg model "$LLM_MODEL" --arg base_url "$LLM_BASE_URL" \
  --arg bot_rev "$BOT_REV" --argjson bot_dirty "$BOT_DIRTY" \
  --argjson suite_version "$(jq .suite_version "$SCENARIOS")" \
  --arg tool_choice "${EMIL_TOOL_CHOICE:-required}" \
  '{run_id:$run_id, seed:$seed, difficulty:$difficulty, model:$model, base_url:$base_url,
    bot_rev:$bot_rev, bot_dirty:$bot_dirty, suite_version:$suite_version, tool_choice:$tool_choice}' \
  > "$RESULTS_DIR/meta.json"

# ---- helpers -----------------------------------------------------------------
bench_bot_pids() {
  local pid
  for pid in $(pgrep -x emil-bot 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "MC_PORT=$MC_PORT"; then
      echo "$pid"
    fi
  done
}

stop_bot() {
  local launcher="$1"
  kill -TERM "-$launcher" 2>/dev/null || true
  sleep 4
  for pid in $(bench_bot_pids); do kill -TERM "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in $(bench_bot_pids); do kill -KILL "$pid" 2>/dev/null || true; done
}
trap 'stop_bot "${BOT_PID:-0}" 2>/dev/null || true' EXIT

# Objective check → echoes the current count.
check_objective() {
  local type="$1" arg="$2"
  local out n
  case "$type" in
    stat)
      out="$(rcon "scoreboard players get $MC_USERNAME bench_obj")" || out=""
      n="$(grep -oE '[0-9]+' <<<"$out" | head -1 || true)"
      ;;
    inventory)
      out="$(rcon "clear $MC_USERNAME $arg 0")" || out=""
      n="$(grep -oE 'Found [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
      ;;
  esac
  echo "${n:-0}"
}

# ---- scenario loop -----------------------------------------------------------
N_SCEN="$(jq '.scenarios | length' "$SCENARIOS")"
RESULTS_JSON="$RESULTS_DIR/results.jsonl"
: > "$RESULTS_JSON"

for i in $(seq 0 $((N_SCEN - 1))); do
  SCEN="$(jq -c ".scenarios[$i]" "$SCENARIOS")"
  ID="$(jq -r .id <<<"$SCEN")"
  [ -n "$BENCH_ONLY" ] && [ "$ID" != "$BENCH_ONLY" ] && continue
  TITLE="$(jq -r .title <<<"$SCEN")"
  TIMEOUT_S="$(jq -r .timeout_s <<<"$SCEN")"
  OBJ_TYPE="$(jq -r .objective.type <<<"$SCEN")"
  OBJ_TARGET="$(jq -r .objective.target <<<"$SCEN")"
  OBJ_ARG="$(jq -r '.objective.item // .objective.criterion' <<<"$SCEN")"

  SCEN_DIR="$RESULTS_DIR/$ID"
  mkdir -p "$SCEN_DIR/session" "$SCEN_DIR/diary" "$SCEN_DIR/episodes"
  log "=== $ID: $TITLE (timeout ${TIMEOUT_S}s, objective $OBJ_TYPE $OBJ_ARG >= $OBJ_TARGET)"

  # Per-scenario stat objective: recreated so the count starts at 0.
  rcon "scoreboard objectives remove bench_obj" >/dev/null || true
  if [ "$OBJ_TYPE" = "stat" ]; then
    rcon "scoreboard objectives add bench_obj $OBJ_ARG" >/dev/null \
      || die "$ID: could not create stat objective '$OBJ_ARG'"
  fi

  # Launch: fresh session AND diary per scenario — memory, plan file, and
  # spatial map must not leak across stages (the plan file lives in the diary
  # dir and survives restarts by design).
  BOT_LOG="$SCEN_DIR/bot.log"
  env \
    MC_HOST="$MC_HOST" MC_PORT="$MC_PORT" MC_AUTH="$MC_AUTH" MC_USERNAME="$MC_USERNAME" \
    LLM_BASE_URL="$LLM_BASE_URL" LLM_MODEL="$LLM_MODEL" \
    EPISODE_DIR="$SCEN_DIR/episodes" SESSION_DIR="$SCEN_DIR/session" \
    EMIL_DIARY_DIR="$SCEN_DIR/diary" \
    setsid bash "$REPO_DIR/run/npc.sh" >"$BOT_LOG" 2>&1 &
  BOT_PID=$!

  JOINED=0
  for _ in $(seq 1 300); do
    rcon list | grep -q "$MC_USERNAME" && { JOINED=1; break; }
    kill -0 "$BOT_PID" 2>/dev/null || die "$ID: bot exited before joining — see $BOT_LOG"
    sleep 2
  done
  [ "$JOINED" = "1" ] || die "$ID: bot did not join — see $BOT_LOG"

  # World-state reset + kit, only once the player entity exists.
  rcon "clear $MC_USERNAME" >/dev/null || true
  rcon "time set 1000" >/dev/null || true
  rcon "weather clear" >/dev/null || true
  while IFS= read -r cmd; do
    [ -z "$cmd" ] && continue
    rcon "${cmd//\{player\}/$MC_USERNAME}" >/dev/null \
      || log "WARNING: kit command failed: $cmd"
  done < <(jq -r '.kit[]' <<<"$SCEN")

  START="$(date +%s)"
  PASS=0
  COUNT=0
  while [ $(( $(date +%s) - START )) -lt "$TIMEOUT_S" ]; do
    sleep 5
    COUNT="$(check_objective "$OBJ_TYPE" "$OBJ_ARG")"
    if [ "$COUNT" -ge "$OBJ_TARGET" ]; then PASS=1; break; fi
    if ! kill -0 "$BOT_PID" 2>/dev/null && [ -z "$(bench_bot_pids)" ]; then
      log "$ID: bot died mid-scenario — see $BOT_LOG"
      break
    fi
  done
  ELAPSED=$(( $(date +%s) - START ))

  log "$ID: $([ "$PASS" = 1 ] && echo "PASS in ${ELAPSED}s" || echo "FAIL (count=$COUNT/${OBJ_TARGET} after ${ELAPSED}s)")"
  stop_bot "$BOT_PID"

  EPISODE_FILE="$(ls -t "$SCEN_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  jq -nc \
    --arg id "$ID" --arg title "$TITLE" --argjson pass "$PASS" \
    --argjson seconds "$ELAPSED" --argjson count "$COUNT" --argjson target "$OBJ_TARGET" \
    --argjson timeout "$TIMEOUT_S" --arg episode "${EPISODE_FILE:-}" \
    '{id:$id, title:$title, pass:($pass==1), seconds:$seconds, count:$count,
      target:$target, timeout_s:$timeout, episode:$episode}' >> "$RESULTS_JSON"
done

rcon "scoreboard objectives remove bench_obj" >/dev/null || true

# ---- score -------------------------------------------------------------------
log "scoring"
python3 "$SCRIPT_DIR/bench_score.py" --run-dir "$RESULTS_DIR"
log "done. artifacts in $RESULTS_DIR"
