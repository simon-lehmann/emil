#!/usr/bin/env bash
# Eval harness for the emil NPC — the project's measuring stick.
#
# Spins up a fresh training world on the DISPOSABLE mc-training server (:25566),
# runs the bot for a fixed wall-clock window against the locally-served model,
# then scores the run. Everything is env-driven and idempotent (each run gets a
# timestamped id; nothing is ever deleted — old worlds are MOVED aside).
#
# SAFETY: this script only ever touches the 'mc-training' container. It refuses
# to run if the bot port is the live server's (25565), never starts any GPU
# container, and never deletes world data.
#
#   EVAL_MINUTES=30 EVAL_SEED=emil-baseline-1 ./eval/run_eval.sh
#   EVAL_PREFLIGHT_ONLY=1 ./eval/run_eval.sh   # check env & bail, no world change
set -euo pipefail

# ---- config (env-driven, all overridable) -----------------------------------
EVAL_MINUTES="${EVAL_MINUTES:-30}"
EVAL_SEED="${EVAL_SEED:-emil-baseline-1}"
EVAL_LEVEL_TYPE="${EVAL_LEVEL_TYPE:-minecraft:normal}"   # unescaped — itzg escapes it into server.properties
EVAL_DIFFICULTY="${EVAL_DIFFICULTY:-easy}"
EVAL_FRESH_WORLD="${EVAL_FRESH_WORLD:-1}"
MC_USERNAME="${MC_USERNAME:-Emil}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
EVAL_PREFLIGHT_ONLY="${EVAL_PREFLIGHT_ONLY:-0}"

# Fixed for the training server — the bot NEVER points at the live box.
MC_HOST="127.0.0.1"
MC_PORT="25566"
MC_AUTH="offline"
CONTAINER="mc-training"

# ---- paths -------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"
SERVER_DATA="$REPO_DIR/server/data"
WORLD_DIR="$SERVER_DATA/world"
BACKUP_ROOT="$SERVER_DATA/world-backups"
# Eval episodes live INSIDE the run's results dir, not the shared training pool
# (issue #1: eval episodes in data/episodes/ leaked eval-world facts into SFT).
# The bot also stamps non-live episodes `sandboxed` and build_dataset.py drops
# them — this redirect is the first line of defense, the stamp the second.
# NOTE: set after RUN_ID below.
EPISODE_DIR=""
SESSION_DIR="$REPO_DIR/data/sandbox/sessions"
# EVAL_FRESH_SESSION=1 (default): each eval starts from an empty per-run session dir —
# reproducible conditions, and a reloaded oversized history can't 400 the opening turns
# (lc-agent only compacts post-turn). The NPC's real session file is left untouched.
# Set 0 to eval with the shared sandbox session (never the live one — the bot
# sandboxes session+diary itself for any non-25565 port; see bot/src/config.rs).
EVAL_FRESH_SESSION="${EVAL_FRESH_SESSION:-1}"

RUN_ID="$(date +%Y%m%d-%H%M%S)"
RESULTS_DIR="$SCRIPT_DIR/results/$RUN_ID"
EPISODE_DIR="$RESULTS_DIR/episodes"

log() { echo "[eval $(date +%H:%M:%S)] $*"; }
die() { echo "[eval ABORT] $*" >&2; exit 1; }

# ---- hard safety guards ------------------------------------------------------
[ "$MC_PORT" = "25565" ] && die "MC_PORT is 25565 (the LIVE server). Refusing. The eval only ever uses 25566."
[ "$CONTAINER" = "minecraft" ] && die "Refusing: eval must never touch the live 'minecraft' container."

# ---- (a) preflight -----------------------------------------------------------
log "run-id: $RUN_ID"
log "preflight: checking LLM endpoint $LLM_BASE_URL/models"
if ! curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null; then
  die "LLM endpoint $LLM_BASE_URL/models did not answer. Start the model server yourself (this script NEVER launches GPU containers), then re-run."
fi
log "preflight: LLM endpoint OK"

command -v docker >/dev/null || die "docker not found on PATH."
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"

# Export world-shape knobs so compose renders the eval world. Defaults in
# compose.yml preserve the old superflat arena; here we ask for a normal
# survival world so advancements/deaths are exercisable.
export LEVEL_TYPE="$EVAL_LEVEL_TYPE"
export DIFFICULTY="$EVAL_DIFFICULTY"
export SEED="$EVAL_SEED"
export SPAWN_MONSTERS="${SPAWN_MONSTERS:-true}"
export SPAWN_ANIMALS="${SPAWN_ANIMALS:-true}"
export GENERATE_STRUCTURES="${GENERATE_STRUCTURES:-true}"

log "preflight: bringing up $CONTAINER via compose"
docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null

docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" \
  || die "$CONTAINER container does not exist after compose up."
log "preflight: $CONTAINER container exists"

if [ "$EVAL_PREFLIGHT_ONLY" = "1" ]; then
  log "EVAL_PREFLIGHT_ONLY=1 — preflight passed, stopping here. No world changes made."
  exit 0
fi

mkdir -p "$RESULTS_DIR"

# ---- (b) fresh world ---------------------------------------------------------
if [ "$EVAL_FRESH_WORLD" = "1" ]; then
  log "fresh world: stopping $CONTAINER"
  docker compose -f "$COMPOSE" stop "$CONTAINER" >/dev/null
  if [ -d "$WORLD_DIR" ]; then
    mkdir -p "$BACKUP_ROOT"
    DEST="$BACKUP_ROOT/$RUN_ID"
    log "fresh world: moving current world aside -> $DEST (never deleted)"
    mv "$WORLD_DIR" "$DEST"
  else
    log "fresh world: no existing world dir to move"
  fi
  log "fresh world: starting $CONTAINER with seed='$EVAL_SEED' level-type='$EVAL_LEVEL_TYPE' difficulty='$EVAL_DIFFICULTY'"
  docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null
else
  log "EVAL_FRESH_WORLD=0 — reusing existing world"
  docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null
fi

# wait for server readiness by polling rcon 'list'
log "waiting for server readiness (rcon list)"
READY=0
for _ in $(seq 1 120); do
  if docker exec "$CONTAINER" rcon-cli list 2>/dev/null | grep -q "players online"; then
    READY=1
    break
  fi
  sleep 2
done
[ "$READY" = "1" ] || die "server did not become ready in time (rcon list never answered)."
log "server ready"

# ---- (c) launch the bot ------------------------------------------------------
if [ "$EVAL_FRESH_SESSION" = "1" ]; then
  SESSION_DIR="$RESULTS_DIR/session"
  mkdir -p "$SESSION_DIR"
  log "fresh per-run session dir: $SESSION_DIR (shared session untouched)"
fi
SESSION_FILE="$SESSION_DIR/$MC_USERNAME.jsonl"
SESSION_BASELINE_BYTES=0
[ -f "$SESSION_FILE" ] && SESSION_BASELINE_BYTES="$(stat -c %s "$SESSION_FILE")"

BOT_LOG="$RESULTS_DIR/bot.log"
log "launching bot ($MC_USERNAME) -> $BOT_LOG"
LAUNCH_EPOCH="$(date +%s)"
env \
  MC_HOST="$MC_HOST" MC_PORT="$MC_PORT" MC_AUTH="$MC_AUTH" MC_USERNAME="$MC_USERNAME" \
  LLM_BASE_URL="$LLM_BASE_URL" \
  EPISODE_DIR="$EPISODE_DIR" SESSION_DIR="$SESSION_DIR" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$BOT_LOG" 2>&1 &
BOT_PID=$!
log "bot launcher pid=$BOT_PID (builds then connects; waiting for it to join)"

# wait for the bot to actually join before starting the clock (skips build time)
JOINED=0
for _ in $(seq 1 300); do
  if docker exec "$CONTAINER" rcon-cli list 2>/dev/null | grep -q "$MC_USERNAME"; then
    JOINED=1
    break
  fi
  # if the launcher died during build/connect, bail early
  if ! kill -0 "$BOT_PID" 2>/dev/null; then
    die "bot launcher exited before joining — see $BOT_LOG"
  fi
  sleep 2
done
[ "$JOINED" = "1" ] || die "bot did not join within timeout — see $BOT_LOG"

# Pin THIS run's episode file. It is created when the BRAIN starts — a moment
# AFTER the join we just confirmed — so newest-by-mtime can race and pin the
# previous session's file (bit us live 2026-07-17). Deterministic rule instead:
# largest filename epoch >= LAUNCH_EPOCH-5, retrying while the brain spins up.
EPISODE_FILE=""
for _ in $(seq 1 15); do
  EPISODE_FILE="$(ls "$EPISODE_DIR"/ep-*-"$MC_USERNAME".jsonl 2>/dev/null \
    | awk -F'[/-]' -v min="$((LAUNCH_EPOCH - 5))" '{ n = $(NF-1); if (n >= min && n > best) { best = n; f = $0 } } END { print f }' || true)"
  [ -n "$EPISODE_FILE" ] && break
  sleep 2
done
if [ -n "$EPISODE_FILE" ]; then
  log "episode file: $EPISODE_FILE"
else
  log "WARNING: no episode file in $EPISODE_DIR after join — scorer will mark episode MISSING"
fi

START_EPOCH="$(date +%s)"
log "bot joined. start-epoch=$START_EPOCH. running for ${EVAL_MINUTES} min."

# ---- (d) wait EVAL_MINUTES ---------------------------------------------------
TOTAL_SECS=$(( EVAL_MINUTES * 60 ))
ELAPSED=0
STEP=30
while [ "$ELAPSED" -lt "$TOTAL_SECS" ]; do
  sleep "$STEP"
  ELAPSED=$(( ELAPSED + STEP ))
  if ! kill -0 "$BOT_PID" 2>/dev/null; then
    log "WARNING: bot launcher pid $BOT_PID exited early at ${ELAPSED}s — see $BOT_LOG"
    break
  fi
  log "progress: ${ELAPSED}/${TOTAL_SECS}s"
done

END_EPOCH="$(date +%s)"

# ---- (e) stop the bot cleanly ------------------------------------------------
log "stopping bot"
# Only ever kill emil-bot processes that target the TRAINING server: a live
# bot (run/live.sh) runs with MC_PORT=25565 and must survive eval teardown.
# (Group-scoped pkill is not enough — setsid may fork, orphaning $BOT_PID.)
eval_bot_pids() {
  local pid
  for pid in $(pgrep -x emil-bot 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "MC_PORT=$MC_PORT"; then
      echo "$pid"
    fi
  done
}
# Primary: SIGTERM the launcher's process group (setsid made it a group leader).
kill -TERM "-$BOT_PID" 2>/dev/null || true
sleep 5
# Fallback: kill this run's bot binary, matched by training-server env.
for pid in $(eval_bot_pids); do kill -TERM "$pid" 2>/dev/null || true; done
sleep 2
for pid in $(eval_bot_pids); do
  log "eval bot pid $pid still running, sending SIGKILL"
  kill -KILL "$pid" 2>/dev/null || true
done
log "bot stopped"

# ---- (f) score ---------------------------------------------------------------
log "scoring run"
EPISODE_ARGS=()
[ -n "$EPISODE_FILE" ] && EPISODE_ARGS=(--episode "$EPISODE_FILE")
python3 "$SCRIPT_DIR/scoreboard.py" \
  --run-dir "$RESULTS_DIR" \
  --world-dir "$WORLD_DIR" \
  --player "$MC_USERNAME" \
  --start-epoch "$START_EPOCH" \
  --end-epoch "$END_EPOCH" \
  --episode-dir "$EPISODE_DIR" \
  "${EPISODE_ARGS[@]}" \
  --session-dir "$SESSION_DIR" \
  --session-baseline-bytes "$SESSION_BASELINE_BYTES"

log "done. artifacts in $RESULTS_DIR"
