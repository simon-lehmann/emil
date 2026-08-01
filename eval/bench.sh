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
# never the real server, never a GPU container, never deletes a world.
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
LLM_MODEL="${LLM_MODEL:-emil-base}"

# Calibration mode: replace the model with a scripted stand-in
# (eval/mock_llm.py), one script per scenario at $BENCH_SCRIPT_DIR/<id>.json.
# Everything else — world, kit, milestones, scoring — is identical, which is
# the point: a calibration run has to measure the same thing a real run does,
# so it must not take a different code path. Needs no GPU and no weights.
BENCH_SCRIPT_DIR="${BENCH_SCRIPT_DIR:-}"
BENCH_MOCK_PORT="${BENCH_MOCK_PORT:-8011}"

MC_HOST="127.0.0.1"
MC_PORT="25566"
MC_AUTH="offline"
CONTAINER="mc-training"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Model-facing configuration — token budgets + observation shape — comes from
# the ONE owner shared with run/live.sh (LOOP_PLAN.md P0.3): a bench that runs
# different budgets than live measures a model live never ships. The v3-era
# drift this kills: bench bots ran the config.rs defaults (2048 output /
# 20480 window) while live exported 6144/36000 — a think-truncated model on
# the bench, untruncated live, and neither value in meta.json. Overrides
# still work (every knob is ${VAR:-default}); they are recorded either way.
# NOTE the obs default changed with this: v2 on, like live — the controls-1
# surface requires the objects layer, and suite v4 fences the change.
. "$REPO_DIR/run/model_env.sh"
COMPOSE="$REPO_DIR/server/compose.yml"
SERVER_DATA="$REPO_DIR/server/data"
WORLD_DIR="$SERVER_DATA/world"
BACKUP_ROOT="$SERVER_DATA/world-backups"
SCENARIOS="$SCRIPT_DIR/bench_scenarios.json"

# BENCH_RUN_ID override: bench_sweep.sh names its trials <sweep>-t<n> so the
# sweep's members are addressable without racing "newest dir wins".
RUN_ID="${BENCH_RUN_ID:-bench-$(date +%Y%m%d-%H%M%S)}"
RESULTS_DIR="$SCRIPT_DIR/results/$RUN_ID"

log() { echo "[bench $(date +%H:%M:%S)] $*"; }
die() { echo "[bench ABORT] $*" >&2; exit 1; }
rcon() { docker exec "$CONTAINER" rcon-cli "$@" 2>/dev/null; }

# Run an rcon command and require its REPLY to contain `$2`.
#
# rcon-cli exits 0 even when the game rejects the command — verified:
# `scoreboard objectives add <existing> <criterion>` prints "An objective
# already exists by that name" and still exits 0. Every `|| die` / `|| log`
# guard on an rcon call is therefore blind, which is how stage N silently ran
# with stage N-1's objectives still bound to the wrong criteria and carrying
# their scores (s3/s4 "passed" in 6s reading s2's counters). Check the text.
rcon_expect() {
  local cmd="$1" want="$2" what="$3" out
  out="$(rcon "$cmd")" || true
  case "$out" in
    *"$want"*) return 0 ;;
    *) die "$what — rcon said: ${out:-<no reply>}" ;;
  esac
}

# ---- hard safety guards ------------------------------------------------------
[ "$MC_PORT" = "25565" ] && die "MC_PORT is 25565 (the REAL server). Refusing."
[ "$CONTAINER" = "minecraft" ] && die "Refusing to touch the live 'minecraft' container."
[ -f "$SCENARIOS" ] || die "scenario file missing: $SCENARIOS"
command -v jq >/dev/null || die "jq not found on PATH."
command -v docker >/dev/null || die "docker not found on PATH."
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"

# ---- preflight ---------------------------------------------------------------
log "run-id: $RUN_ID"
if [ -n "$BENCH_SCRIPT_DIR" ]; then
  [ -d "$BENCH_SCRIPT_DIR" ] || die "BENCH_SCRIPT_DIR '$BENCH_SCRIPT_DIR' is not a directory."
  # The mode is derived from the script dir, not hardcoded "mock-oracle" for
  # everything scripted: the v3 floor run (bench-20260727-103117) recorded
  # model:"mock-oracle", so an all-zero floor sweep and a broken oracle were
  # indistinguishable without opening mock.log. oracle_scripts -> "oracle",
  # floor_scripts -> "floor", anything else keeps its basename verbatim.
  BENCH_MODE="$(basename "$BENCH_SCRIPT_DIR")"; BENCH_MODE="${BENCH_MODE%_scripts}"
  LLM_MODEL="mock-$BENCH_MODE"
  log "preflight: CALIBRATION mode ($BENCH_MODE) — scripted stand-in from $BENCH_SCRIPT_DIR (no GPU)"
else
  BENCH_MODE="model"
  curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null \
    || die "LLM endpoint $LLM_BASE_URL/models did not answer. Start the model server first."
  log "preflight: LLM endpoint OK"
fi

export LEVEL_TYPE="$BENCH_LEVEL_TYPE"
export DIFFICULTY="$BENCH_DIFFICULTY"
export SEED="$BENCH_SEED"
export SPAWN_MONSTERS="${SPAWN_MONSTERS:-true}"
export SPAWN_ANIMALS="${SPAWN_ANIMALS:-true}"
export GENERATE_STRUCTURES="${GENERATE_STRUCTURES:-true}"

# ---- fresh world -------------------------------------------------------------
wait_server_ready() {
  log "waiting for server readiness"
  local ready=0
  for _ in $(seq 1 120); do
    rcon list | grep -q "players online" && { ready=1; break; }
    sleep 2
  done
  [ "$ready" = "1" ] || die "server did not become ready."
  rcon "difficulty $BENCH_DIFFICULTY" >/dev/null || true
}

# Stop the server, archive the current world under $BACKUP_ROOT/<name>, and
# come back up on a regenerated world (same $SEED — the exports above are what
# compose feeds the container). Never deletes: used worlds are moved aside,
# ~16 MB each.
cycle_world() {
  local backup_name="$1"
  log "fresh world: stopping $CONTAINER"
  docker compose -f "$COMPOSE" stop "$CONTAINER" >/dev/null
  if [ -d "$WORLD_DIR" ]; then
    mkdir -p "$BACKUP_ROOT"
    log "fresh world: moving current world aside -> $BACKUP_ROOT/$backup_name"
    mv "$WORLD_DIR" "$BACKUP_ROOT/$backup_name"
  fi
  log "fresh world: starting with seed='$BENCH_SEED' difficulty='$BENCH_DIFFICULTY'"
  docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null
  wait_server_ready
}

if [ "$BENCH_FRESH_WORLD" = "1" ]; then
  cycle_world "$RUN_ID"
else
  docker compose -f "$COMPOSE" up -d "$CONTAINER" >/dev/null
  wait_server_ready
fi

# Validate every scoreboard criterion AND inventory item id against the live
# registry before any stage runs. A rejected name never fails at bench time —
# its milestone just reads 0 for the whole run (check_criteria.py's docstring
# has the mechanics), so a run that would be blind must not start.
log "preflight: validating scenario criteria + item ids against the server"
python3 "$SCRIPT_DIR/check_criteria.py" --scenarios "$SCENARIOS" \
  || die "bench_scenarios.json contains names the server rejects — see above"

mkdir -p "$RESULTS_DIR"

# Record run conditions — a bench score without its conditions is a rumor.
BOT_REV="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BOT_DIRTY="$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
# Era stamp (docs/INTERFACES.md §3): same name and derivation as the episode
# header's harness_rev, taken from the runner's checkout. The header's
# build-time value — once A12 stamps it — is read back by bench_score.py,
# which also derives prompt_rev from the served system prompt.
HARNESS_REV="$(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo unknown)"

# The scorer's denominator: what this run PROMISED to attempt. Recorded up
# front so a runner that crashes mid-suite cannot score over just the stages
# it happened to finish — bench_score.py scores every id listed here, and a
# missing result row is a 0 with died:true, not a smaller suite.
if [ -n "$BENCH_ONLY" ]; then
  STAGES_EXPECTED="$(jq -c --arg only "$BENCH_ONLY" \
    '[.scenarios[].id | select(. == $only)]' "$SCENARIOS")"
  [ "$STAGES_EXPECTED" != "[]" ] || die "BENCH_ONLY='$BENCH_ONLY' matches no scenario id"
else
  STAGES_EXPECTED="$(jq -c '[.scenarios[].id]' "$SCENARIOS")"
fi

# Dataset lineage of the SERVED weights: resolve the model dir (env MODEL_PATH wins;
# otherwise read --model out of the serving container's args and map the container's
# HF cache back to the host's) and pick up its lineage.json (written by the
# merge/quantize steps). Base models and pre-lineage checkpoints record nulls —
# "unknown" is data too.
# SERVE_NAME is auto-detected rather than defaulted to one script's container
# name: the serving container is whichever serve/*.sh was started (nemotron-npc,
# qwen-npc, ...), and hardcoding one of them silently records model_path:null —
# a run that looks lineage-free instead of one pointed at the wrong container.
# MODEL MODE ONLY: a calibration run queried no model, so it gets nulls
# explicitly — the v3 floor/oracle runs inherited model_path/dataset_id from
# whatever container happened to publish :8000, attributing scripted runs to
# a training run. False lineage is worse than none.
MODEL_PATH="${MODEL_PATH:-}"
DATASET_ID=null; TRAIN_RUN=null; SERVE_IMAGE=""; SERVE_IMAGE_ID=""
if [ "$BENCH_MODE" = "model" ]; then
  SERVE_NAME="${SERVE_NAME:-$(docker ps --filter publish=8000 --format '{{.Names}}' | head -1)}"
  if [[ -n "$SERVE_NAME" ]]; then
    # The inference stack itself, pinned per run: both serve scripts run
    # mutable nightly tags, so a background `docker pull` can change the
    # stack under an A/B silently. The tag says what was asked for; the
    # image id says what actually ran.
    SERVE_IMAGE="$(docker inspect "$SERVE_NAME" --format '{{.Config.Image}}' 2>/dev/null || true)"
    SERVE_IMAGE_ID="$(docker inspect "$SERVE_NAME" --format '{{.Image}}' 2>/dev/null || true)"
  fi
  if [[ -z "$MODEL_PATH" ]]; then
    CONTAINER_MODEL="$(docker inspect "$SERVE_NAME" \
        --format '{{json .Args}}' 2>/dev/null \
      | jq -r 'index("--model") as $i | if $i then .[$i+1] else empty end' || true)"
    [[ -n "$CONTAINER_MODEL" ]] && \
      MODEL_PATH="${CONTAINER_MODEL/#\/root\/.cache\/huggingface/$HOME/.cache/huggingface}"
  fi
  if [[ -n "$MODEL_PATH" && -f "$MODEL_PATH/lineage.json" ]]; then
    DATASET_ID="$(jq '.dataset_id' "$MODEL_PATH/lineage.json")"
    TRAIN_RUN="$(jq '.train_run' "$MODEL_PATH/lineage.json")"
  fi
fi

jq -n \
  --arg run_id "$RUN_ID" --arg seed "$BENCH_SEED" --arg difficulty "$BENCH_DIFFICULTY" \
  --arg model "$LLM_MODEL" --arg base_url "$LLM_BASE_URL" \
  --arg bot_rev "$BOT_REV" --argjson bot_dirty "$BOT_DIRTY" \
  --arg harness_rev "$HARNESS_REV" \
  --argjson suite_version "$(jq .suite_version "$SCENARIOS")" \
  --arg tool_choice "${EMIL_TOOL_CHOICE:-required}" \
  --argjson obs_v2 "$([ "$EMIL_OBS_V2" = "0" ] && echo false || echo true)" \
  --argjson imperatives "$([ "$EMIL_PROGRESSION_IMPERATIVES" = "0" ] && echo false || echo true)" \
  --arg model_path "$MODEL_PATH" \
  --argjson dataset_id "$DATASET_ID" --argjson train_run "$TRAIN_RUN" \
  --argjson stages_expected "$STAGES_EXPECTED" \
  --arg mode "$BENCH_MODE" --arg calib_scripts "$BENCH_SCRIPT_DIR" \
  --argjson llm_max_tokens "$LLM_MAX_TOKENS" \
  --argjson llm_context_window "$LLM_CONTEXT_WINDOW" \
  --arg serve_image "$SERVE_IMAGE" --arg serve_image_id "$SERVE_IMAGE_ID" \
  '{run_id:$run_id, seed:$seed, difficulty:$difficulty, model:$model, base_url:$base_url,
    mode:$mode, calib_scripts:(if $calib_scripts == "" then null else $calib_scripts end),
    model_path:(if $model_path == "" then null else $model_path end),
    train_run:$train_run, dataset_id:$dataset_id,
    serve_image:(if $serve_image == "" then null else $serve_image end),
    serve_image_id:(if $serve_image_id == "" then null else $serve_image_id end),
    llm_max_tokens:$llm_max_tokens, llm_context_window:$llm_context_window,
    bot_rev:$bot_rev, bot_dirty:$bot_dirty, harness_rev:$harness_rev,
    suite_version:$suite_version, tool_choice:$tool_choice,
    obs_v2:$obs_v2, progression_imperatives:$imperatives,
    stages_expected:$stages_expected}' \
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
stop_mock() {
  [ -n "${MOCK_PID:-}" ] || return 0
  kill -TERM "$MOCK_PID" 2>/dev/null || true
  wait "$MOCK_PID" 2>/dev/null || true
  MOCK_PID=""
}
trap 'stop_bot "${BOT_PID:-0}" 2>/dev/null || true; stop_mock 2>/dev/null || true' EXIT

# Current value of one milestone.
#   stat      — sums the objectives registered for its criteria (one per
#               criterion, so "any log species" is a sum, not a guess).
#   inventory — probes the live inventory with a no-op `clear`.
# An unset score prints "Can't get value of <obj> for <player>; none is set",
# which carries digits only inside the objective NAME — hence the match on
# "has N" rather than on the first number in the line.
ms_value() {
  local idx="$1" type="$2" spec="$3"
  local total=0 out n j
  case "$type" in
    stat)
      local crits; IFS=',' read -ra crits <<<"$spec"
      for j in "${!crits[@]}"; do
        out="$(rcon "scoreboard players get $MC_USERNAME bm_${idx}_${j}")" || out=""
        n="$(grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
        total=$(( total + ${n:-0} ))
      done
      ;;
    inventory)
      out="$(rcon "clear $MC_USERNAME $spec 0")" || out=""
      n="$(grep -oE 'Found [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
      total="${n:-0}"
      ;;
  esac
  echo "$total"
}

# Objectives this script has created, so they can be removed by name.
#
# Do NOT go back to parsing `scoreboard objectives list`: that reply is
# truncated once there are a dozen or so objectives (it cut off mid-name at
# `..., [bm_1_6`), so a removal loop driven by it only ever sees a prefix of
# what exists — which is half of why stage N inherited stage N-1's counters.
CREATED_OBJECTIVES=()

clear_bench_objectives() {
  local obj
  for obj in "${CREATED_OBJECTIVES[@]:-}"; do
    [ -n "$obj" ] && rcon "scoreboard objectives remove $obj" >/dev/null 2>&1
  done
  CREATED_OBJECTIVES=()
  rcon "scoreboard objectives remove bench_obj" >/dev/null 2>&1 || true
}

# ---- scenario loop -----------------------------------------------------------
N_SCEN="$(jq '.scenarios | length' "$SCENARIOS")"
RESULTS_JSON="$RESULTS_DIR/results.jsonl"
: > "$RESULTS_JSON"
SETS="$(jq -c '.criteria_sets // {}' "$SCENARIOS")"
START_POS="$(jq -r 'if .start_pos then "\(.start_pos.x) \(.start_pos.y) \(.start_pos.z)" else "null" end' "$SCENARIOS")"
[ "$START_POS" = "null" ] \
  && log "WARNING: no start_pos — stages will begin wherever the server spawns the bot, which varies run to run even on a fixed seed" \
  || log "start position (fixed for every stage): $START_POS"

STAGES_RUN=0
PREV_ID=""
for i in $(seq 0 $((N_SCEN - 1))); do
  SCEN="$(jq -c ".scenarios[$i]" "$SCENARIOS")"
  ID="$(jq -r .id <<<"$SCEN")"
  [ -n "$BENCH_ONLY" ] && [ "$ID" != "$BENCH_ONLY" ] && continue

  # Fresh world for EVERY stage, not just the run (suite v5). Between stages
  # the old flow reset inventory/time/weather but the TERRAIN persisted, so a
  # stage inherited its predecessors' diggings: in the v4 oracle sweep
  # (sweep-20260730-205951, 0/3 on s4) s4's teleport to start_pos dropped the
  # bot straight down the 14-deep shaft s3 had dug in the same column — its
  # first "digs" broke s3's leftover crafting table at y=68. That coupling
  # holds for model runs too: how a model plays s3 rewrites the world s4 is
  # scored in. A stage score is only a measurement of the stage if every
  # stage starts from the seed world.
  if [ "$STAGES_RUN" -gt 0 ] && [ "$BENCH_FRESH_WORLD" = "1" ]; then
    cycle_world "$RUN_ID-used-by-$PREV_ID"
  fi
  STAGES_RUN=$((STAGES_RUN + 1))
  PREV_ID="$ID"

  TITLE="$(jq -r .title <<<"$SCEN")"
  TIMEOUT_S="$(jq -r .timeout_s <<<"$SCEN")"

  # Flatten this stage's milestones into parallel arrays. `criteria_set` is
  # resolved here so the polling loop never has to look anything up.
  MS_ID=(); MS_TYPE=(); MS_TARGET=(); MS_SPEC=(); MS_DESC=(); MS_DONE=(); MS_AT=()
  COMPLETION_IDX=-1
  while IFS=$'\t' read -r m_idx m_id m_type m_target m_completion m_spec m_desc; do
    MS_ID+=("$m_id"); MS_TYPE+=("$m_type"); MS_TARGET+=("$m_target")
    MS_SPEC+=("$m_spec"); MS_DESC+=("$m_desc"); MS_DONE+=(0); MS_AT+=(-1)
    if [ "$m_completion" = "true" ]; then COMPLETION_IDX="$m_idx"; fi
  done < <(jq -r --argjson sets "$SETS" '
      .milestones | to_entries[] | .key as $i | .value as $m |
      [ $i, $m.id, $m.type, ($m.target // 1), ($m.completion // false),
        (if $m.type == "stat"
         then ((($m.criteria // [])
                + (if $m.criteria_set then ($sets[$m.criteria_set] // []) else [] end))
               | join(","))
         else $m.item end),
        ($m.desc // "") ] | @tsv' <<<"$SCEN")

  N_MS="${#MS_ID[@]}"
  [ "$N_MS" -gt 0 ] || die "$ID: scenario has no milestones"
  # The last milestone is the completion objective by convention; requiring the
  # flag to be explicit stops a reordering edit from silently moving the finish
  # line.
  [ "$COMPLETION_IDX" -ge 0 ] || die "$ID: no milestone marked \"completion\": true"

  SCEN_DIR="$RESULTS_DIR/$ID"
  mkdir -p "$SCEN_DIR/session" "$SCEN_DIR/diary" "$SCEN_DIR/episodes"
  TRACE="$SCEN_DIR/trace.jsonl"
  : > "$TRACE"
  log "=== $ID: $TITLE (timeout ${TIMEOUT_S}s, $N_MS milestones, completion=${MS_ID[$COMPLETION_IDX]})"

  # Per-scenario objectives, recreated so every counter starts at 0. One
  # objective per criterion; ms_value sums them.
  clear_bench_objectives
  for m in $(seq 0 $((N_MS - 1))); do
    [ "${MS_TYPE[$m]}" = "stat" ] || continue
    IFS=',' read -ra CRITS <<<"${MS_SPEC[$m]}"
    for c in "${!CRITS[@]}"; do
      # remove-then-add, and require the reply to say it was actually created.
      # A surviving objective from an earlier stage is still bound to that
      # stage's criterion and still holds its score, so a silently-skipped
      # create doesn't read as zero — it reads as the previous stage's answer.
      rcon "scoreboard objectives remove bm_${m}_${c}" >/dev/null 2>&1 || true
      rcon_expect "scoreboard objectives add bm_${m}_${c} ${CRITS[$c]}" \
        "Created new objective" \
        "$ID: could not create objective for '${CRITS[$c]}' (run eval/check_criteria.py)"
      CREATED_OBJECTIVES+=("bm_${m}_${c}")
    done
  done

  # Calibration mode: one scripted stand-in per scenario, restarted so its
  # cursor begins at step 0 for every stage.
  STAGE_LLM_URL="$LLM_BASE_URL"
  if [ -n "$BENCH_SCRIPT_DIR" ]; then
    SCRIPT_FILE="$BENCH_SCRIPT_DIR/$ID.json"
    [ -f "$SCRIPT_FILE" ] || die "$ID: no calibration script at $SCRIPT_FILE"
    stop_mock
    python3 "$SCRIPT_DIR/mock_llm.py" --script "$SCRIPT_FILE" \
      --port "$BENCH_MOCK_PORT" --trace "$SCEN_DIR/mock.jsonl" \
      >"$SCEN_DIR/mock.log" 2>&1 &
    MOCK_PID=$!
    STAGE_LLM_URL="http://127.0.0.1:$BENCH_MOCK_PORT/v1"
    for _ in $(seq 1 30); do
      curl -sf --max-time 2 "$STAGE_LLM_URL/models" >/dev/null && break
      sleep 1
    done
    curl -sf --max-time 2 "$STAGE_LLM_URL/models" >/dev/null \
      || die "$ID: scripted stand-in did not come up — see $SCEN_DIR/mock.log"
  fi

  # Launch: fresh session AND diary per scenario — memory, plan file, and
  # spatial map must not leak across stages (the plan file lives in the diary
  # dir and survives restarts by design).
  BOT_LOG="$SCEN_DIR/bot.log"
  env \
    MC_HOST="$MC_HOST" MC_PORT="$MC_PORT" MC_AUTH="$MC_AUTH" MC_USERNAME="$MC_USERNAME" \
    LLM_BASE_URL="$STAGE_LLM_URL" LLM_MODEL="$LLM_MODEL" \
    LLM_MAX_TOKENS="$LLM_MAX_TOKENS" LLM_CONTEXT_WINDOW="$LLM_CONTEXT_WINDOW" \
    EPISODE_DIR="$SCEN_DIR/episodes" SESSION_DIR="$SCEN_DIR/session" \
    EMIL_DIARY_DIR="$SCEN_DIR/diary" \
    EMIL_OBS_V2="$EMIL_OBS_V2" \
    EMIL_PROGRESSION_IMPERATIVES="$EMIL_PROGRESSION_IMPERATIVES" \
    setsid bash "$REPO_DIR/run/npc.sh" >"$BOT_LOG" 2>&1 &
  BOT_PID=$!

  JOINED=0
  for _ in $(seq 1 300); do
    rcon list | grep -q "$MC_USERNAME" && { JOINED=1; break; }
    kill -0 "$BOT_PID" 2>/dev/null || die "$ID: bot exited before joining — see $BOT_LOG"
    sleep 2
  done
  [ "$JOINED" = "1" ] || die "$ID: bot did not join — see $BOT_LOG"

  # World-state reset, only once the player entity exists.
  rcon "clear $MC_USERNAME" >/dev/null || true
  rcon "time set 1000" >/dev/null || true
  rcon "weather clear" >/dev/null || true

  # Kit BEFORE the teleport (and before the settle wait). The bot starts its
  # first turn as soon as it has perception, so every second between join and
  # kit is a second it can spend acting on an inventory that is about to
  # change: s2's opening call returned "not enough birch logs — have 0" for a
  # stage whose kit is eight birch logs. Narrow the window as far as the
  # join-poll allows, and give the items first so the phantom-empty view is
  # the shortest-lived thing here.
  while IFS= read -r cmd; do
    [ -z "$cmd" ] && continue
    KIT_CMD="${cmd//\{player\}/$MC_USERNAME}"
    # `give` replies "Gave N [Item] to <player>"; anything else is a failure
    # that rcon-cli's exit code would have hidden.
    rcon_expect "$KIT_CMD" "to $MC_USERNAME" "$ID: kit command failed: $KIT_CMD"
  done < <(jq -r '.kit[]' <<<"$SCEN")

  # Deterministic start position. A fixed seed does NOT fix where the bot
  # starts — the server picks a random point inside the spawn radius on every
  # join, and across ten runs of emil-bench-1 that spanned ~20 blocks
  # horizontally and y=71..83. Different terrain and different trees in range
  # went straight into the score. Teleporting is what makes "same seed" mean
  # "same starting world".
  if [ "$START_POS" != "null" ]; then
    rcon_expect "tp $MC_USERNAME $START_POS" "Teleported" \
      "$ID: could not teleport to start position $START_POS"
    sleep 3   # let the chunk load and the bot settle before it is observed
  fi

  START="$(date +%s)"
  PASS=0
  DIED=0
  while [ $(( $(date +%s) - START )) -lt "$TIMEOUT_S" ]; do
    sleep 5
    NOW=$(( $(date +%s) - START ))
    TICK=""
    for m in $(seq 0 $((N_MS - 1))); do
      # Milestones are latched: once hit they stop being polled. Beyond saving
      # rcon round-trips, this is what makes a non-monotonic probe (an
      # inventory count that falls when the item is consumed) safe to use — the
      # first sighting is the measurement.
      if [ "${MS_DONE[$m]}" = "1" ]; then
        V="${MS_TARGET[$m]}"
      else
        V="$(ms_value "$m" "${MS_TYPE[$m]}" "${MS_SPEC[$m]}")"
        if [ "$V" -ge "${MS_TARGET[$m]}" ]; then
          MS_DONE[$m]=1
          MS_AT[$m]=$NOW
          log "$ID: + ${MS_ID[$m]} at ${NOW}s (${MS_DESC[$m]})"
        fi
      fi
      TICK="$TICK,\"${MS_ID[$m]}\":$V"
    done
    # Per-tick progress trace: the curve, not just the endpoint. This is what
    # lets a run that failed still say where and when it stalled.
    echo "{\"t\":$NOW${TICK}}" >> "$TRACE"

    [ "${MS_DONE[$COMPLETION_IDX]}" = "1" ] && { PASS=1; break; }
    if ! kill -0 "$BOT_PID" 2>/dev/null && [ -z "$(bench_bot_pids)" ]; then
      log "$ID: bot died mid-scenario — see $BOT_LOG"
      DIED=1
      break
    fi
  done
  ELAPSED=$(( $(date +%s) - START ))

  HIT=0
  for m in $(seq 0 $((N_MS - 1))); do [ "${MS_DONE[$m]}" = "1" ] && HIT=$((HIT + 1)); done
  log "$ID: $([ "$PASS" = 1 ] && echo "PASS in ${ELAPSED}s" || echo "FAIL after ${ELAPSED}s") — milestones $HIT/$N_MS"
  stop_bot "$BOT_PID"
  stop_mock

  # Milestone rows for the scorer. `at_s` is -1 for milestones never reached.
  MS_JSON="[]"
  for m in $(seq 0 $((N_MS - 1))); do
    MS_JSON="$(jq -c \
      --arg id "${MS_ID[$m]}" --arg desc "${MS_DESC[$m]}" \
      --argjson target "${MS_TARGET[$m]}" --argjson hit "${MS_DONE[$m]}" \
      --argjson at "${MS_AT[$m]}" \
      --argjson completion "$([ "$m" = "$COMPLETION_IDX" ] && echo true || echo false)" \
      '. + [{id:$id, desc:$desc, target:$target, hit:($hit==1),
             at_s:(if $at < 0 then null else $at end), completion:$completion}]' \
      <<<"$MS_JSON")"
  done

  EPISODE_FILE="$(ls -t "$SCEN_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  jq -nc \
    --arg id "$ID" --arg title "$TITLE" --argjson pass "$PASS" \
    --argjson seconds "$ELAPSED" --argjson timeout "$TIMEOUT_S" \
    --argjson par "$(jq -r '.par_s // "null"' <<<"$SCEN")" \
    --argjson milestones "$MS_JSON" --argjson died "$DIED" \
    --arg episode "${EPISODE_FILE:-}" --arg trace "$TRACE" \
    '{id:$id, title:$title, pass:($pass==1), seconds:$seconds, timeout_s:$timeout,
      par_s:$par, bot_died:($died==1), milestones:$milestones,
      episode:$episode, trace:$trace}' >> "$RESULTS_JSON"
done

clear_bench_objectives

# ---- score -------------------------------------------------------------------
log "scoring"
python3 "$SCRIPT_DIR/bench_score.py" --run-dir "$RESULTS_DIR"
log "done. artifacts in $RESULTS_DIR"
