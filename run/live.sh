#!/usr/bin/env bash
# Continuous real-server run: Emil on the real server (:25565), restarted on crash.
#
# This is the data-collection mode of the flywheel. Episodes append to
# data/episodes/ep-<epoch>-<name>.jsonl exactly like eval runs, and the
# persistent session (data/sessions/<name>.jsonl) carries his memory across
# restarts. Nothing is ingested automatically: at the next retraining cycle,
# train/build_dataset.py picks these episodes up via build_from_episodes,
# gated by --episode-min-epoch (raise the floor to start a new era).
#
# NOT a measuring stick: live episodes are uncontrolled (real players,
# persistent world, restarts) — never score them. Checkpoint metrics come
# from eval/run_eval.sh only (see eval/README.md).
#
#   run/live.sh            # start supervised loop (foreground; use tmux/nohup)
#   run/live.sh stop       # stop supervisor + bot
#   run/live.sh status     # is it running, which episode file is current
#
# Knobs (env): MC_USERNAME (default Emil), MC_PORT (default 25565), LLM_MODEL, LLM_BASE_URL — same as npc.sh.
#
# Disk hygiene: each loop iteration runs scripts/rotate_logs.sh (gzips cold
# bot-*.log/episodes, deletes only old .log.gz — episodes are never deleted).
# See ROTATE_* knobs there. Because a healthy forever-session bot may run for
# weeks without restarting (so the between-restart pass never fires), a
# background watcher also copytruncates the ACTIVE bot log whenever it
# outgrows LOG_ROTATE_MB (default 64) — logs only; the live episode file is
# real training data and is never touched mid-run. A bot that gives up after
# a sustained LLM outage exits 42 (see bot/src/brain.rs
# LLM_UNREACHABLE_EXIT_CODE); the restart loop below re-runs the LLM /models
# preflight every iteration and blocks the respawn until it passes, instead
# of hammering a dead endpoint.
#
# Evals may run concurrently: run_eval.sh teardown only kills bots whose env
# targets the training server (MC_PORT=25566); this bot is never matched.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

LOG_DIR="$ROOT/run/logs/live"
PIDFILE="$LOG_DIR/supervisor.pid"
mkdir -p "$LOG_DIR"

export MC_HOST="${MC_HOST:-127.0.0.1}"
export MC_PORT="${MC_PORT:-25565}"
: "${MC_AUTH:?set MC_AUTH explicitly (offline|microsoft) for the target server}"
export MC_AUTH
export MC_USERNAME="${MC_USERNAME:-Emil}"
export LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8000/v1}"
# Token budgets + observation shape live in run/model_env.sh — the ONE owner,
# shared with eval/bench.sh so the bench measures the configuration live
# actually runs (LOOP_PLAN.md P0.3). Override any knob in the environment as
# before; the defaults and their full rationale moved there verbatim.
. "$ROOT/run/model_env.sh"

# The dashboard travels with the real-server run: emil.example.com is only
# interesting while there is a run to watch, and having to remember two
# commands is how you end up staring at a dead page. Both are user systemd
# units (tools/dash/README.md), so this is idempotent and costs nothing when
# they are already up. Never fatal — a dashboard problem must not stop the run.
DASH_UNITS=(emil-dash cloudflared)
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# LoadState, not a parse of `list-unit-files` — the table form returned a
# spurious miss while a unit was mid-stop, and a false "not installed" would
# silently skip the dashboard for a whole iteration.
dash_units_present() {
  [[ "$(systemctl --user show -p LoadState --value "${DASH_UNITS[0]}.service" 2>/dev/null)" == "loaded" ]]
}

ensure_dash() {
  [[ "${EMIL_NO_DASH:-0}" == "1" ]] && return 0
  dash_units_present || { echo "[live] dashboard units not installed — see tools/dash/README.md"; return 0; }
  for u in "${DASH_UNITS[@]}"; do
    if [[ "$(systemctl --user is-active "$u" 2>/dev/null)" != "active" ]]; then
      echo "[live] starting $u"
      systemctl --user start "$u" 2>&1 | sed 's/^/[live] /' || true
    fi
  done
}

dash_status() {
  dash_units_present || return 0
  for u in "${DASH_UNITS[@]}"; do
    printf '%-12s %s\n' "$u:" "$(systemctl --user is-active "$u" 2>/dev/null || echo unknown)"
  done
  [[ -f "$HOME/.cloudflared/config.yml" ]] &&
    grep -m1 'hostname:' "$HOME/.cloudflared/config.yml" |
      awk '{printf "dash url:    https://%s\n", $NF}'
}

# LIVENESS IS TURNS TAKEN, NOT A PID. The brain runs as its own task inside the
# bot process, so anything that stops it — a panic, a deadlock, an LLM stream
# that never completes — leaves a process that still passes `kill -0` and still
# holds the username while Emil stands still. Live 2026-07-27: eight hours
# frozen, reported as "running" the entire time. The bot now exits 43 when the
# brain task dies (brain.rs BRAIN_DEAD_EXIT_CODE), which covers panics; this
# watchdog covers the rest, because a HUNG brain never panics and never exits.
#
# The signal is the episode file's mtime: every turn appends rows, and idle
# wakes keep appending even when nothing is happening, so a live bot cannot go
# quiet for long. The threshold is deliberately far above any legitimate gap
# (idle wakes run ~1/min; the longest queued activities are minutes) — this is
# a "definitely wedged" check, not a latency alarm. STALL_TIMEOUT_S=0 disables.
STALL_TIMEOUT_S="${STALL_TIMEOUT_S:-900}"
STALL_CHECK_S="${STALL_CHECK_S:-60}"

# Seconds since the newest episode for this username was last appended to,
# floored at `$1` (the bot's start time; pass 0 to measure the file alone).
# The floor matters in both directions: a bot that has not written its first
# row yet is still judged — from its own start, so a wedge during boot is
# caught — and a stale episode left by a PREVIOUS run can never make a healthy,
# still-connecting bot look like it has been silent for hours.
episode_idle_s() {
  local since="$1" ep mtime now
  ep="$(ls -t "$ROOT"/data/episodes/ep-*-"$MC_USERNAME".jsonl 2>/dev/null | head -1)"
  mtime=0
  if [[ -n "$ep" && -f "$ep" ]]; then
    mtime=$(stat -c %Y "$ep" 2>/dev/null || echo 0)
  fi
  if (( mtime < since )); then mtime="$since"; fi
  now=$(date +%s)
  echo $(( now - mtime ))
}

case "${1:-start}" in
  stop)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      PID="$(cat "$PIDFILE")"
      kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
      echo "sent TERM to supervisor group $PID"
    else
      echo "not running"
    fi
    # The dashboard deliberately stays up: when the run dies, the page telling
    # you it died is the thing you want. Stop it with
    #   systemctl --user stop emil-dash cloudflared
    exit 0 ;;
  status)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "running (supervisor pid $(cat "$PIDFILE"))"
      ls -t "$ROOT"/data/episodes/ep-*-"$MC_USERNAME".jsonl 2>/dev/null | head -1 \
        | xargs -r -I{} sh -c 'echo "episode: {} ($(wc -l < {}) lines)"'
      # "running" is a claim about the PID; whether he is TAKING TURNS is a
      # different question, and the one that matters. Report both — the eight
      # hours on 2026-07-27 were "running" from the first second to the last.
      IDLE="$(episode_idle_s 0)"
      if (( STALL_TIMEOUT_S > 0 && IDLE > STALL_TIMEOUT_S )); then
        echo "brain:       STALLED — no episode rows for ${IDLE}s (> ${STALL_TIMEOUT_S}s)"
      else
        echo "brain:       last turn ${IDLE}s ago"
      fi
    else
      echo "not running"
    fi
    dash_status
    exit 0 ;;
  start) ;;
  *) echo "usage: run/live.sh [start|stop|status]" >&2; exit 2 ;;
esac

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDFILE")); run/live.sh stop first" >&2
  exit 1
fi

# Preflight: model server and live MC server must both be up. We never start
# the GPU container from here (unified memory — see the dgx-spark runbook).
if ! curl -sf "$LLM_BASE_URL/models" >/dev/null; then
  echo "LLM not reachable at $LLM_BASE_URL — start one of serve/*.sh (nemotron.sh, qwen.sh)" >&2
  exit 1
fi
if ! timeout 3 bash -c "exec 3<>/dev/tcp/$MC_HOST/$MC_PORT" 2>/dev/null; then
  echo "no Minecraft server at $MC_HOST:$MC_PORT" >&2
  exit 1
fi
# Data-version preflight: warn LOUDLY if the jar dumps under data/mc/ don't
# match the server VERSION pinned in server/compose.yml (or are missing) — the
# bot would run with stale/fallback recipe+tag knowledge. Non-fatal by design:
# a version drift degrades crafting knowledge, it doesn't make the run useless.
if ! python3 "$ROOT/scripts/check_data_version.py"; then
  echo "==============================================================" >&2
  echo "[live] WARNING: data/mc/ jar dump is missing or does not match" >&2
  echo "[live] the pinned server version (see diagnostics above)."     >&2
  echo "[live] Run scripts/extract_mc_data.py to regenerate, then"     >&2
  echo "[live] restart. Continuing anyway with degraded recipe data."  >&2
  echo "==============================================================" >&2
fi

# Bring the dashboard up with the run (EMIL_NO_DASH=1 to skip).
ensure_dash

# Build up front so crash-restarts are instant (npc.sh's build becomes a no-op).
# Same profile default as npc.sh, or the prebuild warms the wrong target dir.
(cd bot && cargo build --profile "${EMIL_CARGO_PROFILE:-release}")

echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT
BOT_PID=""
trap '[[ -n "$BOT_PID" ]] && kill -TERM -- "-$BOT_PID" 2>/dev/null; exit 0' TERM INT

# Belt-and-braces: lc-agent now trims/resets the context by size pre-turn
# (2026-07-21 forever-session fix), so an oversized reloaded session can no
# longer wedge the bot. Still archive grossly oversized sessions on (re)start —
# cheaper than making the first turn churn through a giant trim. Diary/RAG
# memories are untouched; only recent conversational history is shelved.
# 48 KB ≈ the 20480-token estimated context budget with slack.
SESSION_ROTATE_KB="${SESSION_ROTATE_KB:-48}"
SESSION_FILE="$ROOT/data/sessions/$MC_USERNAME.jsonl"
rotate_session_if_oversized() {
  local kb
  [[ -f "$SESSION_FILE" ]] || return 0
  kb=$(( $(stat -c %s "$SESSION_FILE") / 1024 ))
  if (( kb > SESSION_ROTATE_KB )); then
    local dest="$ROOT/data/sessions/archive/$MC_USERNAME-$(date +%Y%m%d-%H%M%S).jsonl"
    mkdir -p "$ROOT/data/sessions/archive"
    mv "$SESSION_FILE" "$dest"
    echo "[live] session was ${kb}KB (> ${SESSION_ROTATE_KB}KB context budget) — archived to $dest, starting fresh"
  fi
}

# In-run rotation of the ACTIVE bot log (H-4 second half): one bot process may
# now run for weeks (forever-session fixes), so rotate_logs.sh — which only
# runs between restarts, and whose mtime filter can never match a file being
# appended to — structurally cannot bound a healthy run's log. Copytruncate:
# copy the log, truncate the original in place (the bot keeps its fd; a few
# lines appended between cp and truncate can be lost, acceptable for
# reproducible tracing output — this is exactly why episodes are NOT rotated
# this way), gzip the copy. The .log.gz result ages out via rotate_logs.sh's
# existing 14-day cleanup.
LOG_ROTATE_MB="${LOG_ROTATE_MB:-64}"
LOG_ROTATE_CHECK_S="${LOG_ROTATE_CHECK_S:-600}"
rotate_active_log_if_oversized() {
  local log="$1" bytes dest
  [[ -f "$log" ]] || return 0
  bytes=$(stat -c %s "$log" 2>/dev/null) || return 0
  if (( bytes > LOG_ROTATE_MB * 1024 * 1024 )); then
    dest="${log%.log}-$(date +%Y%m%d-%H%M%S).log"
    if cp -- "$log" "$dest" && truncate -s 0 -- "$log"; then
      gzip -f -- "$dest" || true
      echo "[live] $(date -Is) active log reached $(( bytes / 1024 / 1024 ))MB — copytruncated to $dest.gz"
    else
      rm -f -- "$dest"
      echo "[live] $(date -Is) active-log rotation failed for $log — will retry"
    fi
  fi
}

BACKOFF=5
while true; do
  rotate_session_if_oversized
  # Same idempotent check every iteration, so a dashboard that died at 3am is
  # back on the next bot restart without anyone noticing it was gone.
  ensure_dash
  # Disk hygiene: gzip cold logs/episodes (never delete episodes). Best-effort
  # — a rotation hiccup must never take the supervisor down with it.
  bash "$ROOT/scripts/rotate_logs.sh" || echo "[live] rotate_logs.sh failed (rc=$?), continuing"
  # Per-restart LLM gate: a bot that exits 42 (brain.rs — gave up after
  # sustained transport failures, confirmed via /models) would otherwise be
  # respawned into the same wall every $BACKOFF seconds. Wait here instead,
  # so the restart resumes the instant the server is back — mirrors the
  # one-time startup preflight above, just re-checked every iteration.
  while ! curl -sf "$LLM_BASE_URL/models" >/dev/null; do
    echo "[live] $(date -Is) LLM not reachable at $LLM_BASE_URL — waiting ${BACKOFF}s before retrying"
    sleep "$BACKOFF"
  done
  TS="$(date +%Y%m%d-%H%M%S)"
  LOG="$LOG_DIR/bot-$TS.log"
  echo "[live] $(date -Is) starting bot as $MC_USERNAME on $MC_HOST:$MC_PORT (log: $LOG)"
  START=$(date +%s)
  setsid run/npc.sh >"$LOG" 2>&1 &
  BOT_PID=$!
  # Size watcher for the active log — lives exactly as long as this bot
  # process; a healthy weeks-long run gets its log bounded without a restart.
  (
    while kill -0 "$BOT_PID" 2>/dev/null; do
      sleep "$LOG_ROTATE_CHECK_S"
      rotate_active_log_if_oversized "$LOG"
    done
  ) &
  WATCHER_PID=$!
  # Stall watchdog (see STALL_TIMEOUT_S above): a wedged brain never exits on
  # its own, so kill the bot and let the loop below restart it. TERM to the
  # process group first — `setsid` made BOT_PID the group leader, and the bot's
  # own TERM handler flushes the episode under the writer lock — then KILL as
  # the backstop if it does not go.
  (
    if (( STALL_TIMEOUT_S > 0 )); then
      while kill -0 "$BOT_PID" 2>/dev/null; do
        sleep "$STALL_CHECK_S"
        IDLE="$(episode_idle_s "$START")"
        if (( IDLE > STALL_TIMEOUT_S )); then
          echo "[live] $(date -Is) no episode rows for ${IDLE}s (> ${STALL_TIMEOUT_S}s) — brain wedged, killing bot for a restart"
          kill -TERM -- "-$BOT_PID" 2>/dev/null || kill -TERM "$BOT_PID" 2>/dev/null || true
          sleep 15
          kill -KILL -- "-$BOT_PID" 2>/dev/null || kill -KILL "$BOT_PID" 2>/dev/null || true
          break
        fi
      done
    fi
  ) &
  STALL_PID=$!
  wait "$BOT_PID" && RC=0 || RC=$?
  kill "$WATCHER_PID" 2>/dev/null || true
  kill "$STALL_PID" 2>/dev/null || true
  BOT_PID=""
  RAN=$(( $(date +%s) - START ))
  echo "[live] $(date -Is) bot exited rc=$RC after ${RAN}s"
  # A run that survived >5 min was healthy; reset the backoff. (Plain
  # assignments only — a failing (( )) here would trip set -e and silently
  # kill the supervisor.)
  if (( RAN > 300 )); then BACKOFF=5; else BACKOFF=$(( BACKOFF * 2 > 120 ? 120 : BACKOFF * 2 )); fi
  echo "[live] restarting in ${BACKOFF}s"
  sleep "$BACKOFF"
done
