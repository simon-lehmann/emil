#!/usr/bin/env bash
# Continuous real-server run: Emil on the real server (:25565), restarted on crash.
#
# Clef (serve/clef.sh) drives his body, the thought-lane LLM (serve/qwen.sh)
# writes his thoughts; neither GPU container is ever started from here
# (unified memory — see the dgx-spark runbook). Episodes append to
# data/episodes/ep-<epoch>-<name>.jsonl, frames to <episode>.frames/.
#
# NOT a measuring stick: live episodes are uncontrolled (real players,
# persistent world, restarts) — never score them.
#
#   run/live.sh            # start supervised loop (foreground; use tmux/nohup)
#   run/live.sh stop       # stop supervisor + bot
#   run/live.sh status     # is it running, which episode file is current
#
# Env: MC_USERNAME (default Emil),
# MC_PORT (default 25565), EMIL_CLEF_URL, LLM_MODEL, LLM_BASE_URL — same as
# npc.sh.
#
# Disk hygiene: each loop iteration runs scripts/rotate_logs.sh (gzips cold
# bot-*.log/episodes, deletes only old .log.gz — episodes are never deleted).
# See ROTATE_* knobs there. Because a healthy forever-session bot may run for
# weeks without restarting (so the between-restart pass never fires), a
# background watcher also copytruncates the ACTIVE bot log whenever it
# outgrows LOG_ROTATE_MB (default 64) — logs only; the live episode file is
# real training data and is never touched mid-run. The restart loop re-checks
# Clef and the LLM every iteration and blocks the respawn until both answer,
# instead of hammering a dead endpoint.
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
export EMIL_CLEF_URL="${EMIL_CLEF_URL:-http://127.0.0.1:11437}"

# Both models must answer before a bot starts: Clef picks every control, the
# LLM writes the thoughts Clef reads.
models_up() {
  if ! curl -sf --max-time 10 "$EMIL_CLEF_URL/health" >/dev/null; then
    echo "Clef not reachable at $EMIL_CLEF_URL — start serve/clef.sh"
    return 1
  fi
  if ! curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null; then
    echo "LLM not reachable at $LLM_BASE_URL — start serve/qwen.sh"
    return 1
  fi
}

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

# LIVENESS IS STEPS TAKEN, NOT A PID. The Clef driver runs as its own task
# inside the bot process, so anything that stops it — a panic, a deadlock, a
# request that never completes — leaves a process that still passes `kill -0`
# and still holds the username while Emil stands still. The bot exits 43 when
# the driver task ends (clef.rs DRIVER_DEAD_EXIT_CODE), which covers panics;
# this watchdog covers the rest, because a HUNG driver never exits.
#
# The signal is the episode file's mtime: every Clef step (~1 s) appends a row,
# so the threshold is a "definitely wedged" check, not a latency alarm.
# STALL_TIMEOUT_S=0 disables.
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
      # "running" is a claim about the PID; whether he is TAKING STEPS is a
      # different question, and the one that matters. Report both.
      IDLE="$(episode_idle_s 0)"
      if (( STALL_TIMEOUT_S > 0 && IDLE > STALL_TIMEOUT_S )); then
        echo "driver:      STALLED — no episode rows for ${IDLE}s (> ${STALL_TIMEOUT_S}s)"
      else
        echo "driver:      last step ${IDLE}s ago"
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

# Preflight: both models and the MC server must be up.
models_up >&2 || exit 1
if ! timeout 3 bash -c "exec 3<>/dev/tcp/$MC_HOST/$MC_PORT" 2>/dev/null; then
  echo "no Minecraft server at $MC_HOST:$MC_PORT" >&2
  exit 1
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
  # Same idempotent check every iteration, so a dashboard that died at 3am is
  # back on the next bot restart without anyone noticing it was gone.
  ensure_dash
  # Disk hygiene: gzip cold logs/episodes (never delete episodes). Best-effort
  # — a rotation hiccup must never take the supervisor down with it.
  bash "$ROOT/scripts/rotate_logs.sh" || echo "[live] rotate_logs.sh failed (rc=$?), continuing"
  # Per-restart model gate: wait here instead of respawning into a dead
  # endpoint every $BACKOFF seconds; resumes the instant both answer.
  while ! MSG="$(models_up)"; do
    echo "[live] $(date -Is) $MSG — waiting ${BACKOFF}s before retrying"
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
  # Stall watchdog (see STALL_TIMEOUT_S above): a wedged driver never exits on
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
          echo "[live] $(date -Is) no episode rows for ${IDLE}s (> ${STALL_TIMEOUT_S}s) — driver wedged, killing bot for a restart"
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
