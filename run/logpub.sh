#!/usr/bin/env bash
# logpub.sh — periodically publish Emil's transcripts to the website.
#
# Outbound only: this reads data/episodes/ locally and does `git push` to the
# site repo. Nothing on this box listens, no tunnel, no port forward, no
# inbound anything. The published feed also lags the world by
# EMIL_LOG_DELAY_MIN minutes (default 10).
#
#   run/logpub.sh            # supervised loop (foreground; use tmux/nohup)
#   run/logpub.sh once       # single pass, commit + push, then exit
#   run/logpub.sh dry        # single pass to run/logpub-out/, no git at all
#   run/logpub.sh stop       # stop the loop
#   run/logpub.sh status     # running? what was published last?
#
# Knobs (env):
#   EMIL_LOG_INTERVAL_S   seconds between passes           (default 300)
#   EMIL_LOG_DELAY_MIN    publication lag in minutes       (default 10)
#   EMIL_LOG_KEEP         publish only N newest episodes   (default 0 = all)
#   EMIL_SITE_REPO        site checkout                    (~/repo/fictional-waffle)
#   EMIL_SITE_WORKTREE    dedicated publish worktree       (~/repo/.fictional-waffle-logs)
#   EMIL_SITE_BRANCH      branch to push to                (master)
#   MC_USERNAME           which NPC's episodes             (Emil)
#   LOGPUB_EXTRA          extra flags, e.g. --redact-players
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

LOG_DIR="$ROOT/run/logs/logpub"
PIDFILE="$LOG_DIR/logpub.pid"
mkdir -p "$LOG_DIR"

INTERVAL="${EMIL_LOG_INTERVAL_S:-300}"
PUBLISH=(python3 "$ROOT/tools/logpub/publish.py" ${LOGPUB_EXTRA:-})

case "${1:-start}" in
  dry)
    exec "${PUBLISH[@]}"
    ;;
  once)
    exec "${PUBLISH[@]}" --push
    ;;
  stop)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      PID="$(cat "$PIDFILE")"
      kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
      echo "sent TERM to logpub $PID"
    else
      echo "not running"
    fi
    exit 0 ;;
  status)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PIDFILE"))"
    else
      echo "not running"
    fi
    WT="${EMIL_SITE_WORKTREE:-$HOME/repo/.fictional-waffle-logs}"
    if [[ -d "$WT/.git" ]]; then
      echo "last publish commit: $(git -C "$WT" log --oneline -1 2>/dev/null)"
    fi
    exit 0 ;;
  start) ;;
  *) echo "usage: run/logpub.sh [start|once|dry|stop|status]" >&2; exit 2 ;;
esac

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PIDFILE"))" >&2
  exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

echo "[logpub] loop every ${INTERVAL}s, delay ${EMIL_LOG_DELAY_MIN:-10}m"
while true; do
  # Never fatal: a failed push (network blip, remote moved on) just means the
  # next pass republishes — the exporter is idempotent and content-addressed.
  "${PUBLISH[@]}" --push 2>&1 | sed "s/^/$(date +%H:%M:%S) /"
  sleep "$INTERVAL"
done
