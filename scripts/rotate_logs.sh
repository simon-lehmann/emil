#!/usr/bin/env bash
# rotate_logs.sh — disk hygiene for the continuous live run. Invoked once per
# iteration from run/live.sh's restart loop; cheap and idempotent, so it costs
# ~nothing when there's nothing to do.
#
#   * run/logs/live/*.log older than 1 day  -> gzip in place.
#     run/logs/live/*.log.gz older than 14 days -> delete.
#     Log text is reproducible tracing output — safe to eventually discard.
#
#   * data/episodes/*.jsonl NOT modified in the last 48h -> gzip in place,
#     NEVER deleted. Episodes are the flywheel's training data (data/episodes
#     is gitignored precisely because it's real, non-reproducible data). The
#     48h grace window means the live bot's CURRENT session file — still being
#     appended to, so its mtime keeps advancing — is never touched; only a
#     completed prior session's episode is a rotation candidate.
#
# Every reader of ep-*.jsonl (train/build_dataset.py, eval/audit_episodes.py,
# train/distill_thinks.py, data/ingest/convert_andy4.py) already reads
# `.jsonl.gz` transparently, so gzipping in place here doesn't drop data from
# the training pipeline.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

LOG_DIR="$ROOT/run/logs/live"
EPISODE_DIR="$ROOT/data/episodes"

# All ages expressed in minutes (find -mmin) for exact thresholds — find's
# day-based -mtime rounds down to whole days, which is off by up to 24h at
# the boundary.
LOG_MAX_AGE_MIN="${ROTATE_LOG_MAX_AGE_MIN:-1440}"    # 1 day
GZ_MAX_AGE_MIN="${ROTATE_GZ_MAX_AGE_MIN:-20160}"     # 14 days
EPISODE_COLD_MIN="${ROTATE_EPISODE_COLD_MIN:-2880}"  # 48 hours

# Note: deliberately not `set -e` — a rotation hiccup (permission blip, a file
# vanishing mid-scan) must never be able to take the live supervisor down with
# it. Each step is independent and best-effort; failures are logged, not fatal.

rotate_glob() {
  # rotate_glob <dir> <name-pattern> <age-min> <cmd...> — gzip/rm every match
  # older than <age-min>, NUL-delimited so filenames with spaces are safe.
  local dir="$1" pattern="$2" age_min="$3"
  shift 3
  local matches=()
  while IFS= read -r -d '' f; do
    matches+=("$f")
  done < <(find "$dir" -maxdepth 1 -type f -name "$pattern" -mmin "+$age_min" -print0 2>/dev/null)
  if [[ ${#matches[@]} -eq 0 ]]; then
    return 0
  fi
  "$@" "${matches[@]}"
  echo "[rotate_logs] ${*} -> ${#matches[@]} file(s) matching $pattern older than ${age_min}m in $dir"
}

if [[ -d "$LOG_DIR" ]]; then
  rotate_glob "$LOG_DIR" '*.log' "$LOG_MAX_AGE_MIN" gzip -f
  rotate_glob "$LOG_DIR" '*.log.gz' "$GZ_MAX_AGE_MIN" rm -f
fi

if [[ -d "$EPISODE_DIR" ]]; then
  # NEVER rm here — gzip only. Episodes are permanent training data.
  rotate_glob "$EPISODE_DIR" 'ep-*.jsonl' "$EPISODE_COLD_MIN" gzip -f
fi

exit 0
