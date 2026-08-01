#!/usr/bin/env bash
# probe_tick.sh — is the azalea client healthy on a fast-ticking server?
# (DOJO_PLAN.md §6 prerequisite, run once per server generation / client rev.)
#
# STAGE_TICK_BOOST rests on two facts this script measures instead of assuming:
#   1. `tick rate N` exists on this Paper generation and its reply shape is
#      known (run_stages.sh sends it best-effort; a silently rejected command
#      would mean every "boosted" batch actually ran at 20 tps).
#   2. An azalea bot stays connected and position-stable at the boosted rate —
#      no kick, no rubber-banding. The bot is launched BRAIN-HELD (no LLM
#      needed, the go-file is never touched), so this probes the client stack
#      alone, exactly the part a wall-clock-ticking client could get wrong.
#
# Usage: ./train/stages/probe_tick.sh [--side a] [--rate 200] [--hold 60]
# PASS/FAIL per check on stdout; note the result + date in the registry
# comment of the stage that boosts.

set -euo pipefail

SIDE="a"; RATE=200; HOLD=60
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --hold) HOLD="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"

declare -A ALL_CTR=(  [a]=mc-stage-a [b]=mc-stage-b [c]=mc-stage-c [d]=mc-stage-d )
declare -A ALL_PORT=( [a]=25567 [b]=25568 [c]=25569 [d]=25571 )
CTR="${ALL_CTR[$SIDE]:-}"; PORT="${ALL_PORT[$SIDE]:-}"
[ -n "$CTR" ] || { echo "unknown side '$SIDE' (a-d)" >&2; exit 2; }

PROBE_USER="ProbeTick"
FAILS=0
say()  { echo "probe: $*"; }
verdict() { # name ok detail
  if [ "$2" = 1 ]; then echo "PASS  $1  $3"; else echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)); fi
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }

cleanup() {
  rcon "tick rate 20" >/dev/null 2>&1 || true
  [ -n "${BOT_PID:-}" ] && kill -TERM "-$BOT_PID" 2>/dev/null || true
  docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

say "starting $CTR (:$PORT)"
docker compose -f "$COMPOSE" up -d "$CTR" >/dev/null
for _ in $(seq 1 150); do
  rcon list 2>/dev/null | grep -q "players online" && break
  sleep 2
done
rcon list | grep -q "players online" || { echo "FAIL  server  $CTR never became ready"; exit 1; }

# -- 1. command shape ---------------------------------------------------------
R_QUERY="$(rcon "tick query" || true)"
say "tick query reply: ${R_QUERY:-<empty>}"
R_SET="$(rcon "tick rate $RATE" || true)"
say "tick rate $RATE reply: ${R_SET:-<empty>}"
[ -n "$R_SET" ] && verdict "tick-rate-cmd" 1 "reply text above — pin it in run_stages.sh if you make the send checked" \
                || verdict "tick-rate-cmd" 0 "no reply — this server generation may not have /tick"

# -- 2. the clock actually runs at RATE ---------------------------------------
G1="$(rcon "time query gametime" | grep -oE '[0-9]+' | head -1 || echo 0)"
sleep 5
G2="$(rcon "time query gametime" | grep -oE '[0-9]+' | head -1 || echo 0)"
ADV=$(( G2 - G1 )); WANT=$(( RATE * 5 ))
# generous band: >60% of nominal counts as running fast (startup stutter is real)
if [ "$ADV" -ge $(( WANT * 6 / 10 )) ]; then
  verdict "clock-speed" 1 "advanced $ADV ticks in 5s (nominal $WANT)"
else
  verdict "clock-speed" 0 "advanced only $ADV ticks in 5s (nominal $WANT) — boost is not real"
fi

# -- 3. azalea client health at speed -----------------------------------------
say "launching brain-held bot '$PROBE_USER' (no LLM traffic; go-file never touched)"
GO="$(mktemp -d)/go"
env MC_HOST=127.0.0.1 MC_PORT="$PORT" MC_AUTH=offline MC_USERNAME="$PROBE_USER" \
  EPISODE_DIR="$(mktemp -d)" SESSION_DIR="$(mktemp -d)" EMIL_DIARY_DIR="$(mktemp -d)" \
  EMIL_HOLD_BRAIN=1 EMIL_STAGE_GO_FILE="$GO" \
  setsid bash "$REPO_DIR/run/npc.sh" >"$(mktemp)" 2>&1 &
BOT_PID=$!
JOINED=0
for _ in $(seq 1 60); do rcon list | grep -q "$PROBE_USER" && { JOINED=1; break; }; sleep 2; done
verdict "join" "$JOINED" "bot join at rate $RATE"
if [ "$JOINED" = 1 ]; then
  P1="$(rcon "data get entity $PROBE_USER Pos" || true)"
  say "holding $HOLD s at rate $RATE"
  sleep "$HOLD"
  ON=0; rcon list | grep -q "$PROBE_USER" && ON=1
  verdict "stays-connected" "$ON" "still online after ${HOLD}s"
  P2="$(rcon "data get entity $PROBE_USER Pos" || true)"
  [ -n "$P1" ] && [ "$P1" = "$P2" ] && verdict "position-stable" 1 "no drift while idle" \
                                     || verdict "position-stable" 0 "position moved while idle: '$P1' -> '$P2'"
fi

rcon "tick rate 20" >/dev/null 2>&1 || true
echo
if [ "$FAILS" = 0 ]; then
  echo "ALL PASS — note 'probe_tick ${RATE}tps PASS $(date +%F)' in the boosting stage's registry comment"
else
  echo "$FAILS FAILURE(S) — do not set STAGE_TICK_BOOST; unboosted focus stages still work (just slow)"
  exit 1
fi
