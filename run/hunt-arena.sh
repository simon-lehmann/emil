#!/usr/bin/env bash
# Demo/eval: spawn N victim bots on the superflat training arena, then release
# an autonomous hunter that clears the roster. Training server only.
set -euo pipefail
cd "$(dirname "$0")/.."

BOT=bot/target/debug/craftnpc-bot
VICTIMS=(${VICTIMS:-Alina Bram Cato})
LOGDIR=${LOGDIR:-/tmp/craftnpc-hunt}
mkdir -p "$LOGDIR"

rcon() { docker exec mc-training rcon-cli "$@"; }

echo "arena prep: superflat, no mobs, immediate respawn"
rcon "gamerule doImmediateRespawn true" >/dev/null
rcon "gamerule doMobSpawning false" >/dev/null

# Victims join spaced >4s to clear Paper's connection-throttle (same host IP).
for v in "${VICTIMS[@]}"; do
  MC_USERNAME="$v" BRAIN=scripted "$BOT" >"$LOGDIR/v_$v.log" 2>&1 &
  echo "  + victim $v"
  sleep 6
done
sleep 2

roster=$(IFS=,; echo "${VICTIMS[*]}")
echo "releasing hunter (targets: $roster)"
MC_USERNAME=Hunter BRAIN=scripted AUTO_HUNT=1 HUNT_TARGETS="$roster" \
  "$BOT" >"$LOGDIR/hunter.log" 2>&1 &
sleep 6
rcon "give Hunter netherite_sword" >/dev/null
echo "hunter armed. tail -f $LOGDIR/hunter.log"
