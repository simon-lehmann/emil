#!/usr/bin/env bash
# Launch a SWARM of N hunters. They independently pick the nearest living
# target, so on shared targets they naturally focus-fire — the counter to
# equipped players who fight back (more DPS than one player can tank/heal).
#
# Defaults to the training server. For the LIVE server, pass MC_PORT=25565
# MC_AUTH=offline and whitelist each hunter name first (that's yours to run):
#   for i in $(seq 1 N); do docker exec minecraft rcon-cli whitelist add Hunter$i; done
set -euo pipefail
cd "$(dirname "$0")/.."

BOT=bot/target/debug/craftnpc-bot
COUNT=${COUNT:-3}
TARGETS=${TARGETS:-Alina,Bram,Cato}
SEEK=${HUNT_SEEK:-}
MC_HOST=${MC_HOST:-127.0.0.1}
MC_PORT=${MC_PORT:-25566}
MC_AUTH=${MC_AUTH:-offline}
LOGDIR=${LOGDIR:-/tmp/craftnpc-swarm}
mkdir -p "$LOGDIR"

echo "launching $COUNT hunters -> $MC_HOST:$MC_PORT (targets: $TARGETS)"
for i in $(seq 1 "$COUNT"); do
  name="Hunter$i"
  MC_HOST="$MC_HOST" MC_PORT="$MC_PORT" MC_AUTH="$MC_AUTH" MC_USERNAME="$name" \
    BRAIN=scripted AUTO_HUNT=1 HUNT_TARGETS="$TARGETS" HUNT_SEEK="$SEEK" \
    EPISODE_DIR=data/episodes \
    "$BOT" >"$LOGDIR/$name.log" 2>&1 &
  echo "  + $name"
  sleep 6   # beat Paper's connection-throttle (same host IP)
done
echo "swarm up. logs: $LOGDIR/  |  stop all: pkill -x craftnpc-bot"
