#!/usr/bin/env bash
# Record a bench scenario until it passes: starts BENCH_ONLY=<scenario>,
# waits for Emil to join mc-training, films him with speccam, checks PASS.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
SCENARIO="${SCENARIO:-s1_wood}"
ATTEMPTS="${ATTEMPTS:-4}"
REC_SECONDS="${REC_SECONDS:-420}"

for i in $(seq 1 "$ATTEMPTS"); do
  echo "=== attempt $i/$ATTEMPTS ($(date +%H:%M:%S))"
  rm -rf "rec-bench-$i"; mkdir -p "rec-bench-$i"
  ( cd ../.. && BENCH_ONLY="$SCENARIO" ./eval/bench.sh ) > "rec-bench-$i/bench.log" 2>&1 &
  BENCH_PID=$!

  # wait for Emil to be on the training server (world reset can take a while)
  for _ in $(seq 1 120); do
    docker exec mc-training rcon-cli list 2>/dev/null | grep -q Emil && break
    sleep 5
  done
  if ! docker exec mc-training rcon-cli list 2>/dev/null | grep -q Emil; then
    echo "Emil never joined; skipping attempt"; kill "$BENCH_PID" 2>/dev/null; wait "$BENCH_PID" 2>/dev/null; continue
  fi
  echo "Emil online; starting cam"
  PROXY_PORT=25571 RCON_CONTAINER=mc-training TARGET=Emil \
    node speccam.js "./rec-bench-$i" "$REC_SECONDS" > "rec-bench-$i/speccam.log" 2>&1 &
  CAM_PID=$!

  wait "$BENCH_PID"
  wait "$CAM_PID" 2>/dev/null
  RESULT_DIR=$(ls -dt ../../eval/results/bench-* | head -1)
  echo "bench result: $RESULT_DIR"
  if grep -q "PASS" "$RESULT_DIR/bench.md" 2>/dev/null; then
    echo "PASSED on attempt $i"
    echo "$RESULT_DIR" > "rec-bench-$i/RESULT_DIR"
    echo "$i" > PASS_ATTEMPT
    exit 0
  fi
  echo "failed; next attempt"
done
echo "no pass in $ATTEMPTS attempts"
exit 1
