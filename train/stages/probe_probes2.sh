#!/usr/bin/env bash
# Phase-2 probe, round 2. Round 1 (probes-20260802-132801) refuted three
# things at once and this script settles what replaces them:
#
#   * rcon-cli CONCATENATES its arguments into one command string — three
#     `execute if block`s in one invocation came back "Incorrect argument for
#     command". So there is no batching: a box scan costs one docker exec per
#     cell, and block_count's cell cap has to be priced off a real loop.
#   * `fill X replace X` answers "No blocks were filled" (Level.setBlock
#     returns false for an identical state, and FillCommand counts only placed
#     blocks), while `fill Y replace X` answers "Successfully filled 9
#     block(s)". BREADTH_PLAN's sketched counter is therefore not a counter
#     unless it MUTATES, so it is refused — this run only re-times the scan
#     that replaces it.
#   * `advancement query` does not exist. Vanilla has grant/revoke only. The
#     selector option `@a[advancements={…}]` is the real world-truth read and
#     is measured here for the first time.
#
# Plus the question round 1 could not answer because Peaceful refused the
# zombie: does `execute store result … if entity` write the score when the
# condition MATCHES NOTHING, or leave the previous value standing? entity_absent
# is a predicate about ZERO, so a stale score is the difference between a
# cleared room and a lie.
#
# Owns side g and nothing else.
set -euo pipefail

SIDE="g"; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"

declare -A LEGAL_CTR=(  [g]=mc-stage-g )
declare -A LEGAL_PORT=( [g]=25574 )
CTR="${LEGAL_CTR[$SIDE]:-}"; PORT="${LEGAL_PORT[$SIDE]:-}"
[ -n "$CTR" ] || { echo "side '$SIDE' is not this probe's to touch (owns: g)" >&2; exit 2; }
case "$CTR" in minecraft|mc-training) echo "REFUSING '$CTR' — live/bench server" >&2; exit 2 ;; esac
case "$PORT" in 25565|25566) echo "REFUSING :$PORT — live/bench port" >&2; exit 2 ;; esac

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null)" >&2; exit 1; }
printf 'pid %s probe_probes2 since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/probes2-$STAMP"
mkdir -p "$OUT"
LOG="$OUT/replies.txt"
: > "$LOG"
FAILS=0
say() { echo "probe: $*"; }
verdict() {
  case "$2" in
    1) echo "PASS  $1  $3" ;;
    0) echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)) ;;
    *) echo "INFO  $1  $3" ;;
  esac
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
rcon_log() {
  local out; out="$(rcon "$@" || true)"
  printf '$ %s\n  %s\n' "$*" "${out:-<no reply>}" >> "$LOG"
  printf '%s' "$out"
}
cleanup() {
  rcon "forceload remove all" >/dev/null 2>&1 || true
  rcon "difficulty peaceful" >/dev/null 2>&1 || true
  [ "$KEEP" = 1 ] || docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

say "starting $CTR (:$PORT), results -> $OUT"
docker compose -f "$COMPOSE" up -d "$CTR" >/dev/null
for _ in $(seq 1 150); do
  rcon list 2>/dev/null | grep -q "players online" && break
  sleep 2
done
rcon list | grep -q "players online" || { echo "FAIL  server  $CTR never became ready"; exit 1; }
MAPPED="$(docker port "$CTR" 25565/tcp 2>/dev/null | head -1 || true)"
case "$MAPPED" in *:25565|*:25566) echo "REFUSING: $CTR on $MAPPED" >&2; exit 2 ;; esac

BX=800; BY=80; BZ=800
rcon_log "forceload add $((BX - 32)) $((BZ - 32)) $((BX + 32)) $((BZ + 32))" >/dev/null
rcon_log "scoreboard objectives add sbox dummy" >/dev/null
sleep 2

# ---- A. per-cell scan cost, one rcon per cell (the real cost model) ----------
scan_ms() {  # n_cells -> ms
  local n="$1" i t0 t1
  t0=$(date +%s%N)
  for i in $(seq 0 $((n - 1))); do
    rcon "execute if block $((BX + i % 16)) $((BY + (i / 16) % 5)) $((BZ + i / 80)) minecraft:air" >/dev/null 2>&1 || true
  done
  t1=$(date +%s%N)
  echo $(( (t1 - t0) / 1000000 ))
}
for n in 1 8 16 27 64; do
  ms="$(scan_ms "$n")"
  verdict "scan-$n" - "${n} cells, one rcon each: ${ms} ms ($(( ms / (n>0?n:1) )) ms/cell)"
  printf 'scan %s cells: %s ms\n' "$n" "$ms" >> "$LOG"
done

# ---- B. store-on-a-failed-condition -----------------------------------------
# Set the scratch to a nonzero value, then count something that is not there.
# If the score still reads 7, `execute store result` did not run and every
# zero-count predicate would inherit the previous poll's answer.
rcon_log "scoreboard players set #box sbox 7" >/dev/null
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
after="$(rcon_log "scoreboard players get #box sbox")"
n_after="$(grep -oE 'has [0-9]+' <<<"$after" | grep -oE '[0-9]+' || echo -)"
if [ "$n_after" = "0" ]; then
  verdict store-on-failure 1 "pre-set 7, counted nothing -> score 0: the store DOES run on a failed condition"
else
  verdict store-on-failure 0 "pre-set 7, counted nothing -> score $n_after: the store did NOT run — a zero count must reset the scratch first"
fi

# ---- C. the same count with something actually in the box -------------------
rcon_log "difficulty normal" >/dev/null
rcon_log "summon minecraft:zombie $((BX + 6)) $BY $((BZ + 6))" >/dev/null
rcon_log "summon minecraft:zombie $((BX + 7)) $BY $((BZ + 6))" >/dev/null
sleep 1
rcon_log "scoreboard players set #box sbox 0" >/dev/null
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
two="$(rcon_log "scoreboard players get #box sbox")"
n_two="$(grep -oE 'has [0-9]+' <<<"$two" | grep -oE '[0-9]+' || echo -)"
if [ "$n_two" = "2" ]; then verdict entity-count-two 1 "two zombies in the box -> score 2"
else verdict entity-count-two 0 "two zombies in the box -> score '$n_two' (reply '$two')"; fi
rcon_log "kill @e[type=minecraft:zombie,distance=..2000]" >/dev/null
sleep 1
rcon_log "scoreboard players set #box sbox 9" >/dev/null
rcon_log "execute store result score #box sbox positioned $((BX + 4)) $((BY - 2)) $((BZ + 4)) if entity @e[type=minecraft:zombie,dx=5,dy=5,dz=5]" >/dev/null
gone="$(rcon_log "scoreboard players get #box sbox")"
n_gone="$(grep -oE 'has [0-9]+' <<<"$gone" | grep -oE '[0-9]+' || echo -)"
if [ "$n_gone" = "0" ]; then verdict entity-count-cleared 1 "box cleared, scratch pre-set 9 -> score 0"
else verdict entity-count-cleared 0 "box cleared, scratch pre-set 9 -> '$n_gone' (reply '$gone')"; fi

# ---- D. advancement --------------------------------------------------------
# `advancement query` does not exist (round 1: 'Incorrect argument for
# command'). The selector option is the real read. No body is online here, so
# the grammar under test is the COMMAND's, not the answer's: a valid
# advancement id must parse and answer Test passed/failed, and an invalid one
# must be textually distinguishable.
adv_ok="$(rcon_log "execute if entity @a[advancements={minecraft:story/mine_stone=true}]")"
verdict adv-selector - "known advancement, nobody online -> '${adv_ok:-<no reply>}'"
adv_bad="$(rcon_log "execute if entity @a[advancements={minecraft:not/an_advancement=true}]")"
verdict adv-unknown - "unknown advancement -> '${adv_bad:-<no reply>}'"
adv_named="$(rcon_log "execute if entity @a[name=Nobody,advancements={minecraft:story/mine_stone=true}]")"
verdict adv-named - "name-scoped form -> '${adv_named:-<no reply>}'"
adv_grant="$(rcon_log "advancement grant @a only minecraft:story/mine_stone")"
verdict adv-grant-nobody - "grant with nobody online -> '${adv_grant:-<no reply>}'"

# ---- E. block_at against a #tag that does not exist -------------------------
# The failure mode block_at shares with blocks_clear: an unknown tag never
# matches, so a "the block is THERE" predicate reads permanently false (safe)
# where blocks_clear's reads permanently true (a lie). Recorded either way.
rcon_log "setblock $BX $BY $BZ minecraft:obsidian" >/dev/null
bad_tag="$(rcon_log "execute if block $BX $BY $BZ #minecraft:not_a_tag")"
verdict block-at-bad-tag - "unknown tag -> '${bad_tag:-<no reply>}'"

printf '\n%s failure(s). Replies: %s\n' "$FAILS" "$LOG"
exit 0
