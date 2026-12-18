#!/usr/bin/env bash
# build_world_pool.sh — pre-generate the stage-world template pool.
#
# Why (2026-09-07, Simon's call): a drill rollout starts from a world that has
# never been touched. run_stages.sh got that by generating a fresh world per
# rollout, which costs a JVM boot plus a world-gen burst on every cycle — the
# hottest moment the box has (12 worlds generating at once measured 71C).
# A pool of pre-generated worlds keeps the isolation guarantee exactly (the
# template is copied, never played in) and removes the generation: prepare
# becomes a copy plus a Paper boot.
#
# What a template is: one Paper world at seed emil-stage-pool-NN, normal level
# type, structures on, animals on, monsters OFF and difficulty peaceful while it
# generates (so no hostile mob is baked into the chunks — the stage's own
# difficulty and spawn flags apply at rollout start, as before), with the
# PREGEN_BLOCKS square around the world spawn force-loaded once so every chunk
# a bot loads on join (view distance 8) already exists on disk.
#
# The seed namespace is emil-stage-* on purpose: run_stages.sh refuses any
# other namespace, and a pool seed is exactly what its results rows record.
#
# Resumable: a seed whose template already exists is skipped. Rebuild after a
# server upgrade — each template records the Paper jar it was generated with,
# and prepare_server refuses a template from a different jar.
#
#   ./train/stages/build_world_pool.sh                 # 16 templates on side p
#   COUNT=24 SIDE=o ./train/stages/build_world_pool.sh
#
# Knobs (env): COUNT (16), SIDE (p — the spare stage side to generate on; the
# side lock is taken exactly as run_stages.sh takes it), POOL (server/world-pool),
# PREGEN_BLOCKS (208 — half-width in blocks of the pre-generated square: 208 is
# 13 chunks each way, i.e. view distance 8 plus 5 chunks of walking margin).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
SERVER_DIR="$REPO_DIR/server"
COMPOSE="$SERVER_DIR/compose.yml"

COUNT="${COUNT:-16}"
SIDE="${SIDE:-p}"
POOL="${POOL:-$SERVER_DIR/world-pool}"
PREGEN_BLOCKS="${PREGEN_BLOCKS:-208}"

log() { echo "[pool $(date +%H:%M:%S)] $*"; }
die() { echo "[pool] FATAL: $*" >&2; exit 2; }

case "$SIDE" in [a-p]) ;; *) die "SIDE must be one letter a..p (got '$SIDE')" ;; esac
[ "$COUNT" -ge 1 ] 2>/dev/null || die "COUNT must be a positive integer"
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"
CTR="mc-stage-$SIDE"
DATA="$SERVER_DIR/stage-$SIDE-data"
PFX="STAGE_$(tr '[:lower:]' '[:upper:]' <<<"$SIDE")"
[ -d "$DATA" ] || die "side data dir missing: $DATA (start $CTR once so the image lays it out)"

# Same exclusive side lock as run_stages.sh: a batch that owns this side must
# never have its container stopped under it, and vice versa.
LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
exec {lock_fd}>>"$LOCK_DIR/side-$SIDE.lock"
flock -n "$lock_fd" \
  || die "side '$SIDE' is owned by another run — holder: $(cat "$LOCK_DIR/side-$SIDE.lock" 2>/dev/null || echo '<unknown>')"
printf 'pid %s build_world_pool since %s\n' "$$" "$(date -Is)" > "$LOCK_DIR/side-$SIDE.lock"

rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
rcon_expect() {  # cmd expect — the reply text is the only truth (rcon-cli exits 0 on rejection)
  local reply; reply="$(rcon "$1")"
  grep -q "$2" <<<"$reply" || die "rcon '$1' -> '$reply' (expected '$2')"
}

paper_jar() { basename "$(ls "$DATA"/paper-*.jar 2>/dev/null | head -1)" 2>/dev/null || true; }

cleanup() { docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1 || true; }
trap cleanup EXIT

mkdir -p "$POOL"
log "pool $POOL: $COUNT template(s) on $CTR, pregen ±${PREGEN_BLOCKS} blocks around spawn"

for i in $(seq 1 "$COUNT"); do
  seed="$(printf 'emil-stage-pool-%02d' "$i")"
  dest="$POOL/$seed"
  if [ -f "$dest/meta.json" ] && [ -d "$dest/world" ]; then
    log "$seed: present, skipping"
    continue
  fi
  rm -rf "$dest"
  t0=$(date +%s)
  docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1 || true
  # The side's previous world is scratch (a drill sandbox, never the live
  # server); the path guard keeps the deletion inside the stage sandbox.
  case "$DATA/world" in
    "$SERVER_DIR"/stage-[a-p]-data/world) rm -rf "${DATA:?}/world" ;;
    *) die "refusing to delete '$DATA/world'" ;;
  esac
  env "${PFX}_SEED=$seed" "${PFX}_DIFFICULTY=peaceful" \
      "${PFX}_LEVEL_TYPE=minecraft:normal" \
      "${PFX}_SPAWN_MONSTERS=false" "${PFX}_SPAWN_ANIMALS=true" \
      "${PFX}_GENERATE_STRUCTURES=true" \
      docker compose -f "$COMPOSE" up -d "$CTR" >/dev/null 2>&1
  ok=0
  for _ in $(seq 1 150); do
    rcon list | grep -q "players online" && { ok=1; break; }
    sleep 2
  done
  [ "$ok" = "1" ] || die "$seed: server did not become ready"
  # The console's command position is the overworld spawn, so ~ is spawn.
  # forceload caps one call at 256 chunks: four quadrants of 13x13.
  b="$PREGEN_BLOCKS"
  rcon_expect "forceload add ~-$b ~-$b ~-1 ~-1"       "Marked"
  rcon_expect "forceload add ~0 ~-$b ~$((b-1)) ~-1"   "Marked"
  rcon_expect "forceload add ~-$b ~0 ~-1 ~$((b-1))"   "Marked"
  rcon_expect "forceload add ~0 ~0 ~$((b-1)) ~$((b-1))" "Marked"
  # `forceload query <x> <z>` takes a column position; the reply names the
  # chunk. Informational only, so a format change must not abort the build.
  spawn_chunk="$( { rcon "forceload query ~ ~" | grep -o '\[[-0-9]*, [-0-9]*\]' | head -1; } || true)"
  gen_ok=0
  for _ in $(seq 1 150); do
    sleep 2; all=1
    for c in "~-$b ~ ~-$b" "~$((b-1)) ~ ~$((b-1))" "~-$b ~ ~$((b-1))" "~$((b-1)) ~ ~-$b"; do
      rcon "execute if loaded $c" | grep -q "passed" || { all=0; break; }
    done
    [ "$all" = "1" ] && { gen_ok=1; break; }
  done
  [ "$gen_ok" = "1" ] || die "$seed: pre-generation did not finish in 300 s"
  rcon_expect "forceload remove all" "Unmarked"
  rcon_expect "save-all flush" "Saved"
  docker compose -f "$COMPOSE" stop "$CTR" >/dev/null 2>&1
  [ -d "$DATA/world" ] || die "$seed: no world dir after generation"
  mkdir -p "$dest"
  mv "$DATA/world" "$dest/world"
  rm -f "$dest/world/session.lock"
  rm -rf "$dest/world/players"          # a template has no player state
  jq -n --arg seed "$seed" --arg jar "$(paper_jar)" --arg built "$(date -Is)" \
        --argjson pregen "$b" --arg spawn "$spawn_chunk" \
        --arg size "$(du -sm "$dest/world" | cut -f1)" \
        '{seed: $seed, paper_jar: $jar, built_at: $built, pregen_blocks: $pregen,
          spawn_chunk: $spawn, size_mb: ($size | tonumber),
          generated_with: {difficulty: "peaceful", spawn_monsters: false,
                           spawn_animals: true, generate_structures: true,
                           level_type: "minecraft:normal"}}' > "$dest/meta.json"
  log "$seed: built in $(( $(date +%s) - t0 ))s, $(du -sh "$dest/world" | cut -f1), spawn chunk $spawn_chunk"
done
log "pool complete: $(ls -d "$POOL"/emil-stage-pool-*/ 2>/dev/null | wc -l) template(s) in $POOL"
