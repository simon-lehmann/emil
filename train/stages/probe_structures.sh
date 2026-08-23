#!/usr/bin/env bash
# probe_structures.sh — can the runner SITE a drill on a real generated
# structure? (BREADTH_PLAN.md blocker B3, Phase 0.)
#
# 20 overworld-structure stages plus the fortress, bastion and end-city
# families all rest on one unverified assumption: that `/locate structure`
# answers on this server generation, in a grammar a bash scaffold can parse,
# with failures a scaffold can TELL APART from success. rcon-cli exits 0 either
# way — the reply text is the only truth (this is why run_stages.sh has
# rcon_expect at all), so a site type built on an unparsed reply would tp the
# bot to coordinates it invented.
#
# What this measures, all from world truth over rcon, no bot and no LLM:
#
#   locate       `locate structure <id>` for the 12 structures the plan names,
#                each in ITS dimension via `execute in <dim> run` — verbatim
#                reply + wall time
#   grammar      the exact reply shape, and a sed that extracts x and z from
#                it, PROVEN on the real replies including negative coordinates
#   not-found    the reply when the structure is not in that dimension
#   unknown-id   the reply when the id does not exist
#   feedback     that both survive `gamerule send_command_feedback false`,
#                which is what run_stages.sh sets before every rollout
#   anchor       that `execute positioned` re-anchors the search — without it
#                "nearest" means nearest to world spawn, not to the bot
#   distance     how far "nearest" actually is, sampled from N random origins,
#                because a site 7 km out is a worldgen stall, not a scaffold
#   chunkgen     wall time to generate the 11x11 chunk box around a far site
#   place        whether `/place structure` exists as a fallback, what it
#                answers, what it needs, and what it does to the terrain
#
# Usage: ./train/stages/probe_structures.sh [--side p] [--origins 6] [--keep]
# PASS/FAIL per check on stdout, every reply verbatim, full log in
# results/structures-<stamp>/. Nothing here writes a stamp another script
# obeys — the output is evidence for BREADTH_PLAN's B3 row and for the
# registry comment of the stages it unblocks.

set -euo pipefail

SIDE="p"; ORIGINS=6; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --side) SIDE="$2"; shift 2 ;;
    --origins) ORIGINS="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"

# ---- side ownership ---------------------------------------------------------
# Phase 0 runs concurrent probes on other sides; this one owns side p and
# NOTHING else, so the legal set is a single letter rather than the runner's
# a-p. Widening it is a deliberate edit, not a flag.
declare -A LEGAL_CTR=(  [p]=mc-stage-p )
declare -A LEGAL_PORT=( [p]=25583 )
CTR="${LEGAL_CTR[$SIDE]:-}"; PORT="${LEGAL_PORT[$SIDE]:-}"
[ -n "$CTR" ] || { echo "side '$SIDE' is not this probe's to touch (owns: p / mc-stage-p :25583)" >&2; exit 2; }

# Belt and braces on top of the table: name the forbidden targets out loud so
# a future compose edit that repoints side p cannot make this script quietly
# scaffold the live world.
case "$CTR" in minecraft|mc-training) echo "REFUSING '$CTR' — live/bench server" >&2; exit 2 ;; esac
case "$PORT" in 25565|25566) echo "REFUSING :$PORT — live/bench port" >&2; exit 2 ;; esac

LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
SIDE_LOCK="$LOCK_DIR/side-$SIDE.lock"
exec {SIDE_LOCK_FD}>>"$SIDE_LOCK"
flock -n "$SIDE_LOCK_FD" \
  || { echo "side '$SIDE' is owned by another run — holder: $(cat "$SIDE_LOCK" 2>/dev/null || echo '<unknown>')" >&2; exit 1; }
printf 'pid %s probe_structures since %s\n' "$$" "$(date -Is)" > "$SIDE_LOCK"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$SCRIPT_DIR/results/structures-$STAMP"
mkdir -p "$OUT"
LOG="$OUT/replies.txt"
: > "$LOG"
FAILS=0

say()  { echo "probe: $*"; }
verdict() { # name ok detail   (ok: 1 pass, 0 fail, - informational)
  case "$2" in
    1) echo "PASS  $1  $3" ;;
    0) echo "FAIL  $1  $3"; FAILS=$((FAILS + 1)) ;;
    *) echo "INFO  $1  $3" ;;
  esac
}
rcon() { docker exec "$CTR" rcon-cli "$@" 2>/dev/null; }
# Every reply this probe judges is also written verbatim to $LOG — the point of
# the exercise is the text, so nothing gets summarised before it is recorded.
rcon_log() { # cmd -> reply on stdout, "<cmd> -> <reply>" in the log
  local out; out="$(rcon "$1" || true)"
  printf '$ %s\n  %s\n' "$1" "${out:-<no reply>}" >> "$LOG"
  printf '%s' "$out"
}
# Callers read the reply through a command substitution, i.e. from a SUBSHELL —
# a plain `LAST_MS=…` assignment in here would be discarded on the way out and
# every measurement would report 0ms (measured: it did, first run). The elapsed
# time therefore travels through a file, which survives the subshell.
MS_FILE="$OUT/.last_ms"; echo 0 > "$MS_FILE"
timed_rcon() { # cmd -> reply on stdout, ms into $MS_FILE (read with last_ms)
  local t0 t1 out
  t0=$(date +%s%N); out="$(rcon_log "$1")"; t1=$(date +%s%N)
  echo $(( (t1 - t0) / 1000000 )) > "$MS_FILE"
  printf '%s' "$out"
}
last_ms() { cat "$MS_FILE"; }

cleanup() {
  # Forceloaded chunks tick forever; leaving them behind would make the next
  # world on this side generate under a load this probe caused.
  rcon "forceload remove all" >/dev/null 2>&1 || true
  rcon "gamerule send_command_feedback true" >/dev/null 2>&1 || true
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

# Only now that the container is up: prove the port it actually publishes is
# not the live or bench one. A compose edit is the failure mode this catches.
MAPPED="$(docker port "$CTR" 25565/tcp 2>/dev/null | head -1 || true)"
case "$MAPPED" in
  *:25565|*:25566) echo "REFUSING: $CTR is published on $MAPPED — that is the live/bench port" >&2; exit 2 ;;
esac
say "published on $MAPPED"

SEED_REPLY="$(rcon_log 'seed')"
SEED="$(grep -oE '\-?[0-9]+' <<<"$SEED_REPLY" | head -1 || true)"
say "world seed: ${SEED:-<unreadable>} — every distance below is a fact about THIS seed"

# ---- the parser under test ---------------------------------------------------
# One anchored expression, used for every structure and printed in the report:
# whatever this probe claims about the grammar is exactly what a site scaffold
# would run. Anchored at both ends on purpose — a loose match would happily
# read coordinates out of an error message.
LOCATE_SED='s/^The nearest [^ ]+ is at \[(-?[0-9]+), ~, (-?[0-9]+)\] \(([0-9]+) blocks away\)$/\1 \2 \3/p'
parse_locate() { sed -nE "$LOCATE_SED" <<<"$1"; }   # -> "x z dist" or empty

# ---- shared world probes -----------------------------------------------------
block_state() { # x y z -> air | solid | unloaded
  case "$(rcon "execute if block $1 $2 $3 minecraft:air" || true)" in
    *"not loaded"*) echo unloaded ;;
    *"Test passed"*) echo air ;;
    *"Test failed"*) echo solid ;;
    *) echo unloaded ;;
  esac
}
loaded_at() { [ "$(block_state "$1" 64 "$2")" != unloaded ]; }
GEN_MS=0; GEN_OK=0
# NOTE ON THE NUMBER gen_box REPORTS: its first poll already costs four
# `docker exec rcon-cli` round trips (~50 ms each), so ~200 ms is this probe's
# MEASUREMENT FLOOR. A box that reports 200-300 ms finished generating inside
# that floor — read those as "under a third of a second", not as a precise
# figure. Anything that took real time would show up as multiples of the
# 500 ms poll interval.
gen_box() { # cx cz radius_blocks label — forceload and wait for real generation
  local cx="$1" cz="$2" rad="$3" label="$4" t0 t1 ok=0
  rcon_log "forceload add $((cx - rad)) $((cz - rad)) $((cx + rad)) $((cz + rad))" >/dev/null
  t0=$(date +%s%N)
  for _ in $(seq 1 600); do
    if loaded_at "$cx" "$cz" && loaded_at $((cx - rad)) $((cz - rad)) \
       && loaded_at $((cx + rad)) $((cz + rad)) && loaded_at $((cx - rad)) $((cz + rad)); then ok=1; break; fi
    sleep 0.5
  done
  t1=$(date +%s%N)
  GEN_MS=$(( (t1 - t0) / 1000000 )); GEN_OK="$ok"
  say "$label: forceload ${rad}m box at $cx,$cz -> ok=$ok in ${GEN_MS}ms"
}
# "Solid" here means "not air", so an ocean column reports its WATERLINE, not
# its floor. Every caller below either works on land or only needs a height to
# hand to `place structure`, where the waterline is the honest answer anyway.
surface_y() { # x z -> highest non-air y (coarse 16 then binary), or -999
  local x="$1" z="$2" y lo hi mid
  hi=""
  for y in $(seq 176 -16 -64); do
    if [ "$(block_state "$x" "$y" "$z")" = solid ]; then hi="$y"; break; fi
  done
  [ -n "$hi" ] || { echo -999; return 0; }
  lo="$hi"; hi=$((hi + 16))          # solid at lo, air at hi
  while [ $((hi - lo)) -gt 1 ]; do
    mid=$(( (hi + lo) / 2 ))
    if [ "$(block_state "$x" "$mid" "$z")" = solid ]; then lo="$mid"; else hi="$mid"; fi
  done
  echo "$lo"
}

# ---- what we probe -----------------------------------------------------------
# id:dimension. `execute in <dim> run` is how a dimension other than the
# overworld is reached from an rcon console that has no position and no body.
STRUCTS=(
  minecraft:mineshaft:minecraft:overworld
  minecraft:desert_pyramid:minecraft:overworld
  minecraft:jungle_pyramid:minecraft:overworld
  minecraft:stronghold:minecraft:overworld
  minecraft:village_plains:minecraft:overworld
  minecraft:ruined_portal:minecraft:overworld
  minecraft:fortress:minecraft:the_nether
  minecraft:bastion_remnant:minecraft:the_nether
  minecraft:end_city:minecraft:the_end
  minecraft:monument:minecraft:overworld
  minecraft:shipwreck:minecraft:overworld
  minecraft:buried_treasure:minecraft:overworld
)
sid()  { local s="$1"; echo "${s%:minecraft:*}"; }             # minecraft:mineshaft
sdim() { local s="$1"; echo "minecraft:${s##*:minecraft:}"; }  # minecraft:overworld

locate_cmd() { # id dim [x z] -> the command string
  local id="$1" dim="$2" x="${3:-}" z="${4:-}"
  if [ -n "$x" ]; then
    echo "execute in $dim positioned $x 64 $z run locate structure $id"
  else
    echo "execute in $dim run locate structure $id"
  fi
}

echo
echo "=== 1. locate structure, one per structure, in its own dimension ==="
declare -A HIT_X HIT_Z HIT_D HIT_MS
for s in "${STRUCTS[@]}"; do
  id="$(sid "$s")"; dim="$(sdim "$s")"; short="${id#minecraft:}"
  reply="$(timed_rcon "$(locate_cmd "$id" "$dim")")"; ms="$(last_ms)"
  read -r px pz pd <<<"$(parse_locate "$reply")" || true
  if [ -n "${pd:-}" ]; then
    HIT_X[$short]="$px"; HIT_Z[$short]="$pz"; HIT_D[$short]="$pd"; HIT_MS[$short]="$ms"
    verdict "locate:$short" 1 "$reply   [${ms}ms; parsed x=$px z=$pz dist=$pd]"
  else
    verdict "locate:$short" 0 "${reply:-<no reply>}   [${ms}ms; DID NOT PARSE]"
  fi
  unset px pz pd
done

echo
echo "=== 2. the grammar, and the sed that reads it ==="
echo "  sed -nE '$LOCATE_SED'"
SAMPLE="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:overworld)")"
echo "  real reply : $SAMPLE"
echo "  extracted  : $(parse_locate "$SAMPLE")   (x z dist)"
# y is a literal tilde, not a number: a site scaffold gets TWO coordinates from
# locate and must find its own y (surface scan / the depth the stage wants).
if grep -qE '^The nearest [^ ]+ is at \[-?[0-9]+, ~, -?[0-9]+\] \([0-9]+ blocks away\)$' <<<"$SAMPLE"; then
  verdict "grammar:shape" 1 "'The nearest <id> is at [x, ~, z] (N blocks away)' — bracketed, comma-space separated, y is the literal '~'"
else
  verdict "grammar:shape" 0 "reply did not match the assumed shape: $SAMPLE"
fi
# Negative coordinates: find one among the real replies rather than asserting
# they format the same. If this seed handed us none, force one by searching
# from an origin deep in the negative quadrant.
NEG=""
for short in "${!HIT_X[@]}"; do
  case "${HIT_X[$short]}${HIT_Z[$short]}" in *-*) NEG="$short -> [${HIT_X[$short]}, ~, ${HIT_Z[$short]}]"; break ;; esac
done
if [ -z "$NEG" ]; then
  r="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:overworld -9000 -9000)")"
  read -r nx nz nd <<<"$(parse_locate "$r")" || true
  [ -n "${nd:-}" ] && NEG="forced from -9000,-9000 -> [$nx, ~, $nz]"
fi
if [ -n "$NEG" ]; then
  verdict "grammar:negatives" 1 "negatives carry a bare minus and parse with the same expression ($NEG)"
else
  verdict "grammar:negatives" 0 "could not obtain a negative coordinate to test the parser against"
fi

echo
echo "=== 3. failures must be distinguishable from success ==="
# Two different failures, and neither may satisfy the success parser — the
# whole reason rcon_expect reads reply TEXT instead of the exit code.
UNK="$(rcon_log 'locate structure minecraft:not_a_structure')"
if [ -n "$UNK" ] && [ -z "$(parse_locate "$UNK")" ]; then
  verdict "fail:unknown-id" 1 "$UNK"
else
  verdict "fail:unknown-id" 0 "not distinguishable from a hit: ${UNK:-<no reply>}"
fi
# "Out of search range" is reachable without a 10-minute search by asking for a
# structure that cannot exist in the dimension you ask in — same not-found
# path, same reply, arrived at cheaply.
NF="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:the_end)")"
if [ -n "$NF" ] && [ -z "$(parse_locate "$NF")" ]; then
  verdict "fail:not-found" 1 "$NF"
else
  verdict "fail:not-found" 0 "not distinguishable from a hit: ${NF:-<no reply>}"
fi
NFO="$(rcon_log "$(locate_cmd minecraft:fortress minecraft:overworld)")"
verdict "fail:wrong-dimension" - "$NFO"

echo
echo "=== 4. under the runner's gamerules ==="
rcon_log 'gamerule send_command_feedback false' >/dev/null
rcon_log 'gamerule log_admin_commands false' >/dev/null
Q="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:overworld)")"
QF="$(rcon_log 'locate structure minecraft:not_a_structure')"
if [ "$Q" = "$SAMPLE" ] && [ -n "$QF" ]; then
  verdict "feedback-off" 1 "unchanged with send_command_feedback=false (hit: '$Q'; miss: '$QF')"
else
  verdict "feedback-off" 0 "reply changed with feedback off: '$Q' / '$QF'"
fi
rcon_log 'gamerule send_command_feedback true' >/dev/null

echo
echo "=== 5. does the search anchor where we tell it to? ==="
# Without this, "nearest" means nearest to the console's origin, and a site
# that tps the bot to it is siting every drill on world spawn's neighbourhood
# forever. With it, `execute at <player> run locate …` sites on the BOT.
A1="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:overworld 5000 5000)")"
A2="$(rcon_log "$(locate_cmd minecraft:mineshaft minecraft:overworld -5000 -5000)")"
read -r a1x a1z a1d <<<"$(parse_locate "$A1")" || true
read -r a2x a2z a2d <<<"$(parse_locate "$A2")" || true
if [ -n "${a1d:-}" ] && [ -n "${a2d:-}" ] && [ "$a1x $a1z" != "$a2x $a2z" ]; then
  verdict "anchor:positioned" 1 "positioned 5000/5000 -> [$a1x,$a1z] d=$a1d; -5000/-5000 -> [$a2x,$a2z] d=$a2d"
else
  verdict "anchor:positioned" 0 "the search did not move with the origin: '$A1' / '$A2'"
fi

echo
echo "=== 6. how far is 'nearest', really? ($ORIGINS random origins each) ==="
# One seed's spawn neighbourhood is an anecdote. run_stages.sh regenerates the
# world every rollout, so what a `locate:` site actually faces is the
# distribution over origins — sampled here from random points in the same
# world, which is what structure spacing makes representative.
DIST_TSV="$OUT/distances.tsv"
printf 'structure\tmin\tmedian\tmax\tmedian_ms\tmisses\n' > "$DIST_TSV"
for s in "${STRUCTS[@]}"; do
  id="$(sid "$s")"; dim="$(sdim "$s")"; short="${id#minecraft:}"
  ds=(); mss=(); miss=0
  for _ in $(seq 1 "$ORIGINS"); do
    ox=$(( (RANDOM * 32 + RANDOM) % 40001 - 20000 ))
    oz=$(( (RANDOM * 32 + RANDOM) % 40001 - 20000 ))
    r="$(timed_rcon "$(locate_cmd "$id" "$dim" "$ox" "$oz")")"
    read -r qx qz qd <<<"$(parse_locate "$r")" || true
    if [ -n "${qd:-}" ]; then ds+=("$qd"); mss+=("$(last_ms)"); else miss=$((miss + 1)); fi
    unset qx qz qd
  done
  if [ "${#ds[@]}" -gt 0 ]; then
    sorted="$(printf '%s\n' "${ds[@]}" | sort -n)"
    mn="$(head -1 <<<"$sorted")"; mx="$(tail -1 <<<"$sorted")"
    md="$(awk '{v[n++]=$1} END{print v[int((n-1)/2)]}' <<<"$sorted")"
    mdms="$(printf '%s\n' "${mss[@]}" | sort -n | awk '{v[n++]=$1} END{print v[int((n-1)/2)]}')"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$short" "$mn" "$md" "$mx" "$mdms" "$miss" >> "$DIST_TSV"
    verdict "distance:$short" - "min=${mn}m median=${md}m max=${mx}m  (locate median ${mdms}ms, ${miss}/${ORIGINS} not found)"
  else
    printf '%s\t-\t-\t-\t-\t%s\n' "$short" "$miss" >> "$DIST_TSV"
    verdict "distance:$short" 0 "not found from any of $ORIGINS origins"
  fi
done
say "distance table: $DIST_TSV"

echo
echo "=== 7. what does it cost to actually GENERATE a far site? ==="
# The scaffold does not just need coordinates, it needs a loaded, GENERATED
# world at them before the go signal. Two boxes: an 11x11-chunk one, and a
# 15x15 (the biggest a single `forceload add` takes — its limit is 256 chunks)
# which is about what a player at view distance 8 pulls in. "Loaded" is not
# taken on the forceload reply's word: the box only counts as generated when a
# surface scan at its centre finds real terrain, because a chunk that answers
# "not loaded" and a chunk that is empty look identical to a block test.
#
# The site has to be VIRGIN or the number is a lie: a chunk generated by an
# earlier section (or an earlier run of this probe) loads from disk in
# milliseconds. So each case locates a structure from a fresh random origin
# 8-20 km out — ground this world has never had a reason to build — and
# asserts the centre reads "not loaded" before the clock starts.
chunkgen_case() { # id dim label radius
  local id="$1" dim="$2" label="$3" rad="$4" ox oz r x z d sy pre
  ox=$(( 8000 + RANDOM % 12000 )); [ $((RANDOM % 2)) = 0 ] && ox=$(( -ox ))
  oz=$(( 8000 + RANDOM % 12000 )); [ $((RANDOM % 2)) = 0 ] && oz=$(( -oz ))
  r="$(rcon_log "$(locate_cmd "$id" "$dim" "$ox" "$oz")")"
  read -r x z d <<<"$(parse_locate "$r")" || true
  if [ -z "${d:-}" ]; then verdict "chunkgen:$label" 0 "no site to generate from origin $ox,$oz: $r"; return; fi
  pre="$(block_state "$x" 64 "$z")"
  gen_box "$x" "$z" "$rad" "chunkgen:$label"
  sy="$(surface_y "$x" "$z")"
  if [ "$GEN_OK" = 1 ] && [ "$sy" != "-999" ]; then
    verdict "chunkgen:$label" 1 "$(( (rad * 2 / 16) + 1 ))x$(( (rad * 2 / 16) + 1 )) chunks around a ${id#minecraft:} at $x,$z (${d}m from origin $ox,$oz, pre-state '$pre') generated in ${GEN_MS}ms; real terrain, surface y=$sy"
  else
    verdict "chunkgen:$label" 0 "box at $x,$z: forceload ok=$GEN_OK after ${GEN_MS}ms, surface scan y=$sy"
  fi
  rcon "forceload remove all" >/dev/null 2>&1 || true
}
chunkgen_case minecraft:village_plains minecraft:overworld "11x11"  80
chunkgen_case minecraft:mineshaft      minecraft:overworld "15x15" 112

echo
echo "=== 8. /place structure as the fallback ==="
# Fallback question 1: does the command exist at all, and is a bad id
# distinguishable the same way locate's is?
PBAD="$(rcon_log 'place structure minecraft:not_a_structure 100 64 100')"
case "$PBAD" in
  *"no structure with type"*) verdict "place:exists" 1 "the command parses and rejects a bad id: $PBAD" ;;
  "")                         verdict "place:exists" 0 "no reply at all — place structure may not exist on this generation" ;;
  *)                          verdict "place:exists" - "$PBAD" ;;
esac
# Fallback question 2: it needs the destination chunks ALREADY GENERATED, which
# is the same cost §7 measured — the fallback does not dodge worldgen, it only
# dodges the distance.
PFAR="$(rcon_log 'place structure minecraft:village_plains 900000 64 900000')"
case "$PFAR" in
  *"not loaded"*) verdict "place:needs-loaded" 1 "$PFAR" ;;
  *)              verdict "place:needs-loaded" - "${PFAR:-<no reply>}" ;;
esac
# Fallback question 3: does it stamp REAL BLOCKS, and where do they land?
# Counted, not eyeballed: `fill <box> minecraft:gold_block replace <block>`
# answers "Successfully filled N block(s)", which is a census of <block> in that
# box. It is destructive on purpose — the BEFORE pass replaces every existing
# <block> with gold, so it is simultaneously the census and the CLEAR, and every
# block counted afterwards is attributable to the place and nothing else. The
# consequence for the caller: the test is "after > 0", never "after > before".
# A site that already held 62 fences and took no stamp reads 62 -> 0, which
# "after > before" scores as a hit — this probe made exactly that mistake on
# its first ocean run, and the assertion below is the fix.
# (`fill X replace X` is NOT a census: an identical-state set counts as no
# change and answers "No blocks were filled". Measured 2026-08-02.)
# The per-cell map travels through a file for the same reason $MS_FILE does:
# callers read the total through a command substitution, so a global assigned
# in here is thrown away with the subshell.
MAP_FILE="$OUT/.last_map"; : > "$MAP_FILE"
census_map() { cat "$MAP_FILE"; }
census() {  # cx cz y0 blockid -> total on stdout, per-cell map into $MAP_FILE
  local cx="$1" cz="$2" y0="$3" blk="$4" x0 z0 out n tot=0 map=""
  for x0 in $((cx - 60)) $((cx - 20)) $((cx + 20)); do
    for z0 in $((cz - 60)) $((cz - 20)) $((cz + 20)); do
      # 40x20x40 = 32000 blocks, just under the 32768 fill ceiling.
      out="$(rcon "fill $x0 $y0 $z0 $((x0 + 39)) $((y0 + 19)) $((z0 + 39)) minecraft:gold_block replace $blk" || true)"
      n="$(grep -oE '[0-9]+ block' <<<"$out" | grep -oE '[0-9]+' | head -1 || true)"
      n="${n:-0}"; tot=$((tot + n)); map="$map $((x0 - cx)),$((z0 - cz)):$n"
    done
  done
  printf '%s\n' "$map" > "$MAP_FILE"; echo "$tot"
}

PX=$(( 20000 + RANDOM % 8000 )); PZ=$(( 20000 + RANDOM % 8000 ))
gen_box "$PX" "$PZ" 96 "place-site"
if [ "$GEN_OK" = 1 ]; then
  PY="$(surface_y "$PX" "$PZ")"
  PROF_BEFORE=""
  for off in "0 0" "12 0" "0 12"; do
    read -r dx dz <<<"$off"
    PROF_BEFORE="$PROF_BEFORE $(surface_y $((PX + dx)) $((PZ + dz)))"
  done
  V_BEFORE="$(census "$PX" "$PZ" $((PY - 8)) minecraft:oak_planks)"
  PREPLY="$(rcon_log "place structure minecraft:village_plains $PX $PY $PZ")"
  sleep 3
  V_AFTER="$(census "$PX" "$PZ" $((PY - 8)) minecraft:oak_planks)"; V_MAP="$(census_map)"
  VILL="$(rcon_log "execute positioned $PX $PY $PZ run execute if entity @e[type=villager,distance=..64]")"
  PROF_AFTER=""
  for off in "0 0" "12 0" "0 12"; do
    read -r dx dz <<<"$off"
    PROF_AFTER="$PROF_AFTER $(surface_y $((PX + dx)) $((PZ + dz)))"
  done
  case "$PREPLY" in
    *"Generated structure"*) verdict "place:reply" 1 "$PREPLY" ;;
    *)                       verdict "place:reply" 0 "${PREPLY:-<no reply>}" ;;
  esac
  if [ "$V_AFTER" -gt 0 ]; then
    verdict "place:stamps-blocks" 1 "oak_planks in the 120x20x120 census box: $V_BEFORE cleared, $V_AFTER written by the stamp; entities came with it ($VILL); per-cell dx,dz:n =$V_MAP"
  else
    verdict "place:stamps-blocks" 0 "the reply claimed a structure but the cleared box is still empty ($V_BEFORE cleared -> $V_AFTER)"
  fi
  verdict "place:terrain" - "surface y at 3 footprint points before:$PROF_BEFORE after:$PROF_AFTER (stamped at y=$PY — the height WE chose, since locate answers '~': place does no terrain adaptation and locate reports no height)"

  # Fallback question 4, the honesty one, in two halves.
  #
  # (a) ON LAND: does the stamp land where you point it? Census the same 3x3
  #     grid over three depth slabs and print WHERE the blocks went.
  # (b) IN THE OCEAN: `place structure` answers "Generated structure" and
  #     writes NOTHING. Mineshaft corridors refuse to generate against liquid
  #     edges, and the command reports success anyway — measured 2026-08-02 at
  #     a deep-ocean site. That is a success-shaped lie of exactly the kind
  #     rcon_expect cannot catch, because the reply IS the success text. Any
  #     `place`-based site must verify the world, not the reply, so this probe
  #     reproduces it on purpose: the guaranteed-ocean coordinate is the
  #     monument locate already handed us.
  mineshaft_census() {  # cx cz -> total oak_fence over y5..y64, map into $M_MAP_OUT
    local cx="$1" cz="$2" y0 c tot=0 map=""
    for y0 in 5 25 45; do
      c="$(census "$cx" "$cz" "$y0" minecraft:oak_fence)"
      tot=$((tot + c)); map="$map | y$y0=$c [$(census_map)]"
    done
    printf '%s\n' "$map" > "$OUT/.mmap"
    echo "$tot"
  }

  # (a) a LAND site: step out from the village site until the biome is not
  # ocean and the surface is solid ground, so the terrain cannot be the reason
  # a stamp writes nothing.
  MX=""; for d in 600 900 1200 1500; do
    cx=$((PX + d)); cz=$((PZ + d))
    gen_box "$cx" "$cz" 96 "land-scan-$d"
    [ "$GEN_OK" = 1 ] || continue
    case "$(rcon "execute positioned $cx 62 $cz run execute if biome ~ ~ ~ #minecraft:is_ocean" || true)" in
      *"Test passed"*) rcon "forceload remove all" >/dev/null 2>&1 || true; continue ;;
    esac
    [ "$(block_state "$cx" 62 "$cz")" = solid ] || { rcon "forceload remove all" >/dev/null 2>&1 || true; continue; }
    MX="$cx"; MZ="$cz"; break
  done
  if [ -n "$MX" ]; then
    M_BEFORE="$(mineshaft_census "$MX" "$MZ")"
    MREPLY="$(rcon_log "place structure minecraft:mineshaft $MX 30 $MZ")"
    sleep 3
    M_AFTER="$(mineshaft_census "$MX" "$MZ")"; M_MAP="$(cat "$OUT/.mmap")"
    A_CORE="$(block_state "$MX" 31 "$MZ")"
    if [ "$M_AFTER" -gt 0 ]; then
      verdict "place:footprint" 1 "$MREPLY | oak_fence over 120x60x120 at a LAND site: $M_BEFORE cleared, $M_AFTER written$M_MAP; the block AT the anchor (y31) is '$A_CORE' — the stamp spreads far past the coordinate you name, sits in a different y slab, and can miss the anchor entirely"
    else
      verdict "place:footprint" 0 "$MREPLY | nothing written even on land ($M_BEFORE cleared -> $M_AFTER) — place is less reliable than the ocean case alone suggests"
    fi
    verdict "place:context" - "the census box was virgin ground before the stamp: a placed mineshaft has no cave system around it, no biome match and no decoration pass — worldgen ran when the chunk generated and is not re-run for a stamp"
  else
    verdict "place:footprint" 0 "could not find a land site to stamp within 1500m of $PX,$PZ"
  fi
  rcon "forceload remove all" >/dev/null 2>&1 || true

  # (b) the ocean lie, reproduced deliberately.
  OX="${HIT_X[monument]:-}"; OZ="${HIT_Z[monument]:-}"
  if [ -n "$OX" ]; then
    gen_box "$OX" "$OZ" 96 "ocean-site"
    if [ "$GEN_OK" = 1 ]; then
      IS_OCEAN="$(rcon_log "execute positioned $OX 62 $OZ run execute if biome ~ ~ ~ #minecraft:is_ocean")"
      O_BEFORE="$(mineshaft_census "$OX" "$OZ")"
      OREPLY="$(rcon_log "place structure minecraft:mineshaft $OX 30 $OZ")"
      sleep 3
      O_AFTER="$(mineshaft_census "$OX" "$OZ")"
      case "$OREPLY" in
        "Generated structure"*)
          if [ "$O_AFTER" = 0 ]; then
            verdict "place:silent-noop" - "HAZARD REPRODUCED — '$OREPLY' at an ocean site ($IS_OCEAN) wrote NOTHING: oak_fence $O_BEFORE cleared, $O_AFTER written. The success reply is not world truth; a place-based site MUST verify blocks, never the reply."
          else
            verdict "place:silent-noop" - "the ocean site DID take the stamp this time ($O_BEFORE cleared, $O_AFTER written) — the no-op is conditional, not universal"
          fi ;;
        *) verdict "place:silent-noop" - "ocean stamp answered '${OREPLY:-<no reply>}' (census $O_BEFORE -> $O_AFTER)" ;;
      esac
    fi
    rcon "forceload remove all" >/dev/null 2>&1 || true
  fi
fi

echo
echo "=== summary ==="
{
  echo "seed: ${SEED:-?}"
  echo "locate sed: sed -nE '$LOCATE_SED'"
  for s in "${STRUCTS[@]}"; do
    short="$(sid "$s")"; short="${short#minecraft:}"
    echo "$short  dim=$(sdim "$s")  spawn-nearest=${HIT_D[$short]:-MISS}m  at=[${HIT_X[$short]:-?},~,${HIT_Z[$short]:-?}]"
  done
} | tee "$OUT/summary.txt"
say "verbatim replies: $LOG"

echo
if [ "$FAILS" = 0 ]; then
  echo "ALL PASS — /locate structure is a usable siting mechanism on this generation."
else
  echo "$FAILS FAILURE(S) — each one is a prerequisite for the structure families."
fi
