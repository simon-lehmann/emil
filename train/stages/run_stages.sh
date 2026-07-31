#!/usr/bin/env bash
# Rollout runner for training stages — the machine that MANUFACTURES
# trajectories (STAGE_PLAN.md), where eval/bench.sh measures them.
#
# One invocation drills ONE stage from train/stages/stages.json for n rollouts:
# fresh world per rollout, all scaffolding over rcon while the bot idles with
# its brain held (EMIL_HOLD_BRAIN=1), then a go signal (file touch), then
# world-truth scoring — milestones AND guards — until completion, guard trip,
# turn-budget blowout, or timeout. One episode + one result row per rollout.
# The world-cycle cost is hidden by double-buffering two sandbox servers:
# while rollout N runs on one side, the next fresh world generates on the
# other, and the old world is torn down behind the bot's back.
#
# Same safety contract as bench.sh, extended: touches ONLY mc-stage-a (:25567)
# and mc-stage-b (:25568). Never the live server (:25565 / 'minecraft'),
# never the bench (:25566 / 'mc-training'), never a GPU container, and the
# bench's scenario file is never read — stages and bench never share content.
#
#   ./train/stages/run_stages.sh --stage shelter_nightfall --rollouts 8
#   STAGE_KEEP_WORLDS=1 ./train/stages/run_stages.sh --stage build_hut_t1 --rollouts 2
set -euo pipefail

MC_USERNAME="${MC_USERNAME:-Emil}"
MC_AUTH="offline"
MC_HOST="127.0.0.1"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-emil-base}"

# Drills generate data for the CURRENT era, so the observation shape defaults
# to what the live bot runs (obs v2), not to the bench's frozen-baseline
# default. Override only if you know why.
EMIL_OBS_V2="${EMIL_OBS_V2:-1}"
EMIL_PROGRESSION_IMPERATIVES="${EMIL_PROGRESSION_IMPERATIVES:-$([ "$EMIL_OBS_V2" = "0" ] && echo 1 || echo 0)}"

# World-shape knobs for the stage sandboxes. Drills happen in real terrain —
# normal generation, mobs on — unlike the bench's controlled flat arena.
STAGE_LEVEL_TYPE="${STAGE_LEVEL_TYPE:-minecraft:normal}"
STAGE_SPAWN_MONSTERS="${STAGE_SPAWN_MONSTERS:-true}"
STAGE_SPAWN_ANIMALS="${STAGE_SPAWN_ANIMALS:-true}"

# Worlds are moved aside like bench.sh does, then deleted by default — n
# rollouts would otherwise hoard n worlds of disk. Set 1 to keep them for
# forensics.
STAGE_KEEP_WORLDS="${STAGE_KEEP_WORLDS:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"
SERVER_DIR="$REPO_DIR/server"
REGISTRY="${STAGE_REGISTRY:-$SCRIPT_DIR/stages.json}"

# The two double-buffered sides. These are the ONLY legal targets.
SIDE_CTR=(mc-stage-a mc-stage-b)
SIDE_PORT=(25567 25568)
SIDE_DATA=("$SERVER_DIR/stage-a-data" "$SERVER_DIR/stage-b-data")
SIDE_PFX=(STAGE_A STAGE_B)

log() { echo "[stages $(date +%H:%M:%S)] $*"; }
die() { echo "[stages ABORT] $*" >&2; exit 1; }
rcon() { docker exec "$1" rcon-cli "${@:2}" 2>/dev/null; }

# Run an rcon command against container $1 and require its REPLY to contain
# $3. Same discipline as bench.sh, for the same reason: rcon-cli exits 0 even
# when the game rejects the command — the reply text is the only truth, and a
# scaffold step that silently failed is a stage that lies about its own setup.
rcon_expect() {
  local ctr="$1" cmd="$2" want="$3" what="$4" out
  out="$(rcon "$ctr" "$cmd")" || true
  case "$out" in
    *"$want"*) return 0 ;;
    *) die "$what — rcon said: ${out:-<no reply>}" ;;
  esac
}

# ---- hard safety guards ------------------------------------------------------
# Checked before anything else. The live server and the bench are OFF LIMITS,
# by port AND by name, and the only legal targets are the two stage sides.
for p in "${SIDE_PORT[@]}"; do
  [ "$p" != "25565" ] || die "port 25565 is the LIVE server. Refusing."
  [ "$p" != "25566" ] || die "port 25566 is the bench (mc-training). Refusing."
done
for c in "${SIDE_CTR[@]}"; do
  [ "$c" != "minecraft" ] || die "container 'minecraft' is the LIVE server. Refusing."
  [ "$c" != "mc-training" ] || die "container 'mc-training' is the bench. Refusing."
done
case "${SIDE_CTR[0]}/${SIDE_CTR[1]}" in
  mc-stage-a/mc-stage-b) ;;
  *) die "only mc-stage-a/mc-stage-b are legal stage targets" ;;
esac

command -v jq >/dev/null || die "jq not found on PATH."
command -v docker >/dev/null || die "docker not found on PATH."
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"
[ -f "$REGISTRY" ] || die "stage registry missing: $REGISTRY"

# ---- CLI ---------------------------------------------------------------------
STAGE_ID=""
ROLLOUTS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --stage)    STAGE_ID="${2:-}"; shift 2 ;;
    --rollouts) ROLLOUTS="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) die "unknown argument '$1' (usage: run_stages.sh --stage <id> --rollouts <n>)" ;;
  esac
done
[ -n "$STAGE_ID" ] || die "usage: run_stages.sh --stage <id> --rollouts <n>"
[[ "$ROLLOUTS" =~ ^[0-9]+$ ]] && [ "$ROLLOUTS" -ge 1 ] || die "--rollouts must be a positive integer"

# ---- stage lookup ------------------------------------------------------------
STAGE_JSON="$(jq -c --arg id "$STAGE_ID" '.stages[] | select(.id == $id)' "$REGISTRY")"
[ -n "$STAGE_JSON" ] || die "unknown stage '$STAGE_ID' — known: $(jq -r '[.stages[].id] | join(", ")' "$REGISTRY")"
# NOTE: not `.enabled // true` — jq's // treats false as empty, which would
# read "enabled": false as enabled. Compare against false explicitly.
[ "$(jq -r '.enabled != false' <<<"$STAGE_JSON")" = "true" ] \
  || die "stage '$STAGE_ID' is disabled: $(jq -r '.comment // "no comment in registry"' <<<"$STAGE_JSON")"

REGISTRY_VERSION="$(jq -r '.registry_version' "$REGISTRY")"
[[ "$REGISTRY_VERSION" =~ ^[0-9]+$ ]] || die "registry_version missing or not an integer"

# Canonical hash of the stage spec — the identity every rollout row and every
# episode header carries. jq -cS so key order can never change the hash.
SPEC_HASH="$(jq -cS --arg id "$STAGE_ID" '.stages[] | select(.id == $id)' "$REGISTRY" | sha256sum | awk '{print $1}')"

# Combat stages need the body's combat engine (STAGE_PLAN.md P8): the brain's
# hit{} on a hostile only becomes a sustained engagement with the knob on.
# Family-scoped so non-combat stages keep recording engine-off behavior.
STAGE_FAMILY="$(jq -r '.family' <<<"$STAGE_JSON")"
COMBAT_ENGINE=0; [ "$STAGE_FAMILY" = "combat" ] && COMBAT_ENGINE=1

# pre_go (default) or after_first_turn — see the summon-site comment in the
# rollout body for why warm-start summoning exists.
ACTORS_WHEN="$(jq -r '.actors_when // "pre_go"' <<<"$STAGE_JSON")"
case "$ACTORS_WHEN" in pre_go|after_first_turn) ;; *) die "unknown actors_when '$ACTORS_WHEN'" ;; esac

W_DIFFICULTY="$(jq -r '.world.difficulty' <<<"$STAGE_JSON")"
W_TIME="$(jq -r '.world.time' <<<"$STAGE_JSON")"
W_WEATHER="$(jq -r '.world.weather' <<<"$STAGE_JSON")"
W_SITE="$(jq -r '.world.site' <<<"$STAGE_JSON")"
TIMEOUT_S="$(jq -r '.budgets.timeout_s' <<<"$STAGE_JSON")"
MAX_TURNS="$(jq -r '.budgets.max_turns' <<<"$STAGE_JSON")"
PAR_TURNS="$(jq -c '.budgets.par_turns // null' <<<"$STAGE_JSON")"

# Seeds: "random" mints one emil-stage-* seed per rollout; a list round-robins.
# The namespace is enforced — a bench seed in this file is content sharing
# with the measuring stick (P4), and that is a config error, not a choice.
RUN_STAMP="$(date +%s)"
SEED_LIST=()
if [ "$(jq -r '.world.seed | if type == "string" then . else "list" end' <<<"$STAGE_JSON")" != "random" ]; then
  mapfile -t SEED_LIST < <(jq -r '.world.seed[]' <<<"$STAGE_JSON")
  [ "${#SEED_LIST[@]}" -gt 0 ] || die "world.seed must be \"random\" or a non-empty list"
  for s in "${SEED_LIST[@]}"; do
    case "$s" in
      emil-bench-*) die "seed '$s' is in the BENCH namespace — stages never reuse bench seeds (P4)" ;;
      emil-stage-*) ;;
      *) die "seed '$s' is outside the emil-stage-* namespace" ;;
    esac
  done
fi
seed_for() {
  local n="$1"
  if [ "${#SEED_LIST[@]}" -eq 0 ]; then
    echo "emil-stage-${STAGE_ID}-${RUN_STAMP}-r${n}"
  else
    echo "${SEED_LIST[$(( (n - 1) % ${#SEED_LIST[@]} ))]}"
  fi
}

# Kit variants: pool = base kit (variant 0) + kit.variants[], round-robin by
# rollout so a small n still touches every loadout (P6).
N_VAR=$(( 1 + $(jq '.kit.variants // [] | length' <<<"$STAGE_JSON") ))
variant_json() {
  local vi="$1"
  if [ "$vi" -eq 0 ]; then
    jq -c '{idx: 0, inventory: (.kit.inventory // []), scaffold: (.kit.scaffold // [])}' <<<"$STAGE_JSON"
  else
    jq -c --argjson vi "$vi" \
      '.kit.variants[$vi - 1] | {idx: $vi, inventory: (.inventory // []), scaffold: (.scaffold // [])}' \
      <<<"$STAGE_JSON"
  fi
}

# ---- milestones + guards, flattened once -------------------------------------
# criteria_set references resolve HERE, from this file's own sets — never from
# the bench file. An unresolved reference flattens to an empty spec, which is
# a registry bug and dies now rather than polling zeros for a whole rollout.
SETS="$(jq -c '.criteria_sets // {}' "$REGISTRY")"

M_ID=(); M_TYPE=(); M_TARGET=(); M_SPEC=(); M_DESC=()
COMPLETION_IDX=-1
while IFS=$'\t' read -r m_idx m_id m_type m_target m_completion m_spec m_desc; do
  # "-" is the placeholder for "no criteria" (dawn milestones): tab is IFS
  # whitespace, so a genuinely EMPTY middle field would collapse and shift
  # every field after it — verified, not theory.
  [ "$m_spec" = "-" ] && m_spec=""
  case "$m_type" in
    stat)
      [ -n "$m_spec" ] || die "$STAGE_ID: milestone '$m_id' has no criteria (bad criteria_set reference?)" ;;
    dawn) ;;  # runner-probed: whole world-days elapsed since go (`time query day`)
    *) die "$STAGE_ID: milestone '$m_id' has unknown type '$m_type'" ;;
  esac
  M_ID+=("$m_id"); M_TYPE+=("$m_type"); M_TARGET+=("$m_target")
  M_SPEC+=("$m_spec"); M_DESC+=("$m_desc")
  [ "$m_completion" = "true" ] && COMPLETION_IDX="$m_idx"
done < <(jq -r --argjson sets "$SETS" '
    .milestones | to_entries[] | .key as $i | .value as $m |
    [ $i, $m.id, $m.type, ($m.target // 1), ($m.completion // false),
      (if $m.type == "stat"
       then (((($m.criteria // [])
               + (if $m.criteria_set then ($sets[$m.criteria_set] // []) else [] end))
              | join(",")) | if . == "" then "-" else . end)
       else "-" end),
      ($m.desc // "") ] | @tsv' <<<"$STAGE_JSON")
N_MS="${#M_ID[@]}"
[ "$N_MS" -gt 0 ] || die "$STAGE_ID: stage has no milestones"
[ "$COMPLETION_IDX" -ge 0 ] || die "$STAGE_ID: no milestone marked \"completion\": true"

G_ID=(); G_SPEC=(); G_MAX=()
while IFS=$'\t' read -r g_id g_spec g_max; do
  [ "$g_spec" != "-" ] || die "$STAGE_ID: guard '$g_id' has no criteria (bad criteria_set reference?)"
  [[ "$g_max" =~ ^[0-9]+$ ]] || die "$STAGE_ID: guard '$g_id' max is '$g_max', not a non-negative integer"
  G_ID+=("$g_id"); G_SPEC+=("$g_spec"); G_MAX+=("$g_max")
done < <(jq -r --argjson sets "$SETS" '
    (.guards // [])[] |
    [ .id,
      ((((.criteria // [])
         + (if .criteria_set then ($sets[.criteria_set] // []) else [] end))
        | join(",")) | if . == "" then "-" else . end),
      .max ] | @tsv' <<<"$STAGE_JSON")
N_G="${#G_ID[@]}"

# ---- actors ------------------------------------------------------------------
N_ACT="$(jq '.actors | length' <<<"$STAGE_JSON")"
for a in $(seq 0 $((N_ACT - 1))); do
  DMIN="$(jq -r ".actors[$a].distance[0]" <<<"$STAGE_JSON")"
  ANCHOR="$(jq -r ".actors[$a].site_anchor // \"\"" <<<"$STAGE_JSON")"
  # The honest-perception minimum: the first observation must not open with
  # something inside arm's reach that no play could have put there.
  [ -n "$ANCHOR" ] || [ "$DMIN" -ge 12 ] \
    || die "$STAGE_ID: actor $a min distance $DMIN is under the 12-block honest-perception minimum"
done

summon_actors() {  # container rollout-n — summon every stage actor now
  local ctr="$1" n="$2"
  local a k summ acnt dmin dmax nbt anchor placement dx dz coords
  for a in $(seq 0 $((N_ACT - 1))); do
    summ="$(jq -r ".actors[$a].summon" <<<"$STAGE_JSON")"
    acnt="$(jq -r ".actors[$a].count // 1" <<<"$STAGE_JSON")"
    dmin="$(jq -r ".actors[$a].distance[0]" <<<"$STAGE_JSON")"
    dmax="$(jq -r ".actors[$a].distance[1]" <<<"$STAGE_JSON")"
    nbt="$(jq -r ".actors[$a].nbt // \"\"" <<<"$STAGE_JSON")"
    anchor="$(jq -r ".actors[$a].site_anchor // \"\"" <<<"$STAGE_JSON")"
    placement="$(jq -r ".actors[$a].placement // \"ring\"" <<<"$STAGE_JSON")"
    for k in $(seq 1 "$acnt"); do
      if [ "$anchor" = "water" ]; then
        [ "$W_SITE" = "arena:shore" ] || die "r$n: actor $a wants site_anchor water but site is '$W_SITE'"
        coords="~10 ~-1 ~0"
      elif [ -n "$anchor" ]; then
        die "r$n: unknown site_anchor '$anchor'"
      elif [ "$placement" = "front" ]; then
        # Local (caret) coords: dmin blocks along the bot's facing AT SUMMON
        # TIME, so the actor lands inside the honest view cone — hostile_mobs
        # honors facing ("you cannot see behind your back", bot/src/
        # visibility.rs), and the 2026-07-30 smoke proved a random-angle
        # spawn is usually a mob the brain never learns exists. Staging the
        # situation, not faking the perception: he sees it because it is
        # actually in front of him. Under actors_when=after_first_turn this
        # is his mid-play facing, wherever he happens to look — that variance
        # is the point.
        coords="^ ^1 ^$dmin"
      else
        read -r dx dz <<<"$(actor_offset "$dmin" "$dmax")"
        coords="~$dx ~1 ~$dz"
      fi
      rcon_expect "$ctr" "execute at $MC_USERNAME run summon minecraft:$summ $coords $nbt" \
        "Summoned" "r$n: could not summon actor $a ($summ #$k)"
    done
  done
}

actor_offset() {  # min max -> "dx dz", random angle, uniform distance
  awk -v min="$1" -v max="$2" -v s="$RANDOM.$SECONDS" \
    'BEGIN{srand(s); a = rand() * 6.283185; d = min + rand() * (max - min);
           printf "%d %d", int(cos(a) * d), int(sin(a) * d)}'
}

# ---- preflight ---------------------------------------------------------------
RUN_ID="stages-$(date +%Y%m%d-%H%M%S)-$STAGE_ID"
RESULTS_DIR="$SCRIPT_DIR/results/$RUN_ID"
RESULTS_JSON="$RESULTS_DIR/results.jsonl"

log "run-id: $RUN_ID ($ROLLOUTS rollout(s) of '$STAGE_ID', registry v$REGISTRY_VERSION, spec ${SPEC_HASH:0:12})"
curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null \
  || die "LLM endpoint $LLM_BASE_URL/models did not answer. Start the model server first."
log "preflight: LLM endpoint OK"

mkdir -p "$RESULTS_DIR"
: > "$RESULTS_JSON"

# Record run conditions — a drill batch without its conditions is a rumor.
BOT_REV="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BOT_DIRTY="$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
HARNESS_REV="$(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo unknown)"
jq -n \
  --arg run_id "$RUN_ID" --arg stage_id "$STAGE_ID" \
  --argjson registry_version "$REGISTRY_VERSION" --arg spec_hash "$SPEC_HASH" \
  --argjson rollouts "$ROLLOUTS" \
  --arg seed_mode "$([ "${#SEED_LIST[@]}" -eq 0 ] && echo random || echo list)" \
  --arg model "$LLM_MODEL" --arg base_url "$LLM_BASE_URL" \
  --arg bot_rev "$BOT_REV" --argjson bot_dirty "$BOT_DIRTY" \
  --arg harness_rev "$HARNESS_REV" \
  --argjson obs_v2 "$([ "$EMIL_OBS_V2" = "0" ] && echo false || echo true)" \
  --arg tool_choice "${EMIL_TOOL_CHOICE:-required}" \
  '{run_id: $run_id, stage_id: $stage_id, registry_version: $registry_version,
    spec_hash: $spec_hash, rollouts: $rollouts, seed_mode: $seed_mode,
    model: $model, base_url: $base_url,
    bot_rev: $bot_rev, bot_dirty: $bot_dirty, harness_rev: $harness_rev,
    obs_v2: $obs_v2, tool_choice: $tool_choice}' \
  > "$RESULTS_DIR/meta.json"

# ---- server plumbing ---------------------------------------------------------
prepare_server() {  # side seed tag — fresh world, started, ready
  local side="$1" seed="$2" tag="$3"
  local ctr="${SIDE_CTR[$side]}" data="${SIDE_DATA[$side]}" pfx="${SIDE_PFX[$side]}"
  log "prepare[$ctr]: fresh world, seed '$seed'"
  docker compose -f "$COMPOSE" stop "$ctr" >/dev/null 2>&1 || true
  if [ -d "$data/world" ]; then
    mkdir -p "$data/world-backups"
    mv "$data/world" "$data/world-backups/$tag"
    if [ "$STAGE_KEEP_WORLDS" != "1" ]; then
      # Delete only what was just moved, and only if the path is provably
      # inside a stage sandbox's backup dir. Anything else is a refusal.
      case "$data/world-backups/$tag" in
        "$SERVER_DIR"/stage-[ab]-data/world-backups/stages-*)
          rm -rf "${data:?}/world-backups/${tag:?}" ;;
        *) die "refusing to delete '$data/world-backups/$tag' — not a stage sandbox backup" ;;
      esac
    fi
  fi
  env "${pfx}_SEED=$seed" "${pfx}_DIFFICULTY=$W_DIFFICULTY" \
      "${pfx}_LEVEL_TYPE=$STAGE_LEVEL_TYPE" \
      "${pfx}_SPAWN_MONSTERS=$STAGE_SPAWN_MONSTERS" \
      "${pfx}_SPAWN_ANIMALS=$STAGE_SPAWN_ANIMALS" \
      "${pfx}_GENERATE_STRUCTURES=true" \
      docker compose -f "$COMPOSE" up -d "$ctr" >/dev/null 2>&1
  local ok=0
  for _ in $(seq 1 150); do
    rcon "$ctr" list 2>/dev/null | grep -q "players online" && { ok=1; break; }
    sleep 2
  done
  [ "$ok" = "1" ] || die "prepare[$ctr]: server did not become ready"
  log "prepare[$ctr]: ready"
}

# Bot pids are found the way bench.sh finds them — by the MC_PORT baked into
# the process environment — so a stray bot on the OTHER stage side (or the
# live server) is never in the blast radius.
stage_bot_pids() {
  local port="$1" pid
  for pid in $(pgrep -x emil-bot 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "MC_PORT=$port"; then
      echo "$pid"
    fi
  done
}

stop_bot() {  # launcher-pid port — fresh session per rollout means a real stop
  local launcher="$1" port="$2" pid
  kill -TERM "-$launcher" 2>/dev/null || true
  sleep 4
  for pid in $(stage_bot_pids "$port"); do kill -TERM "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in $(stage_bot_pids "$port"); do kill -KILL "$pid" 2>/dev/null || true; done
}

cleanup() {
  stop_bot "${BOT_PID:-0}" "${CUR_PORT:-0}" 2>/dev/null || true
  [ -n "${PREP_PID:-}" ] && kill "$PREP_PID" 2>/dev/null || true
  # Drill sandboxes don't idle next to a live server and a GPU serve.
  docker compose -f "$COMPOSE" stop mc-stage-a mc-stage-b >/dev/null 2>&1 || true
}
trap cleanup EXIT

# ---- site resolution ---------------------------------------------------------
# v1 keeps this deliberately dumb (STAGE_PLAN.md §3: site resolution is the
# runner's job; perfect biome matching is NOT required for v1). All builds are
# anchored at the bot's join position via `execute at`, finished before the
# go signal, so they are world scaffolding the brain never witnesses:
#   flat_open   — 17x17 grass platform under the join point + 7 blocks of air
#                 cleared above it; natural terrain beyond the edge.
#   arena:flat  — same mechanism, 25x25, for room to strafe and retreat.
#   arena:shore — arena:flat plus a stone-shelled 9x9x2 water basin cut into
#                 the platform east of the join point (waterline flush with
#                 the surface); `site_anchor: "water"` actors summon at its
#                 center (~10 ~-1 ~0).
# `fill` replies are checked for "filled", which both "Successfully filled N"
# and the all-blocks-already-matched "no blocks were filled" contain — either
# way the region IS what the site asked for; a not-loaded/out-of-world error
# contains neither and dies.
build_site() {
  local ctr="$1" site="$2"
  case "$site" in
    flat_open)
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-8 ~-1 ~-8 ~8 ~-1 ~8 minecraft:grass_block" \
        "filled" "site flat_open: platform fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-8 ~ ~-8 ~8 ~6 ~8 minecraft:air" \
        "filled" "site flat_open: clearance fill failed"
      ;;
    arena:flat)
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-12 ~-1 ~-12 ~12 ~-1 ~12 minecraft:grass_block" \
        "filled" "site arena:flat: platform fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-12 ~ ~-12 ~12 ~7 ~12 minecraft:air" \
        "filled" "site arena:flat: clearance fill failed"
      ;;
    arena:cover)
      # Wider platform than arena:flat (±16): ranged actors spawn at 16m so
      # the approach itself is the drill; 33x33 keeps that on prepared ground.
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-16 ~-1 ~-16 ~16 ~-1 ~16 minecraft:grass_block" \
        "filled" "site arena:cover: platform fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~-16 ~ ~-16 ~16 ~7 ~16 minecraft:air" \
        "filled" "site arena:cover: clearance fill failed"
      # Two stone walls on the LINE between the bot and a front-placed actor
      # (caret = facing-local, same frame as placement:"front"), built AFTER
      # the clearance fill so it cannot wipe them: 3-wide 2-high at 5 forward
      # (centered) and at 8 forward (offset right). Cover the brain can use
      # against a bow — or ignore, which is also data.
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ^-1 ^ ^5 ^1 ^1 ^5 minecraft:stone" \
        "filled" "site arena:cover: near wall fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ^2 ^ ^8 ^4 ^1 ^8 minecraft:stone" \
        "filled" "site arena:cover: far wall fill failed"
      ;;
    arena:shore)
      build_site "$ctr" "arena:flat"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~5 ~-3 ~-5 ~15 ~-1 ~5 minecraft:stone" \
        "filled" "site arena:shore: basin shell fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run fill ~6 ~-2 ~-4 ~14 ~-1 ~4 minecraft:water" \
        "filled" "site arena:shore: basin water fill failed"
      ;;
    *) die "unknown site type '$site' (v1 knows: flat_open, arena:flat, arena:shore)" ;;
  esac
}

# ---- scoring probes -----------------------------------------------------------
day_tick() {  # container -> current tick of the minecraft:day timeline (RAW)
  # This server answers "Timeline minecraft:day is at N tick(s)". The 07-30
  # probe read N as a CUMULATIVE counter and derived days as N/24000 — but
  # the probe ran on day 0, where cumulative and within-day are identical.
  # MEASURED 2026-07-31 (stages-20260731-185702, r5, watched live at 30s
  # cadence): the value WRAPS at 24000 (23695 -> 298 across sunrise), so it
  # is the within-day clock and N/24000 is always 0 — every dawn-type
  # completion was unreachable, and three honest survivals (r2 slept, r3
  # recovered+outlasted, r5 outlasted with 10 logs) scored as failures.
  # Days are therefore COUNTED, not read: the poll loop watches for the
  # value DECREASING between polls (sunrise wrap, and sleep — which jumps
  # the clock down to next-morning — both present as a decrease) and
  # accumulates DAYS_ELAPSED. This function only reports the raw tick.
  local out n
  out="$(rcon "$1" "time query day")" || out=""
  n="$(grep -oE '[0-9]+ tick' <<<"$out" | grep -oE '[0-9]+' | head -1 || true)"
  [ -n "$n" ] || die "could not read world day tick from '$out'"
  echo "$n"
}

# Current value of one milestone. stat sums its per-criterion objectives
# (sm_<m>_<j>), exactly bench's ms_value; dawn is world days elapsed since
# the go signal. The "has N" match is bench's, for bench's reason: an unset
# score's error text carries digits only inside the objective NAME.
ms_value() {
  local ctr="$1" idx="$2"
  local total=0 out n j crits
  case "${M_TYPE[$idx]}" in
    stat)
      IFS=',' read -ra crits <<<"${M_SPEC[$idx]}"
      for j in "${!crits[@]}"; do
        out="$(rcon "$ctr" "scoreboard players get $MC_USERNAME sm_${idx}_${j}")" || out=""
        n="$(grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
        total=$(( total + ${n:-0} ))
      done
      ;;
    dawn)
      # Maintained by the poll loop (wrap counting), not probed here: this
      # function runs in a $(...) subshell, where mutated state would vanish.
      total=$DAYS_ELAPSED
      ;;
  esac
  echo "$total"
}

guard_value() {
  local ctr="$1" idx="$2"
  local total=0 out n j crits
  IFS=',' read -ra crits <<<"${G_SPEC[$idx]}"
  for j in "${!crits[@]}"; do
    out="$(rcon "$ctr" "scoreboard players get $MC_USERNAME sg_${idx}_${j}")" || out=""
    n="$(grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
    total=$(( total + ${n:-0} ))
  done
  echo "$total"
}

# Turn counting — the number training sees. An episode is JSONL; the bot
# writes one `"kind":"turn"` row per observation delivered to the model (one
# brain turn). `round` rows are LLM round-trips WITHIN a turn and `action`
# rows are individual tool calls, so neither is the budgeted unit; verified
# against a live episode (225 turn rows vs 1340 round rows). fromjson? keeps
# a half-written last line from crashing the count mid-poll.
count_turns() {
  local ep
  ep="$(ls -t "$R_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  [ -n "$ep" ] || { echo 0; return; }
  jq -Rn '[inputs | fromjson? | select(.kind == "turn")] | length' < "$ep"
}

# ---- one rollout -------------------------------------------------------------
run_rollout() {
  local n="$1" side="$2" seed="$3"
  local ctr="${SIDE_CTR[$side]}" port="${SIDE_PORT[$side]}"
  local vi m g j c out

  vi=$(( (n - 1) % N_VAR ))
  local variant; variant="$(variant_json "$vi")"

  R_DIR="$RESULTS_DIR/rollout-$(printf '%03d' "$n")"
  mkdir -p "$R_DIR/episodes" "$R_DIR/session" "$R_DIR/diary"
  GO_FILE="$R_DIR/go"
  rm -f "$GO_FILE"
  local trace="$R_DIR/trace.jsonl" bot_log="$R_DIR/bot.log"
  : > "$trace"
  log "=== rollout $n/$ROLLOUTS on $ctr (:$port) — seed '$seed', variant $vi"

  # World-level scaffolding BEFORE the bot ever joins. The gamerules go first:
  # sendCommandFeedback/logAdminCommands off means no ops chatter can reach
  # his chat feed even after go — bare '[server]' lines demonstrably reach him
  # and get misread. rcon itself still gets replies (the rcon source accepts
  # output regardless of the gamerule), which is what keeps rcon_expect alive.
  # Gamerule names are snake_case on this server generation (probed 2026-07-30:
  # camelCase "sendCommandFeedback" is a syntax error, "send_command_feedback"
  # answers "Gamerule send_command_feedback is now set to: false").
  rcon_expect "$ctr" "gamerule send_command_feedback false" "false" "r$n: could not set send_command_feedback"
  rcon_expect "$ctr" "gamerule log_admin_commands false" "false" "r$n: could not set log_admin_commands"
  rcon_expect "$ctr" "difficulty $W_DIFFICULTY" "ifficulty" "r$n: could not set difficulty"
  # Reply is dimension-scoped on this server: "Set minecraft:overworld to N tick(s)"
  rcon_expect "$ctr" "time set $W_TIME" "tick(s)" "r$n: could not set time"
  rcon_expect "$ctr" "weather $W_WEATHER" "Set the weather" "r$n: could not set weather"

  # Launch, brain held. The bot joins, idles brainless, polls for the go-file,
  # and stamps the stage meta into its episode session header (provenance
  # only — the stamp never renders into a training row).
  local meta
  meta="$(jq -nc --arg id "$STAGE_ID" --argjson rv "$REGISTRY_VERSION" \
    --arg h "$SPEC_HASH" --argjson n "$n" \
    '{id: $id, registry_version: $rv, spec_hash: $h, rollout: $n}')"
  env \
    MC_HOST="$MC_HOST" MC_PORT="$port" MC_AUTH="$MC_AUTH" MC_USERNAME="$MC_USERNAME" \
    LLM_BASE_URL="$LLM_BASE_URL" LLM_MODEL="$LLM_MODEL" \
    EPISODE_DIR="$R_DIR/episodes" \
    SESSION_DIR="$REPO_DIR/data/sandbox/stage-sessions/$RUN_ID-r$n" \
    EMIL_DIARY_DIR="$REPO_DIR/data/sandbox/stage-diaries/$RUN_ID-r$n" \
    EMIL_OBS_V2="$EMIL_OBS_V2" \
    EMIL_PROGRESSION_IMPERATIVES="$EMIL_PROGRESSION_IMPERATIVES" \
    EMIL_COMBAT_ENGINE="$COMBAT_ENGINE" \
    EMIL_HOLD_BRAIN=1 \
    EMIL_STAGE_GO_FILE="$GO_FILE" \
    EMIL_STAGE_META="$meta" \
    setsid bash "$REPO_DIR/run/npc.sh" >"$bot_log" 2>&1 &
  BOT_PID=$!
  CUR_PORT="$port"

  local joined=0
  for _ in $(seq 1 300); do
    rcon "$ctr" list | grep -q "$MC_USERNAME" && { joined=1; break; }
    kill -0 "$BOT_PID" 2>/dev/null || die "r$n: bot exited before joining — see $bot_log"
    sleep 2
  done
  [ "$joined" = "1" ] || die "r$n: bot did not join — see $bot_log"

  # Player-level scaffolding. The brain is held, so none of this is observed:
  # the kit is simply THERE on his first turn, the site was always this shape.
  rcon "$ctr" "clear $MC_USERNAME" >/dev/null || true   # empty inventory replies with a failure string, so no expect
  build_site "$ctr" "$W_SITE"

  local s_cmd s_expect
  while IFS=$'\t' read -r s_cmd s_expect; do
    [ -n "$s_cmd" ] || continue
    s_cmd="${s_cmd//\{player\}/$MC_USERNAME}"
    rcon_expect "$ctr" "$s_cmd" "$s_expect" "r$n: variant scaffold command failed: $s_cmd"
  done < <(jq -r '.scaffold[]? | [.cmd, (.expect // "")] | @tsv' <<<"$variant")

  local entry item cnt
  while IFS= read -r entry; do
    [ -n "$entry" ] || continue
    item="${entry%:*}"; cnt="${entry##*:}"
    rcon_expect "$ctr" "give $MC_USERNAME minecraft:$item $cnt" "to $MC_USERNAME" \
      "r$n: kit give failed: $entry"
  done < <(jq -r '.inventory[]?' <<<"$variant")

  # Actors pre-go (the default): outside the 12-block honest-perception
  # minimum, before the go signal, so the opening observation is a mob that
  # is simply out there. `actors_when: "after_first_turn"` defers the summon
  # into the poll loop instead — the 2026-07-30 A/B measured that a t=0 mob
  # resolves entirely inside the first COLD turn (full prefill + plan lane,
  # 8-15s) while a 12m mob needs only ~5s to arrive: the stage was testing
  # his coldest moment against maximum threat. Warm-start summon is also the
  # live-realistic condition — threats appear while he is mid-loop, not at
  # the instant of waking up.
  [ "$ACTORS_WHEN" = "pre_go" ] && summon_actors "$ctr" "$n"

  # Objectives LAST, seconds before go, so play_time-target milestones don't
  # accrue hold-time. remove-then-add with a checked reply, per bench's
  # hard-won rule: a silently-skipped create doesn't read as zero — it reads
  # as somebody else's answer.
  for m in $(seq 0 $((N_MS - 1))); do
    [ "${M_TYPE[$m]}" = "stat" ] || continue
    IFS=',' read -ra CRITS <<<"${M_SPEC[$m]}"
    for c in "${!CRITS[@]}"; do
      rcon "$ctr" "scoreboard objectives remove sm_${m}_${c}" >/dev/null 2>&1 || true
      rcon_expect "$ctr" "scoreboard objectives add sm_${m}_${c} ${CRITS[$c]}" \
        "Created new objective" "r$n: could not create milestone objective for '${CRITS[$c]}'"
    done
  done
  for g in $(seq 0 $((N_G - 1))); do
    IFS=',' read -ra CRITS <<<"${G_SPEC[$g]}"
    for c in "${!CRITS[@]}"; do
      rcon "$ctr" "scoreboard objectives remove sg_${g}_${c}" >/dev/null 2>&1 || true
      rcon_expect "$ctr" "scoreboard objectives add sg_${g}_${c} ${CRITS[$c]}" \
        "Created new objective" "r$n: could not create guard objective for '${CRITS[$c]}'"
    done
  done
  DAYS_ELAPSED=0
  LAST_DAYTICK="$(day_tick "$ctr")"

  # The brain must wake to a settled world. Velocity is not recorded in
  # episode rows, so audit_drill.py cannot catch a mid-fall first observation
  # after the fact — this probe is the only place settledness is ever proven.
  # Settled = on the ground and not moving: OnGround 1b plus two identical
  # Pos replies 1s apart. Actors stand >=12 blocks out, so nothing should be
  # shoving him; ~20s of retries covers the drop onto a just-filled platform.
  local pos_a pos_b grounded settle_tries=0
  while :; do
    grounded="$(rcon "$ctr" "data get entity $MC_USERNAME OnGround")" || grounded=""
    pos_a="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || pos_a=""
    sleep 1
    pos_b="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || pos_b=""
    case "$grounded" in
      *": 1b"*) [ -n "$pos_a" ] && [ "$pos_a" = "$pos_b" ] && break ;;
    esac
    settle_tries=$((settle_tries + 2))
    [ "$settle_tries" -lt 20 ] || die \
      "r$n: bot never settled before go (OnGround/Pos still changing): ${grounded:-<no reply>}"
  done

  # Everything verified. Release the brain.
  local start pass=0 died=0 tripped="" over_turns=0 turns=0 now tick gtick v gv
  local actors_out=1
  [ "$ACTORS_WHEN" = "after_first_turn" ] && actors_out=0
  local ms_done=() ms_at=()
  for m in $(seq 0 $((N_MS - 1))); do ms_done+=(0); ms_at+=(-1); done
  start="$(date +%s)"
  touch "$GO_FILE"
  log "r$n: GO — brain released (timeout ${TIMEOUT_S}s, max_turns $MAX_TURNS)"

  while [ $(( $(date +%s) - start )) -lt "$TIMEOUT_S" ]; do
    sleep 5
    now=$(( $(date +%s) - start ))
    # Day counting by wrap detection (see day_tick): a decrease between two
    # polls is a day rolling over — by outlasting the night or by sleeping.
    # Done here in the loop body so the state survives; ms_value only reads.
    cur_daytick="$(day_tick "$ctr")"
    if [ "$cur_daytick" -lt "$LAST_DAYTICK" ]; then
      DAYS_ELAPSED=$(( DAYS_ELAPSED + 1 ))
    fi
    LAST_DAYTICK="$cur_daytick"
    tick=""
    for m in $(seq 0 $((N_MS - 1))); do
      # Latched, like bench: the first sighting is the measurement.
      if [ "${ms_done[$m]}" = "1" ]; then
        v="${M_TARGET[$m]}"
      else
        v="$(ms_value "$ctr" "$m")"
        if [ "$v" -ge "${M_TARGET[$m]}" ]; then
          ms_done[$m]=1
          ms_at[$m]=$now
          log "r$n: + ${M_ID[$m]} at ${now}s (${M_DESC[$m]})"
        fi
      fi
      tick="$tick,\"${M_ID[$m]}\":$v"
    done
    gtick=""
    for g in $(seq 0 $((N_G - 1))); do
      gv="$(guard_value "$ctr" "$g")"
      gtick="$gtick,\"g_${G_ID[$g]}\":$gv"
      # Guard criteria are monotonic counters: once over the cap, the rollout
      # is disqualified forever — no reason to keep burning wall clock.
      if [ "$gv" -gt "${G_MAX[$g]}" ] && [ -z "$tripped" ]; then
        tripped="${G_ID[$g]}"
      fi
    done
    turns="$(count_turns)"
    echo "{\"t\":$now${tick}${gtick},\"turns\":$turns}" >> "$trace"

    # Warm-start actors: the world stays calm through his first turn (cold
    # prefill + plan lane), then the threat appears while he is mid-loop —
    # the live-realistic condition, and the only one where a decision can
    # precede contact at all (encounter ~5s vs cold first turn 8-15s).
    if [ "$actors_out" = 0 ] && [ "$turns" -ge 1 ]; then
      summon_actors "$ctr" "$n"
      actors_out=1
      log "r$n: actors summoned warm at ${now}s (first turn done)"
    fi

    if [ -n "$tripped" ]; then
      log "r$n: guard '$tripped' tripped at ${now}s — rollout disqualified"
      break
    fi
    [ "${ms_done[$COMPLETION_IDX]}" = "1" ] && { pass=1; break; }
    if [ "$turns" -gt "$MAX_TURNS" ]; then
      over_turns=1
      log "r$n: over turn budget ($turns > $MAX_TURNS) at ${now}s — stopping"
      break
    fi
    if ! kill -0 "$BOT_PID" 2>/dev/null && [ -z "$(stage_bot_pids "$port")" ]; then
      log "r$n: bot died mid-rollout — see $bot_log"
      died=1
      break
    fi
  done
  local wall_s=$(( $(date +%s) - start ))

  # Final guard read (values can move inside the last poll gap), then stop.
  # Scoreboard scores survive the player leaving, but reading before the
  # world is torn down is the only order that can't lose them.
  if [ -z "$tripped" ]; then
    for g in $(seq 0 $((N_G - 1))); do
      gv="$(guard_value "$ctr" "$g")"
      [ "$gv" -gt "${G_MAX[$g]}" ] && { tripped="${G_ID[$g]}"; break; }
    done
  fi
  local guards_ok=true
  [ -z "$tripped" ] || guards_ok=false

  stop_bot "$BOT_PID" "$port"
  turns="$(count_turns)"

  local episode
  episode="$(ls -t "$R_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"

  # Milestone detail for the selection layer (results.jsonl keeps the fixed
  # row shape; OR-shaped selection rules — recovered_drops vs slept — read
  # this file instead).
  local ms_json="[]"
  for m in $(seq 0 $((N_MS - 1))); do
    ms_json="$(jq -c \
      --arg id "${M_ID[$m]}" --arg desc "${M_DESC[$m]}" \
      --argjson target "${M_TARGET[$m]}" --argjson hit "${ms_done[$m]}" \
      --argjson at "${ms_at[$m]}" \
      --argjson completion "$([ "$m" = "$COMPLETION_IDX" ] && echo true || echo false)" \
      '. + [{id: $id, desc: $desc, target: $target, hit: ($hit == 1),
             at_s: (if $at < 0 then null else $at end), completion: $completion}]' \
      <<<"$ms_json")"
  done
  jq -n --argjson milestones "$ms_json" \
    --arg tripped "$tripped" --argjson died "$died" --argjson over_turns "$over_turns" \
    '{milestones: $milestones,
      guard_tripped: (if $tripped == "" then null else $tripped end),
      bot_died: ($died == 1), over_turn_budget: ($over_turns == 1)}' \
    > "$R_DIR/milestones.json"

  jq -nc \
    --arg stage_id "$STAGE_ID" --arg family "$STAGE_FAMILY" \
    --argjson registry_version "$REGISTRY_VERSION" \
    --arg spec_hash "$SPEC_HASH" --argjson rollout "$n" \
    --arg seed "$seed" --argjson variant "$variant" \
    --argjson completion "$([ "$pass" = 1 ] && echo true || echo false)" \
    --argjson guards_ok "$guards_ok" \
    --argjson turns "$turns" --argjson par_turns "$PAR_TURNS" \
    --argjson wall_s "$wall_s" --arg episode "${episode:-}" \
    '{stage_id: $stage_id, family: $family, registry_version: $registry_version,
      spec_hash: $spec_hash, rollout: $rollout, seed: $seed, variant: $variant,
      completion: $completion, guards_ok: $guards_ok, turns: $turns,
      par_turns: $par_turns, wall_s: $wall_s,
      episode: (if $episode == "" then null else $episode end)}' \
    >> "$RESULTS_JSON"

  log "r$n: $([ "$pass" = 1 ] && echo COMPLETION || echo "no completion") guards_ok=$guards_ok turns=$turns wall=${wall_s}s"
}

# ---- rollout loop, double-buffered -------------------------------------------
# While rollout N runs on one side, the other side tears down its old world
# and generates rollout N+1's fresh one in the background. prepare_server is
# self-contained (container + world dir + readiness), so `&` + wait is the
# whole trick — correctness over cleverness.
PREP_PID=""
prepare_server 0 "$(seed_for 1)" "$RUN_ID-r1"

for N in $(seq 1 "$ROLLOUTS"); do
  SIDE=$(( (N - 1) % 2 ))
  OTHER=$(( N % 2 ))
  if [ "$N" -lt "$ROLLOUTS" ]; then
    prepare_server "$OTHER" "$(seed_for $((N + 1)))" "$RUN_ID-r$((N + 1))" \
      >>"$RESULTS_DIR/prepare.log" 2>&1 &
    PREP_PID=$!
  fi
  run_rollout "$N" "$SIDE" "$(seed_for "$N")"
  if [ "$N" -lt "$ROLLOUTS" ]; then
    wait "$PREP_PID" || die "background prepare for rollout $((N + 1)) failed — see $RESULTS_DIR/prepare.log"
    PREP_PID=""
  fi
done

log "done. $ROLLOUTS result row(s) in $RESULTS_JSON"
