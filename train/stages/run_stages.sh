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
# Same safety contract as bench.sh, extended: touches ONLY the stage sides it
# was given (--sides, default a,b → mc-stage-a :25567 / mc-stage-b :25568;
# c-p :25569/:25571-:25583 exist for parallel lanes). Never the real server
# (:25565 / 'minecraft'), never the bench (:25566 / 'mc-training'), never a
# GPU container, and the bench's scenario file is never read — stages and
# bench never share content.
#
# One invocation is one LANE: it owns its sides exclusively. For two lanes at
# once use run_parallel.sh, which partitions the sides and passes each lane a
# disjoint --sides plus a --run-tag/--rollout-start so run ids, seeds and
# rollout numbers can never collide across lanes.
#
# --dry-scaffold is the OTHER mode (BREADTH_PLAN.md §4 W4): build the world the
# scenario claims, read every milestone and every guard exactly ONCE on that
# untouched world, tear down. No go signal, no decisions, NO LLM — the brain is
# held for the whole thing, so it runs in CI on a box with no GPU. It answers
# two questions the linter structurally cannot: can this site + scaffold
# actually be built on Paper 26.2, and does any completion predicate already
# read TRUE before Emil has done anything (a predicate that does is broken, and
# the sweep FAILS on it). One JSON report per stage plus one summary line.
# EVERY kit variant is swept, because a variant is a different world and a leak
# in variant 1 is as fatal as one in variant 0; --variant-0-only sweeps the base
# kit alone, which floors the verdict at `warn` on a stage that HAS variants and
# still reports `pass` on one that has none (1/1 is complete coverage). The
# earlier wording here — "can then never report `pass`" — was measurably false
# and is the same sentence W0_REPORT §10.8 corrected at the other end of this
# file; this copy, which is what `--help` prints, was missed.
#
#   ./train/stages/run_stages.sh --stage shelter_nightfall --rollouts 8
#   STAGE_KEEP_WORLDS=1 ./train/stages/run_stages.sh --stage build_hut_t1 --rollouts 2
#   ./train/stages/run_stages.sh --stage combat_zombie_1v1 --rollouts 4 \
#     --sides c,d --run-tag l2 --rollout-start 5
#   ./train/stages/run_stages.sh --stage chop_clean_t1 --dry-scaffold --sides a
#   ./train/stages/run_stages.sh --stage craft_pickaxe_t2 --dry-scaffold \
#     --dry-dir train/stages/results/dry-sweep
set -euo pipefail

MC_USERNAME="${MC_USERNAME:-Emil}"
MC_AUTH="offline"
MC_HOST="127.0.0.1"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-emil-base}"

# Model-facing budgets from the single owner, like live.sh and bench.sh.
# Before this line drills ran the config.rs defaults (2048 output / 20480
# window) while bench and live ran 6144/36000 — exactly the divergence
# model_env.sh exists to kill, still present on the drill path until now.
# Every knob in there is ${VAR:-default}, so a deliberate A/B still overrides.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../run/model_env.sh"

# Drills generate data for the CURRENT era, so the observation shape defaults
# to what the live bot runs (obs v2), not to the bench's frozen-baseline
# default. Override only if you know why.

# World-shape knobs for the stage sandboxes. Drills happen in real terrain —
# normal generation, mobs on — unlike the bench's controlled flat arena.
STAGE_LEVEL_TYPE="${STAGE_LEVEL_TYPE:-minecraft:normal}"
STAGE_SPAWN_MONSTERS="${STAGE_SPAWN_MONSTERS:-true}"
STAGE_SPAWN_ANIMALS="${STAGE_SPAWN_ANIMALS:-true}"

# Worlds are moved aside like bench.sh does, then deleted by default — n
# rollouts would otherwise hoard n worlds of disk. Set 1 to keep them for
# forensics.
STAGE_KEEP_WORLDS="${STAGE_KEEP_WORLDS:-0}"

# Compress body-side waits by speeding the server clock (DOJO_PLAN.md §6):
# 0/1 = off; N>1 raises `tick rate` to 20×N while the newest turn shows
# `body.doing: waiting …`, restored the poll after it stops. Runner
# scaffolding only — the bot never sees the command (feedback gamerules are
# off) and all its wait accounting reads the day clock, which the boost
# legitimately advances. focus-family stages only: furnaces, item despawn
# and combat still run on wall-clock constants. Probe the client at the
# chosen rate first: train/stages/probe_tick.sh.
STAGE_TICK_BOOST="${STAGE_TICK_BOOST:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE="$REPO_DIR/server/compose.yml"
SERVER_DIR="$REPO_DIR/server"
REGISTRY="${STAGE_REGISTRY:-$SCRIPT_DIR/stages.json}"

# Every stage side that exists. --sides picks the subset THIS invocation owns
# (default a,b — the classic double-buffered pair); the letters here are the
# ONLY legal targets, and everything else stays a refusal.
declare -A ALL_CTR=( [a]=mc-stage-a [b]=mc-stage-b [c]=mc-stage-c [d]=mc-stage-d
                     [e]=mc-stage-e [f]=mc-stage-f [g]=mc-stage-g [h]=mc-stage-h
                     [i]=mc-stage-i [j]=mc-stage-j [k]=mc-stage-k [l]=mc-stage-l
                     [m]=mc-stage-m [n]=mc-stage-n [o]=mc-stage-o [p]=mc-stage-p )
declare -A ALL_PORT=( [a]=25567 [b]=25568 [c]=25569 [d]=25571   # 25570 = ViaProxy
                      [e]=25572 [f]=25573 [g]=25574 [h]=25575
                      [i]=25576 [j]=25577 [k]=25578 [l]=25579
                      [m]=25580 [n]=25581 [o]=25582 [p]=25583 )
declare -A ALL_PFX=( [a]=STAGE_A [b]=STAGE_B [c]=STAGE_C [d]=STAGE_D
                     [e]=STAGE_E [f]=STAGE_F [g]=STAGE_G [h]=STAGE_H
                     [i]=STAGE_I [j]=STAGE_J [k]=STAGE_K [l]=STAGE_L
                     [m]=STAGE_M [n]=STAGE_N [o]=STAGE_O [p]=STAGE_P )

log() { echo "[stages${RUN_TAG:+ $RUN_TAG} $(date +%H:%M:%S)] $*"; }
# DIE_LOG is set only by --dry-scaffold: every abort path in this script funnels
# through die(), and a dry sweep that abandons a stage without a report is a
# stage W4 cannot tell apart from one that was never attempted. Recording the
# reason here is what lets cleanup() finalize a `fail` report from any depth of
# the call stack (a site fill that dies inside build_site, a malformed
# milestone spec, a bot that never joins) instead of leaving a hole.
#
# DIE_SLUG_FILE is the same idea one level finer. A die() that reached the
# report as `["scaffold-aborted"]` says "this world would not build", and for
# most aborts that is the truth. It is NOT the truth for the load-time checks
# that refuse a predicate which is already satisfied at t0 — those are the
# sweep's own finding, arrived at without building anything, and W4 aggregates
# on these slugs (README: "reasons are kebab-slugs so W4 aggregates without
# reading English"). die_slug() names the finding; dry_finalize_on_abort reads
# the file back. A FILE and not a variable because die() is reached from inside
# command substitutions, where an assignment dies with the subshell.
DIE_LOG=""
DIE_SLUG_FILE=""
die() {
  echo "[stages ABORT] $*" >&2
  [ -z "$DIE_LOG" ] || printf '%s\n' "$*" > "$DIE_LOG"
  exit 1
}
die_slug() {  # kebab-slug message…
  local slug="$1"; shift
  [ -z "$DIE_SLUG_FILE" ] || printf '%s\n' "$slug" > "$DIE_SLUG_FILE"
  die "$@"
}
rcon() { docker exec "$1" rcon-cli "${@:2}" 2>/dev/null; }

# Run an rcon command against container $1 and require its REPLY to contain
# $3. Same discipline as bench.sh, for the same reason: rcon-cli exits 0 even
# when the game rejects the command — the reply text is the only truth, and a
# scaffold step that silently failed is a stage that lies about its own setup.
rcon_expect() {
  local ctr="$1" cmd="$2" want="$3" what="$4" out try
  # AN EMPTY REPLY IS A LOST ANSWER, NOT A REJECTION. rcon-cli returns nothing
  # when the connection times out, and a server mid-worldgen (or one lane of
  # eight, load 65) does that under load — measured twice: two lanes lost to
  # `<no reply>` in the 16-way generation burst, and the first mine batch died
  # on a lava purge that was perfectly valid. A REJECTED command always answers
  # something, so only the empty case is retried; anything with text in it is
  # the server's verdict and is judged immediately.
  for try in 1 2 3; do
    out="$(rcon "$ctr" "$cmd")" || true
    case "$out" in
      *"$want"*) return 0 ;;
      "") [ "$try" -lt 3 ] && { sleep $(( try * 2 )); continue; } ;;
      *) break ;;
    esac
  done
  die "$what — rcon said: ${out:-<no reply after 3 tries>}"
}

# A `fill` that changes NOTHING is a command failure, and under `execute at
# <selector>` a command failure reaches rcon as SILENCE — no text at all. Every
# site fill is idempotent by design, so "the region already looks like this" is
# a SUCCESS and has to be read as one. An empty reply is therefore accepted; a
# reply with any other text in it (the syntax is wrong, the block name is
# unknown) is still a hard failure. rcon_expect's retry logic does not apply —
# here an empty reply is the answer, not a lost one.
#
# THIS PATH IS DELIBERATELY BLUNTER THAN rcon_scaffold BELOW, and the reason is
# the caller: every command that reaches rcon_fill is written IN THIS FILE, a
# few lines above, with coordinates this script chose around a body it just
# teleported. rcon_scaffold's job is to judge silence from a row an AUTHOR wrote
# in stages.json, where "the anchor matched nothing" and "that region is not
# loaded" are live possibilities rather than script bugs.
rcon_fill() {  # container cmd what
  local ctr="$1" cmd="$2" what="$3" out
  out="$(rcon "$ctr" "$cmd")" || true
  case "$out" in
    *filled*|"") return 0 ;;
    *) die "$what — rcon said: $out" ;;
  esac
}

# floor(), not int(): truncation rounds toward zero and would shift a
# join-anchored box a whole block on negative coordinates.
floor_i() { awk -v v="$1" 'BEGIN{printf "%d", (v >= 0 || v == int(v)) ? int(v) : int(v) - 1}'; }

# ---- scaffold rows: silence is a question, not a verdict ---------------------
# MEASURED 2026-08-02 on mc-stage-e (Paper 26.2, send_command_feedback=false),
# and it CORRECTS the guess this file used to carry. It is not `execute` that
# eats the answer, and it is not `fill`: it is the FORK.
#
#   execute positioned 0 80 0 run fill … minecraft:air        (0 changed)  → "No blocks were filled"
#   execute at @e[tag=probe,limit=1] run fill … minecraft:air (0 changed)  → <nothing>
#   execute at @e[tag=probe,limit=1] run fill … minecraft:stone (256)      → "Successfully filled 256 block(s)"
#   execute at @e[tag=probe,limit=1] run fill … minecraft:not_a_block      → "Unknown block type 'minecraft:not_a_block'"
#   execute at @e[tag=probe,limit=1] run fill 8000000 80 … minecraft:stone → <nothing>   ("not loaded", swallowed)
#   execute at @e[tag=nosuchtag]     run fill … minecraft:stone           → <nothing>   (matched nobody)
#   execute positioned 0 80 0 run setblock ~ ~ ~ <same block>              → "Could not set the block"
#
# `execute at <selector>` re-sources the command through a selector. On this
# generation the inner command's RUNTIME outcome never comes back through that
# fork — only its success text and its PARSE errors do. So silence from a
# scaffold row means exactly one thing: "it parsed, and it did not report a
# change". That covers three very different worlds:
#
#   the row asked for a shape the world ALREADY has  → the postcondition HOLDS
#   the anchor selector matched nothing              → the row reached NOTHING
#   the target region is not loaded                  → the row reached NOTHING
#
# Only the first is benign and the reply cannot tell them apart, which is why
# `strip_mine_t1` aborted on about two runs in three: `mine:shallow` purges lava
# and water but leaves natural cave air, so `fill ~2 ~ ~0 ~3 ~1 ~0 air` over
# cells a cave already emptied is a legal no-op — and rcon_expect read the
# silence as three lost answers and killed the world (W0_REPORT §10.7 item 11).
#
# THE FIX IS TO ASK AGAIN WITH THE FORK REMOVED. Resolve the anchor's own
# position and rotation and re-issue the SAME inner command under
# `execute in <dim> positioned <x y z> rotated <yaw pitch>`, where every one of
# those outcomes is stated in words. The server does the diagnosing; this
# script only reads it. Nothing is widened: a reply with text in it is judged
# exactly as before, on the first pass, and the re-ask only ever happens after
# three consecutive empty replies.
#
# WHAT THIS CAN NO LONGER DETECT, stated plainly:
#  * A declarative row that changed nothing when its author expected a change —
#    `setblock <pos> <ore>` onto a block that is already that ore, say. The row
#    is accepted because the world does have the shape the row names. The
#    scaffold's claim is a POSTCONDITION ("the world looks like this"), not a
#    delta ("this many blocks moved"), and after this change the runner can only
#    verify the postcondition. An author who needs the stronger claim has to
#    state it as a milestone, not as an `expect` string.
#  * Nothing else. The anchor is checked, the region's loadedness is checked (by
#    the server, in the unforked re-ask), parse errors were never swallowed in
#    the first place, and a row whose re-issue is not a no-op is never re-asked.

# The two sentences this server uses for "the world already looks like that".
# Both are FAILURES of the command and SUCCESSES of the row's postcondition:
# vanilla counts a block only when `setBlock` actually changes the state, so
# "nothing was filled/set" is the server stating that every target cell already
# equals what the row asked for (or, for `fill … replace <filter>` / `… keep`,
# that nothing matched — which is the same postcondition, conditionally stated).
SCAFFOLD_NOOP_RE='No blocks were filled|Could not set the block'

# Commands whose SECOND issue is a no-op when the first one landed. Silence may
# be forgiven only for these: re-asking `summon` would spawn a second mob and
# re-asking `give` would hand out a second stack, so for anything else the three
# empty replies stay exactly as fatal as they were.
scaffold_is_idempotent() {  # inner-command
  case "$1" in fill\ *|setblock\ *) return 0 ;; *) return 1 ;; esac
}

entity_pos_i() {  # container selector -> "x y z" floored to block coords
  local raw fx fy fz
  raw="$(rcon "$1" "data get entity $2 Pos")" || raw=""
  read -r fx fy fz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$raw" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  [ -n "${fz:-}" ] || return 1
  # floor() and then add the row's own integer `~` offsets is the same block the
  # server picks (it adds first and floors after) for every INTEGER offset, and
  # scaffold offsets are integers. Non-integer offsets would diverge by a block;
  # nothing in the registry writes one.
  echo "$(floor_i "$fx") $(floor_i "$fy") $(floor_i "$fz")"
}

entity_rot() {  # container selector -> "yaw pitch" — `^` rows need the frame
  local raw yaw pitch
  raw="$(rcon "$1" "data get entity $2 Rotation")" || raw=""
  read -r yaw pitch <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*f' <<<"$raw" | tr -d 'f' | head -2 | tr '\n' ' ')" || true
  [ -n "${pitch:-}" ] || return 1
  echo "$yaw $pitch"
}

# Called ONLY after rcon_scaffold has seen three consecutive empty replies.
# Returns 0 when the row's postcondition demonstrably holds; dies otherwise,
# quoting whatever the server said when asked without the fork.
scaffold_silence_verdict() {  # container cmd want what
  local ctr="$1" cmd="$2" want="$3" what="$4"
  local anchor inner pos rot out
  local silent="<no reply after 3 tries>"
  # The fork is the only thing this runner has ever measured swallowing an
  # answer. An UNFORKED row that says nothing is unexplained, and unexplained
  # silence stays fatal — that is the protection, not a formality.
  case "$cmd" in
    "execute at "*" run "*) ;;
    *) die "$what — rcon said: $silent. The row is not anchored on 'execute at <selector> run …', the only shape whose silence this runner can diagnose, so nothing here can tell a lost answer from a row that did nothing." ;;
  esac
  anchor="${cmd#execute at }"; anchor="${anchor%% run *}"
  inner="${cmd#*" run "}"

  # 1. THE ANCHOR. Unforked, so it answers both ways ("Test passed. Count: N" /
  #    "Test failed"). A selector that matches nothing is the failure mode that
  #    looks most like the benign one and is the least forgivable: the row
  #    reached no world at all.
  out="$(rcon "$ctr" "execute if entity $anchor")" || true
  case "$out" in
    "Test passed"*) ;;
    *) die "$what — rcon said: $silent, and the row's anchor '$anchor' matches no entity ('execute if entity' said '${out:-<no reply>}'). The row reached nothing." ;;
  esac

  # 2. RE-ASKABLE? Anything that is not declarative would repeat its effect.
  scaffold_is_idempotent "$inner" \
    || die "$what — rcon said: $silent. Under 'execute at <selector>' that is the inner command's runtime outcome being swallowed, and only a declarative row (fill/setblock) can be re-asked to find out which one — re-issuing '${inner%% *}' would repeat its effect."

  # 3. THE SAME COMMAND, UNFORKED. `positioned` + `rotated` reproduce exactly
  #    what `at <entity>` set up (position, facing frame for `^`), and `in
  #    <dim>` pins the dimension enter_dimension already put the body in.
  pos="$(entity_pos_i "$ctr" "$anchor")" \
    || die "$what — rcon said: $silent, and the anchor '$anchor' has no readable Pos to re-ask from."
  rot="$(entity_rot "$ctr" "$anchor")" \
    || die "$what — rcon said: $silent, and the anchor '$anchor' has no readable Rotation to re-ask from."
  out="$(rcon "$ctr" "execute in minecraft:$W_DIMENSION positioned $pos rotated $rot run $inner")" || true
  # The no-op reading is checked FIRST and on purpose: "No blocks were filled"
  # contains the substring "filled", which is what most of the registry's fill
  # rows declare as `expect`, so testing $want first would report a no-op as a
  # recovered lost answer and log a lie.
  if grep -qE "$SCAFFOLD_NOOP_RE" <<<"$out"; then
    log "scaffold: '$cmd' answered nothing under its fork; unforked at $pos the server said '$out' — the world already has the shape the row names, so the row is satisfied"
    return 0
  fi
  case "$out" in
    *"$want"*)
      log "scaffold: '$cmd' answered nothing three times, but landed on the unforked re-ask ('$out') — the earlier replies were lost, not verdicts"
      return 0 ;;
  esac
  die "$what — rcon said: $silent under 'execute at $anchor'; re-asked unforked at $pos it said: ${out:-<no reply>}"
}

# The strict path for a scaffold row an AUTHOR wrote. Identical to rcon_expect
# on every reply that has text in it — the retry, the substring judgement and
# the abort are the same code with the same meaning — and different only in what
# it does after three empty replies.
#
# A row with an EMPTY `expect` never reaches the silence path at all: `*""*`
# matches the first reply whatever it is, so the row is simply unchecked. That
# is not widened here, because it is already a fatal one rule upstream
# (`R7.scaffold_no_expect` in lint_stages.py) and a second, weaker copy of a
# check is how two gates start disagreeing.
rcon_scaffold() {  # container cmd want what
  local ctr="$1" cmd="$2" want="$3" what="$4" out try
  for try in 1 2 3; do
    out="$(rcon "$ctr" "$cmd")" || true
    case "$out" in
      *"$want"*) return 0 ;;
      "") [ "$try" -lt 3 ] && { sleep $(( try * 2 )); continue; } ;;
      *) die "$what — rcon said: $out" ;;
    esac
  done
  scaffold_silence_verdict "$ctr" "$cmd" "$want" "$what"
}

command -v jq >/dev/null || die "jq not found on PATH."
command -v docker >/dev/null || die "docker not found on PATH."
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"
[ -f "$REGISTRY" ] || die "stage registry missing: $REGISTRY"

# ---- CLI ---------------------------------------------------------------------
STAGE_ID=""
ROLLOUTS=1
ROLLOUT_START=1
SIDES_ARG="${STAGE_SIDES:-a,b}"
RUN_TAG=""
DRY_SCAFFOLD=0
# "" = neither flag given (the default applies), "all" | "one" = stated on the
# command line. Kept separate from DRY_ALL_VARIANTS so the non-dry path can
# still refuse a dry-only flag after the default flipped to every-variant.
DRY_VARIANT_ARG=""
DRY_ALL_VARIANTS=0
DRY_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stage)         STAGE_ID="${2:-}"; shift 2 ;;
    --rollouts)      ROLLOUTS="${2:-}"; shift 2 ;;
    --rollout-start) ROLLOUT_START="${2:-}"; shift 2 ;;
    --sides)         SIDES_ARG="${2:-}"; shift 2 ;;
    --run-tag)       RUN_TAG="${2:-}"; shift 2 ;;
    --dry-scaffold)  DRY_SCAFFOLD=1; shift ;;
    # --all-variants is now the default and stays accepted as an explicit
    # affirmation (taxonomy.json lists it as a flag of this mode, and every
    # caller written before 2026-08-02 passes it).
    --all-variants)  DRY_VARIANT_ARG=all; shift ;;
    --variant-0-only) DRY_VARIANT_ARG=one; shift ;;
    --dry-dir)       DRY_DIR="${2:-}"; shift 2 ;;
    -h|--help)
      # The whole contiguous comment block after the shebang, however long it
      # grows. It used to be `sed -n '2,44p'`, and adding four lines to the
      # header silently truncated `--help` mid-usage-example — a magic line
      # number in a file whose header is the documentation is a guarantee that
      # the two drift. test_help_prints_the_whole_header pins it.
      awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *) die "unknown argument '$1' (usage: run_stages.sh --stage <id> --rollouts <n> [--sides a,b] [--run-tag t] [--rollout-start m] | --stage <id> --dry-scaffold [--variant-0-only] [--dry-dir p])" ;;
  esac
done
[ -n "$STAGE_ID" ] || die "usage: run_stages.sh --stage <id> --rollouts <n>"
if [ "$DRY_SCAFFOLD" = "0" ]; then
  [ -z "$DRY_VARIANT_ARG" ] || die "--all-variants/--variant-0-only are --dry-scaffold flags (a real batch round-robins the variants by rollout)"
  [ -z "$DRY_DIR" ] || die "--dry-dir is a --dry-scaffold flag"
fi
# THE DEFAULT IS EVERY VARIANT, and that is a deliberate 2026-08-02 reversal.
# It used to be variant 0 only, with the partial coverage disclosed in the
# report's `all_variants` field — and the verdict was `pass` and the exit code
# 0, which is what CI and the W4 loop actually key on. A kit variant is a
# DIFFERENT WORLD (its own inventory, its own scaffold commands), 19 of the 43
# stages carry one, and the registry expands to 66 variant-worlds — so all 66
# have to be built for the sweep's one claim ("no completion predicate reads
# true on the untouched world") to be a claim about the registry rather than
# about two thirds of it. Measured cost on one warm side: ~26 s per world, so
# ~29 min for the whole registry against ~19 min at variant 0 only (and ~2 min
# spread across 16 sides). --variant-0-only still exists for a fast local loop.
# What it guarantees, stated precisely because the earlier wording here was
# measurably false: when it actually SKIPS a world, run_dry_scaffold adds a
# `variants-not-swept:<n>/<N>` reason and floors the verdict at `warn`. On a
# stage with no variants nothing is skipped (swept == N_VAR), no reason is
# added, and the verdict IS `pass` — honest, because 1/1 is complete coverage.
# And `warn` exits 0, so on a stage that DOES have variants this flag is a
# disclosure, not a gate: CI and the W4 loop key on the exit code and will read
# a partial sweep as success. W0_REPORT section 10.7 item 12.
DRY_ALL_VARIANTS=1
if [ "$DRY_VARIANT_ARG" = "one" ]; then DRY_ALL_VARIANTS=0; fi
[[ "$ROLLOUTS" =~ ^[0-9]+$ ]] && [ "$ROLLOUTS" -ge 1 ] || die "--rollouts must be a positive integer"
[[ "$ROLLOUT_START" =~ ^[0-9]+$ ]] && [ "$ROLLOUT_START" -ge 1 ] || die "--rollout-start must be a positive integer"
# 1-8 chars is the bot's EMIL_EPISODE_TAG contract (config.rs) — enforce it
# HERE so a too-long tag dies before any server is touched, not at bot launch.
[[ -z "$RUN_TAG" || "$RUN_TAG" =~ ^[a-z0-9]{1,8}$ ]] \
  || die "--run-tag must be 1-8 lowercase alphanumeric chars (it rides in run ids, seeds, and episode filenames)"

# ---- side resolution + hard safety guards ------------------------------------
# The letters in --sides resolve against the fixed tables above; anything not
# in the tables is a refusal, and the live/bench ports+names stay blacklisted
# by value as well — defense in depth against a future table edit.
SIDE_CTR=(); SIDE_PORT=(); SIDE_DATA=(); SIDE_PFX=()
IFS=',' read -ra SIDE_LETTERS <<<"$SIDES_ARG"
[ "${#SIDE_LETTERS[@]}" -ge 1 ] || die "--sides must name at least one of: ${!ALL_CTR[*]}"
# A dry sweep has nothing to double-buffer — there is one world per variant and
# no rollout after it — so it takes ONE side and leaves the rest for the lanes
# that need them. Truncating before the lock loop matters: a 16-way sweep that
# locked pairs would idle half the box on sides it never touches.
if [ "$DRY_SCAFFOLD" = "1" ] && [ "${#SIDE_LETTERS[@]}" -gt 1 ]; then
  echo "[stages] --dry-scaffold uses one side; taking '${SIDE_LETTERS[0]}' and leaving ${SIDE_LETTERS[*]:1}" >&2
  SIDE_LETTERS=("${SIDE_LETTERS[0]}")
fi
declare -A SEEN_SIDE=()
for sl in "${SIDE_LETTERS[@]}"; do
  [ -n "${ALL_CTR[$sl]:-}" ] || die "unknown side '$sl' — legal sides: ${!ALL_CTR[*]}"
  [ -z "${SEEN_SIDE[$sl]:-}" ] || die "side '$sl' listed twice in --sides"
  SEEN_SIDE[$sl]=1
  SIDE_CTR+=("${ALL_CTR[$sl]}")
  SIDE_PORT+=("${ALL_PORT[$sl]}")
  SIDE_DATA+=("$SERVER_DIR/stage-$sl-data")
  SIDE_PFX+=("${ALL_PFX[$sl]}")
done
for p in "${SIDE_PORT[@]}"; do
  [ "$p" != "25565" ] || die "port 25565 is the REAL server. Refusing."
  [ "$p" != "25566" ] || die "port 25566 is the bench (mc-training). Refusing."
done
for c in "${SIDE_CTR[@]}"; do
  [ "$c" != "minecraft" ] || die "container 'minecraft' is the REAL server. Refusing."
  [ "$c" != "mc-training" ] || die "container 'mc-training' is the bench. Refusing."
  case "$c" in mc-stage-[a-p]) ;; *) die "only mc-stage-a..p are legal stage targets" ;; esac
done
N_SIDES="${#SIDE_CTR[@]}"

# ---- side ownership locks ----------------------------------------------------
# One invocation owns its sides EXCLUSIVELY for its whole lifetime: without a
# lock, a second invocation claiming an in-use side `docker compose stop`s
# another run's container mid-rollout. Non-blocking flock per side, held on an
# open fd until this process exits — the kernel releases it with the fd, so a
# crash can never leave a stale lock. The file CONTENT names the holder for
# the die message; it is advisory text, never the lock itself.
LOCK_DIR="$SCRIPT_DIR/results/.side-locks"
mkdir -p "$LOCK_DIR"
for sl in "${SIDE_LETTERS[@]}"; do
  side_lock="$LOCK_DIR/side-$sl.lock"
  exec {side_lock_fd}>>"$side_lock"   # append-open: a failed claim must not clobber the holder note
  flock -n "$side_lock_fd" \
    || die "side '$sl' is owned by another run — holder: $(cat "$side_lock" 2>/dev/null || echo '<unknown>')"
  printf 'pid %s stage %s tag %s since %s\n' "$$" "$STAGE_ID" "${RUN_TAG:-<none>}" "$(date -Is)" > "$side_lock"
done

# ---- stage lookup ------------------------------------------------------------
STAGE_JSON="$(jq -c --arg id "$STAGE_ID" '.stages[] | select(.id == $id)' "$REGISTRY")"
[ -n "$STAGE_JSON" ] || die "unknown stage '$STAGE_ID' — known: $(jq -r '[.stages[].id] | join(", ")' "$REGISTRY")"
# NOTE: not `.enabled // true` — jq's // treats false as empty, which would
# read "enabled": false as enabled. Compare against false explicitly.
STAGE_ENABLED="$(jq -r '.enabled != false' <<<"$STAGE_JSON")"
# The disabled refusal exists so a disabled stage can never produce a training
# row. --dry-scaffold produces no rows, no episode and no decisions — it builds
# the world and reads the probes once — so it runs a disabled stage on purpose:
# the ~60 stages authored-and-blocked behind B1/B4 are exactly the ones whose
# scaffolds have never been proven, and the day a blocker lifts they turn on
# with no design work. `enabled` rides in the report so an aggregator can tell.
if [ "$DRY_SCAFFOLD" = "0" ]; then
  [ "$STAGE_ENABLED" = "true" ] \
    || die "stage '$STAGE_ID' is disabled: $(jq -r '.comment // "no comment in registry"' <<<"$STAGE_JSON")"
fi

REGISTRY_VERSION="$(jq -r '.registry_version' "$REGISTRY")"
[[ "$REGISTRY_VERSION" =~ ^[0-9]+$ ]] || die "registry_version missing or not an integer"

# Two identities, two jobs (SPEC_HASH_DECISION.md §5) — every rollout row and
# every episode header carries both. jq -cS so key order can never change
# either hash.
#   spec_hash — full-object PROVENANCE: sha256 of the stage object exactly as
#     the registry states it. ANY edit — a comment, a lanes_max — changes it.
#   spec_key  — behavioral COMPARABILITY: the same hash with the descriptive
#     denylist removed and criteria_set references expanded inline (sorted).
#     Selection (build_dataset.select_drills) pools rollout rows on THIS, so a
#     comment edit no longer orphans a batch and a criteria_sets content edit
#     no longer silently poisons one. spec_key.jq is the single statement of
#     the algorithm; train/tests/test_stage_spec_key.py pins its denylist.
SPEC_HASH="$(jq -cS --arg id "$STAGE_ID" '.stages[] | select(.id == $id)' "$REGISTRY" | sha256sum | awk '{print $1}')"
SPEC_KEY="$(jq -cS --arg id "$STAGE_ID" -f "$SCRIPT_DIR/spec_key.jq" "$REGISTRY" | sha256sum | awk '{print $1}')"

# ---- the provenance hole (SPEC_HASH_DECISION.md §5 step 6) -------------------
# 54 archived rows carry a spec_hash no committed registry can reproduce — they
# ran against registry states that were never saved, and no hashing rule can
# make them auditable after the fact. A real batch therefore refuses to start
# while the registry is dirty in git (or untracked, or outside the repo),
# unless STAGE_ALLOW_DIRTY_REGISTRY=1 — and a run that takes the exemption
# stamps registry_dirty:true on every row it writes, so the exception stays
# legible per row forever. --dry-scaffold is exempt: it writes no rows, and CI
# sweeps scratch registries on purpose.
REGISTRY_DIRTY=false
if git -C "$REPO_DIR" ls-files --error-unmatch "$REGISTRY" >/dev/null 2>&1; then
  git -C "$REPO_DIR" status --porcelain -- "$REGISTRY" 2>/dev/null | grep -q . && REGISTRY_DIRTY=true
else
  REGISTRY_DIRTY=true   # untracked or outside the repo: no commit reproduces it
fi
if [ "$REGISTRY_DIRTY" = "true" ] && [ "$DRY_SCAFFOLD" = "0" ] && [ "${STAGE_ALLOW_DIRTY_REGISTRY:-0}" != "1" ]; then
  die "registry $REGISTRY is dirty in git — rows written now would carry a spec_hash no committed revision can reproduce (the provenance hole, SPEC_HASH_DECISION.md §1: 54 such rows already exist and are unpoolable forever). Commit stages.json first, or set STAGE_ALLOW_DIRTY_REGISTRY=1 to run anyway with registry_dirty:true stamped on every row."
fi

# Combat stages need the body's combat engine (STAGE_PLAN.md P8): the brain's
# hit{} on a hostile only becomes a sustained engagement with the knob on.
# Family-scoped so non-combat stages keep recording engine-off behavior.
STAGE_FAMILY="$(jq -r '.family' <<<"$STAGE_JSON")"
COMBAT_ENGINE=0; [ "$STAGE_FAMILY" = "combat" ] && COMBAT_ENGINE=1

# ---- dry-scaffold: report file, then the feature gate -------------------------
# The report is opened BEFORE any validation that can die, so that every way
# this stage can fail — a malformed milestone spec, a site fill the server
# rejects, a bot that never joins — leaves a machine-readable `fail` behind
# instead of a hole in the sweep. cleanup() finalizes it from DIE_LOG.
DRY_REPORT=""
DRY_FINAL=0
DRY_START=0
W_SITE_REPORT=""
if [ "$DRY_SCAFFOLD" = "1" ]; then
  [ -n "$DRY_DIR" ] || DRY_DIR="${STAGE_DRY_DIR:-$SCRIPT_DIR/results/dry-$(date +%Y%m%d-%H%M%S)}"
  mkdir -p "$DRY_DIR"
  DRY_DIR="$(cd "$DRY_DIR" && pwd)"
  DRY_REPORT="$DRY_DIR/$STAGE_ID.json"
  DIE_LOG="$DRY_DIR/.$STAGE_ID.die"
  DIE_SLUG_FILE="$DRY_DIR/.$STAGE_ID.slug"
  rm -f "$DIE_LOG" "$DIE_SLUG_FILE"
  DRY_START="$(date +%s)"
fi

# One dry-scaffold report, written through a single jq template so the schema
# has exactly one statement in this file. `verdict` is the whole answer:
#   pass  — the world built and no probe read true on it
#   warn  — built, but a NON-completion milestone was already true at t0
#   fail  — the world did not build, or the COMPLETION predicate was already
#           true, or a guard was already over its cap
#   skip  — the stage names a runner feature this runner does not implement
# `reasons` carries kebab-slugs, never prose, so W4 aggregates without reading
# English. The human summary line is printed separately and is never the record.
#
# SCHEMA `dry_scaffold/2`, bumped 2026-08-02. `/1` was written for eight months
# of two different payloads: the report grew `free_at_t0` on every milestone and
# an extra block (`all_variants`, `variants_in_registry`, `dimension`,
# `llm_contacted`) without the string moving, so one schema name covered two
# shapes and an aggregator could not tell them apart (W0_REPORT §10.8). `/2`
# names the shape this function writes TODAY:
#
#   {schema, stage_id, family, registry_version, spec_hash, enabled, site,
#    verdict, reasons[], variants[], wall_s, runner_rev, at}
#   + on a completed sweep: {all_variants, variants_in_registry, dimension,
#                            llm_contacted}
#   + on an abort:          {error}
#   variants[].milestones[] carry `free_at_t0` alongside `true_at_t0`.
#
# The archives are separable WITHOUT the stamp, which is what makes the bump
# safe rather than lossy: a `/1` report whose `variants[].milestones[]` carry
# `free_at_t0` is really this shape (`dry-v21-full`, `dry-v22-full` — 86 files),
# and one whose milestones do not is really the old one (`dry-sweep-full`,
# `dry-v20*`, `dry-locate`, `dry-nether*`, `dry-proof`, `dry-regress` — 67
# files). Re-stamping the first group is a one-liner
# (`jq '.schema="dry_scaffold/2"'` over every report with that key) and is left
# to whoever owns those sweeps; they are gitignored local evidence, and
# annotating a record beats silently rewriting one.
dry_write_report() {  # verdict reasons-json variants-json extra-json
  local verdict="$1" reasons="$2" variants="$3" extra="${4:-{\}}"
  jq -n \
    --arg schema "dry_scaffold/2" \
    --arg stage_id "$STAGE_ID" --arg family "$STAGE_FAMILY" \
    --argjson registry_version "$REGISTRY_VERSION" --arg spec_hash "$SPEC_HASH" \
    --argjson enabled "$STAGE_ENABLED" \
    --arg site "$W_SITE_REPORT" \
    --arg verdict "$verdict" --argjson reasons "$reasons" \
    --argjson variants "$variants" --argjson extra "$extra" \
    --argjson wall_s "$(( $(date +%s) - DRY_START ))" \
    --arg runner_rev "$(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo unknown)" \
    --arg at "$(date -Is)" \
    '{schema: $schema, stage_id: $stage_id, family: $family,
      registry_version: $registry_version, spec_hash: $spec_hash,
      enabled: $enabled, site: $site, verdict: $verdict, reasons: $reasons,
      variants: $variants, wall_s: $wall_s, runner_rev: $runner_rev, at: $at}
     + $extra' \
    > "$DRY_REPORT"
  DRY_FINAL=1
}

# A dry sweep that dies partway still owes W4 a verdict. Anything that reached
# die() left its message in DIE_LOG; anything that died some other way (a kill,
# a bash error under set -e) gets the generic reason. Either way the stage ends
# up in the report as `fail`, never as a hole. Installed as the EXIT trap the
# moment the report exists and replaced by cleanup() later, which calls it.
dry_finalize_on_abort() {
  [ "$DRY_SCAFFOLD" = "1" ] || return 0
  if [ "$DRY_FINAL" = "0" ] && [ -n "$DRY_REPORT" ]; then
    local why="aborted before the probes were read" slug="scaffold-aborted"
    [ -s "${DIE_LOG:-/nonexistent}" ] && why="$(head -c 800 "$DIE_LOG")"
    # A load-time refusal that named its own finding keeps that name. Only the
    # aborts nobody classified fall through to "scaffold-aborted", which is
    # then the honest reading: the world would not build.
    [ -s "${DIE_SLUG_FILE:-/nonexistent}" ] && slug="$(head -1 "$DIE_SLUG_FILE")"
    dry_write_report fail \
      "$(jq -nc --arg s "$slug" '[$s]')" \
      "${DRY_VARIANTS:-[]}" \
      "$(jq -nc --arg e "$why" '{error: $e}')" || true
    printf '[dry] %-28s FAIL  %s  %s\n' "$STAGE_ID" "$slug" "$why"
  fi
  [ -z "${DIE_LOG:-}" ] || rm -f "$DIE_LOG"
  [ -z "${DIE_SLUG_FILE:-}" ] || rm -f "$DIE_SLUG_FILE"
  return 0
}

# `requires.runner` names capabilities; taxonomy.json says which of them this
# runner implements TODAY. A stage authored against `dimension` or `block_at`
# is not broken — it is waiting — and running it would burn a world and then
# die inside the milestone flattening with a message that reads like a
# scaffolding bug. So it SKIPS, loudly and machine-readably. The milestone and
# guard type lists are gated the same way and for the same reason: taxonomy
# keeps the two flags deliberately duplicated (a stage DECLARES a feature and
# its milestones SAY a type), and an author who updates one but not the other
# should still get a skip rather than a crash.
dry_absent_features() {  # -> newline-separated "<name>:<where>" for anything not present
  local tx="$SCRIPT_DIR/taxonomy.json" f p
  [ -f "$tx" ] || { echo "taxonomy.json:missing"; return; }
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    p="$(jq -r --arg f "$f" '.runner_features.entries[$f].present // "unknown"' "$tx")"
    [ "$p" = "true" ] || echo "$f:requires.runner"
  done < <(jq -r '.requires.runner // [] | .[]' <<<"$STAGE_JSON")
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    p="$(jq -r --arg f "$f" '.milestone_types.entries[$f].present // "unknown"' "$tx")"
    [ "$p" = "true" ] || echo "$f:milestone_type"
  done < <(jq -r '[.milestones[].type] | unique | .[]' <<<"$STAGE_JSON")
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    p="$(jq -r --arg f "$f" '.guard_types.entries[$f].present // "unknown"' "$tx")"
    [ "$p" = "true" ] || echo "$f:guard_type"
  done < <(jq -r '[(.guards // [])[] | (.type // "stat")] | unique | .[]' <<<"$STAGE_JSON")
}

if [ "$DRY_SCAFFOLD" = "1" ]; then
  W_SITE_REPORT="$(jq -r '.world.site // ""' <<<"$STAGE_JSON")"
  DRY_VARIANTS='[]'
  trap dry_finalize_on_abort EXIT
  DRY_ABSENT="$(dry_absent_features)"
  if [ -n "$DRY_ABSENT" ]; then
    dry_write_report skip \
      "$(jq -Rn '[inputs | select(length > 0) | "absent-runner-feature:" + (. | split(":")[0])]' <<<"$DRY_ABSENT")" \
      '[]' \
      "$(jq -Rn '{skipped: {reason: "absent_runner_feature",
                  features: [inputs | select(length > 0)
                             | split(":") | {name: .[0], declared_in: .[1]}]}}' <<<"$DRY_ABSENT")"
    printf '[dry] %-28s SKIP  runner feature not implemented: %s (report %s)\n' \
      "$STAGE_ID" "$(cut -d: -f1 <<<"$DRY_ABSENT" | tr '\n' ' ')" "$DRY_REPORT"
    exit 0
  fi
fi

if [ "$STAGE_TICK_BOOST" -gt 1 ]; then
  [ "$STAGE_FAMILY" = "focus" ] \
    || die "STAGE_TICK_BOOST is focus-family only — '$STAGE_FAMILY' stages touch wall-clock subsystems that desync at speed (DOJO_PLAN.md §6)"
  [ "$STAGE_TICK_BOOST" -le 20 ] || die "STAGE_TICK_BOOST $STAGE_TICK_BOOST is past the tested ceiling (20)"
  # The probe is a precondition, not advice: `tick rate` is sent best-effort,
  # so a server generation without it runs a whole "boosted" batch at 20 tps
  # and records it as boosted. probe_tick.sh writes the stamp on ALL PASS;
  # require it fresh and covering the requested boost.
  TICK_STAMP="$SCRIPT_DIR/results/tick_probe_ok.json"
  TICK_STAMP_HINT="run: ./train/stages/probe_tick.sh --rate $(( 20 * STAGE_TICK_BOOST ))"
  [ -f "$TICK_STAMP" ] \
    || die "STAGE_TICK_BOOST=$STAGE_TICK_BOOST but no probe stamp at $TICK_STAMP — $TICK_STAMP_HINT"
  STAMP_EPOCH="$(jq -r '.probed_epoch // 0' "$TICK_STAMP")"
  STAMP_BOOST="$(jq -r '.boost_max // 0' "$TICK_STAMP")"
  [[ "$STAMP_EPOCH" =~ ^[0-9]+$ && "$STAMP_BOOST" =~ ^[0-9]+$ ]] \
    || die "probe stamp $TICK_STAMP is malformed — $TICK_STAMP_HINT"
  [ $(( $(date +%s) - STAMP_EPOCH )) -le 86400 ] \
    || die "probe stamp $TICK_STAMP is older than 24h ($(jq -r '.probed_at // "?"' "$TICK_STAMP")) — $TICK_STAMP_HINT"
  [ "$STAMP_BOOST" -ge "$STAGE_TICK_BOOST" ] \
    || die "probe stamp covers boost x$STAMP_BOOST ($(( STAMP_BOOST * 20 )) tps), requested x$STAGE_TICK_BOOST — $TICK_STAMP_HINT"
fi

# pre_go (default) or after_first_turn — see the summon-site comment in the
# rollout body for why warm-start summoning exists.
ACTORS_WHEN="$(jq -r '.actors_when // "pre_go"' <<<"$STAGE_JSON")"
case "$ACTORS_WHEN" in pre_go|after_first_turn) ;; *) die "unknown actors_when '$ACTORS_WHEN'" ;; esac

W_DIFFICULTY="$(jq -r '.world.difficulty' <<<"$STAGE_JSON")"
W_TIME="$(jq -r '.world.time' <<<"$STAGE_JSON")"
W_WEATHER="$(jq -r '.world.weather' <<<"$STAGE_JSON")"
W_SITE="$(jq -r '.world.site' <<<"$STAGE_JSON")"

# ---- world.dimension (BREADTH_PLAN B2) ---------------------------------------
# Every fact below was MEASURED by train/stages/probe_dimensions.sh on
# 2026-08-02; the verbatim rcon replies are in
# results/dimensions-20260802-091257/replies.tsv and nothing here is inferred.
#
#  1. COLD CHUNKS ARE NOT LOADED. `execute in minecraft:the_nether run setblock
#     200 80 200 …` answers "That position is not loaded" in a nether nobody has
#     visited; the same command after `forceload add` answers "Changed the block
#     at 200, 80, 200". So every dimension scaffold is preceded by a forceload.
#  2. `execute at <player> run fill/setblock` FOLLOWS HIS DIMENSION for free —
#     `execute at ProbeDim run setblock ~ ~4 ~ minecraft:gold_block` landed in
#     the nether and the same coordinate read "That position is not loaded" from
#     the overworld. build_site, summon_actors, the kit scaffold, the companion
#     tp and near_probe (`execute at <companion>`) therefore need NO change.
#  3. `execute positioned … if entity` (in_box, entity_in_box) and `execute if
#     block` (blocks_clear) DO NOT follow. Unprefixed they run in the overworld
#     at nether coordinates and answer "Test failed" / "That position is not
#     loaded". The second one is dangerous rather than merely wrong:
#     blocks_clear counts any non-passing reply as CLEARED, so an unprefixed
#     nether blocks_clear would report every cell broken before Emil swings
#     once. Both carry $DIM_IN below.
#  4. THE NETHER HAS NO CLOCK. `execute in minecraft:the_nether run time set
#     18000` answers "There is no default clock in dimension
#     minecraft:the_nether", while the bare `time query day` this script polls
#     keeps answering the OVERWORLD sun (1063 → 1065 ticks across that
#     rejection). `weather` IS accepted there and applies to the overworld. So
#     neither knob may be set on a non-overworld stage — a silently-ignored
#     world knob is a stage that lies about its own setup, which is exactly what
#     rcon_expect exists to prevent — and a `dawn` milestone outside the
#     overworld is not an error the runner can catch at all (it would measure a
#     sun that dimension does not have), which is why lint_stages.py rejects it.
#  5. STAT PROBES ARE DIMENSION-BLIND: play_time ticked 21 → 182 with the body
#     in the nether, so every `stat` milestone and guard works unchanged.
#  6. A NAIVE TP IS NOT A JOIN POINT. Both probe runs landed in air and then
#     FELL — 2 blocks in one, 14 in the other, arriving at 10/20 hp. See
#     enter_dimension() for the purge-floor-carve-tp that held 20/20 hp for 15s.
#
# The disk half needs nothing: Paper 26.2 keeps all three dimensions inside
# world/dimensions/minecraft/, with no sibling world_nether/world_the_end, so
# prepare_server's existing `mv $data/world` teardown takes the nether with it
# (a gold-block marker at 200/80/200 read "Test passed" before the reset and
# "Test failed" after it, at the same seed).
W_DIMENSION="$(jq -r '.world.dimension // "overworld"' <<<"$STAGE_JSON")"
case "$W_DIMENSION" in
  overworld|the_nether) ;;
  the_end)
    # Not a refusal on the mechanism: probe_dimensions.sh took the body to the
    # end and held it (floor+carve+tp, 19 hp for 15s, and the in_box probe read
    # him there). What is missing is a SITE. The end's hazard is the void rather
    # than lava, the central island carries the dragon and its crystals, and a
    # platform hung in the void is a different world again — that geometry needs
    # its own design pass and its own dry sweep, not a copy of nether:waste with
    # end_stone in it.
    die "$STAGE_ID: world.dimension 'the_end' — the join mechanism is proven (probe_dimensions.sh) but no end:* site builder exists yet, so a stage there would have nowhere to stand. Author the site first." ;;
  *) die "$STAGE_ID: unknown world.dimension '$W_DIMENSION' (knows: overworld, the_nether)" ;;
esac

# The `in <dim>` prefix every ABSOLUTE-COORDINATE probe carries (fact 3). It
# stays EMPTY in the overworld on purpose: the rcon console already executes
# there, so the 37 stages that predate this build byte-identical commands and
# their proven behavior cannot move underneath them.
DIM_IN=""
[ "$W_DIMENSION" = "overworld" ] || DIM_IN="in minecraft:$W_DIMENSION "

# A site and a dimension that disagree build a world nobody asked for, silently:
# build_site anchors every fill on `execute at <player>` (fact 2), so a
# `nether:*` site named by an overworld stage fills netherrack around his
# overworld body, and an overworld site named by a nether stage fills grass and
# water into a dimension that has neither.
case "$W_SITE" in
  nether:*)
    [ "$W_DIMENSION" = "the_nether" ] \
      || die "$STAGE_ID: site '$W_SITE' is a nether site but world.dimension is '$W_DIMENSION'" ;;
  locate:*)
    # Not "that site fills the wrong blocks" — locate:* fills almost nothing.
    # Its HEIGHT MODEL is what is overworld-only: the join y comes from a
    # surface scan, and the nether's scan finds the bedrock roof over a lava sea
    # while the end's floor is the void. Blocker B7.
    [ "$W_DIMENSION" = "overworld" ] \
      || die "$STAGE_ID: site '$W_SITE' derives its join height from a surface scan, which only the overworld has — world.dimension is '$W_DIMENSION' (blocker B7)" ;;
  *)
    [ "$W_DIMENSION" = "overworld" ] \
      || die "$STAGE_ID: world.dimension '$W_DIMENSION' with site '$W_SITE' — that site builds overworld geometry; name a site of that dimension" ;;
esac

# Fact 4, enforced at LOAD time rather than skipped at run time. Skipping the
# command quietly would leave a stage whose registry says `"time": 1000` and
# whose world never heard it.
if [ "$W_DIMENSION" != "overworld" ]; then
  [ "$(jq '.world | has("time")' <<<"$STAGE_JSON")" = "false" ] \
    || die "$STAGE_ID: world.time is set but world.dimension is '$W_DIMENSION' — 'time set' answers 'There is no default clock in dimension minecraft:$W_DIMENSION' there, so the knob would be a lie in the registry. Drop it."
  [ "$(jq '.world | has("weather")' <<<"$STAGE_JSON")" = "false" ] \
    || die "$STAGE_ID: world.weather is set but world.dimension is '$W_DIMENSION' — weather is accepted there and applied to the OVERWORLD sky this stage cannot see. Drop it."
fi

TIMEOUT_S="$(jq -r '.budgets.timeout_s' <<<"$STAGE_JSON")"
MAX_TURNS="$(jq -r '.budgets.max_turns' <<<"$STAGE_JSON")"
PAR_TURNS="$(jq -c '.budgets.par_turns // null' <<<"$STAGE_JSON")"

# Seeds: "random" mints one emil-stage-* seed per rollout; a list round-robins.
# The namespace is enforced — a bench seed in this file is content sharing
# with the measuring stick (P4), and that is a config error, not a choice.
# The pid and tag ride in the stamp so two invocations minting seeds for the
# same stage in the same second still mint DISTINCT seeds (P6: a duplicated
# seed is a duplicated world layout) — the pid covers the untagged manual
# case the tag cannot.
RUN_STAMP="$(date +%s)-p$$${RUN_TAG:+-$RUN_TAG}"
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

# Seed ladder (DOJO_PLAN.md §5): seeds[] round-robins by rollout like kit
# variants. A level-0 entry carries no plan; any other level's `plan` text is
# written as a legacy PLAIN-TEXT plan file into the rollout's fresh diary
# before launch — load_plan takes raw text verbatim and stamps
# from_previous_session on every disk load, so the seed renders as HIS OWN
# standing plan from before this session, at unknown age (set_at_epoch 0),
# with no fabricated provenance. Preflight: a seed states a conclusion in his
# voice — never call syntax, never runner vocabulary. The seed text is inside
# the stage object, so spec_hash already covers it.
N_SEEDS="$(jq '.seeds // [] | length' <<<"$STAGE_JSON")"
if [ "$N_SEEDS" -gt 0 ]; then
  while IFS= read -r s_line; do
    [ -n "$s_line" ] || continue
    if grep -qE '`|[a-z_]+\{' <<<"$s_line"; then
      die "$STAGE_ID: seed plan line looks like call syntax (backtick or 'name{'): $s_line"
    fi
    s_lower="$(tr '[:upper:]' '[:lower:]' <<<"$s_line")"
    for w in stage rollout drill bench registry scaffold; do
      grep -qw "$w" <<<"$s_lower" \
        && die "$STAGE_ID: seed plan speaks runner vocabulary ('$w'): $s_line"
    done
  done < <(jq -r '.seeds[].plan // empty' <<<"$STAGE_JSON")
fi
seed_json_for() {
  local n="$1"
  if [ "$N_SEEDS" -eq 0 ]; then
    echo '{"level": 0}'
  else
    jq -c --argjson i "$(( (n - 1) % N_SEEDS ))" '.seeds[$i]' <<<"$STAGE_JSON"
  fi
}

# ---- milestones + guards, flattened once -------------------------------------
# criteria_set references resolve HERE, from this file's own sets — never from
# the bench file. An unresolved reference flattens to an empty spec, which is
# a registry bug and dies now rather than polling zeros for a whole rollout.
SETS="$(jq -c '.criteria_sets // {}' "$REGISTRY")"

M_ID=(); M_TYPE=(); M_TARGET=(); M_SPEC=(); M_EXTRA=(); M_DESC=()
COMPLETION_IDX=-1
HAS_IN_BOX=0
HAS_ENTITY_BOX=0
HAS_HOLD_BOX=0
while IFS=$'\t' read -r m_idx m_id m_type m_target m_completion m_spec m_extra m_desc; do
  # "-" is the placeholder for "no criteria" (dawn milestones): tab is IFS
  # whitespace, so a genuinely EMPTY middle field would collapse and shift
  # every field after it — verified, not theory.
  [ "$m_spec" = "-" ] && m_spec=""
  # The extra column is per-type payload: criteria_by_rollout variants on
  # stat (PER-ROLLOUT-PRED), the condition on entity_in_box_conditioned
  # (H-A), the nbt clause on entity_in_box_nbt (H-B). "-" = none, same
  # tab-IFS reasoning as m_spec.
  [ "$m_extra" = "-" ] && m_extra=""
  case "$m_type" in
    stat)
      if [ -n "$m_extra" ]; then
        # PER-ROLLOUT-PRED: criteria variants selected per rollout by the
        # SAME (n-1) % k index that picks the chat line-set, so the voiced
        # ask and the measured check cannot desync. Resolved at rollout
        # setup, before this rollout's objectives are created.
        n_mvar="$(awk -F'|' '{print NF}' <<<"$m_extra")"
        [ "$n_mvar" -ge 2 ] \
          || die "$STAGE_ID: milestone '$m_id' has criteria_by_rollout with $n_mvar variant(s) — one variant is a plain criteria list, two is the floor"
        if [ "$(jq 'has("chat_script")' <<<"$STAGE_JSON")" = "true" ]; then
          n_sets="$(jq '.chat_script.lines | length' <<<"$STAGE_JSON")"
          [ "$n_sets" = "$n_mvar" ] \
            || die "$STAGE_ID: milestone '$m_id' has $n_mvar criteria variants but chat_script has $n_sets line-sets — both rotate by (n-1) %% k and must be the same k or the ask and the check desync"
        fi
      else
        [ -n "$m_spec" ] || die "$STAGE_ID: milestone '$m_id' has no criteria (bad criteria_set reference?)"
      fi ;;
    dawn) ;;  # runner-probed: whole world-days elapsed since go (`time query day`)
    chat_reply)
      # runner-probed off the episode log (the count_turns channel): chat-tool
      # results that answered a waiting message by id ("answered cN"). Needs a
      # scripted line for there to be a message to answer.
      [ "$(jq 'has("chat_script")' <<<"$STAGE_JSON")" = "true" ] \
        || die "$STAGE_ID: milestone '$m_id' is type chat_reply but the stage has no chat_script" ;;
    near)
      # runner-probed: cumulative 5s polls with Emil within `radius` blocks of
      # the stage companion. Needs a companion to be within range OF.
      [[ "$m_spec" =~ ^[0-9]+$ ]] || die "$STAGE_ID: milestone '$m_id' (near) has no integer radius"
      [ "$(jq 'has("companion")' <<<"$STAGE_JSON")" = "true" ] \
        || die "$STAGE_ID: milestone '$m_id' is type near but the stage has no companion block" ;;
    in_box)
      # runner-probed: Emil inside a box anchored at the JOIN POINT — the
      # position every site fill was executed at, so a box stated in the
      # site's own frame is world truth (`execute positioned ... if entity
      # @a[name=...,dx=,dy=,dz=]`, the near_probe pattern). Spec is
      # box: [ox,oy,oz,dx,dy,dz] — world-axis offsets + extents. Stateless
      # probe, latched by the poll loop like every milestone.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5}$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (in_box) needs box: [ox,oy,oz,dx,dy,dz]"
      HAS_IN_BOX=1 ;;
    entity_in_box)
      # runner-probed: the same join-anchored box, counting LIVESTOCK instead
      # of Emil, and counting CONSECUTIVE polls rather than latching on one.
      # Both halves matter. Counting entities (`execute store result … if
      # entity` yields the number matched) is how "two cows are in the pen"
      # becomes world truth; requiring the box to hold poll after poll is what
      # stops a cow chased through the gap from completing a husbandry drill.
      # Spec: ox,oy,oz,dx,dy,dz,<entity>,<need>.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5},[a-z_]+,[0-9]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (entity_in_box) needs box: [ox,oy,oz,dx,dy,dz] plus entity + need"
      # `need` >= 1, refused HERE as well as in lint_stages.py, on purpose. The
      # poll loop tests `box_now -ge $box_need`, so need:0 is TRUE ON EVERY
      # POLL — the milestone then completes after `target` polls of an empty
      # box and an empty trajectory, which is the exact defect --dry-scaffold
      # exists to catch and the one shape its world read cannot see (0 entities
      # >= 0 need is satisfied by the untouched world by construction). The
      # linter refuses it too; this second refusal is the one that survives
      # `STAGE_REGISTRY=... run_stages.sh`, which never consults the linter.
      m_need="${m_spec##*,}"
      [ "$m_need" -ge 1 ] \
        || die_slug "$([ "$m_completion" = "true" ] && echo completion || echo milestone)-true-at-t0:$m_id@load" \
             "$STAGE_ID: milestone '$m_id' (entity_in_box) has need $m_need — the poll tests 'count >= need', so need 0 holds on every poll of an EMPTY box and the milestone completes on the empty trajectory. State how many animals the pen must hold (>= 1)."
      HAS_IN_BOX=1; HAS_ENTITY_BOX=1 ;;
    blocks_clear)
      # runner-probed: how many of these join-anchored cells no longer hold a
      # block of `tag`. This is the "is the thing GONE" predicate — a stat
      # counter says how much he broke, and a half-felled tree breaks plenty.
      # The cells are named because the stage scaffolded whatever stands in
      # them, so the check is world truth about the exact object the drill put
      # there. `execute if block <pos> #tag` is the vanilla tag test, so one
      # spec covers every wood species at once.
      [[ "$m_spec" =~ ^[a-z_:#]+\|-?[0-9]+,-?[0-9]+,-?[0-9]+(;-?[0-9]+,-?[0-9]+,-?[0-9]+)*$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (blocks_clear) needs tag + cells: [[x,y,z], …]"
      HAS_IN_BOX=1 ;;
    block_at)
      # runner-probed: how many named join-anchored cells DO hold the block or
      # tag they name. The missing sibling of blocks_clear — that one asks "is
      # it GONE", this one asks "is it THERE" — and the predicate behind "the
      # portal frame is complete", "the bed is placed", "the door is hung".
      # One milestone carries the whole frame: the spec is a list of
      # (position, block-or-tag) pairs and `target` is how many of them must
      # match, so ten obsidian cells are one completion and not ten stages.
      #
      # POLARITY, and it is the whole reason this type is safe where its
      # sibling is delicate: blocks_clear counts every NON-passing reply as
      # cleared, so a reply it did not anticipate ("That position is not
      # loaded") reads as progress. block_at counts ONLY "Test passed" as
      # present, so every surprise reply reads as not-yet — the direction that
      # can under-report a real completion but can never mint a false one.
      # Spec: x,y,z,<block|#tag>;x,y,z,<block|#tag>;…
      [[ "$m_spec" =~ ^-?[0-9]+,-?[0-9]+,-?[0-9]+,[a-z_:#/]+(;-?[0-9]+,-?[0-9]+,-?[0-9]+,[a-z_:#/]+)*$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (block_at) needs cells: [[x,y,z], …] with a per-cell block or a stage-level \`block\`, each a plain name or #tag (no [block=states] — the state syntax uses the commas this spec is flattened with)"
      # One rcon per cell, MEASURED at 48 ms each on this box
      # (results/probes2-*: 1/8/16/27/64 cells at 59/368/786/1322/3079 ms, and
      # rcon-cli concatenates multiple arguments into ONE command string, so
      # there is no batching to be had). 32 cells is ~1.5 s of a 5 s poll —
      # already the most expensive probe in the loop, and the cap is here so a
      # stage cannot silently stretch the poll period every other milestone's
      # timing is measured against.
      m_cells="$(awk -F';' '{print NF}' <<<"$m_spec")"
      [ "$m_cells" -le 32 ] \
        || die "$STAGE_ID: milestone '$m_id' (block_at) names $m_cells cells; the cap is 32 (one rcon per cell, 48 ms each measured — 32 cells is ~1.5 s of a 5 s poll)"
      HAS_IN_BOX=1 ;;
    block_count)
      # runner-probed: how many blocks inside a join-anchored box match a block
      # or tag. "Ten obsidian stand in the frame", "the corridor is lit".
      # Spec: ox,oy,oz,dx,dy,dz,<block|#tag> — the box is dx*dy*dz CELLS from
      # the origin, i.e. spans and not selector extents (in_box's last three
      # mean something else; these are counts, and each must be >= 1).
      #
      # THE MECHANISM IS A SCAN, and `fill … replace` counting was measured and
      # REFUSED. BREADTH_PLAN §2 sketches `execute store result … run fill …
      # replace`, but a self-fill answers "No blocks were filled" (measured,
      # results/probes-*: Level.setBlock returns false for an identical state
      # and FillCommand counts only placed blocks), so the only version that
      # counts is one that writes a DIFFERENT block — a probe that edits the
      # world it is measuring, and FillCommand runs Clearable.tryClear on every
      # block entity in the box before it even tries. A predicate may not
      # rearrange the drill.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5},[a-z_:#/]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (block_count) needs box: [ox,oy,oz,dx,dy,dz] plus a \`block\` (plain name or #tag)"
      IFS=',' read -r _ _ _ m_dx m_dy m_dz _ <<<"$m_spec"
      { [ "$m_dx" -ge 1 ] && [ "$m_dy" -ge 1 ] && [ "$m_dz" -ge 1 ]; } \
        || die "$STAGE_ID: milestone '$m_id' (block_count) box spans are [$m_dx,$m_dy,$m_dz]; each is a CELL COUNT and must be at least 1"
      [ $(( m_dx * m_dy * m_dz )) -le 64 ] \
        || die "$STAGE_ID: milestone '$m_id' (block_count) box is $(( m_dx * m_dy * m_dz )) cells; the cap is 64 (one rcon per cell, 48 ms each measured — 64 cells is ~3.1 s, most of a 5 s poll). Name a smaller box."
      HAS_IN_BOX=1 ;;
    dimension_is)
      # runner-probed: the body is standing in a named dimension. The only
      # honest completion for a portal drill — building the frame is not going
      # through it — and, with entity_absent, the reason a stage never has to
      # fall back on "survive N polls": both are terminal statements about the
      # world, so the drill ends when the world says so instead of when a
      # counter runs out.
      #
      # The FORM is the one probe_dimensions.sh measured, and the two obvious
      # alternatives are both traps it caught: `@a[dimension=…]` does not exist
      # on this generation ("Unknown option 'dimension'"), and `execute in <dim>
      # if entity @a[name=…]` passes in BOTH dimensions because an unpositioned
      # selector is not dimension-scoped. What works is the NBT read, one rcon
      # and no coordinates: `data get entity <p> Dimension` answers
      # `<p> has the following entity data: "minecraft:the_nether"`.
      #
      # Written as a regex and not as a nested `case`: this arm lives inside
      # the milestone-type case block, and test_dry_scaffold_contract learns
      # which types the runner accepts by reading that block up to where it
      # closes. A nested case would close it early and the contract test would
      # silently start checking three dimension names instead of twelve
      # milestone types. (Which is also why this comment does not spell the
      # closing keyword out — the scanner matches the bare word anywhere.)
      [[ "$m_spec" =~ ^(overworld|the_nether|the_end)$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (dimension_is) names dimension '$m_spec' (knows: overworld, the_nether, the_end)"
      # the_end is legal as a DESTINATION even though world.dimension refuses
      # it (B6): the probe reads where the body is, and walking into a
      # dimension the runner cannot build a site in is exactly the drill.
      # The one t0 check this runner can make WITHOUT building a world, and so
      # the one that must not be filed as a build failure: `world.dimension`
      # and the milestone's dimension are both in the registry, and if they
      # match the predicate reads true on the untouched world. Same finding the
      # variant probes report, arrived at earlier — same slug.
      [ "$m_spec" != "$W_DIMENSION" ] \
        || die_slug "$([ "$m_completion" = "true" ] && echo completion || echo milestone)-true-at-t0:$m_id@load" \
             "$STAGE_ID: milestone '$m_id' (dimension_is) names '$m_spec', which is where the stage STARTS (world.dimension) — the predicate is true before he acts"
      ;;
    entity_absent)
      # runner-probed: ZERO entities of a kind inside a join-anchored box, over
      # CONSECUTIVE polls. Both halves matter, for entity_in_box's reason
      # mirrored: one poll that happens to see an empty box is a mob standing
      # behind a corner of it, not a cleared room. `target` is the number of
      # consecutive zero polls.
      #
      # This is the type that retires "survive N ticks" as a combat outcome. A
      # play_time counter says he was alive; this says the room is empty, which
      # is the thing the drill was about.
      #
      # Spec: ox,oy,oz,dx,dy,dz,<entity> — the same join-anchored box as
      # entity_in_box, with the need fixed at 0 by the type's own meaning.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5},[a-z_]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (entity_absent) needs box: [ox,oy,oz,dx,dy,dz] plus entity"
      HAS_IN_BOX=1; HAS_ENTITY_BOX=1 ;;
    advancement)
      # runner-probed: the game's own world truth. `execute if entity
      # @a[name=<p>,advancements={<id>=true}]` — one rcon, nothing of ours in
      # the loop, and unfakeable in a way none of our scoreboard criteria are:
      # the dragon kill, entering the end, netherite.
      #
      # `advancement query` DOES NOT EXIST (measured: "Incorrect argument for
      # command"). Vanilla has grant and revoke only, and both MUTATE, so the
      # selector option above is the only read there is.
      #
      # THE BLIND SPOT, stated because nothing downstream can catch it: an
      # advancement id the server does not know answers "Test failed" rather
      # than an error (measured), and there is no rcon that validates an id
      # without a player online and without granting it. A typo is therefore a
      # milestone that can NEVER fire — the safe direction (it can never mint a
      # false completion) but invisible to --dry-scaffold, whose whole question
      # is whether a predicate reads false at t0. lint_stages.py checks the
      # shape and the root tab; past that it is on the author.
      [[ "$m_spec" =~ ^[a-z_]+:[a-z_0-9]+(/[a-z_0-9]+)+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (advancement) needs a namespaced id like minecraft:end/kill_dragon, got '$m_spec'"
      [ "$m_target" = "1" ] \
        || die "$STAGE_ID: milestone '$m_id' (advancement) has target $m_target — the probe answers 0 or 1, so the only meaningful target is 1"
      ;;
    in_box_hold)
      # runner-probed: in_box with the consecutive-poll hold its two box
      # neighbours already carry (entity_in_box's BOX_HOLD, entity_absent's
      # ABSENT_HOLD). `target` is consecutive polls with Emil inside the
      # join-anchored box; any poll outside resets the run to zero, so a
      # one-placement hop through the box can never latch a "stood out of
      # reach" (IN-BOX-HOLD, taxonomy v9's minted gap). Spec: box
      # [ox,oy,oz,dx,dy,dz], in_box's own shape.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5}$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (in_box_hold) needs box: [ox,oy,oz,dx,dy,dz]"
      HAS_IN_BOX=1; HAS_HOLD_BOX=1 ;;
    entity_in_box_conditioned)
      # runner-probed: entity_in_box where a poll counts ONLY while a per-poll
      # side condition also holds, and a poll failing the condition RESETS the
      # run exactly as an entity stepping out does (H-A). Two condition kinds
      # and deliberately no radius kind (the radius shape was refuted by the
      # herd ladder's link critic): player_absent — Emil is NOT inside a
      # join-anchored box (refuses stand-in-the-pen-and-dwell); blocks_intact
      # — every named cell still holds its block/tag (refuses mining a
      # hand-hold; only "Test passed" reads as intact, so a surprise reply
      # resets the hold rather than feeding it, block_at's polarity).
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5},[a-z_]+,[0-9]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (entity_in_box_conditioned) needs box: [ox,oy,oz,dx,dy,dz] plus entity + need"
      m_need="${m_spec##*,}"
      [ "$m_need" -ge 1 ] \
        || die_slug "$([ "$m_completion" = "true" ] && echo completion || echo milestone)-true-at-t0:$m_id@load" \
             "$STAGE_ID: milestone '$m_id' (entity_in_box_conditioned) has need $m_need — need 0 holds on every poll of an EMPTY box (entity_in_box's own refusal, same seam)"
      if [[ ! "$m_extra" =~ ^player_absent~-?[0-9]+(,-?[0-9]+){5}$ ]] \
        && [[ ! "$m_extra" =~ ^blocks_intact~[a-z_:#/]+~-?[0-9]+,-?[0-9]+,-?[0-9]+(;-?[0-9]+,-?[0-9]+,-?[0-9]+)*$ ]]; then
        die "$STAGE_ID: milestone '$m_id' (entity_in_box_conditioned) needs condition {kind: player_absent, box: [..6..]} or {kind: blocks_intact, block, cells: [[x,y,z], ...]} — got '$m_extra'"
      fi
      HAS_IN_BOX=1; HAS_ENTITY_BOX=1 ;;
    entity_in_box_nbt)
      # runner-probed: entity_in_box with an nbt={...} clause appended to the
      # box selector, so the count is of DISTINCT LIVING entities carrying a
      # state flag rather than of a bare kind (H-B — herd_shear_t0's "three
      # sheep still standing, all shorn"). Same box + entity + need shape and
      # the same consecutive-poll hold as entity_in_box.
      [[ "$m_spec" =~ ^-?[0-9]+(,-?[0-9]+){5},[a-z_]+,[0-9]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (entity_in_box_nbt) needs box: [ox,oy,oz,dx,dy,dz] plus entity + need"
      m_need="${m_spec##*,}"
      [ "$m_need" -ge 1 ] \
        || die_slug "$([ "$m_completion" = "true" ] && echo completion || echo milestone)-true-at-t0:$m_id@load" \
             "$STAGE_ID: milestone '$m_id' (entity_in_box_nbt) has need $m_need — need 0 holds on every poll of an EMPTY box (entity_in_box's own refusal, same seam)"
      [[ "$m_extra" =~ ^\{.*\}$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (entity_in_box_nbt) needs nbt: \"{...}\" — got '$m_extra'"
      HAS_IN_BOX=1; HAS_ENTITY_BOX=1 ;;
    inventory_has)
      # runner-probed possession count (POSSESS/H-C): vanilla `clear <p>
      # <item> 0` REMOVES NOTHING and answers "Found N item(s)" — one rcon,
      # no component read, the exact mechanism probe_interact_wire.sh already
      # uses to count the milk bucket. Spec is the bare item id; `target` is
      # how many he must be carrying.
      [[ "$m_spec" =~ ^[a-z_0-9]+$ ]] \
        || die "$STAGE_ID: milestone '$m_id' (inventory_has) needs item: a bare minecraft id like milk_bucket"
      ;;
    *) die "$STAGE_ID: milestone '$m_id' has unknown type '$m_type'" ;;
  esac
  M_ID+=("$m_id"); M_TYPE+=("$m_type"); M_TARGET+=("$m_target")
  M_SPEC+=("$m_spec"); M_EXTRA+=("$m_extra"); M_DESC+=("$m_desc")
  [ "$m_completion" = "true" ] && COMPLETION_IDX="$m_idx"
done < <(jq -r --argjson sets "$SETS" '
    .milestones | to_entries[] | .key as $i | .value as $m |
    [ $i, $m.id, $m.type, ($m.target // 1), ($m.completion // false),
      (if $m.type == "stat"
       then (((($m.criteria // [])
               + (if $m.criteria_set then ($sets[$m.criteria_set] // []) else [] end))
              | join(",")) | if . == "" then "-" else . end)
       elif $m.type == "near" then (($m.radius // 6) | tostring)
       elif $m.type == "in_box" or $m.type == "in_box_hold"
       then ((($m.box // []) | map(tostring) | join(",")) | if . == "" then "-" else . end)
       elif $m.type == "entity_in_box" or $m.type == "entity_in_box_conditioned"
            or $m.type == "entity_in_box_nbt"
       then (((($m.box // []) | map(tostring)) + [($m.entity // "")] + [(($m.need // 1) | tostring)] | join(","))
             | if . == "" then "-" else . end)
       elif $m.type == "blocks_clear"
       then (($m.tag // "#minecraft:logs") + "|"
             + (($m.cells // []) | map(map(tostring) | join(",")) | join(";")))
       elif $m.type == "block_at"
       # Each cell resolves to its own (x,y,z,block) 4-tuple HERE, so the
       # runner never has to carry a default around: a cell may state its
       # fourth element or inherit the milestone-level `block`. An empty cell
       # list collapses to "" and comes back as the "-" placeholder, which the
       # shape regex then refuses by name — the same way in_box does. (No
       # apostrophes in here: this comment lives inside a single-quoted jq
       # program, and one would end it mid-expression.)
       then ((($m.cells // []) | map(
                ((.[0:3] | map(tostring) | join(","))
                 + "," + ((.[3] // $m.block // "") | tostring))) | join(";"))
             | if . == "" then "-" else . end)
       elif $m.type == "block_count"
       then (((($m.box // []) | map(tostring)) + [($m.block // "")] | join(","))
             | if . == "" then "-" else . end)
       # dimension_is and advancement flatten to a BARE string, so they are the
       # two most exposed to the tab-IFS hazard the read loop warns about: a
       # missing key would render an EMPTY middle field, tab is IFS whitespace,
       # and every field after it would shift by one. Both go through the "-"
       # placeholder for that reason and not for tidiness.
       elif $m.type == "dimension_is"
       then (($m.dimension // "") | if . == "" then "-" else . end)
       elif $m.type == "entity_absent"
       then (((($m.box // []) | map(tostring)) + [($m.entity // "")] | join(","))
             | if . == "" then "-" else . end)
       elif $m.type == "advancement"
       then (($m.advancement // "") | if . == "" then "-" else . end)
       elif $m.type == "inventory_has"
       then (($m.item // "") | if . == "" then "-" else . end)
       else "-" end),
      # Per-type extra payload (the M_EXTRA column — "-" = none): stat may
      # carry criteria_by_rollout variants (PER-ROLLOUT-PRED, pipe-joined),
      # entity_in_box_conditioned its condition (H-A, tilde-joined),
      # entity_in_box_nbt its selector clause (H-B, verbatim).
      ((if ($m.criteria_by_rollout // null) != null and $m.type == "stat"
        then ($m.criteria_by_rollout | map(join(",")) | join("|"))
        elif $m.type == "entity_in_box_conditioned"
        then (($m.condition // {}) |
              if .kind == "player_absent"
              then ("player_absent~" + ((.box // []) | map(tostring) | join(",")))
              elif .kind == "blocks_intact"
              then ("blocks_intact~" + (.block // "") + "~"
                    + ((.cells // []) | map(map(tostring) | join(",")) | join(";")))
              else "" end)
        elif $m.type == "entity_in_box_nbt" then ($m.nbt // "")
        else "" end) | if . == "" then "-" else . end),
      ($m.desc // "") ] | @tsv' <<<"$STAGE_JSON")
N_MS="${#M_ID[@]}"
[ "$N_MS" -gt 0 ] || die "$STAGE_ID: stage has no milestones"
[ "$COMPLETION_IDX" -ge 0 ] || die "$STAGE_ID: no milestone marked \"completion\": true"

G_ID=(); G_TYPE=(); G_SPEC=(); G_MAX=(); G_MIN=()
while IFS=$'\t' read -r g_id g_type g_spec g_max g_min g_hasmax; do
  case "$g_type" in
    stat)
      [ "$g_spec" != "-" ] || die "$STAGE_ID: guard '$g_id' has no criteria (bad criteria_set reference?)" ;;
    stall)
      # runner-probed: CONSECUTIVE 5s polls with Emil's Pos unchanged. The
      # spec is an exemption radius: standing still within that many blocks
      # of the companion doesn't count (waiting next to the person you
      # followed is arrival, not a stall). 0 = no exemption.
      [[ "$g_spec" =~ ^[0-9]+$ ]] || die "$STAGE_ID: guard '$g_id' (stall) has no integer near_exempt radius" ;;
    item_lost)
      # A FLOOR on a picked_up/used PAIR, derived from one item name so the
      # two criteria can never drift apart: the guard reads
      #   minecraft.picked_up:minecraft.<item> + minecraft.used:minecraft.<item>
      # and disqualifies a trajectory where that sum never reached `min`. The
      # case it exists for is "he did not lose the water bucket in the lava":
      # if the bucket went into the lava, neither counter ever moved.
      #
      # WHY THE PAIR AND NOT JUST picked_up. An item consumed ON PURPOSE is
      # the point of the marquee portal-cast drill — a water bucket is emptied
      # to place the water, and a guard meant to catch LOSING it must not trip
      # on USING it. `used` is what makes the deliberate consumption legible;
      # `picked_up` is what makes the recovery legible. Either satisfies the
      # floor, which is exactly the disjunction "it did not just vanish".
      #
      # WHAT IT CANNOT SEE, so nobody trusts it further than this:
      #   * WHICH loss happened. Dropped in lava, left in a chest, despawned
      #     on the floor, or never carried at all are one reading: the
      #     counters simply never moved. It reports that the trajectory has no
      #     evidence of the item, not that the item was destroyed.
      #   * A loss AFTER the floor is met. Scoreboard criteria only grow, so a
      #     bucket emptied at the lava (used +1) and then dropped in it still
      #     clears min 1. The guard is a statement about the whole rollout, not
      #     about the end state — an inventory predicate would be the latter,
      #     and the runner has none.
      #   * WHICH item. A second bucket picked up somewhere else counts the
      #     same as the kit one; the criteria name a type, not an instance.
      #   * A death. Dropping everything on death moves no counter either, but
      #     that is the death guard's job and every stage carries one.
      # Like every floor it is judged ONLY at the end of the rollout, for the
      # reason stated below: an unfinished run is not a failed one.
      [[ "$g_spec" =~ ^minecraft\.picked_up:minecraft\.[a-z_]+,minecraft\.used:minecraft\.[a-z_]+$ ]] \
        || die "$STAGE_ID: guard '$g_id' (item_lost) needs \`item\`, a bare item name like water_bucket"
      [ "$g_min" -ge 1 ] 2>/dev/null \
        || die "$STAGE_ID: guard '$g_id' (item_lost) has min '$g_min' — a floor of 0 can never disqualify anything, and item_lost has no other mode"
      [ "$g_hasmax" != "true" ] \
        || die "$STAGE_ID: guard '$g_id' (item_lost) states a \`max\` — it is a floor guard only, and a cap on 'picked up or used' would disqualify the trajectory for succeeding" ;;
    *) die "$STAGE_ID: guard '$g_id' has unknown type '$g_type'" ;;
  esac
  [[ "$g_max" =~ ^[0-9]+$ ]] || die "$STAGE_ID: guard '$g_id' max is '$g_max', not a non-negative integer"
  # A FLOOR guard (`min`) is the mirror disqualifier: not "he did too much of
  # this" but "the trajectory never did the thing that makes it worth
  # imitating" — walking back out of the mine empty-handed, killing the herd
  # the drill asked him to breed. Floors are counters that only grow, so they
  # can only be judged when the rollout ENDS; the poll loop never trips them
  # (an unfinished run is not a failed one — "interrupted ≠ failed").
  [[ "$g_min" =~ ^[0-9]+$ ]] || die "$STAGE_ID: guard '$g_id' min is '$g_min', not a non-negative integer"
  case "$g_type" in
    stat|item_lost) ;;
    *) [ "$g_min" = "0" ] \
         || die "$STAGE_ID: guard '$g_id' is type '$g_type' — only stat and item_lost guards can carry a min" ;;
  esac
  G_ID+=("$g_id"); G_TYPE+=("$g_type"); G_SPEC+=("$g_spec"); G_MAX+=("$g_max"); G_MIN+=("$g_min")
done < <(jq -r --argjson sets "$SETS" '
    (.guards // [])[] |
    [ .id, (.type // "stat"),
      (if (.type // "stat") == "stall" then ((.near_exempt // 0) | tostring)
       # item_lost DERIVES its criteria pair from one item name, so the two
       # halves cannot drift and neither can be typed wrong on its own. It
       # flattens into the same comma-joined criteria field every stat guard
       # uses, which is what lets guard_value and the objective creation stay
       # one code path.
       elif (.type // "stat") == "item_lost"
       then ((.item // "") | if . == "" then "-"
             else "minecraft.picked_up:minecraft." + . + ",minecraft.used:minecraft." + . end)
       else ((((.criteria // [])
         + (if .criteria_set then ($sets[.criteria_set] // []) else [] end))
        | join(",")) | if . == "" then "-" else . end) end),
      (.max // 2147483647), (.min // 0),
      # A sixth field, always "true"/"false" and therefore never empty: the
      # tab-IFS collapse hazard is why it is a rendered boolean and not an
      # optional value. item_lost needs to tell "max absent" from "max at the
      # default 2147483647", and nothing else can.
      (has("max") | tostring) ] | @tsv' <<<"$STAGE_JSON")
N_G="${#G_ID[@]}"

# ---- companion + injected chat ----------------------------------------------
# `companion` = a scripted second player (gen_companion.py + eval/mock_llm.py
# + a second emil-bot process). `chat_script` = pure speech with no body:
# tellraw arrives at the bot as a genuine `<name> message` chat line
# (tools/dash/chatctl.py proved the path live). Both are stage content —
# names, phrasing, placement all live in the registry (P6/P7).
HAS_COMPANION="$(jq 'has("companion")' <<<"$STAGE_JSON")"
COMP_PLACE_DIST=0; COMP_PLACE_DX=""; COMP_PLACE_DZ=""
if [ "$HAS_COMPANION" = "true" ]; then
  COMP_PLACE_DIST="$(jq -r '.companion.place_distance // 10' <<<"$STAGE_JSON")"
  # Companion minimum is 10, not the actors' 12: the honest-perception rule
  # exists to keep a summoned THREAT out of jump-scare range, and a player
  # standing 10 blocks off is ordinary server life — while the arena:flat
  # platform ends at ±12, so 14 was teleporting the companion 2+ blocks past
  # the prepared ground onto natural terrain (suffocation/fall risk).
  [ "$COMP_PLACE_DIST" -ge 10 ] \
    || die "$STAGE_ID: companion place_distance $COMP_PLACE_DIST is under the 10-block minimum (arm's-reach opener)"
  [ "$COMP_PLACE_DIST" -le 12 ] \
    || die "$STAGE_ID: companion place_distance $COMP_PLACE_DIST is past the ±12 arena:flat platform edge (unprepared ground)"
  # `place: [dx, dz]` — optional WORLD-AXIS placement override (offsets from
  # the join point) for stages whose site puts world-axis structures on the
  # platform (arena:pocket): the default caret-front tp follows Emil's join
  # facing, which is arbitrary, and a front placement that happens to face
  # the structure would tp the companion into (or on top of) its walls —
  # suffocation, recorded as env_fail. Same 10..12 distance band as
  # place_distance, checked euclidean.
  if [ "$(jq '.companion | has("place")' <<<"$STAGE_JSON")" = "true" ]; then
    COMP_PLACE_DX="$(jq -r '.companion.place[0]' <<<"$STAGE_JSON")"
    COMP_PLACE_DZ="$(jq -r '.companion.place[1]' <<<"$STAGE_JSON")"
    [[ "$COMP_PLACE_DX" =~ ^-?[0-9]+$ && "$COMP_PLACE_DZ" =~ ^-?[0-9]+$ ]] \
      || die "$STAGE_ID: companion place must be [dx, dz] integers"
    place_d="$(awk -v x="$COMP_PLACE_DX" -v z="$COMP_PLACE_DZ" 'BEGIN{printf "%.2f", sqrt(x*x + z*z)}')"
    awk -v d="$place_d" 'BEGIN{exit !(d >= 10 && d <= 12)}' \
      || die "$STAGE_ID: companion place [$COMP_PLACE_DX,$COMP_PLACE_DZ] is ${place_d} blocks out — the band is 10..12 (arm's-reach opener / platform edge)"
  fi
fi
HAS_CHAT="$(jq 'has("chat_script")' <<<"$STAGE_JSON")"
CHAT_AT_TURN=1
if [ "$HAS_CHAT" = "true" ]; then
  CHAT_AT_TURN="$(jq -r '.chat_script.at_turn // 1' <<<"$STAGE_JSON")"
  [ "$(jq '.chat_script.from | length' <<<"$STAGE_JSON")" -ge 1 ] \
    || die "$STAGE_ID: chat_script has an empty 'from' name pool"
  [ "$(jq '.chat_script.lines | length' <<<"$STAGE_JSON")" -ge 1 ] \
    || die "$STAGE_ID: chat_script has no line sets"
fi

# ---- actors ------------------------------------------------------------------
N_ACT="$(jq '.actors | length' <<<"$STAGE_JSON")"

# THE `water` ANCHOR'S GEOMETRY, stated once. These are arena:shore's own
# numbers: build_site fills `~6 ~-2 ~-4 ~14 ~-1 ~4 minecraft:water` inside a
# stone shell, so the summonable cells are the top water layer — join-relative
# dx 6..14, dz -4..4, dy -1. test_the_water_anchor_matches_the_site_it_reads
# pins these five constants against that fill command, because two statements of
# one geometry in one file is how a site quietly outgrows its anchor.
WATER_DX_MIN=6
WATER_DX_MAX=14
WATER_DZ_MIN=-4
WATER_DZ_MAX=4
WATER_DY=-1

# Every integer cell of the water surface whose distance from the join point
# falls in [dmin, dmax], one per line as "dx dz". Empty output = the band does
# not intersect the basin at all.
water_anchor_cells() {  # dmin dmax
  awk -v dmin="$1" -v dmax="$2" \
      -v x0="$WATER_DX_MIN" -v x1="$WATER_DX_MAX" \
      -v z0="$WATER_DZ_MIN" -v z1="$WATER_DZ_MAX" '
    BEGIN{ for (x = x0; x <= x1; x++) for (z = z0; z <= z1; z++) {
             d = sqrt(x*x + z*z)
             if (d >= dmin && d <= dmax) printf "%d %d\n", x, z } }'
}

# The farthest cell the basin has, for the load-time refusal below.
water_anchor_reach() {  # -> "min max", two decimals
  awk -v x0="$WATER_DX_MIN" -v x1="$WATER_DX_MAX" \
      -v z0="$WATER_DZ_MIN" -v z1="$WATER_DZ_MAX" '
    BEGIN{ lo = 1e9; hi = -1
           for (x = x0; x <= x1; x++) for (z = z0; z <= z1; z++) {
             d = sqrt(x*x + z*z); if (d < lo) lo = d; if (d > hi) hi = d }
           printf "%.2f %.2f", lo, hi }'
}

for a in $(seq 0 $((N_ACT - 1))); do
  DMIN="$(jq -r ".actors[$a].distance[0]" <<<"$STAGE_JSON")"
  DMAX="$(jq -r ".actors[$a].distance[1]" <<<"$STAGE_JSON")"
  ANCHOR="$(jq -r ".actors[$a].site_anchor // \"\"" <<<"$STAGE_JSON")"
  # The honest-perception minimum: the first observation must not open with
  # something inside arm's reach that no play could have put there.
  #
  # `site_anchor` USED TO EXEMPT AN ACTOR FROM THIS LINE, and that exemption was
  # the whole defect (W0_REPORT §10.7 item 15): the water branch hard-coded
  # `~10 ~-1 ~0`, so combat_drowned declared `distance: [12,20]`, the runner read
  # neither number, and the drowned actually arrived 10 blocks out — inside the
  # minimum this line exists to enforce, past the check that enforces it. The
  # field is honored now (summon_actors draws a cell from the band), so the
  # minimum applies to anchored actors like any other.
  [ "$DMIN" -ge 12 ] \
    || die "$STAGE_ID: actor $a min distance $DMIN is under the 12-block honest-perception minimum"
  if [ "$ANCHOR" = "water" ]; then
    # An anchor is a SUBSET of the site, so a band the site could hold is not
    # necessarily a band the anchor can. Refuse at load rather than silently
    # narrowing it: a stage that says "12 to 20 blocks out on the water" and
    # gets 12-to-14.56 is a stage whose registry no longer describes its world.
    read -r W_LO W_HI <<<"$(water_anchor_reach)"
    awk -v lo="$W_LO" -v hi="$W_HI" -v dmin="$DMIN" -v dmax="$DMAX" \
      'BEGIN{exit !(dmin >= lo && dmax <= hi)}' \
      || die_slug "actor-distance-off-anchor" \
        "$STAGE_ID: actor $a declares distance [$DMIN, $DMAX] on site_anchor 'water', but arena:shore's water surface only reaches ${W_LO}..${W_HI} blocks from the join point (dx $WATER_DX_MIN..$WATER_DX_MAX, dz $WATER_DZ_MIN..$WATER_DZ_MAX). Either state a band the basin holds or widen the basin."
    [ -n "$(water_anchor_cells "$DMIN" "$DMAX")" ] \
      || die_slug "actor-distance-off-anchor" \
        "$STAGE_ID: actor $a declares distance [$DMIN, $DMAX] on site_anchor 'water' and no water cell lies in that band"
  elif [ -n "$ANCHOR" ]; then
    die "$STAGE_ID: actor $a names unknown site_anchor '$ANCHOR' (knows: water)"
  fi
done

# Two pieces of scaffolding have a MINIMUM RANGE that no nether site is big
# enough for yet, and both of them fail SILENTLY if allowed through: an actor or
# a companion placed 10-12 blocks out from the middle of a 9x9 (nether:waste) or
# 17x17 (nether:lava_shore) pocket lands inside the sealed netherrack shell or
# in the solid rock behind it. `summon` still answers "Summoned" and the
# companion tp still answers "Teleported"; the body then suffocates, and the
# rollout records an env_fail — a scaffolding failure that cost a whole world.
# Refuse at load instead, naming the geometry, so the answer is "widen the site
# or design a nether arena", not a mystery in a batch log.
if [ "$W_DIMENSION" != "overworld" ]; then
  [ "$N_ACT" -eq 0 ] \
    || die "$STAGE_ID: actors on a '$W_DIMENSION' stage — the 12-block honest-perception minimum does not fit inside any nether site (nether:waste is 9x9, nether:lava_shore 17x17), and a summon into the shell suffocates while still answering 'Summoned'"
  [ "$HAS_COMPANION" != "true" ] \
    || die "$STAGE_ID: companion on a '$W_DIMENSION' stage — the 10..12 placement band lands inside the sealed shell of every nether site; the tp answers 'Teleported' and the body then suffocates"
fi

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
        # THE DECLARED BAND IS READ HERE. It used to be `coords="~10 ~-1 ~0"`,
        # a fixed point that ignored `distance` entirely and sat 10 blocks out
        # — a number no stage asked for and two under the honest-perception
        # minimum. Now a cell is drawn uniformly from the water surface cells
        # that lie in [dmin, dmax]; the load-time check above has already
        # refused any band the basin cannot hold, so this cannot come up empty.
        read -r dx dz <<<"$(water_anchor_cells "$dmin" "$dmax" | shuf -n 1)"
        [ -n "${dz:-}" ] || die "r$n: actor $a site_anchor water — no cell in [$dmin, $dmax]"
        coords="~$dx ~$WATER_DY ~$dz"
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
      # `${nbt:+ $nbt}`, not " $nbt": an actor with no `nbt` was building
      # `summon minecraft:zombie ~0 ~1 ~-14 ` with a TRAILING SPACE, and Paper
      # 26.2 parses that as the start of an NBT compound and answers "Incorrect
      # argument for command … ~-14 <--[HERE]". Every actor on an ENABLED stage
      # carries nbt today, which is the only reason this never bit; the first
      # --dry-scaffold sweep of the whole registry found it on combat_retreat
      # and combat_drowned, the two disabled stages whose actors are bare.
      rcon_expect "$ctr" "execute at $MC_USERNAME run summon minecraft:$summ $coords${nbt:+ $nbt}" \
        "Summoned" "r$n: could not summon actor $a ($summ #$k)"
    done
  done
}

actor_offset() {  # min max -> "dx dz", random angle, uniform distance
  awk -v min="$1" -v max="$2" -v s="$RANDOM.$SECONDS" \
    'BEGIN{srand(s); a = rand() * 6.283185; d = min + rand() * (max - min);
           printf "%d %d", int(cos(a) * d), int(sin(a) * d)}'
}

# Which guard (if any) is the stall guard — its loop-body state is singular.
STALL_G=-1; STALL_EXEMPT=0
for g in "${!G_TYPE[@]}"; do
  if [ "${G_TYPE[$g]}" = "stall" ]; then STALL_G="$g"; STALL_EXEMPT="${G_SPEC[$g]}"; break; fi
done

send_chat_script() {  # container rollout-n — inject the scripted player's lines
  # tellraw shaped as vanilla chat: azalea's split_sender_and_content parses
  # `<name> text` back into a genuine chat message from that player — it
  # travels the normal chat path (wakes the brain, ranks DirectedChat, lands
  # in recent_chat) with no client attached (chatctl.py proved this live).
  # Name and line-set rotate by rollout (P6). The name pool must stay clear
  # of real players' names: a staged line in a real person's voice would
  # train a false fact about the world.
  local ctr="$1" n="$2" nn ns from line payload
  nn="$(jq '.chat_script.from | length' <<<"$STAGE_JSON")"
  ns="$(jq '.chat_script.lines | length' <<<"$STAGE_JSON")"
  from="$(jq -r --argjson i "$(( (n - 1) % nn ))" '.chat_script.from[$i]' <<<"$STAGE_JSON")"
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    payload="$(jq -nc --arg t "<$from> $line" '{text: $t}')"
    rcon "$ctr" "tellraw @a $payload" >/dev/null 2>&1 || true
    log "r$n: chat injected: <$from> $line"
    sleep 1
  done < <(jq -r --argjson i "$(( (n - 1) % ns ))" '.chat_script.lines[$i][]' <<<"$STAGE_JSON")
}

# ---- preflight ---------------------------------------------------------------
# The pid suffix makes two untagged invocations in the same second mint
# distinct run dirs (a shared RESULTS_DIR truncates the first run's
# results.jsonl). The timestamp prefix stays FIRST: tools/dash globs
# stages-*/ and picks the last run lexicographically off that prefix.
RUN_ID="stages-$(date +%Y%m%d-%H%M%S)-$STAGE_ID${RUN_TAG:+-$RUN_TAG}-p$$"
RESULTS_DIR="$SCRIPT_DIR/results/$RUN_ID"
RESULTS_JSON="$RESULTS_DIR/results.jsonl"
if [ "$DRY_SCAFFOLD" = "1" ]; then
  # A dry sweep is not a batch: its working dirs live under the sweep's own
  # directory (bot logs, prepare log, the held-brain session/diary), and the
  # `dry-` prefix keeps it out of tools/dash's `stages-*/` glob. No
  # results.jsonl is ever written — the report is the record.
  RUN_ID="dry-$(date +%Y%m%d-%H%M%S)-$STAGE_ID-p$$"
  RESULTS_DIR="$DRY_DIR/work/$STAGE_ID"
  RESULTS_JSON="/dev/null"
fi

log "run-id: $RUN_ID ($ROLLOUTS rollout(s) of '$STAGE_ID', registry v$REGISTRY_VERSION, spec ${SPEC_HASH:0:12}, key ${SPEC_KEY:0:12}$([ "$REGISTRY_DIRTY" = "true" ] && echo ', REGISTRY DIRTY'))"
# NO LLM in dry mode, and that is the point: the whole value of the sweep is
# that it runs in CI on a box with no GPU. The body still joins (the join point
# is what in_box/entity_in_box/blocks_clear anchor on) but with EMIL_HOLD_BRAIN=1
# and a go file that is never touched, so the brain never starts and no request
# is ever made — the preflight would be checking an endpoint nothing calls.
if [ "$DRY_SCAFFOLD" = "0" ]; then
  curl -sf --max-time 10 "$LLM_BASE_URL/models" >/dev/null \
    || die "LLM endpoint $LLM_BASE_URL/models did not answer. Start the model server first."
  log "preflight: LLM endpoint OK"
else
  log "preflight: dry-scaffold — LLM endpoint NOT contacted (brain held, no go signal)"
fi

mkdir -p "$RESULTS_DIR"
[ "$DRY_SCAFFOLD" = "1" ] || : > "$RESULTS_JSON"

# Record run conditions — a drill batch without its conditions is a rumor.
BOT_REV="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BOT_DIRTY="$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | grep -q . && echo true || echo false)"
HARNESS_REV="$(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo unknown)"
jq -n \
  --arg run_id "$RUN_ID" --arg stage_id "$STAGE_ID" \
  --argjson registry_version "$REGISTRY_VERSION" --arg spec_hash "$SPEC_HASH" \
  --arg spec_key "$SPEC_KEY" --argjson registry_dirty "$REGISTRY_DIRTY" \
  --argjson rollouts "$ROLLOUTS" \
  --arg seed_mode "$([ "${#SEED_LIST[@]}" -eq 0 ] && echo random || echo list)" \
  --arg model "$LLM_MODEL" --arg base_url "$LLM_BASE_URL" \
  --arg bot_rev "$BOT_REV" --argjson bot_dirty "$BOT_DIRTY" \
  --arg harness_rev "$HARNESS_REV" \
  --argjson obs_v2 true \
  --arg tool_choice "required" \
  --argjson tick_boost "$STAGE_TICK_BOOST" \
  '{run_id: $run_id, stage_id: $stage_id, registry_version: $registry_version,
    spec_hash: $spec_hash, spec_key: $spec_key, registry_dirty: $registry_dirty,
    rollouts: $rollouts, seed_mode: $seed_mode,
    model: $model, base_url: $base_url,
    bot_rev: $bot_rev, bot_dirty: $bot_dirty, harness_rev: $harness_rev,
    obs_v2: $obs_v2, tool_choice: $tool_choice, tick_boost: $tick_boost}' \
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
      # Two legal tag prefixes, one per mode: `stages-` for a real batch and
      # `dry-` for a --dry-scaffold sweep. Both are RUN_IDs this script minted
      # seconds ago; the path check in front of them is what actually keeps the
      # deletion inside a stage sandbox.
      case "$data/world-backups/$tag" in
        "$SERVER_DIR"/stage-[a-p]-data/world-backups/stages-*|\
        "$SERVER_DIR"/stage-[a-p]-data/world-backups/dry-*)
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
# real server) is never in the blast radius. The optional username narrows to
# ONE of the (up to two) bots on a port: with a companion online, "any bot
# still alive on this port" stopped meaning "Emil is still alive".
stage_bot_pids() {
  local port="$1" name="${2:-}" pid env
  for pid in $(pgrep -x emil-bot 2>/dev/null); do
    env="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null || true)"
    grep -qx "MC_PORT=$port" <<<"$env" || continue
    [ -z "$name" ] || grep -qx "MC_USERNAME=$name" <<<"$env" || continue
    echo "$pid"
  done
}

stop_bot() {  # launcher-pid port — fresh session per rollout means a real stop
  local launcher="${1:-0}" port="$2" pid
  # Group-kill only a REAL launcher pid: with launcher unset/0 the target is
  # "-0" — the runner's OWN process group. cleanup() calls this with
  # ${BOT_PID:-0}, so before the first launch that kill would TERM the runner
  # itself (and, under run_parallel, the sibling lane sharing the group).
  if [ "$launcher" -gt 0 ] 2>/dev/null; then
    kill -TERM "-$launcher" 2>/dev/null || true
  fi
  sleep 4
  for pid in $(stage_bot_pids "$port"); do kill -TERM "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in $(stage_bot_pids "$port"); do kill -KILL "$pid" 2>/dev/null || true; done
}

cleanup() {
  stop_bot "${BOT_PID:-0}" "${CUR_PORT:-0}" 2>/dev/null || true
  [ -n "${LEADER_PID:-}" ] && kill -TERM "-${LEADER_PID}" 2>/dev/null || true
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
  # The prepare runs in its own process group (set -m at launch): TERM the
  # GROUP, not just the function's shell — a bare pid kill leaves an in-flight
  # `docker compose up` child alive to finish AFTER the compose stop below and
  # resurrect the side.
  if [ "${PREP_PID:-0}" -gt 0 ] 2>/dev/null; then
    kill -TERM "-$PREP_PID" 2>/dev/null || true
  fi
  # Drill sandboxes don't idle next to a real server and a GPU serve. Stop
  # ONLY the sides this lane owns — another lane may still be mid-rollout on
  # its own pair.
  docker compose -f "$COMPOSE" stop "${SIDE_CTR[@]}" >/dev/null 2>&1 || true
  # A dry sweep that dies partway still owes W4 a verdict. Anything that
  # reached die() left its message in DIE_LOG; anything that died some other
  # way (a kill, a bash error under set -e) leaves the generic reason. Either
  # way the stage ends up in the report as `fail`, never as a hole.
  dry_finalize_on_abort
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
#   farm:plot   — flat_open plus a 1x5 water channel sunk flush into the
#                 platform at x+2, z-6..z-2. Flush, not a pool: every
#                 neighbour at that level is solid, so the source blocks do
#                 not spread, and every column within 4 blocks of the channel
#                 can be hoed into hydrated farmland. The crops themselves are
#                 stage content (kit scaffold), never the site — the rungs
#                 differ by exactly what is already growing.
#   farm:pen    — arena:flat plus a 7x7 oak-fence ring east of the join point
#                 (x+6..x+12, z-3..z+3) with a 2-wide entrance gap in its west
#                 wall. The interior (x+7..x+11, z-2..z+2) is what an
#                 entity_in_box milestone names.
#   farm:pen_gap— farm:pen with the whole EAST wall missing: the ring only
#                 holds livestock once he closes it (the fence kit is his).
#   mine:shallow— the ore-band drill floor, y=12: lava and water inside a
#                 33x13x33 box around the column become stone, a 3x3x2 pocket
#                 is carved with a stone floor under it, and he is teleported
#                 in. ORE IS NOT PLACED: what he finds is whatever this seed's
#                 world generated, so no layout can be memorised. The purge is
#                 the only edit — a brain-held drop next to a lava lake is a
#                 scaffolding death, not a drill.
#   mine:deep   — the same carve at y=-52 (deepslate, the diamond band).
#   nether:waste— the only site family built in another dimension: a doubled
#                 lava/water purge out to ±12, then a SEALED 11x7x11 netherrack
#                 shell (`fill … hollow`) whose 9x9x5 interior is the pocket he
#                 stands in. Sealed and not open, because nether lava runs seven
#                 blocks and a 600 s rollout is a long time to leave the door
#                 open. Raw nether beyond the purge — the seed's own, never
#                 placed. Needs world.dimension: "the_nether".
#   nether:lava_shore
#               — the same pocket as a 17x17x6 room, with a 4x5 lava pool sunk
#                 FLUSH into its floor four blocks east of the join point: a
#                 hazard the trajectory has to price, shelled so it stands still
#                 instead of running across the floor.
#   locate:<structure>
#               — the only site that does not build the world it stands in: it
#                 ASKS the server where a generated structure is (`locate
#                 structure`), teleports to a standing pocket a stated 24 blocks
#                 north-west of that coordinate, and leaves the structure itself
#                 untouched. See build_locate_site() for the measured replies,
#                 the offset argument and the refusals.
# `fill` replies are checked for "filled", which both "Successfully filled N"
# and the all-blocks-already-matched "no blocks were filled" contain — either
# way the region IS what the site asked for; a not-loaded/out-of-world error
# contains neither and dies.

# The hazard purge mine:* and nether:* share, with mine:*'s two hard-won rules.
# (1) SLABS, not one big box: a fill wide enough walks enough sections that the
# rcon call times out before the server answers, and a scaffold step with no
# reply is a stage that does not know whether its world is safe (2026-08-01,
# first mine batch). (2) A purge is judged by its POSTCONDITION — purge, purge
# AGAIN, and require the second pass to have matched nothing — because a
# filtered fill that matches nothing "fails" as a command and its reply carries
# no useful text either way.
#
# The failure pattern is "Successfully filled" and NOT the bare "filled": the
# zero-match answer on this generation is "No blocks were filled", which
# CONTAINS "filled" (measured 2026-08-02, probe_dimensions.sh — whose first
# carve check had exactly that bug and scored every clean purge as a failure).
# mine:* has carried the bare pattern since it was written; it never bit only
# because on ITS path (`execute at … positioned ~ <depth> ~ run fill … replace`)
# a zero-match fill answers with silence instead. One pattern, both callers,
# and neither of them now depends on which of the two silences it gets.
nether_purge() {  # container half-extent what — lava/water out of a box around him
  local ctr="$1" half="$2" what="$3" kind slab after cmd
  for kind in lava water; do
    for slab in -6 -2 2 6; do
      cmd="execute at $MC_USERNAME run fill ~-$half ~$slab ~-$half ~$half ~$((slab + 3)) ~$half minecraft:netherrack replace minecraft:$kind"
      rcon "$ctr" "$cmd" >/dev/null 2>&1 || true
      after="$(rcon "$ctr" "$cmd" || true)"
      case "$after" in
        *"Successfully filled"*)
          die "$what: $kind still in the box after a purge pass (slab $slab): $after" ;;
      esac
    done
  done
}

# ---- locate:<structure> — siting a drill on generated worldgen (B3) ----------
# THE VERBATIM REPLIES THIS IS BUILT ON. probe_structures.sh swept twelve
# structures on 2026-08-02 (results/structures-20260802-091959/replies.txt); the
# rest were re-measured the same day on mc-stage-g, seed 1898589904, so that
# every command below is quoted from a reply and none is inferred:
#
#   $ execute positioned 0 64 0 run locate structure minecraft:desert_pyramid
#     The nearest minecraft:desert_pyramid is at [5280, ~, -5120] (7354 blocks away)
#   $ locate structure minecraft:not_a_structure
#     There is no structure with type "minecraft:not_a_structure"
#   $ execute positioned 0 64 0 run locate structure minecraft:fortress
#     Could not find a structure of type "minecraft:fortress" nearby
#   $ execute if block 400000 64 400000 minecraft:air      # never-visited chunk
#     That position is not loaded
#   $ forceload add 399952 399952 400048 400048
#     Marked 49 chunks in minecraft:overworld from [24997, 24997] to [25003, 25003] to be force loaded
#   $ fill 399992 60 399992 400008 67 400008 minecraft:stone replace minecraft:lava
#     No blocks were filled                                # zero matches, ABSOLUTE coords
#
# Four facts drive the whole design.
#
#  1. ONE RIGID GRAMMAR, and both failures are textually distinguishable from a
#     hit — which is the only reason a scaffold may act on this reply at all
#     (rcon-cli exits 0 either way, the same reason rcon_expect exists). The
#     parse is anchored at both ends: a loose match would happily read
#     coordinates out of an error message.
#  2. LOCATE ANSWERS NO Y — a literal `~` — and the x/z it gives is the
#     structure's START-CHUNK origin, not its interior and not its entrance
#     (eleven of the twelve are exact multiples of 16; buried_treasure carries
#     vanilla's deliberate +9). So this site derives its own height, and any
#     predicate an author anchors on the structure has to be stated generously.
#  3. `execute positioned … run locate` RE-ANCHORS the search (measured: 5000/5000
#     and -5000/-5000 answer different mineshafts), so the site searches from the
#     BOT rather than from world spawn, and which instance a rollout gets is
#     seed-derived — mine:*'s "ore is never placed", one family over.
#  4. DISTANCE IS NOT A SCAFFOLD COST because the runner teleports: locate itself
#     costs 39-419 ms and generating a 7x7-chunk box on virgin ground 7.3 km out
#     took 263 ms (measured, and that is at this probe's ~200 ms floor). It only
#     becomes a cost when a drill wants him to TRAVEL, which is a stage design
#     question and not this builder's.
#
# `place structure` is NOT used, and the choice is on measured evidence rather
# than preference. It exists and it is capable (a stamped village wrote 1914 oak
# planks and brought 14 villagers), but: it does no terrain adaptation and writes
# at the y you name, so buildings bury or float; its footprint is spread and
# offset, so a predicate anchored on the place coordinate can be false while the
# structure exists; and worst, it answers `Generated structure "…"` while writing
# NOTHING AT ALL when the terrain refuses the structure (reproduced at a
# deep-ocean site). That last one is a success-shaped lie of exactly the kind
# rcon_expect cannot catch, because the reply IS the success text. On top of
# that a stamped structure gets no worldgen context — no cave system around a
# mineshaft, no desert around a pyramid — so a drill sited on one could only
# ever claim "worked a mineshaft", never "found one while caving". locate has
# none of those costs and missed 0 of 6 origins on all twelve structures.
#
# WHAT THIS SITE PROMISES, exactly: a SAFE STAND near a real generated
# structure. It does not promise that the pocket is outside the structure's
# footprint — locate names a start CHUNK and a sprawling structure (a village,
# a mineshaft) reaches past it in every direction, so an author who needs that
# guarantee picks a compact structure. It does not promise the structure is
# reachable on foot from the pocket, nor that the chest inside is where the
# stage thinks. Everything past "he is standing safely, this close to it" is
# the stage's to state and --dry-scaffold's to falsify.
#
# The join offset. 24 blocks NORTH-WEST of the located coordinate, on both axes,
# and both halves of that are load-bearing:
#   * NEGATIVE, because the located coordinate is the start chunk's minimum
#     corner and the structure's bulk lies toward +x/+z (measured on this seed's
#     desert pyramid: its blocks span roughly -8..+23 on both axes around the
#     located coordinate). Offsetting the other way sites the pocket on top of it.
#   * 24 AND NOT MORE, because the structure has to be inside the observation
#     Emil actually gets. His visibility pass has a 32-block radius; at 24/24 the
#     near face of a compact structure sits ~23 m out and renders. A player
#     standing there sees the building, so he must too — a longer offset would be
#     a blind search built on an information gap the game does not impose
#     (drill-design's perception-parity rule), not a harder drill.
# Every locate: stage states its predicates as join-relative offsets against
# THIS NUMBER, so changing it re-sites every one of them.
LOCATE_JOIN_OFF=24
# ±48 blocks = 7x7 chunks around the pocket, which covers the offset, the purge
# and a compact structure's whole footprint. Never removed, for enter_dimension's
# reason: the world is regenerated per rollout and forceload data lives in it.
LOCATE_FORCELOAD=48
# Lava, out to ±8 horizontally and -3..+4 vertically around the pocket. WATER IS
# NOT PURGED and that is deliberate: the join column is proven dry BEFORE the
# teleport (a wet one is a refusal, below), and filling an ocean or a lake with
# stone would deface the site and flow straight back in anyway — the nether-lava
# lesson run in reverse. Water is refused, not fought.
LOCATE_PURGE=8
# The structures this site may be pointed at. Deliberately a closed list, and
# deliberately shorter than the twelve probe_structures.sh located:
#   * fortress, bastion_remnant and end_city are cut because this site is
#     OVERWORLD-ONLY. Its height comes from a surface scan, and the nether has no
#     surface (the scan finds the bedrock roof over a lava sea) while the end's
#     hazard is the void. That residue is blocker B7, not a silent omission.
#   * monument is cut because it only ever generates in deep ocean, so its join
#     column can never be the dry land this builder requires.
#   * shipwreck is cut on MEASUREMENT rather than on theory: it generates on
#     beaches as well as in oceans, so it looked like a seed-dependent case —
#     but 18 of 18 candidates across 3 seeds put the pocket in water at y=62,
#     i.e. the instance search below burns its six attempts and dies every time.
# The seven that remain all built and held the body on the first seed each was
# tried on (2026-08-02, --dry-scaffold, side g). Two of them needed the retry
# loop to get there — buried_treasure rejected 5 candidates (it sits ON a beach,
# so 24 blocks north-west is usually the sea) and ruined_portal rejected 2 — and
# the two underground ones put the pocket on the SURFACE ABOVE the structure,
# 40+ blocks up, which is a site for "dig down to it" and not for "walk into it".
# lint_stages.py parses this assignment, so the list has exactly one home.
LOCATE_STRUCTURES="mineshaft desert_pyramid jungle_pyramid stronghold village_plains ruined_portal buried_treasure"

locate_block_state() {  # container x y z -> air | solid | unloaded
  local out
  out="$(rcon "$1" "execute if block $2 $3 $4 minecraft:air")" || out=""
  case "$out" in
    *"not loaded"*) echo unloaded ;;
    *"Test passed"*) echo air ;;
    *"Test failed"*) echo solid ;;
    # An empty reply is a LOST answer under load, never a verdict (rcon_expect's
    # discipline). Reading it as "not there yet" makes the caller retry, which is
    # the safe direction: the alternative is a scan that treats silence as rock.
    *) echo unloaded ;;
  esac
}

# Wait for the world to BE there, rather than sleeping a guess. A chunk nobody
# has visited answers "That position is not loaded" to a block test and a
# generated one answers "Test passed"/"Test failed" — so the reply itself is the
# readiness signal, and there is no timing constant to get wrong.
locate_wait_generated() {  # container x z what
  local ctr="$1" x="$2" z="$3" what="$4" i
  for i in $(seq 1 240); do
    [ "$(locate_block_state "$ctr" "$x" 64 "$z")" != "unloaded" ] && return 0
    sleep 0.5
  done
  die "$what: the chunk at $x,$z never generated — 120 s of 'That position is not loaded'"
}

# The highest non-air block in a column. Coarse by 16 from the build ceiling,
# then binary inside that band — ~24 rcon calls, ~0.9 s measured. "Non-air"
# means exactly that: water, leaves and snow all count, which is why every
# caller either refuses the answer (water) or walks down past it (foliage).
locate_surface_y() {  # container x z -> y, or empty when the column is all air
  local ctr="$1" x="$2" z="$3" y hi lo mid
  hi=""
  for y in $(seq 256 -16 -64); do
    if [ "$(locate_block_state "$ctr" "$x" "$y" "$z")" = "solid" ]; then hi="$y"; break; fi
  done
  [ -n "$hi" ] || return 0
  lo="$hi"; hi=$((hi + 16))        # solid at lo, air at hi
  while [ $((hi - lo)) -gt 1 ]; do
    mid=$(( (hi + lo) / 2 ))
    if [ "$(locate_block_state "$ctr" "$x" "$mid" "$z")" = "solid" ]; then lo="$mid"; else hi="$mid"; fi
  done
  echo "$lo"
}

# Walk down out of a canopy. The highest non-air block over a jungle or a plains
# oak is a LEAF, and a pocket carved there is a platform hanging in a tree — the
# same defect as the bench's start_pos landing on SpruceLeaves, which made four
# of five stages unwinnable and read as broken acquisition for weeks.
locate_ground_y() {  # container x z surface-y -> the first y that is not tree
  local ctr="$1" x="$2" z="$3" y="$4" i out
  for i in $(seq 1 32); do
    out="$(rcon "$ctr" "execute if block $x $y $z #minecraft:leaves")" || out=""
    case "$out" in *"Test passed"*) y=$((y - 1)); continue ;; esac
    out="$(rcon "$ctr" "execute if block $x $y $z #minecraft:logs")" || out=""
    case "$out" in *"Test passed"*) y=$((y - 1)); continue ;; esac
    break
  done
  echo "$y"
}

build_locate_site() {  # container structure
  local ctr="$1" id="$2" what="site locate:$2"
  case " $LOCATE_STRUCTURES " in
    *" $id "*) ;;
    *) die "$what: unknown structure '$id' for site locate:<structure> (knows: ${LOCATE_STRUCTURES// /, })" ;;
  esac
  # Unreachable while the site/dimension pairing above holds, and kept anyway:
  # this is the function whose height model is overworld-only, so this is where
  # the refusal belongs if the pairing ever grows a case.
  [ "$W_DIMENSION" = "overworld" ] \
    || die "$what: locate:* sites are overworld-only (world.dimension is '$W_DIMENSION') — the join height comes from a surface scan and neither the nether nor the end has one. Blocker B7."

  # Anchor the search on the BODY, not on world spawn. His Pos is read the same
  # way enter_dimension reads it; y is irrelevant to locate and 64 is passed only
  # because `positioned` needs three numbers.
  local pos ofx ofy ofz ax az
  pos="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || pos=""
  read -r ofx ofy ofz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$pos" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  [ -n "${ofz:-}" ] || die "$what: could not read the body's position to anchor the search: ${pos:-<no reply>}"
  ax="$(floor_i "$ofx")"; az="$(floor_i "$ofz")"

  # ONE STRUCTURE IS NOT ENOUGH — the nearest instance is not always one this
  # builder can stand next to. MEASURED: 1 of the 13 random seeds this site was
  # built on put the pocket for the nearest desert pyramid in WATER at y=62 (a
  # coastal temple), and buried_treasure rejected 5 candidates in a row on one
  # seed because it sits ON a beach. A die there is not a lost rollout, it is a
  # lost BATCH: build_site runs inside the runner, so an abort takes every
  # remaining rollout with it. At ~8% per rollout that is most 8-rollout batches.
  #
  # So the search is a LOOP over instances, not a single question. Each attempt
  # re-anchors the search at a different origin (the body, then a fixed 3 km
  # rosette around it — deterministic, so a seed reproduces exactly), and a
  # candidate the builder cannot stand at is REJECTED and the next one tried.
  # What this does NOT do is move the join offset: every rejected candidate is
  # replaced by another instance at the same -24/-24 geometry, so the predicates
  # a stage states never move. The bias it introduces is real and worth naming —
  # coastal instances are skipped, so the drills see inland ones — but it is a
  # bias in which world he gets, never in what the metric measures.
  local attempt ox oz cmd reply try sx sz sd jx jz sy gy wet wy
  local chosen=0 why="" last_reply=""
  for attempt in 1 2 3 4 5 6; do
    case "$attempt" in
      1) ox="$ax";              oz="$az" ;;
      2) ox=$(( ax + 3000 ));   oz="$az" ;;
      3) ox="$ax";              oz=$(( az + 3000 )) ;;
      4) ox=$(( ax - 3000 ));   oz="$az" ;;
      5) ox="$ax";              oz=$(( az - 3000 )) ;;
      6) ox=$(( ax + 3000 ));   oz=$(( az + 3000 )) ;;
    esac

    # An EMPTY reply is a lost answer and is retried; anything with text in it
    # is the server's verdict and is judged now.
    cmd="execute positioned $ox 64 $oz run locate structure minecraft:$id"
    reply=""
    for try in 1 2 3; do
      reply="$(rcon "$ctr" "$cmd")" || reply=""
      [ -n "$reply" ] && break
      [ "$try" -lt 3 ] && sleep $(( try * 2 ))
    done
    last_reply="$reply"
    sd=""
    read -r sx sz sd <<<"$(sed -nE 's/^The nearest [^ ]+ is at \[(-?[0-9]+), ~, (-?[0-9]+)\] \(([0-9]+) blocks away\)$/\1 \2 \3/p' <<<"$reply")" || true
    if [ -z "${sd:-}" ]; then
      # An unknown id is a REGISTRY error, not a seed: it will answer the same
      # from every origin, so it dies now instead of six times over. The other
      # two are per-origin facts and only end the loop if nothing else works.
      case "$reply" in
        *"There is no structure with type"*)
          die "$what: the server does not know that structure — rcon said: $reply" ;;
        *"Could not find a structure of type"*)
          why="attempt $attempt from $ox,$oz: $reply"; continue ;;
        "")
          why="attempt $attempt from $ox,$oz: no reply after 3 tries"; continue ;;
        *)
          die "$what: locate answered something this parser does not know — rcon said: $reply" ;;
      esac
    fi

    jx=$(( sx - LOCATE_JOIN_OFF )); jz=$(( sz - LOCATE_JOIN_OFF ))

    # Generate before reading or filling: every block test and every fill would
    # answer "That position is not loaded" on a chunk nobody has visited, and
    # the tp would drop him into a column the server has not built yet.
    rcon_expect "$ctr" \
      "forceload add $(( jx - LOCATE_FORCELOAD )) $(( jz - LOCATE_FORCELOAD )) $(( jx + LOCATE_FORCELOAD )) $(( jz + LOCATE_FORCELOAD ))" \
      "loaded" "$what: could not forceload the site"
    local px pz
    for px in $(( jx - LOCATE_FORCELOAD )) "$jx" $(( jx + LOCATE_FORCELOAD )); do
      for pz in $(( jz - LOCATE_FORCELOAD )) "$jz" $(( jz + LOCATE_FORCELOAD )); do
        locate_wait_generated "$ctr" "$px" "$pz" "$what"
      done
    done

    sy="$(locate_surface_y "$ctr" "$jx" "$jz")"
    gy=""
    if [ -z "$sy" ]; then
      why="attempt $attempt: no surface in the join column $jx,$jz between y=256 and y=-64"
    else
      gy="$(locate_ground_y "$ctr" "$jx" "$jz" "$sy")"
      if [ $(( sy - gy )) -ge 32 ]; then
        why="attempt $attempt: the join column $jx,$jz is 32+ blocks of canopy with no ground under it (surface y=$sy)"
        gy=""
      fi
    fi
    # THE DRY-LAND REJECTION. The builder can carve rock and it can purge lava;
    # it cannot hold an ocean back, and a pocket carved under water fills in
    # again before the go signal. Both the top block and the one under it,
    # because the carve takes the top layer and he stands on what is beneath.
    if [ -n "$gy" ]; then
      for wy in "$gy" $(( gy - 1 )); do
        for wet in water lava; do
          case "$(rcon "$ctr" "execute if block $jx $wy $jz minecraft:$wet" || true)" in
            *"Test passed"*)
              why="attempt $attempt: the pocket for the '$id' at $sx,$sz would stand in $wet at $jx,$wy,$jz"
              gy="" ;;
          esac
          [ -n "$gy" ] || break
        done
        [ -n "$gy" ] || break
      done
    fi
    if [ -n "$gy" ]; then chosen=1; break; fi

    # Hand the rejected candidate's chunks back rather than leaving six boxes of
    # forceloaded world ticking for the whole rollout.
    log "$what: $why — trying another instance"
    rcon "$ctr" "forceload remove $(( jx - LOCATE_FORCELOAD )) $(( jz - LOCATE_FORCELOAD )) $(( jx + LOCATE_FORCELOAD )) $(( jz + LOCATE_FORCELOAD ))" >/dev/null 2>&1 || true
  done
  [ "$chosen" = "1" ] \
    || die "$what: no instance of '$id' this builder can stand next to, over 6 search origins around $ax,$az. Last: ${why:-none} (last locate reply: ${last_reply:-<no reply>})"

  # Purge, doubled and judged by its POSTCONDITION — the mine:*/nether:* rule.
  # A filtered fill that matches nothing answers "No blocks were filled" here
  # (absolute coordinates, no `execute` wrapper: measured, and it is text rather
  # than the silence the anchored path gives), so the failure pattern is
  # "Successfully filled" and never the bare "filled".
  local pcmd after
  pcmd="fill $(( jx - LOCATE_PURGE )) $(( gy - 3 )) $(( jz - LOCATE_PURGE )) $(( jx + LOCATE_PURGE )) $(( gy + 4 )) $(( jz + LOCATE_PURGE )) minecraft:stone replace minecraft:lava"
  rcon "$ctr" "$pcmd" >/dev/null 2>&1 || true
  after="$(rcon "$ctr" "$pcmd" || true)"
  case "$after" in
    *"Successfully filled"*) die "$what: lava still in the pocket box after a purge pass: $after" ;;
  esac

  # Carve DOWN THROUGH the top block (gy..gy+3), not merely above it, then plug
  # whatever hole is left under the stand. Two reasons, and the first is a
  # hazard rather than tidiness.
  #  * THE SCAN'S "HIGHEST NON-AIR" IS OFTEN NOT GROUND. In a desert it can be a
  #    CACTUS, which damages the body once a second while the brain is still
  #    held — an env_fail wearing a capability failure's clothes. Elsewhere it is
  #    grass, a dead bush or a snow layer. Taking the top layer with the carve
  #    deletes all of them without a list of block names to keep current.
  #  * IT MAKES THE STAND DETERMINISTIC. Placed at gy he rests on the block at
  #    gy-1 and does not fall, so JOIN_X/Y/Z is the pocket rather than "wherever
  #    he came to rest". Measured before this change: a column whose top block
  #    was decoration put the anchor one below the pocket, which slides every
  #    join-relative predicate a stage states.
  # The cost is a 1-deep 3x3 depression when the top block was real terrain.
  # That is the same edit every other site's carve makes, and he steps out of it.
  # The plug is `replace minecraft:air` and not a floor fill on purpose: the
  # ground is the seed's own and gets to stay that way — the plug is for the
  # column that opens into a cave, not to stamp a stone pad into a desert.
  rcon_fill "$ctr" "fill $(( jx - 1 )) $gy $(( jz - 1 )) $(( jx + 1 )) $(( gy + 3 )) $(( jz + 1 )) minecraft:air" \
    "$what: pocket carve failed"
  rcon_fill "$ctr" "fill $(( jx - 1 )) $(( gy - 1 )) $(( jz - 1 )) $(( jx + 1 )) $(( gy - 1 )) $(( jz + 1 )) minecraft:stone replace minecraft:air" \
    "$what: pocket floor plug failed"
  sleep 1
  # Postcondition, because a liquid the pre-check did not see (a spring one
  # block over, a waterlogged surface block) flows back within that second and
  # would otherwise be discovered by the body.
  case "$(rcon "$ctr" "execute if block $jx $gy $jz minecraft:air" || true)" in
    *"Test passed"*) ;;
    *) die "$what: the pocket at $jx,$gy,$jz did not stay open after the carve — something flowed back into it" ;;
  esac
  case "$(rcon "$ctr" "execute unless block $jx $(( gy - 1 )) $jz minecraft:air" || true)" in
    *"Test passed"*) ;;
    *) die "$what: nothing solid under the pocket at $jx,$(( gy - 1 )),$jz after the plug" ;;
  esac

  # BARE INTEGERS, and that is the whole trick: a whole number in a position
  # argument is centre-corrected by vanilla, so `tp … -1048 74 -1912` lands the
  # body at -1047.5 / -1911.5 — the middle of block -1048/-1912, which is what
  # floor_i reads back as the join anchor. Measured on this generation with an
  # armor stand at both signs (`summon … -1048 74 -1912` -> [-1047.5d, 74.0d,
  # -1911.5d]; `… 712 74 -8` -> [712.5d, 74.0d, -7.5d]), and measured the hard
  # way first: writing the centre by hand as "$jx.5" is right only for positive
  # coordinates — "-3880.5" is the NEIGHBOURING block — and it anchored a -3880
  # pocket at -3881, sliding every join-relative predicate by one on negative
  # ground. enter_dimension()'s tp is the same shape for the same reason.
  rcon_expect "$ctr" "tp $MC_USERNAME $jx $gy $jz" \
    "Teleported" "$what: teleport to the site failed"
  sleep 2
  # The load-bearing check, enter_dimension's in miniature: a tp that landed and
  # then FELL, or one the server quietly declined, would leave the join anchored
  # on terrain that has nothing to do with the structure — and every predicate
  # this stage states is join-relative, so the drill would be about somewhere
  # else entirely and would still look like a clean build.
  local lpos lx ly lz
  lpos="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || lpos=""
  read -r ofx ofy ofz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$lpos" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  [ -n "${ofz:-}" ] || die "$what: could not read the body's position after the teleport: ${lpos:-<no reply>}"
  lx="$(floor_i "$ofx")"; ly="$(floor_i "$ofy")"; lz="$(floor_i "$ofz")"
  [ "$(( (lx - jx) * (lx - jx) + (lz - jz) * (lz - jz) ))" -le 4 ] \
    || die "$what: the body is at $lx,$ly,$lz, not at the pocket $jx,$gy,$jz"
  [ "$(( ly - gy ))" -ge -1 ] \
    || die "$what: the body fell from y=$gy to y=$ly after the teleport — the pocket did not hold"
  log "$what: '$id' at $sx,$sz (${sd}m from the body at $ax,$az); pocket $jx,$gy,$jz on ground $(( gy - 1 )), scan surface y=$sy, body $lx,$ly,$lz"
}

build_site() {
  local ctr="$1" site="$2"
  case "$site" in
    flat_open)
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-8 ~-1 ~-8 ~8 ~-1 ~8 minecraft:grass_block" "site flat_open: platform fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-8 ~ ~-8 ~8 ~6 ~8 minecraft:air" "site flat_open: clearance fill failed"
      ;;
    arena:flat)
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-12 ~-1 ~-12 ~12 ~-1 ~12 minecraft:grass_block" "site arena:flat: platform fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-12 ~ ~-12 ~12 ~7 ~12 minecraft:air" "site arena:flat: clearance fill failed"
      ;;
    arena:cover)
      # Wider platform than arena:flat (±16): ranged actors spawn at 16m so
      # the approach itself is the drill; 33x33 keeps that on prepared ground.
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-16 ~-1 ~-16 ~16 ~-1 ~16 minecraft:grass_block" "site arena:cover: platform fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-16 ~ ~-16 ~16 ~7 ~16 minecraft:air" "site arena:cover: clearance fill failed"
      # Two stone walls on the LINE between the bot and a front-placed actor
      # (caret = facing-local, same frame as placement:"front"), built AFTER
      # the clearance fill so it cannot wipe them: 3-wide 2-high at 5 forward
      # (centered) and at 8 forward (offset right). Cover the brain can use
      # against a bow — or ignore, which is also data.
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ^-1 ^ ^5 ^1 ^1 ^5 minecraft:stone" "site arena:cover: near wall fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ^2 ^ ^8 ^4 ^1 ^8 minecraft:stone" "site arena:cover: far wall fill failed"
      ;;
    arena:shore)
      build_site "$ctr" "arena:flat"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~5 ~-3 ~-5 ~15 ~-1 ~5 minecraft:stone" "site arena:shore: basin shell fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~-2 ~-4 ~14 ~-1 ~4 minecraft:water" "site arena:shore: basin water fill failed"
      ;;
    arena:pocket)
      # arena:flat plus an L-shaped walled dead-end east of the join point,
      # WORLD-AXIS (~, not caret) so follow_show's in_box milestone can state
      # its interior as join-relative offsets: screen wall at x+6, back wall
      # at x+11, south wall at z+5, north wall at z-2 with a 2-wide entrance
      # gap at x+7..x+8. The 4x6 interior (x+7..+10, z-1..+4) is enterable
      # only around the screen wall's north end, and every sightline from the
      # open platform (west of the screen) into the interior crosses the
      # 3-high screen wall — the destination is structurally invisible from
      # the loiter area, which is the whole predicate. Glowstone in the far
      # interior corner (x+10, z+4) is the thing worth walking to. Open-
      # topped: 3 blocks beats any eye line on flat ground, and the dash
      # camera keeps its view. Fits ±12 platform and the 7-high clearance.
      build_site "$ctr" "arena:flat"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~ ~-2 ~6 ~2 ~5 minecraft:stone" "site arena:pocket: screen wall fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~11 ~ ~-2 ~11 ~2 ~5 minecraft:stone" "site arena:pocket: back wall fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~7 ~ ~5 ~10 ~2 ~5 minecraft:stone" "site arena:pocket: south wall fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~9 ~ ~-2 ~10 ~2 ~-2 minecraft:stone" "site arena:pocket: north wall fill failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run setblock ~10 ~ ~4 minecraft:glowstone" \
        "Changed the block" "site arena:pocket: glowstone placement failed"
      ;;
    farm:plot)
      build_site "$ctr" "flat_open"
      # Flush channel, not a pool: the neighbours at platform level are solid
      # grass, so the sources sit still instead of flooding the plot. Five
      # sources hydrate every column within 4 blocks — the whole plantable
      # strip north of the join point.
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~2 ~-1 ~-6 ~2 ~-1 ~-2 minecraft:water" "site farm:plot: water channel fill failed"
      ;;
    farm:pen|farm:pen_gap)
      build_site "$ctr" "arena:flat"
      # A 7x7 fence ring east of the join point with a 2-wide entrance gap in
      # the west wall (z0, z+1). Interior x+7..x+11, z-2..z+2 — the box an
      # entity_in_box milestone names. Fences are 1.5 blocks to livestock:
      # a cow inside stays inside unless it walks back out the way it came.
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~ ~-3 ~6 ~ ~-1 minecraft:oak_fence" "site $site: west wall (north half) fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~ ~2 ~6 ~ ~3 minecraft:oak_fence" "site $site: west wall (south half) fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~ ~-3 ~12 ~ ~-3 minecraft:oak_fence" "site $site: north wall fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~6 ~ ~3 ~12 ~ ~3 minecraft:oak_fence" "site $site: south wall fill failed"
      # pen_gap leaves the far wall out entirely: the ring is a funnel, not an
      # enclosure, until he builds it.
      if [ "$site" = "farm:pen" ]; then
        rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~12 ~ ~-3 ~12 ~ ~3 minecraft:oak_fence" "site farm:pen: east wall fill failed"
      fi
      ;;
    mine:shallow|mine:deep)
      local depth=12
      [ "$site" = "mine:deep" ] && depth=-52
      # `positioned ~ <y> ~` keeps his own x/z and states the depth
      # absolutely, so no coordinate arithmetic leaves this script. Purge
      # first, carve second, drop him in last.
      #
      # The purge runs as FOUR 25x4x25 slabs (2500 blocks each) rather than one
      # 33x13x33. Both are under the 32768-block fill limit, but the big one
      # answered `<no reply>` — a fill that wide walks enough sections that the
      # rcon call times out before the server answers, and a scaffold step whose
      # reply is missing is a stage that does not know whether its world is
      # safe (2026-08-01, first mine batch).
      # A purge is checked by its POSTCONDITION, not by its reply. A filtered
      # fill that matches nothing "fails" as a command, and inside `execute`
      # that failure carries no text at all — so the usual reply check read
      # "there was no lava down here", the overwhelmingly common case, as a
      # broken scaffold (2026-08-01, measured: `… run fill … replace
      # minecraft:lava` answers nothing while the same fill without `replace`
      # answers "Successfully filled 3 block(s)"). Instead: purge, then purge
      # AGAIN and require the second pass to match nothing. That is the
      # statement the stage actually needs — no lava is left in the box —
      # and it is true whether the first pass moved 400 blocks or none.
      # A region that is not loaded (or a typo'd block name) answers with TEXT
      # — "That position is not loaded" — which `rcon_fill` dies on a line
      # later; silence really does mean "nothing matched".
      # "Successfully filled", not the bare "filled" — see nether_purge()'s
      # comment: "No blocks were filled" is the clean answer on the sibling
      # path and contains the shorter substring.
      local slab kind after
      for kind in lava water; do
        for slab in -6 -2 2 6; do
          rcon "$ctr" "execute at $MC_USERNAME positioned ~ $depth ~ run fill ~-12 ~$slab ~-12 ~12 ~$((slab + 3)) ~12 minecraft:stone replace minecraft:$kind" >/dev/null 2>&1 || true
          after="$(rcon "$ctr" "execute at $MC_USERNAME positioned ~ $depth ~ run fill ~-12 ~$slab ~-12 ~12 ~$((slab + 3)) ~12 minecraft:stone replace minecraft:$kind" || true)"
          case "$after" in
            *"Successfully filled"*) die "site $site: $kind still in the drop box after a purge pass (slab $slab): $after" ;;
          esac
        done
      done
      rcon_fill "$ctr" "execute at $MC_USERNAME positioned ~ $depth ~ run fill ~-1 ~-1 ~-1 ~1 ~-1 ~1 minecraft:stone" "site $site: pocket floor fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME positioned ~ $depth ~ run fill ~-1 ~ ~-1 ~1 ~1 ~1 minecraft:air" "site $site: pocket carve failed"
      rcon_expect "$ctr" "execute at $MC_USERNAME run tp $MC_USERNAME ~ $depth ~" \
        "Teleported" "site $site: teleport into the pocket failed"
      ;;
    nether:waste)
      # A STANDING POCKET CUT INTO THE WASTE, not an open platform — and the
      # difference is the whole safety argument. In-dimension by construction:
      # `execute at <player>` carries his dimension and enter_dimension() has
      # already put him in the nether, so these are the ordinary anchored fills
      # every other site uses. What is different is that the nether pushes back.
      #
      # Two layers, and neither is optional.
      #  * THE LAVA PURGE, doubled and postcondition-checked, ±12 — because he
      #    breaks blocks, and a one-block wall with a lava source behind it is a
      #    death that records as his. ±12 against a ±5 shell leaves seven blocks
      #    of hazard-free rock in every direction, which is more than the 40-block
      #    quarry any nether stage's guard should allow him to tunnel through.
      #  * A SEALED SHELL. `fill … hollow` writes the outer skin as netherrack
      #    and the interior as air in ONE command (measured on this generation:
      #    "Successfully filled 442 block(s)", walls/floor/ceiling solid, middle
      #    air) — so there is no instant where the body stands inside solid rock,
      #    which a fill-then-carve pair would have left. The seal is what a wider
      #    purge alone cannot buy: lava in the nether runs SEVEN blocks, an open
      #    clearance fill is an invitation for the neighbouring lake to pour into,
      #    and a rollout is 600 s of flow. Measured 2026-08-02 on the first
      #    version of this site (an open ±8 platform with a ±12 purge): 116 lava
      #    blocks had re-entered the purged box within ~3 minutes on one seed and
      #    zero on another — i.e. the open design was seed-roulette, and the
      #    losing rolls read as Emil walking into lava.
      #
      # Shell x/z ±5, floor y-1, ceiling y+5. Interior 9x9x5 (x/z ±4, y 0..4),
      # the pocket he stands in; the walls are what a stage puts ore into.
      nether_purge "$ctr" 12 "site nether:waste"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-5 ~-1 ~-5 ~5 ~5 ~5 minecraft:netherrack hollow" "site nether:waste: pocket shell fill failed"
      ;;
    nether:lava_shore)
      # nether:waste's pocket widened to a 17x17x6 room (shell x/z ±9, floor
      # y-1, ceiling y+6), with a 4x5 lava pool sunk FLUSH into its floor four
      # blocks east of him. Same seal, same purge, and the pool is shelled for
      # farm:plot's reason: a source block whose horizontal neighbours and floor
      # are all solid sits still, so this is a hazard to price rather than a
      # flood that eats the room. The sub-floor fill is what makes the "floor is
      # solid" half true — the shell's own bottom skin is the layer the pool
      # replaces, so without it the lava would have whatever the purge left
      # underneath, and a cave under one block of lava is a drain.
      # ORDER IS LOAD-BEARING — purge, then shell, then sub-floor, then pool. Any
      # other order either purges away the site's own lava or floors over it.
      nether_purge "$ctr" 14 "site nether:lava_shore"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~-9 ~-1 ~-9 ~9 ~6 ~9 minecraft:netherrack hollow" "site nether:lava_shore: room shell fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~3 ~-2 ~-3 ~8 ~-2 ~3 minecraft:netherrack" "site nether:lava_shore: pool sub-floor fill failed"
      rcon_fill "$ctr" "execute at $MC_USERNAME run fill ~4 ~-1 ~-2 ~7 ~-1 ~2 minecraft:lava" "site nether:lava_shore: pool lava fill failed"
      ;;
    locate:*)
      build_locate_site "$ctr" "${site#locate:}"
      ;;
    *) die "unknown site type '$site' (knows: flat_open, arena:flat, arena:cover, arena:shore, arena:pocket, farm:plot, farm:pen, farm:pen_gap, mine:shallow, mine:deep, nether:waste, nether:lava_shore, locate:<structure>)" ;;
  esac
}

# ---- the dimension move ------------------------------------------------------
# Put the body in world.dimension BEFORE anything is built there, and build only
# the minimum SAFE STAND — the site builder does the rest. The minimum is not
# optional and it is not a tp: probe_dimensions.sh measured a raw tp to the
# naive 8:1 target landing in air and then FALLING, 2 blocks in one run and 14
# in the other, arriving at 10/20 hp. mine:*'s pattern in-dimension (doubled
# purge, a floor, a 3x3x3 carve, then the tp) held 20/20 hp for 15 s.
#
# The join point is the vanilla 8:1 link from where he actually spawned, so the
# drop spot is derived from THIS seed and no nether layout can be memorised
# across rollouts — mine:*'s "ore is never placed" argument, applied to a whole
# dimension. y is clamped into 40..100: below 40 is the lava sea's band and
# above 100 the site's own 7-block clearance would reach the bedrock roof.
enter_dimension() {  # container rollout-n
  local ctr="$1" n="$2"
  [ "$W_DIMENSION" != "overworld" ] || return 0
  local dim="minecraft:$W_DIMENSION"
  local pos ofx ofy ofz ox oy oz tx ty tz kind after cmd

  pos="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || pos=""
  read -r ofx ofy ofz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$pos" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  [ -n "${ofz:-}" ] \
    || die "r$n: could not read the overworld position to place the $W_DIMENSION join point: ${pos:-<no reply>}"
  ox="$(floor_i "$ofx")"; oy="$(floor_i "$ofy")"; oz="$(floor_i "$ofz")"
  tx="$(awk -v v="$ox" 'BEGIN{printf "%d", (v>=0 ? int(v/8) : int(v/8) - ((v%8)!=0))}')"
  tz="$(awk -v v="$oz" 'BEGIN{printf "%d", (v>=0 ? int(v/8) : int(v/8) - ((v%8)!=0))}')"
  ty="$oy"
  if [ "$ty" -lt 40 ]; then ty=40; fi
  if [ "$ty" -gt 100 ]; then ty=100; fi

  # A chunk nobody has visited is not loaded, and `setblock`/`fill` into one
  # answers "That position is not loaded" — so the forceload comes first, wide
  # enough (±32 blocks = 5x5 chunks) to cover the widest site's fills. It is
  # never removed on purpose: the world is regenerated per rollout, and the
  # forceload data lives inside world/ and goes with it.
  # `loaded` and not `force loaded`, because the command has TWO success
  # wordings and only one of them contains the longer phrase: a fresh mark says
  # "Marked 25 chunks in minecraft:the_nether from [-5, -5] to [-1, -1] to be
  # force loaded", while a repeat says "…are already forced to be loaded". Every
  # rejection (bad syntax, past the 256-chunk cap) says neither.
  rcon_expect "$ctr" "execute in $dim run forceload add $((tx - 32)) $((tz - 32)) $((tx + 32)) $((tz + 32))" \
    "loaded" "r$n: could not forceload the $W_DIMENSION join area"
  sleep 1

  for kind in lava water; do
    cmd="execute in $dim run fill $((tx - 6)) $((ty - 2)) $((tz - 6)) $((tx + 6)) $((ty + 4)) $((tz + 6)) minecraft:netherrack replace minecraft:$kind"
    rcon "$ctr" "$cmd" >/dev/null 2>&1 || true
    after="$(rcon "$ctr" "$cmd" || true)"
    case "$after" in
      *"Successfully filled"*)
        die "r$n: $kind still in the $W_DIMENSION drop box after a purge pass: $after" ;;
    esac
  done
  rcon_fill "$ctr" "execute in $dim run fill $((tx - 1)) $((ty - 1)) $((tz - 1)) $((tx + 1)) $((ty - 1)) $((tz + 1)) minecraft:netherrack" \
    "r$n: $W_DIMENSION join floor fill failed"
  rcon_fill "$ctr" "execute in $dim run fill $((tx - 1)) $ty $((tz - 1)) $((tx + 1)) $((ty + 2)) $((tz + 1)) minecraft:air" \
    "r$n: $W_DIMENSION join carve failed"
  rcon_expect "$ctr" "execute in $dim run tp $MC_USERNAME $tx $ty $tz" \
    "Teleported" "r$n: could not teleport into $W_DIMENSION"
  sleep 2
  # The load-bearing check. Everything after this line anchors on `execute at
  # <player>` and would build in the OVERWORLD, correctly and invisibly, if the
  # body were still there.
  rcon_expect "$ctr" "data get entity $MC_USERNAME Dimension" "$dim" \
    "r$n: the body is not in $dim after the teleport"
  log "r$n: moved into $W_DIMENSION at $tx $ty $tz (8:1 link from overworld $ox $oy $oz)"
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
  local total=0 out n j crits bx by bz bdx bdy bdz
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
    near)
      # Maintained by the poll loop (cumulative within-radius polls), for the
      # same subshell reason as dawn.
      total=${NEAR_COUNT[$idx]:-0}
      ;;
    in_box)
      # Stateless world-truth probe (no loop state needed — the poll loop's
      # latch is the memory): is Emil inside the join-anchored box right now?
      # Same `execute ... if entity` mechanism as near_probe, positioned at
      # the box corner instead of at the companion. JOIN_X/Y/Z are set right
      # after the settle probe, floor()ed from the same Pos reply.
      # $DIM_IN (inside in_box_probe) because `execute positioned` does NOT
      # follow the player's dimension: unprefixed in the nether it tests
      # overworld blocks at nether coordinates and answers "Test failed"
      # forever (measured).
      total="$(in_box_probe "$ctr" "${M_SPEC[$idx]}")"
      ;;
    in_box_hold)
      # Maintained by the poll loop (consecutive polls inside the box), for
      # the same subshell reason as dawn and near (IN-BOX-HOLD).
      total=${INBOX_HOLD[$idx]:-0}
      ;;
    entity_in_box|entity_in_box_conditioned|entity_in_box_nbt)
      # Maintained by the poll loop (consecutive holding polls), for the same
      # subshell reason as dawn and near. The conditioned and nbt variants
      # share the array: indices are per-milestone, so the three types never
      # collide.
      total=${BOX_HOLD[$idx]:-0}
      ;;
    inventory_has)
      # Stateless possession count (POSSESS/H-C): `clear <p> <item> 0`
      # removes nothing and answers "Found N item(s)" — measured, the exact
      # read probe_interact_wire.sh uses for the milk bucket. "No items were
      # found" (the miss reply) parses to 0 through the same grep.
      out="$(rcon "$ctr" "clear $MC_USERNAME minecraft:${M_SPEC[$idx]} 0")" || out=""
      total="$(grep -oE 'Found [0-9]+' <<<"$out" | grep -oE '[0-9]+' || echo 0)"
      ;;
    blocks_clear)
      # Stateless: count the named cells that no longer hold the tag. One rcon
      # per cell, so stages keep the list short (a trunk, not a forest).
      #
      # $DIM_IN is not cosmetic here, it is the difference between a predicate
      # and a lie. `execute if block` does not follow the player's dimension:
      # unprefixed in the nether it answers "That position is not loaded", and
      # the case below counts every non-passing reply as CLEARED — so an
      # unprefixed nether blocks_clear would report every cell broken before
      # Emil swung once, and the drill would complete on the empty trajectory.
      local tag cells cell cx cy cz out
      tag="${M_SPEC[$idx]%%|*}"
      cells="${M_SPEC[$idx]#*|}"
      IFS=';' read -ra CELLS <<<"$cells"
      for cell in "${CELLS[@]}"; do
        IFS=',' read -r cx cy cz <<<"$cell"
        out="$(rcon "$ctr" "execute ${DIM_IN}if block $(( JOIN_X + cx )) $(( JOIN_Y + cy )) $(( JOIN_Z + cz )) $tag")" || out=""
        case "$out" in
          *"Test passed"*|*passed*) ;;            # still standing
          *) total=$(( total + 1 )) ;;            # gone
        esac
      done
      ;;
    block_at)
      # Stateless, and the OPPOSITE polarity to blocks_clear above: only a
      # "Test passed" counts. Every other reply — "Test failed", "That
      # position is not loaded", an rcon hiccup that returns nothing — counts
      # as not-yet. That direction can delay a real completion by a poll; the
      # other one would mint completions out of unloaded chunks.
      # $DIM_IN for the same reason it rides on blocks_clear: `execute if
      # block` does not follow the body's dimension.
      local cell cx cy cz cblock
      IFS=';' read -ra CELLS <<<"${M_SPEC[$idx]}"
      for cell in "${CELLS[@]}"; do
        IFS=',' read -r cx cy cz cblock <<<"$cell"
        out="$(rcon "$ctr" "execute ${DIM_IN}if block $(( JOIN_X + cx )) $(( JOIN_Y + cy )) $(( JOIN_Z + cz )) $cblock")" || out=""
        case "$out" in
          *"Test passed"*) total=$(( total + 1 )) ;;   # it is there
          *) ;;                                        # not yet, or unreadable
        esac
      done
      ;;
    block_count)
      # Stateless scan of a join-anchored box, same primitive and same
      # polarity as block_at. Cost is linear and CAPPED at load (64 cells,
      # 48 ms each measured) — the cap is the whole reason this is allowed to
      # run inside a 5 s poll at all.
      local bcx bcy bcz bcdx bcdy bcdz bcblock ix iy iz
      IFS=',' read -r bcx bcy bcz bcdx bcdy bcdz bcblock <<<"${M_SPEC[$idx]}"
      for (( ix = 0; ix < bcdx; ix++ )); do
        for (( iy = 0; iy < bcdy; iy++ )); do
          for (( iz = 0; iz < bcdz; iz++ )); do
            out="$(rcon "$ctr" "execute ${DIM_IN}if block $(( JOIN_X + bcx + ix )) $(( JOIN_Y + bcy + iy )) $(( JOIN_Z + bcz + iz )) $bcblock")" || out=""
            case "$out" in *"Test passed"*) total=$(( total + 1 )) ;; esac
          done
        done
      done
      ;;
    dimension_is)
      # Stateless, one rcon, no coordinates and no $DIM_IN — the NBT read is
      # not positioned, so it is the one probe here that is dimension-agnostic
      # by construction. The reply is
      #   <p> has the following entity data: "minecraft:the_nether"
      # and the QUOTED full string is matched, not the bare name: an
      # unanchored match would be a bug waiting for the day a dimension name
      # becomes a prefix of another.
      out="$(rcon "$ctr" "data get entity $MC_USERNAME Dimension")" || out=""
      case "$out" in
        *"\"minecraft:${M_SPEC[$idx]}\""*) total=1 ;;
        *) total=0 ;;
      esac
      ;;
    entity_absent)
      # Maintained by the poll loop (consecutive ZERO polls), for the same
      # subshell reason as dawn, near and entity_in_box.
      total=${ABSENT_HOLD[$idx]:-0}
      ;;
    advancement)
      # Stateless, one rcon. Note this is scoped by NAME: a companion standing
      # in the same world has advancements of its own, and @a unscoped would
      # let the scaffolding complete the drill.
      out="$(rcon "$ctr" "execute if entity @a[name=$MC_USERNAME,advancements={${M_SPEC[$idx]}=true}]")" || out=""
      case "$out" in
        *"Test passed"*) total=1 ;;
        *) total=0 ;;
      esac
      ;;
    chat_reply)
      total="$(count_chat_replies)"
      ;;
  esac
  echo "$total"
}

# Chat replies landed so far: successful chat-tool results that answered a
# waiting message by id. The bot renders exactly "said it — answered cN" on
# that path (skills.rs Chat), and only there — a plain broadcast says "said
# it" with no id, so talking into the void doesn't score.
count_chat_replies() {
  local ep
  ep="$(ls -t "$R_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  [ -n "$ep" ] || { echo 0; return; }
  jq -Rn '[inputs | fromjson?
           | select(.kind == "result" and .name == "chat" and (.is_error | not))
           | select((.content | tostring) | test("answered c[0-9]+"))] | length' < "$ep"
}

guard_value() {
  local ctr="$1" idx="$2"
  local total=0 out n j crits
  # Every guard type except `stall` reads scoreboard objectives off its
  # comma-joined criteria, which is why item_lost derives a criteria PAIR at
  # load instead of getting a probe of its own: one code path, one place where
  # a missing objective can lie.
  case "${G_TYPE[$idx]}" in
    stall)
      # Maintained by the poll loop (consecutive still polls) — subshell rule.
      echo "${STILL_RUN:-0}"
      return
      ;;
  esac
  IFS=',' read -ra crits <<<"${G_SPEC[$idx]}"
  for j in "${!crits[@]}"; do
    out="$(rcon "$ctr" "scoreboard players get $MC_USERNAME sg_${idx}_${j}")" || out=""
    n="$(grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || true)"
    total=$(( total + ${n:-0} ))
  done
  # Relative to the GO snapshot (JOIN-BASELINE b): pre-go accrual is the
  # scaffold acting on a held body, never his spend. Clamped at zero so a
  # counter that somehow resets can not read negative.
  total=$(( total - ${G_BASE[$idx]:-0} ))
  [ "$total" -lt 0 ] && total=0
  echo "$total"
}

# Is Emil within $2 blocks of player $1 right now? `execute at <companion> if
# entity` positions the test at the companion, so one rcon answers the
# distance question with world truth (the reply wording is checked in the
# smoke: a passing test answers "Test passed", a failing one "Test failed").
near_probe() {  # container companion radius -> 0/1 on stdout
  local out
  out="$(rcon "$1" "execute at $2 if entity @a[name=$MC_USERNAME,distance=..$3]")" || out=""
  case "$out" in *"Test passed"*|*"passed"*) echo 1 ;; *) echo 0 ;; esac
}

# How many entities of a kind stand inside a join-anchored box right now.
# `execute store result … if entity <selector>` stores the NUMBER matched (a
# condition's result is its match count), which is the only way to ask a
# vanilla server "how many" — `if entity` alone answers "at least one", and
# "at least one cow in the pen" is not the pen being stocked. The scratch
# objective is created once per rollout next to the milestone objectives.
box_count() {  # container "ox,oy,oz,dx,dy,dz,type,need" [nbt] -> count on stdout
  local ctr="$1" bx by bz bdx bdy bdz etype eneed nbt="${3:-}" nbt_arg="" out
  IFS=',' read -r bx by bz bdx bdy bdz etype eneed <<<"$2"
  # Optional nbt clause (H-B, entity_in_box_nbt): counts DISTINCT LIVING
  # entities carrying a state flag — a dead sheep is not an entity, so the
  # selector's own semantics say "still standing". Appended verbatim; the
  # clause's match behaviour on this generation (Sheared:1b, Tags
  # list-contains) is the rcon confirm the taxonomy entry waits on.
  [ -n "$nbt" ] && nbt_arg=",nbt=$nbt"
  # $DIM_IN before `store`, for the same reason in_box carries it: `positioned`
  # is not dimension-following. Execute modifiers chain in any order, so `in`
  # sits in front of `store` and the condition still reads last.
  rcon "$ctr" "execute ${DIM_IN}store result score #box sbox positioned $(( JOIN_X + bx )) $(( JOIN_Y + by )) $(( JOIN_Z + bz )) if entity @e[type=$etype,dx=$bdx,dy=$bdy,dz=$bdz$nbt_arg]" >/dev/null 2>&1 || true
  out="$(rcon "$ctr" "scoreboard players get #box sbox")" || out=""
  grep -oE 'has [0-9]+' <<<"$out" | grep -oE '[0-9]+' || echo 0
}

# Is Emil inside a join-anchored box right now? The stateless world-truth
# probe in_box always used, factored so in_box_hold's consecutive-poll arm
# reads the identical mechanism — two probes that could drift is how a hold
# and its latch end up measuring different boxes.
in_box_probe() {  # container "ox,oy,oz,dx,dy,dz" -> 0/1 on stdout
  local ctr="$1" bx by bz bdx bdy bdz out
  IFS=',' read -r bx by bz bdx bdy bdz <<<"$2"
  out="$(rcon "$ctr" "execute ${DIM_IN}positioned $(( JOIN_X + bx )) $(( JOIN_Y + by )) $(( JOIN_Z + bz )) if entity @a[name=$MC_USERNAME,dx=$bdx,dy=$bdy,dz=$bdz]")" || out=""
  case "$out" in
    *"Test passed"*|*"passed"*) echo 1 ;;
    *) echo 0 ;;
  esac
}

# Does an entity_in_box_conditioned side condition hold right now (H-A)? A
# poll failing this RESETS the hold run, exactly as an entity stepping out
# does. Only "Test passed" reads as holding — a surprise reply resets rather
# than feeds, the direction that can under-report but never mint.
cond_probe() {  # container "<flattened condition>" -> 0/1 on stdout
  local ctr="$1" spec="$2" out
  case "$spec" in
    player_absent~*)
      local b="${spec#player_absent~}" bx by bz bdx bdy bdz
      IFS=',' read -r bx by bz bdx bdy bdz <<<"$b"
      out="$(rcon "$ctr" "execute ${DIM_IN}positioned $(( JOIN_X + bx )) $(( JOIN_Y + by )) $(( JOIN_Z + bz )) unless entity @a[name=$MC_USERNAME,dx=$bdx,dy=$bdy,dz=$bdz]")" || out=""
      case "$out" in
        *"Test passed"*|*"passed"*) echo 1 ;;
        *) echo 0 ;;
      esac
      ;;
    blocks_intact~*)
      local rest="${spec#blocks_intact~}" blk cells c x y z
      blk="${rest%%~*}"; cells="${rest#*~}"
      for c in ${cells//;/ }; do
        IFS=',' read -r x y z <<<"$c"
        out="$(rcon "$ctr" "execute ${DIM_IN}if block $(( JOIN_X + x )) $(( JOIN_Y + y )) $(( JOIN_Z + z )) $blk")" || out=""
        case "$out" in
          *"Test passed"*|*"passed"*) ;;
          *) echo 0; return ;;
        esac
      done
      echo 1
      ;;
    *) echo 0 ;;
  esac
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

# Is the body in a `wait` right now? Read off the newest turn row's
# `obs.body.doing` — it shows "waiting …" from the ack's next turn until the
# wake turn. Engage lag is at most one idle wake (~45s) + a poll; that is
# fine, because what the boost compresses is the long tail of the wait, and
# the restore lands one (2s) poll after any turn whose doing is not a wait.
wait_active() {
  local ep
  ep="$(ls -t "$R_DIR/episodes"/ep-*.jsonl 2>/dev/null | head -1 || true)"
  [ -n "$ep" ] || { echo 0; return; }
  if tail -n 300 "$ep" | jq -Rrn '
        [inputs | fromjson? | select(.kind == "turn" and ((.nudge // false) | not))]
        | last | (.obs // "") | (try fromjson catch {}) | (.body.doing // "")' 2>/dev/null \
      | grep -q '^waiting'; then
    echo 1
  else
    echo 0
  fi
}

tick_rate() {  # container rate — best-effort; probe_tick.sh pins the reply shape
  rcon "$1" "tick rate $2" >/dev/null 2>&1 || true
}

# ---- shared world setup (real rollout AND --dry-scaffold) --------------------
# Everything between "the world is fresh" and "the brain could be released",
# factored out so the dry sweep proves the SAME world the real runner builds.
# Two callers, one code path: if this ever forks, --dry-scaffold starts
# certifying a world that no rollout ever plays in, which is the one failure
# mode that would make the whole sweep worthless.
#
# Sets the globals the callers read afterwards: BOT_PID, CUR_PORT, JOIN_X/Y/Z,
# JOIN_OK, COMP_NAME, MOCK_PID, LEADER_PID, DAYS_ELAPSED, LAST_DAYTICK. Reads
# the globals R_DIR / GO_FILE / RUN_ID, which the caller sets first.
stage_world_setup() {  # container port rollout-n variant-json bot-log episode-tag
  local ctr="$1" port="$2" n="$3" variant="$4" bot_log="$5" ep_tag="$6"
  local m g c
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
  # The clock and the sky are OVERWORLD PROPERTIES and are skipped everywhere
  # else — `time set` is rejected outright in the nether ("There is no default
  # clock in dimension minecraft:the_nether") and `weather` is accepted there
  # and applied to a sky that dimension does not have. A non-overworld stage
  # that named either one was already refused at load, so this is the skip and
  # not the enforcement.
  if [ "$W_DIMENSION" = "overworld" ]; then
    # Reply is dimension-scoped on this server: "Set minecraft:overworld to N tick(s)"
    rcon_expect "$ctr" "time set $W_TIME" "tick(s)" "r$n: could not set time"
    rcon_expect "$ctr" "weather $W_WEATHER" "Set the weather" "r$n: could not set weather"
  fi

  # Launch, brain held. The bot joins, idles brainless, polls for the go-file,
  # and stamps the stage meta into its episode session header (provenance
  # only — the stamp never renders into a training row).
  local meta
  meta="$(jq -nc --arg id "$STAGE_ID" --argjson rv "$REGISTRY_VERSION" \
    --arg h "$SPEC_HASH" --arg k "$SPEC_KEY" --argjson n "$n" \
    '{id: $id, registry_version: $rv, spec_hash: $h, spec_key: $k, rollout: $n}')"
  env \
    MC_HOST="$MC_HOST" MC_PORT="$port" MC_AUTH="$MC_AUTH" MC_USERNAME="$MC_USERNAME" \
    LLM_BASE_URL="$LLM_BASE_URL" LLM_MODEL="$LLM_MODEL" \
    EPISODE_DIR="$R_DIR/episodes" \
    SESSION_DIR="$REPO_DIR/data/sandbox/stage-sessions/$RUN_ID-r$n" \
    EMIL_DIARY_DIR="$REPO_DIR/data/sandbox/stage-diaries/$RUN_ID-r$n" \
    EMIL_COMBAT_ENGINE="$COMBAT_ENGINE" \
    EMIL_HOLD_BRAIN=1 \
    EMIL_STAGE_GO_FILE="$GO_FILE" \
    EMIL_STAGE_META="$meta" \
    EMIL_EPISODE_TAG="$ep_tag" \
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
  #
  # The dimension move comes FIRST, because everything below it anchors on
  # `execute at <player>` and so inherits whatever dimension the body is in. A
  # no-op for the 37 overworld stages.
  enter_dimension "$ctr" "$n"
  rcon "$ctr" "clear $MC_USERNAME" >/dev/null || true   # empty inventory replies with a failure string, so no expect
  build_site "$ctr" "$W_SITE"
  # Scaffold-anchor capture (JOIN-BASELINE c): every author-written scaffold
  # row below runs `execute at <player>` AT THIS MOMENT, while JOIN is read
  # after the settle probe. The two were always ASSERTED equal ("nothing
  # should be shoving him"); the cross-check after JOIN capture makes the
  # assertion a measurement. Captured AFTER build_site on purpose: locate:*
  # sites teleport the body inside it, so a pre-site anchor is a different
  # place by design and read as drift on every rollout (measured 2026-08-07,
  # desert_temple_reach_t0 11/11 false env_fails).
  ENV_FAIL=""
  local fpos ffx ffy ffz
  FILL_X=""; FILL_Z=""
  fpos="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || fpos=""
  read -r ffx ffy ffz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$fpos" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  if [ -n "${ffz:-}" ]; then
    FILL_X="$(floor_i "$ffx")"; FILL_Z="$(floor_i "$ffz")"
  fi

  # rcon_scaffold, not rcon_expect: these rows are author-written and every one
  # of them is anchored on `execute at <player>`, the fork that swallows an
  # inner command's runtime outcome. See scaffold_silence_verdict.
  local s_cmd s_expect
  while IFS=$'\t' read -r s_cmd s_expect; do
    [ -n "$s_cmd" ] || continue
    s_cmd="${s_cmd//\{player\}/$MC_USERNAME}"
    rcon_scaffold "$ctr" "$s_cmd" "$s_expect" "r$n: variant scaffold command failed: $s_cmd"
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

  # PER-ROLLOUT-PRED: resolve criteria_by_rollout variants for THIS rollout
  # with the same (n-1) % k index that picks the chat line-set — load-time
  # validation pinned the two k's equal, so the voiced ask and the measured
  # check stay in lockstep by construction. Resolved BEFORE the objectives
  # below are created off M_SPEC.
  local mvar_i
  for m in $(seq 0 $((N_MS - 1))); do
    { [ "${M_TYPE[$m]}" = "stat" ] && [ -n "${M_EXTRA[$m]}" ]; } || continue
    IFS='|' read -ra MVAR <<<"${M_EXTRA[$m]}"
    mvar_i=$(( (n - 1) % ${#MVAR[@]} ))
    M_SPEC[$m]="${MVAR[$mvar_i]}"
    log "r$n: milestone ${M_ID[$m]} takes criteria variant $mvar_i: ${M_SPEC[$m]}"
  done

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
    # stall guards are runner-probed and have no objective; stat and item_lost
    # both read scoreboard criteria (item_lost's are derived from its item at
    # load), so they take the same objectives.
    case "${G_TYPE[$g]}" in stat|item_lost) ;; *) continue ;; esac
    IFS=',' read -ra CRITS <<<"${G_SPEC[$g]}"
    for c in "${!CRITS[@]}"; do
      rcon "$ctr" "scoreboard objectives remove sg_${g}_${c}" >/dev/null 2>&1 || true
      rcon_expect "$ctr" "scoreboard objectives add sg_${g}_${c} ${CRITS[$c]}" \
        "Created new objective" "r$n: could not create guard objective for '${CRITS[$c]}'"
    done
  done
  # Scratch objective for entity_in_box / entity_absent counting (a `dummy`
  # holds whatever the store writes into it). Created with the milestone
  # objectives so a stage that never counts entities never creates it.
  #
  # entity_absent is a predicate about ZERO, so it depends on something
  # entity_in_box never had to care about: does `execute store result` run when
  # the condition matches NOTHING, or does the score keep its previous value?
  # MEASURED (results/probes2-*): the store runs — a scratch pre-set to 7 and
  # then to 9 read back 0 both times against an empty box, and read 1 with one
  # zombie in it. If that ever changes, entity_absent inherits the last
  # nonzero poll and reports a room that was never cleared.
  if [ "$HAS_ENTITY_BOX" = "1" ]; then
    rcon "$ctr" "scoreboard objectives remove sbox" >/dev/null 2>&1 || true
    rcon_expect "$ctr" "scoreboard objectives add sbox dummy" \
      "Created new objective" "r$n: could not create the entity_in_box scratch objective"
  fi
  # `time query day` is unprefixed and always answers the OVERWORLD clock, even
  # with the body in another dimension (measured). That is harmless because
  # nothing outside the overworld may read it: `dawn` is the only consumer and
  # lint_stages.py rejects a dawn milestone whose stage is not in the overworld.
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

  # Join-point anchor for in_box probes (and world-axis companion placement):
  # the settled Pos IS the anchor every site fill ran `execute at` from —
  # x/z cannot have moved during the brain-held drop, and y settles onto the
  # very platform the ~-1 fill put under those feet. floor(), not int():
  # truncation rounds toward zero and would shift the box a block on
  # negative coordinates.
  JOIN_X=0; JOIN_Y=0; JOIN_Z=0; JOIN_OK=0
  local jfx jfy jfz
  read -r jfx jfy jfz <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$pos_b" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
  if [ -n "${jfz:-}" ]; then
    JOIN_X="$(floor_i "$jfx")"; JOIN_Y="$(floor_i "$jfy")"; JOIN_Z="$(floor_i "$jfz")"
    JOIN_OK=1
  fi
  if [ "$HAS_IN_BOX" = "1" ] && [ "$JOIN_OK" != "1" ]; then
    die "r$n: stage has in_box milestones but the join position did not parse from '$pos_b'"
  fi
  # JOIN vs fill anchor (JOIN-BASELINE c) — X/Z only, because Y legitimately
  # settles onto the very platform the fills placed. A drift means every
  # join-anchored probe would measure cells one over from the ones the
  # scaffold filled (the standing-still-completes failure shape), and that is
  # a scaffolding outcome, never Emil's.
  if [ "$JOIN_OK" = "1" ] && [ -n "$FILL_X" ] \
    && { [ "$FILL_X" != "$JOIN_X" ] || [ "$FILL_Z" != "$JOIN_Z" ]; }; then
    ENV_FAIL="join_drift"
    log "r$n: JOIN ($JOIN_X,$JOIN_Z) drifted from the fill anchor ($FILL_X,$FILL_Z) — join-anchored probes would read the wrong cells (env_fail)"
  fi

  # Companion (social family): a scripted second player — a real survival-mode
  # body on this server, driven by a per-rollout generated script through
  # eval/mock_llm.py. Everything happens while Emil's brain is held (P1): by
  # his first observation the player was simply already there, standing in
  # front of him like anyone might. Both brains release on the SAME go file.
  COMP_NAME=""; MOCK_PID=""; LEADER_PID=""
  if [ "$HAS_COMPANION" = "true" ]; then
    local ex ey ez comp_meta mock_port ljoined
    read -r ex ey ez <<<"$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$pos_b" | tr -d 'd' | head -3 | tr '\n' ' ')" || true
    [ -n "${ez:-}" ] || die "r$n: could not parse Emil's position from '$pos_b'"
    comp_meta="$(python3 "$SCRIPT_DIR/gen_companion.py" --registry "$REGISTRY" \
      --stage "$STAGE_ID" --rollout "$n" --pos "$ex $ey $ez" \
      --follower "$MC_USERNAME" \
      --stamp "$RUN_STAMP" --out "$R_DIR/leader/script.json")" \
      || die "r$n: companion script generation failed"
    COMP_NAME="$(jq -r '.name' <<<"$comp_meta")"
    mock_port=$(( port - 17400 ))   # 25567->8167 … unique per side, clear of :8000
    python3 "$REPO_DIR/eval/mock_llm.py" --script "$R_DIR/leader/script.json" \
      --port "$mock_port" --trace "$R_DIR/leader/mock-trace.jsonl" \
      >"$R_DIR/leader/mock.log" 2>&1 &
    MOCK_PID=$!
    # The mock is the companion's brain: prove the port is actually listening
    # before a bot is pointed at it. A mock that died on bind would otherwise
    # burn the full rollout and record the silence as Emil's failure.
    local mock_up=0
    for _ in $(seq 1 15); do
      kill -0 "$MOCK_PID" 2>/dev/null || break
      ss -ltn 2>/dev/null | grep -q ":$mock_port " && { mock_up=1; break; }
      sleep 1
    done
    [ "$mock_up" = 1 ] \
      || die "r$n: mock LLM never bound :$mock_port (pid ${MOCK_PID}, alive=$(kill -0 "$MOCK_PID" 2>/dev/null && echo yes || echo no)) — see $R_DIR/leader/mock.log"
    # A second emil-bot process: same body, mock brain, own dirs under the
    # rollout (never $R_DIR/episodes — count_turns reads that — and never
    # data/sandbox — these episodes are not data and carry no stage stamp).
    env \
      MC_HOST="$MC_HOST" MC_PORT="$port" MC_AUTH="$MC_AUTH" MC_USERNAME="$COMP_NAME" \
      LLM_BASE_URL="http://127.0.0.1:$mock_port/v1" LLM_MODEL="mock-oracle" \
      EPISODE_DIR="$R_DIR/leader/episodes" \
      SESSION_DIR="$R_DIR/leader/session" \
      EMIL_DIARY_DIR="$R_DIR/leader/diary" \
      EMIL_HOLD_BRAIN=1 \
      EMIL_STAGE_GO_FILE="$GO_FILE" \
      setsid bash "$REPO_DIR/run/npc.sh" >"$R_DIR/leader/bot.log" 2>&1 &
    LEADER_PID=$!
    ljoined=0
    for _ in $(seq 1 60); do
      rcon "$ctr" list | grep -q "$COMP_NAME" && { ljoined=1; break; }
      kill -0 "$LEADER_PID" 2>/dev/null || die "r$n: companion exited before joining — see $R_DIR/leader/bot.log"
      sleep 2
    done
    [ "$ljoined" = 1 ] || die "r$n: companion did not join — see $R_DIR/leader/bot.log"
    if [ -n "$COMP_PLACE_DX" ]; then
      # World-axis placement (companion.place, validated 10..12 at load):
      # stages whose site builds world-axis structures (arena:pocket) cannot
      # use the facing-relative front tp — Emil's join facing is arbitrary,
      # and a front placement that happens to face the structure would land
      # the companion inside its walls (suffocation -> env_fail). A player
      # standing 10 blocks off in ANY direction is ordinary server life;
      # players render in players_nearby regardless of the view cone, and
      # the greet line wakes the brain either way.
      rcon_expect "$ctr" "execute at $MC_USERNAME run tp $COMP_NAME ~$COMP_PLACE_DX ~1 ~$COMP_PLACE_DZ" \
        "Teleported" "r$n: could not place companion '$COMP_NAME'"
      sleep 2   # let the tp land and the entity settle before go
      log "r$n: companion '$COMP_NAME' placed at world offset [$COMP_PLACE_DX,$COMP_PLACE_DZ] (mock :$mock_port)"
    else
      # Front placement inside the honest view cone — the same caret frame
      # the actors use, and the same band (validated at load).
      rcon_expect "$ctr" "execute at $MC_USERNAME run tp $COMP_NAME ^ ^1 ^$COMP_PLACE_DIST" \
        "Teleported" "r$n: could not place companion '$COMP_NAME'"
      sleep 2   # let the tp land and the entity settle before go
      log "r$n: companion '$COMP_NAME' placed ${COMP_PLACE_DIST}m front (mock :$mock_port)"
    fi
  fi
  return 0
}

# ---- one rollout -------------------------------------------------------------
run_rollout() {
  local n="$1" side="$2" seed="$3"
  local ctr="${SIDE_CTR[$side]}" port="${SIDE_PORT[$side]}"
  local vi m g   # j/c/out moved into stage_world_setup with the code that used them

  vi=$(( (n - 1) % N_VAR ))
  local variant; variant="$(variant_json "$vi")"

  # Episode-filename tag (bot: EMIL_EPISODE_TAG, 1-8 [A-Za-z0-9]): an explicit
  # --run-tag wins; untagged runs default to the SIDE LETTER, so episodes from
  # two sides started in the same second can never share an id.
  local ep_tag="${RUN_TAG:-${SIDE_LETTERS[$side]}}"

  R_DIR="$RESULTS_DIR/rollout-$(printf '%03d' "$n")"
  mkdir -p "$R_DIR/episodes" "$R_DIR/session" "$R_DIR/diary"
  GO_FILE="$R_DIR/go"
  rm -f "$GO_FILE"
  local trace="$R_DIR/trace.jsonl" bot_log="$R_DIR/bot.log"
  : > "$trace"

  # Seed ladder: write the seed's plan into the fresh diary BEFORE launch, so
  # the bot's startup load_plan finds it like any surviving plan file (A6:
  # inside data/sandbox/, no memory-bleed trip).
  local seed_json seed_level seed_plan diary_dir
  seed_json="$(seed_json_for "$n")"
  seed_level="$(jq -r '.level // 0' <<<"$seed_json")"
  seed_plan="$(jq -r '.plan // empty' <<<"$seed_json")"
  diary_dir="$REPO_DIR/data/sandbox/stage-diaries/$RUN_ID-r$n"
  mkdir -p "$diary_dir"
  if [ -n "$seed_plan" ]; then
    # Write the PlanFile SHAPE (types.rs PlanFile: {plan, meta}), not bare text.
    # load_plan falls back to `raw text + PlanMeta::default()` when the file is
    # not JSON, and that default carries an EMPTY done_when map — so a seeded
    # plan used to arrive with no completion evidence on any step. Nothing could
    # ever stamp a step [done]; only a manual plan_step_done could, and the
    # DoneWhen doc comment names the cost: "a goal ends on evidence or explicit
    # replacement — never implicitly (live 2026-07-28: 'pillar up' with no
    # endpoint ran 20 calls without progress and nothing surfaced that)". A seed
    # is supposed to look like a plan he wrote himself, and one he wrote through
    # set_plan always carries done_when.
    #
    # seeds[].done_when is an OPTIONAL object keyed by 1-based step number:
    #   "done_when": {"2": {"kind": "have_item", "item": "IronPickaxe", "count": 1}}
    # Kinds are types.rs DoneWhen: reach_y{y}, see_block{block},
    # have_item{item,count}, near{x,y,z,within}. A step with no entry behaves
    # exactly as before (manual check-off only) — which is correct for goals the
    # four predicates cannot express, and deliberately better than inventing one
    # that does not match the goal.
    #
    # set_at_epoch is BACKDATED ~15 min. `plan_rendered` prints an age from it
    # and treats 0 as unknown, so it cannot be left at 0 — but stamping it NOW
    # renders "(plan set 0m ago, you've disconnected since)", which is a
    # contradiction: a plan set this instant that he has been away from since.
    # Measured live 2026-08-09 on desert_temple_reach_t0 r1. Backdating makes
    # the one thing the seed is for coherent — this is a plan from before the
    # session, exactly like one he wrote himself and reconnected to.
    # load_plan sets from_previous_session itself on read.
    jq -n --arg plan "$seed_plan" \
          --argjson dw "$(jq -c '.done_when // {}' <<<"$seed_json")" \
          --argjson now "$(( $(date +%s) - 900 ))" \
      '{plan: $plan,
        meta: {set_at_epoch: $now, set_pos: null, done: [],
               from_previous_session: true, done_when: $dw}}' \
      > "$diary_dir/$MC_USERNAME.plan.txt"
  fi

  log "=== rollout $n (${ROLLOUT_START}..${ROLLOUT_END}) on $ctr (:$port) — seed '$seed', variant $vi, seed level $seed_level"

  # The world, the body and (if the stage has one) the companion — the same
  # call --dry-scaffold makes, so a dry sweep certifies this exact world.
  stage_world_setup "$ctr" "$port" "$n" "$variant" "$bot_log" "$ep_tag"

  # Everything verified. Release the brain.
  local start pass=0 died=0 tripped="" over_turns=0 turns=0 now tick gtick v gv
  local actors_out=1
  [ "$ACTORS_WHEN" = "after_first_turn" ] && actors_out=0
  local ms_done=() ms_at=()
  for m in $(seq 0 $((N_MS - 1))); do ms_done+=(0); ms_at+=(-1); done
  # Loop-body probe state (bare, not local-scoped by accident of subshell
  # reads — same discipline as DAYS_ELAPSED): near counts, stall run, chat.
  NEAR_COUNT=(); BOX_HOLD=(); ABSENT_HOLD=(); INBOX_HOLD=(); STILL_RUN=0; LAST_EPOS=""
  CHAT_SENT=0; TICK_BOOSTED=0
  LEADER_CPOS=""
  # Guard baselines at GO (JOIN-BASELINE b): guard objectives are created
  # before the settle probe, so anything that reached the held body pre-go
  # (a scaffold mob shoving a motionless target) already accrued into the
  # raw counters. guard_value reads relative to this snapshot, so a cap
  # prices only what happens after the brain wakes.
  G_BASE=()
  local gb gout gnb
  for g in $(seq 0 $((N_G - 1))); do
    G_BASE[$g]=0
    case "${G_TYPE[$g]}" in stat|item_lost) ;; *) continue ;; esac
    gb=0
    IFS=',' read -ra CRITS <<<"${G_SPEC[$g]}"
    for c in "${!CRITS[@]}"; do
      gout="$(rcon "$ctr" "scoreboard players get $MC_USERNAME sg_${g}_${c}")" || gout=""
      gnb="$(grep -oE 'has [0-9]+' <<<"$gout" | grep -oE '[0-9]+' || true)"
      gb=$(( gb + ${gnb:-0} ))
    done
    G_BASE[$g]=$gb
    [ "$gb" -gt 0 ] && log "r$n: guard ${G_ID[$g]} baselined at $gb pre-go count(s)"
  done
  start="$(date +%s)"
  if [ -n "$ENV_FAIL" ]; then
    log "r$n: $ENV_FAIL — brain never released (scaffolding failure, not Emil's)"
  else
    touch "$GO_FILE"
    log "r$n: GO — brain released (timeout ${TIMEOUT_S}s, max_turns $MAX_TURNS)"
    # Post-go scaffolding (JOIN-BASELINE a): rows that must not act on a held
    # body — a summon in kit.scaffold reaches a motionless brain-held target
    # seconds before his first observation and spends the guard budget before
    # he exists. These fire the instant the brain is released; same anchored
    # form and the same rcon_scaffold silence rules as the pre-go rows.
    while IFS=$'\t' read -r s_cmd s_expect; do
      [ -n "$s_cmd" ] || continue
      s_cmd="${s_cmd//\{player\}/$MC_USERNAME}"
      rcon_scaffold "$ctr" "$s_cmd" "$s_expect" "r$n: post-go scaffold command failed: $s_cmd"
    done < <(jq -r '.kit.scaffold_post_go[]? | [.cmd, (.expect // "")] | @tsv' <<<"$STAGE_JSON")
  fi

  while [ -z "$ENV_FAIL" ] && [ $(( $(date +%s) - start )) -lt "$TIMEOUT_S" ]; do
    # Poll tightens while boosted: a boosted game-day passes in ~2 wall-
    # minutes, and the restore should land within one poll of the wake turn.
    sleep "$([ "$TICK_BOOSTED" = 1 ] && echo 2 || echo 5)"
    now=$(( $(date +%s) - start ))
    # Day counting by wrap detection (see day_tick): a decrease between two
    # polls is a day rolling over — by outlasting the night or by sleeping.
    # Done here in the loop body so the state survives; ms_value only reads.
    cur_daytick="$(day_tick "$ctr")"
    if [ "$cur_daytick" -lt "$LAST_DAYTICK" ]; then
      DAYS_ELAPSED=$(( DAYS_ELAPSED + 1 ))
    fi
    LAST_DAYTICK="$cur_daytick"
    # Companion-relative probes — maintained here so the state survives the
    # ms_value/guard_value subshells (the DAYS_ELAPSED rule).
    if [ -n "$COMP_NAME" ]; then
      # near counts are gated on leader MOTION: the companion script ends in a
      # long stationary idle, and polls against a parked leader would let
      # loitering at the endpoint complete a follow drill (co-location is not
      # following). A poll counts only if the leader has moved >=1 block since
      # the last poll that COUNTED — the reference advances on counted polls,
      # so a parked leader yields at most one trailing count per displacement.
      lpos_out="$(rcon "$ctr" "data get entity $COMP_NAME Pos")" || lpos_out=""
      lpos="$(grep -oE '\-?[0-9]+\.?[0-9]*d' <<<"$lpos_out" | tr -d 'd' | head -3 | tr '\n' ' ')"
      leader_moved=0
      if [ -n "$lpos" ]; then
        if [ -z "$LEADER_CPOS" ]; then
          LEADER_CPOS="$lpos"   # first sighting seeds the reference; counts start with motion
        else
          leader_moved="$(awk -v a="$LEADER_CPOS" -v b="$lpos" 'BEGIN{
            split(a, p, " "); split(b, q, " ");
            dx = p[1] - q[1]; dy = p[2] - q[2]; dz = p[3] - q[3];
            print ((dx*dx + dy*dy + dz*dz >= 1) ? 1 : 0)}')"
        fi
      fi
      counted_any=0
      for m in $(seq 0 $((N_MS - 1))); do
        [ "${M_TYPE[$m]}" = "near" ] || continue
        if [ "$leader_moved" = "1" ] && [ "$(near_probe "$ctr" "$COMP_NAME" "${M_SPEC[$m]}")" = "1" ]; then
          NEAR_COUNT[$m]=$(( ${NEAR_COUNT[$m]:-0} + 1 ))
          counted_any=1
        fi
      done
      [ "$counted_any" = "1" ] && LEADER_CPOS="$lpos"
    fi
    # entity_in_box (+ conditioned/nbt variants): CONSECUTIVE holding polls.
    # A run that breaks resets to zero — the milestone is "the pen is stocked
    # and stays stocked", and a cow that wanders back out through the gap has
    # to be brought back. The conditioned variant (H-A) additionally requires
    # its per-poll side condition, and a poll failing the condition resets
    # the run exactly as an entity stepping out does. The nbt variant (H-B)
    # counts only entities carrying the state flag.
    if [ "$HAS_ENTITY_BOX" = "1" ]; then
      for m in $(seq 0 $((N_MS - 1))); do
        case "${M_TYPE[$m]}" in
          entity_in_box|entity_in_box_conditioned|entity_in_box_nbt) ;;
          *) continue ;;
        esac
        box_need="${M_SPEC[$m]##*,}"
        if [ "${M_TYPE[$m]}" = "entity_in_box_nbt" ]; then
          box_now="$(box_count "$ctr" "${M_SPEC[$m]}" "${M_EXTRA[$m]}")"
        else
          box_now="$(box_count "$ctr" "${M_SPEC[$m]}")"
        fi
        cond_ok=1
        if [ "${M_TYPE[$m]}" = "entity_in_box_conditioned" ]; then
          cond_ok="$(cond_probe "$ctr" "${M_EXTRA[$m]}")"
        fi
        if [ "$cond_ok" = "1" ] && [ "${box_now:-0}" -ge "${box_need:-1}" ]; then
          BOX_HOLD[$m]=$(( ${BOX_HOLD[$m]:-0} + 1 ))
        else
          BOX_HOLD[$m]=0
        fi
      done
      # entity_absent: the mirror of the block above, and consecutive for the
      # mirrored reason — one poll that happens to find the box empty is a mob
      # standing behind a corner of it, not a cleared room. The spec carries no
      # `need` (the type's need is 0 by definition), so box_count is handed a
      # ",0" it does not read: it takes the entity type from field 7 and the
      # eighth field only exists because entity_in_box's shape has one.
      for m in $(seq 0 $((N_MS - 1))); do
        [ "${M_TYPE[$m]}" = "entity_absent" ] || continue
        box_now="$(box_count "$ctr" "${M_SPEC[$m]},0")"
        if [ "${box_now:-1}" -eq 0 ]; then
          ABSENT_HOLD[$m]=$(( ${ABSENT_HOLD[$m]:-0} + 1 ))
        else
          ABSENT_HOLD[$m]=0
        fi
      done
    fi
    # in_box_hold (IN-BOX-HOLD): consecutive polls with EMIL inside the box,
    # via the same probe stateless in_box reads — any poll outside resets, so
    # a jump transient through the box can never latch.
    if [ "$HAS_HOLD_BOX" = "1" ]; then
      for m in $(seq 0 $((N_MS - 1))); do
        [ "${M_TYPE[$m]}" = "in_box_hold" ] || continue
        if [ "$(in_box_probe "$ctr" "${M_SPEC[$m]}")" = "1" ]; then
          INBOX_HOLD[$m]=$(( ${INBOX_HOLD[$m]:-0} + 1 ))
        else
          INBOX_HOLD[$m]=0
        fi
      done
    fi
    if [ "$STALL_G" -ge 0 ]; then
      # Two identical Pos replies 5s apart = a still poll. Consecutive still
      # polls while NOT standing with the companion (the exemption radius)
      # accumulate; any movement resets the run.
      epos="$(rcon "$ctr" "data get entity $MC_USERNAME Pos")" || epos=""
      if [ -n "$epos" ] && [ "$epos" = "$LAST_EPOS" ]; then
        exempt=0
        if [ "$STALL_EXEMPT" -gt 0 ] && [ -n "$COMP_NAME" ]; then
          exempt="$(near_probe "$ctr" "$COMP_NAME" "$STALL_EXEMPT")"
        fi
        if [ "$exempt" = "1" ]; then STILL_RUN=0; else STILL_RUN=$(( STILL_RUN + 1 )); fi
      else
        STILL_RUN=0
      fi
      LAST_EPOS="$epos"
    fi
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

    # Tick boost (DOJO_PLAN.md §6): speed the clock only while the body is
    # in a wait, restore the moment it is not. Best-effort on both edges —
    # the rate also resets with the container on the next world cycle.
    if [ "$STAGE_TICK_BOOST" -gt 1 ]; then
      if [ "$(wait_active)" = "1" ]; then
        if [ "$TICK_BOOSTED" = 0 ]; then
          tick_rate "$ctr" $(( 20 * STAGE_TICK_BOOST ))
          TICK_BOOSTED=1
          log "r$n: tick rate ×$STAGE_TICK_BOOST at ${now}s (body is waiting)"
        fi
      elif [ "$TICK_BOOSTED" = 1 ]; then
        tick_rate "$ctr" 20
        TICK_BOOSTED=0
        log "r$n: tick rate restored at ${now}s"
      fi
    fi

    # Warm-start actors: the world stays calm through his first turn (cold
    # prefill + plan lane), then the threat appears while he is mid-loop —
    # the live-realistic condition, and the only one where a decision can
    # precede contact at all (encounter ~5s vs cold first turn 8-15s).
    if [ "$actors_out" = 0 ] && [ "$turns" -ge 1 ]; then
      summon_actors "$ctr" "$n"
      actors_out=1
      log "r$n: actors summoned warm at ${now}s (first turn done)"
    fi

    # Injected chat (chat_script): fires once the configured turn count has
    # landed — the warm-start rule for speech (a t=0 line resolves inside the
    # cold first turn exactly like a t=0 mob).
    if [ "$HAS_CHAT" = "true" ] && [ "$CHAT_SENT" = 0 ] && [ "$turns" -ge "$CHAT_AT_TURN" ]; then
      send_chat_script "$ctr" "$n"
      CHAT_SENT=1
      # CHAT-RACE (2026-08-07): the drill starts when the ask lands. All six
      # v10 instruction_craft rollouts completed 5-16 s into turn 1, BEFORE
      # this injection — pre-ask work latched the completion and the batch
      # scored instruction-following that never read an instruction. Two
      # repairs, both here: stat baselines re-snap (fresh objectives count
      # only post-ask acts), and every pre-ask latch and hold run clears —
      # a stateless probe re-latches from live world truth on the next poll
      # if its state persists, which is exactly the honest reading.
      for m in $(seq 0 $((N_MS - 1))); do
        if [ "${M_TYPE[$m]}" = "stat" ]; then
          IFS=',' read -ra RCRITS <<<"${M_SPEC[$m]}"
          for c in "${!RCRITS[@]}"; do
            rcon "$ctr" "scoreboard objectives remove sm_${m}_${c}" >/dev/null 2>&1 || true
            rcon_expect "$ctr" "scoreboard objectives add sm_${m}_${c} ${RCRITS[$c]}" \
              "Created new objective" "r$n: could not re-snap milestone objective for '${RCRITS[$c]}'"
          done
        fi
        ms_done[$m]=0; ms_at[$m]=-1
      done
      NEAR_COUNT=(); BOX_HOLD=(); ABSENT_HOLD=(); INBOX_HOLD=()
      log "r$n: chat sent at ${now}s — milestone baselines re-snapped (the drill starts at the ask)"
    fi

    if [ -n "$tripped" ]; then
      log "r$n: guard '$tripped' tripped at ${now}s — rollout disqualified"
      break
    fi
    # CHAT-RACE, second bolt: a chat_script stage's completion may never fire
    # before the ask has been sent, whatever the latches say.
    if [ "${ms_done[$COMPLETION_IDX]}" = "1" ] \
      && { [ "$HAS_CHAT" != "true" ] || [ "$CHAT_SENT" = 1 ]; }; then
      pass=1; break
    fi
    if [ "$turns" -gt "$MAX_TURNS" ]; then
      over_turns=1
      log "r$n: over turn budget ($turns > $MAX_TURNS) at ${now}s — stopping"
      break
    fi
    if ! kill -0 "$BOT_PID" 2>/dev/null && [ -z "$(stage_bot_pids "$port" "$MC_USERNAME")" ]; then
      log "r$n: bot died mid-rollout — see $bot_log"
      died=1
      break
    fi
    # Scaffolding health: a dead companion or mock brain turns the rest of
    # the rollout into Emil failing at a stage that no longer exists. End it
    # now and record env_fail — distinguishable from his failure, and the
    # selection layer must never admit it as one.
    if [ -n "$COMP_NAME" ]; then
      if [ -n "${MOCK_PID:-}" ] && ! kill -0 "$MOCK_PID" 2>/dev/null; then
        ENV_FAIL="mock_died"
      elif [ -n "${LEADER_PID:-}" ] && ! kill -0 "$LEADER_PID" 2>/dev/null \
          && [ -z "$(stage_bot_pids "$port" "$COMP_NAME")" ]; then
        ENV_FAIL="companion_died"
      fi
    fi
    if [ -n "$ENV_FAIL" ]; then
      log "r$n: $ENV_FAIL at ${now}s — ending rollout (scaffolding failure, not Emil's)"
      break
    fi
  done
  local wall_s=$(( $(date +%s) - start ))
  if [ "$TICK_BOOSTED" = 1 ]; then
    tick_rate "$ctr" 20
    TICK_BOOSTED=0
  fi

  # Final guard read (values can move inside the last poll gap), then stop.
  # Scoreboard scores survive the player leaving, but reading before the
  # world is torn down is the only order that can't lose them.
  if [ -z "$tripped" ]; then
    for g in $(seq 0 $((N_G - 1))); do
      gv="$(guard_value "$ctr" "$g")"
      [ "$gv" -gt "${G_MAX[$g]}" ] && { tripped="${G_ID[$g]}"; break; }
      # Floors are judged HERE and only here: a counter under its min mid-run
      # is a rollout still in progress, not a disqualified one.
      [ "${G_MIN[$g]}" -gt 0 ] && [ "$gv" -lt "${G_MIN[$g]}" ] \
        && { tripped="${G_ID[$g]}"; break; }
    done
  fi
  local guards_ok=true
  [ -z "$tripped" ] || guards_ok=false

  stop_bot "$BOT_PID" "$port"   # port-scoped: takes the companion down too
  if [ -n "${LEADER_PID:-}" ]; then
    kill -TERM "-$LEADER_PID" 2>/dev/null || true
    LEADER_PID=""
  fi
  if [ -n "${MOCK_PID:-}" ]; then
    kill "$MOCK_PID" 2>/dev/null || true
    MOCK_PID=""
  fi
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
  # `engage_ack_required` (ENGAGE-SELECT, 2026-08-07): combat drill selection
  # requires the combat engine's `engaging` ack unless the STAGE declares its
  # honest completion contains no engagement verb (a retreat shape completes
  # via equip+use). Carried here, not in results.jsonl — this file is the
  # runner->selector channel with a free shape; the results row is
  # contract-pinned three ways and its golden row is never hand-edited.
  jq -n --argjson milestones "$ms_json" \
    --arg tripped "$tripped" --argjson died "$died" --argjson over_turns "$over_turns" \
    --argjson engage_ack "$(jq '.selection.engage_ack_required // true' <<<"$STAGE_JSON")" \
    '{milestones: $milestones,
      guard_tripped: (if $tripped == "" then null else $tripped end),
      bot_died: ($died == 1), over_turn_budget: ($over_turns == 1),
      engage_ack_required: $engage_ack}' \
    > "$R_DIR/milestones.json"

  jq -nc \
    --arg stage_id "$STAGE_ID" --arg family "$STAGE_FAMILY" \
    --argjson registry_version "$REGISTRY_VERSION" \
    --arg spec_hash "$SPEC_HASH" --arg spec_key "$SPEC_KEY" \
    --argjson registry_dirty "$REGISTRY_DIRTY" --argjson rollout "$n" \
    --arg seed "$seed" --argjson variant "$variant" \
    --argjson completion "$([ "$pass" = 1 ] && echo true || echo false)" \
    --argjson guards_ok "$guards_ok" \
    --argjson turns "$turns" --argjson par_turns "$PAR_TURNS" \
    --argjson wall_s "$wall_s" --arg episode "${episode:-}" \
    --argjson seed_level "$seed_level" \
    --arg env_fail "$ENV_FAIL" \
    '{stage_id: $stage_id, family: $family, registry_version: $registry_version,
      spec_hash: $spec_hash, spec_key: $spec_key,
      registry_dirty: $registry_dirty, rollout: $rollout, seed: $seed,
      variant: $variant, seed_level: $seed_level,
      completion: $completion, guards_ok: $guards_ok, turns: $turns,
      par_turns: $par_turns, wall_s: $wall_s,
      env_fail: (if $env_fail == "" then null else $env_fail end),
      episode: (if $episode == "" then null else $episode end)}' \
    >> "$RESULTS_JSON"

  log "r$n: $([ "$pass" = 1 ] && echo COMPLETION || echo "no completion") guards_ok=$guards_ok turns=$turns wall=${wall_s}s${ENV_FAIL:+ env_fail=$ENV_FAIL}"
}

# ---- dry-scaffold: build the world, read every probe once, tear down ---------
# BREADTH_PLAN.md §4 W4. The mode answers two questions, and neither of them is
# "did the scaffold succeed at the drill":
#
#   (a) can this site + this kit scaffold actually be built on Paper 26.2 —
#       every fill, every setblock, every summon, every companion tp, checked
#       by its own rcon reply the way a real rollout checks it; and
#   (b) does any completion predicate ALREADY READ TRUE on the untouched world.
#
# (b) is the one the linter structurally cannot catch, because it is a
# statement about the world and not about the JSON. A completion milestone that
# is true before Emil has done anything is a drill that scores the empty
# trajectory, and every rollout it ever produces is a lie about a capability.
# So it is a FAILURE of the sweep, printed as one and recorded as one.
#
# What legitimately reads 0 here is loop state: `dawn` counts day wraps the
# poll loop has not run, `near` counts polls that were never taken, `stall`
# counts still-polls that were never compared, and `entity_in_box` counts
# CONSECUTIVE holding polls. Those counters are 0 by construction and saying so
# hides nothing.
#
# WHAT THE COUNTER HIDES IS THE QUESTION UNDER IT, and every one of them has a
# world question that CAN be asked at t0 (2026-08-02 — before this, four of the
# five got a mechanism excuse and answered nothing):
#
#   entity_in_box  are there already `need` animals in the box?
#   entity_absent  is the room already empty?
#   near           is the body ALREADY inside the radius of the companion?
#   dawn           how much DARK is left between this clock and the dawn the
#                  milestone waits for?
#
# A counter that starts advancing before he has done anything is not the same
# statement as a predicate that already reads true — it is weaker, and the
# report says so in its own field (`free_at_t0`, not `true_at_t0`) with the
# numbers that produced it. It carries the same verdict, because the harm is
# the same: the drill scores a trajectory in which nothing happened. `stall` is
# the one counter still left unasked — a guard, not a completion, and its
# world question ("would a motionless body trip this?") is answerable only by
# standing still for max+1 polls, which is a rollout and not a probe.

# The unit a probe's numbers are in — recorded so an aggregator never has to
# guess whether 3 means blocks, polls or days.
#
# `loop_state+world` is the third probe value and it means exactly what it
# says: `value` is a loop counter that is 0 by construction, and the t0
# question was still asked, of the world, and its answer is in the entry's own
# `t0_*` fields. It is a DIFFERENT STRING from `loop_state` on purpose — a
# reader that learned "probe:loop_state can never fail the sweep" has to notice
# that these two now can.
dry_units() {  # milestone-or-guard type -> "<target-unit> <value-unit> <probe>"
  case "$1" in
    stat)          echo "counter counter world" ;;
    dawn)          echo "world_days world_days loop_state+world" ;;
    chat_reply)    echo "replies replies episode" ;;
    near)          echo "counted_polls counted_polls loop_state+world" ;;
    in_box)        echo "inside inside world" ;;
    entity_in_box) echo "consecutive_polls entities_in_box world" ;;
    blocks_clear)  echo "cells_cleared cells_cleared world" ;;
    block_at)      echo "cells_present cells_present world" ;;
    block_count)   echo "blocks_matching blocks_matching world" ;;
    dimension_is)  echo "in_dimension in_dimension world" ;;
    # Like entity_in_box: the TARGET is consecutive polls (loop state) but the
    # VALUE reported here is the live world count, because "is the box already
    # empty before he starts" is exactly the question this mode exists to ask.
    entity_absent) echo "consecutive_polls entities_in_box world" ;;
    advancement)   echo "granted granted world" ;;
    # in_box's hold twin: target counts polls (loop state), the dry value is
    # the live inside/outside read — "is he already in the box at t0" is the
    # sweep's question, same reasoning as entity_absent above.
    in_box_hold)   echo "consecutive_polls inside world" ;;
    entity_in_box_conditioned) echo "consecutive_polls entities_in_box world" ;;
    entity_in_box_nbt)         echo "consecutive_polls entities_in_box world" ;;
    inventory_has) echo "items_carried items_carried world" ;;
    stall)         echo "consecutive_still_polls consecutive_still_polls loop_state" ;;
    item_lost)     echo "counter counter world" ;;
    *)             echo "unknown unknown unknown" ;;
  esac
}

# ---- the `dawn` world question ------------------------------------------------
# A dawn milestone counts day-tick WRAPS (day_tick's comment has the measured
# reason). Nothing about that counter is a claim about darkness — so a stage
# whose clock sits at 23900 completes "survive the night" 100 ticks later on a
# body that never moved, and the counter reads an honest 0 the whole way.
#
# The question with an answer is: between this clock and the dawn the milestone
# waits for, how much of Minecraft's DARK does he actually have to sit through?
# The dark window is ticks 13000..23000 of each day — `time set night` is 13000
# and the sky is fully bright again by 23460, so 13000..23000 is the inner,
# CONSERVATIVE reading (it under-counts the dark, which is the direction that
# makes this rule fire less often, not more).
#
# The floor is 2000 ticks: 100 s at the standard 20 tps, 10 s under the 10x
# STAGE_TICK_BOOST, i.e. a handful of the poll loop's own 5 s polls. Below that,
# a motionless body completes. MEASURED against the four shipping dawn stages,
# which sit at 9500-10000 dark ticks — nearly five times the floor — so this
# refuses the 23900 shape without touching a single honest stage.
DAWN_DARK_FLOOR=2000
dawn_dark_left() {  # within-day-tick target-days -> dark game ticks in between
  awk -v t="$1" -v n="$2" 'BEGIN{
    dark = 0
    for (k = 0; k < n; k++) {
      lo = t;      if (13000 + 24000*k > lo) lo = 13000 + 24000*k
      hi = n*24000; if (23000 + 24000*k < hi) hi = 23000 + 24000*k
      if (hi > lo) dark += hi - lo
    }
    print dark
  }'
}

# One variant: fresh world already prepared, build it, read every probe once,
# take the body back down. The variant's JSON object is WRITTEN TO A FILE
# ($R_DIR/variant.json), not printed: log() writes to stdout, so a caller that
# captured this function's stdout would capture the whole scaffold log with it.
dry_probe_variant() {  # side variant-idx seed
  local side="$1" vi="$2" seed="$3"
  local ctr="${SIDE_CTR[$side]}" port="${SIDE_PORT[$side]}"
  local variant; variant="$(variant_json "$vi")"
  local n=$(( vi + 1 ))

  R_DIR="$RESULTS_DIR/variant-$(printf '%03d' "$vi")"
  mkdir -p "$R_DIR/episodes" "$R_DIR/session" "$R_DIR/diary"
  GO_FILE="$R_DIR/go"
  # The go file is created NOWHERE in this mode. That is the whole no-LLM
  # trick: EMIL_HOLD_BRAIN=1 parks the body in-world under reflexes with the
  # brain unstarted, so there is a settled Pos to anchor JOIN_X/Y/Z on (the
  # frame in_box, entity_in_box and blocks_clear are all stated in) and not one
  # request is ever made to LLM_BASE_URL.
  rm -f "$GO_FILE"
  local bot_log="$R_DIR/bot.log"

  log "--- dry variant $vi on $ctr (:$port) — seed '$seed'"
  stage_world_setup "$ctr" "$port" "$n" "$variant" "$bot_log" "dry"

  local m g ms_json="[]" g_json="[]"
  local mtype mval mtrue mfree mextra need units tu vu probe
  local dawn_now dawn_target dark_world dark_reg near_r near_now
  for m in $(seq 0 $((N_MS - 1))); do
    mtype="${M_TYPE[$m]}"
    units="$(dry_units "$mtype")"; read -r tu vu probe <<<"$units"
    need=null; mfree=false; mextra='{}'
    case "$mtype" in
      dawn)
        # The COUNTER is loop state and reads an honest 0 — no poll has run, no
        # wrap has been seen. The WORLD QUESTION is dawn_dark_left()'s, and it
        # is asked twice, of two different sources, because they can disagree:
        #
        #   the world  `time query day` right now, which is what the body will
        #              actually face at go — this is the untouched-world read
        #              the mode promises, and it has already absorbed however
        #              long the join took;
        #   the knob   world.time, which is what `time set` wrote and what the
        #              author intended. A stage that only survives the sweep
        #              because a slow cargo build ticked the clock past its own
        #              sunrise is a drill whose difficulty depends on build
        #              time. That is not a drill.
        #
        # Either reading under the floor is the finding. `true_at_t0` stays
        # FALSE — the milestone genuinely is not complete — and `free_at_t0`
        # carries it instead: the world reaches the target on its own.
        mval=0; mtrue=false
        dawn_now="$(day_tick "$ctr")"
        dawn_target="${M_TARGET[$m]}"
        dark_world="$(dawn_dark_left "$dawn_now" "$dawn_target")"
        if [[ "$W_TIME" =~ ^[0-9]+$ ]]; then
          dark_reg="$(dawn_dark_left "$W_TIME" "$dawn_target")"
        else
          dark_reg=""   # no world.time knob to read (a non-overworld stage)
        fi
        [ "$dark_world" -lt "$DAWN_DARK_FLOOR" ] && mfree=true
        if [ -n "$dark_reg" ] && [ "$dark_reg" -lt "$DAWN_DARK_FLOOR" ]; then mfree=true; fi
        mextra="$(jq -nc \
          --argjson t0 "$dawn_now" --argjson to_dawn "$(( dawn_target * 24000 - dawn_now ))" \
          --argjson dark "$dark_world" \
          --argjson reg "$([ -n "$dark_reg" ] && echo "$W_TIME" || echo null)" \
          --argjson reg_dark "$([ -n "$dark_reg" ] && echo "$dark_reg" || echo null)" \
          --argjson floor "$DAWN_DARK_FLOOR" \
          '{t0_day_tick: $t0, ticks_to_dawn: $to_dawn, dark_ticks_left: $dark,
            registry_time: $reg, registry_dark_ticks_left: $reg_dark,
            dark_ticks_floor: $floor}')" ;;
      near)
        # The same treatment entity_in_box has had all along, and for the same
        # reason: the counter is loop state, but the PER-POLL TEST under it is
        # a world question — "is he inside the radius?" — and near_probe()
        # answers it in one rcon. If it already answers yes on the untouched
        # world then the count starts advancing from the first poll with the
        # body motionless, which is this registry's own cautionary tale (a
        # following drill completed by standing still).
        #
        # What this proves: the first poll is free. What it does NOT prove: the
        # whole target is free — the companion walks, and a body that stays put
        # can fall out of the radius before `target` polls accumulate (counts
        # are gated on leader motion, see the poll loop). The verdict is `fail`
        # anyway: the same statement about entity_in_box is a fail, the drill
        # is not measuring what it says either way, and radius vs
        # place_distance is a two-number fix in the registry.
        mval=0; mtrue=false
        near_r="${M_SPEC[$m]}"
        near_now=0
        [ -n "$COMP_NAME" ] && near_now="$(near_probe "$ctr" "$COMP_NAME" "$near_r")"
        [ "$near_now" = "1" ] && mtrue=true
        mextra="$(jq -nc --argjson r "$near_r" \
          --argjson inr "$([ "$near_now" = "1" ] && echo true || echo false)" \
          --argjson pd "${COMP_PLACE_DIST:-0}" \
          '{radius: $r, t0_in_radius: $inr, companion_place_distance: $pd}')" ;;
      entity_in_box)
        # `value` is the WORLD read (how many are in the box right now), not
        # the consecutive-poll counter the milestone scores — the counter is 0
        # by construction and would answer nothing. `need` is what makes the
        # count a predicate.
        need="${M_SPEC[$m]##*,}"
        mval="$(box_count "$ctr" "${M_SPEC[$m]}")"
        mtrue=false
        [ "${mval:-0}" -ge "${need:-1}" ] && mtrue=true ;;
      entity_absent)
        # Same treatment, opposite question, and the STRICT reading is
        # deliberate: `need` is 0 and true_at_t0 means the box was ALREADY
        # empty on the untouched world. For a completion milestone that is a
        # sweep failure, and it should be — a cleared-room drill whose mobs
        # arrive after the first turn starts with the predicate true, and the
        # consecutive-poll counter is not enough to save it, because the first
        # polls run before the actors do.
        need=0
        mval="$(box_count "$ctr" "${M_SPEC[$m]},0")"
        mtrue=false
        [ "${mval:-1}" -eq 0 ] && mtrue=true ;;
      in_box_hold)
        # The counter is loop state (0 by construction); the world question
        # is in_box's own — is he ALREADY inside at t0? Same treatment as
        # entity_in_box's count.
        mval="$(in_box_probe "$ctr" "${M_SPEC[$m]}")"
        mtrue=false
        [ "${mval:-0}" = "1" ] && mtrue=true ;;
      entity_in_box_conditioned)
        # World read = the box count AND the side condition, because a poll
        # counts only when both hold (H-A) — true_at_t0 is "the first poll
        # would already count on the untouched world". Both halves land in
        # extra so the report can say WHICH half was already true.
        need="${M_SPEC[$m]##*,}"
        mval="$(box_count "$ctr" "${M_SPEC[$m]}")"
        cnow="$(cond_probe "$ctr" "${M_EXTRA[$m]}")"
        mtrue=false
        [ "${mval:-0}" -ge "${need:-1}" ] && [ "$cnow" = "1" ] && mtrue=true
        mextra="$(jq -nc \
          --argjson inbox "$([ "${mval:-0}" -ge "${need:-1}" ] && echo true || echo false)" \
          --argjson cond "$([ "$cnow" = "1" ] && echo true || echo false)" \
          '{t0_count_met: $inbox, t0_condition_holds: $cond}')" ;;
      entity_in_box_nbt)
        # entity_in_box's read with the nbt clause on the selector (H-B).
        need="${M_SPEC[$m]##*,}"
        mval="$(box_count "$ctr" "${M_SPEC[$m]}" "${M_EXTRA[$m]}")"
        mtrue=false
        [ "${mval:-0}" -ge "${need:-1}" ] && mtrue=true ;;
      *)
        mval="$(ms_value "$ctr" "$m")"
        mtrue=false
        [ "${mval:-0}" -ge "${M_TARGET[$m]}" ] && mtrue=true ;;
    esac
    # `true_at_t0`  the milestone's own world question already reads true.
    # `free_at_t0`  it does not, and the world reaches the target anyway with
    #               nothing done (today: only `dawn`). Two different statements,
    #               two fields, one verdict — see run_dry_scaffold.
    ms_json="$(jq -c \
      --arg id "${M_ID[$m]}" --arg type "$mtype" --arg desc "${M_DESC[$m]}" \
      --argjson completion "$([ "$m" = "$COMPLETION_IDX" ] && echo true || echo false)" \
      --argjson target "${M_TARGET[$m]}" --arg target_unit "$tu" \
      --argjson value "${mval:-0}" --arg value_unit "$vu" \
      --argjson need "${need:-null}" \
      --arg probe "$probe" --argjson true_at_t0 "$mtrue" \
      --argjson free_at_t0 "$mfree" --argjson extra "$mextra" \
      '. + [{id: $id, type: $type, desc: $desc, completion: $completion,
             target: $target, target_unit: $target_unit,
             value: $value, value_unit: $value_unit, need: $need,
             probe: $probe, true_at_t0: $true_at_t0, free_at_t0: $free_at_t0}
            + $extra]' <<<"$ms_json")"
  done

  local gtype gval gover
  for g in $(seq 0 $((N_G - 1))); do
    gtype="${G_TYPE[$g]}"
    units="$(dry_units "$gtype")"; read -r tu vu probe <<<"$units"
    if [ "$gtype" = "stall" ]; then
      gval=0
    else
      gval="$(guard_value "$ctr" "$g")"
    fi
    gover=false
    [ "${gval:-0}" -gt "${G_MAX[$g]}" ] && gover=true
    # A `min` floor is NOT checked here and must not be: floors are judged at
    # the end of a rollout, and every floor is under water on an untouched
    # world by definition. It rides in the report so the reader can see it.
    g_json="$(jq -c \
      --arg id "${G_ID[$g]}" --arg type "$gtype" \
      --argjson max "${G_MAX[$g]}" --argjson min "${G_MIN[$g]}" \
      --argjson value "${gval:-0}" --arg value_unit "$vu" \
      --arg probe "$probe" --argjson over_max_at_t0 "$gover" \
      '. + [{id: $id, type: $type, max: $max, min: $min,
             value: $value, value_unit: $value_unit, probe: $probe,
             over_max_at_t0: $over_max_at_t0, min_checked: false}]' <<<"$g_json")"
  done

  # Actors under actors_when=after_first_turn never summoned above, because
  # there is no first turn. Summon them NOW — after the probes, so they cannot
  # colour the untouched-world reading — purely to prove the summon command and
  # its NBT parse. The reply is checked by summon_actors like anywhere else.
  local late_actors=false
  if [ "$N_ACT" -gt 0 ] && [ "$ACTORS_WHEN" != "pre_go" ]; then
    summon_actors "$ctr" "$n"
    late_actors=true
  fi

  local comp_json=null
  if [ -n "$COMP_NAME" ]; then
    comp_json="$(jq -nc --arg name "$COMP_NAME" '{name: $name, placed: true}')"
  fi

  stop_bot "$BOT_PID" "$port"
  BOT_PID=""
  if [ -n "${LEADER_PID:-}" ]; then kill -TERM "-$LEADER_PID" 2>/dev/null || true; LEADER_PID=""; fi
  if [ -n "${MOCK_PID:-}" ]; then kill "$MOCK_PID" 2>/dev/null || true; MOCK_PID=""; fi

  jq -nc \
    --argjson idx "$vi" --arg seed "$seed" \
    --argjson inventory "$(jq -c '.inventory // []' <<<"$variant")" \
    --argjson scaffold_cmds "$(jq -c '.scaffold // [] | length' <<<"$variant")" \
    --argjson join "$(jq -nc --argjson x "$JOIN_X" --argjson y "$JOIN_Y" --argjson z "$JOIN_Z" \
                        --argjson ok "$([ "$JOIN_OK" = "1" ] && echo true || echo false)" \
                        '{x: $x, y: $y, z: $z, parsed: $ok, anchor: "settled_pos"}')" \
    --argjson actors "$N_ACT" --argjson actors_late "$late_actors" \
    --argjson companion "$comp_json" \
    --argjson milestones "$ms_json" --argjson guards "$g_json" \
    '{idx: $idx, seed: $seed, build_ok: true, inventory: $inventory,
      scaffold_cmds: $scaffold_cmds, join: $join,
      actors: $actors, actors_summoned_after_probes: $actors_late,
      companion: $companion, milestones: $milestones, guards: $guards}' \
    > "$R_DIR/variant.json"
}

run_dry_scaffold() {
  local last_vi=0
  [ "$DRY_ALL_VARIANTS" = "1" ] && last_vi=$(( N_VAR - 1 ))
  local vi seed
  DRY_VARIANTS='[]'
  for vi in $(seq 0 "$last_vi"); do
    seed="$(seed_for $(( vi + 1 )))"
    prepare_server 0 "$seed" "$RUN_ID-v$vi"
    dry_probe_variant 0 "$vi" "$seed"
    DRY_VARIANTS="$(jq -c --slurpfile v "$R_DIR/variant.json" '. + $v' <<<"$DRY_VARIANTS")"
  done

  # Verdict. `fail` is reserved for the statements that make a stage unusable —
  # the completion predicate already read true, the world reaches it with
  # nothing done, or a guard was already over its cap (a rollout that starts
  # disqualified). The same statement about a NON-completion milestone is a
  # `warn`: it is usually a telemetry marker the kit itself satisfies, it is
  # worth seeing, and it does not by itself invalidate the drill's outcome.
  local reasons verdict swept
  swept="$(jq 'length' <<<"$DRY_VARIANTS")"
  reasons="$(jq -c --argjson swept "$swept" --argjson n_var "$N_VAR" '
    [ .[] as $v
      | ( $v.milestones[]
          | select(.true_at_t0)
          | (if .completion then "completion-true-at-t0:" else "milestone-true-at-t0:" end)
            + .id + "@v" + ($v.idx | tostring) ),
        ( $v.milestones[]
          | select((.free_at_t0 // false) and (.true_at_t0 | not))
          | (if .completion then "completion-free-at-t0:" else "milestone-free-at-t0:" end)
            + .id + "@v" + ($v.idx | tostring) ),
        ( $v.guards[]
          | select(.over_max_at_t0)
          | "guard-over-max-at-t0:" + .id + "@v" + ($v.idx | tostring) ) ]
    # A partial sweep is a statement about SOME of the worlds this stage plays
    # in, and it may not be reported in a shape CI reads as a clean bill. The
    # `all_variants` field said so before and the verdict said `pass` anyway;
    # this is the same disclosure in the channel that is actually read.
    + (if $swept < $n_var
       then ["variants-not-swept:" + ($swept | tostring) + "/" + ($n_var | tostring)]
       else [] end)' \
    <<<"$DRY_VARIANTS")"
  if jq -e 'any(.[]; startswith("completion-true-at-t0:")
                     or startswith("completion-free-at-t0:")
                     or startswith("guard-over-max-at-t0:"))' \
       <<<"$reasons" >/dev/null; then
    verdict=fail
  elif [ "$(jq 'length' <<<"$reasons")" -gt 0 ]; then
    verdict=warn
  else
    verdict=pass
  fi

  dry_write_report "$verdict" "$reasons" "$DRY_VARIANTS" \
    "$(jq -nc --argjson all "$([ "$DRY_ALL_VARIANTS" = "1" ] && echo true || echo false)" \
              --argjson n_var "$N_VAR" --arg dim "$W_DIMENSION" \
              '{all_variants: $all, variants_in_registry: $n_var, dimension: $dim,
                llm_contacted: false}')"

  local head tail
  head="$(printf '[dry] %-28s %-5s variants=%s site=%s' \
    "$STAGE_ID" "$(tr '[:lower:]' '[:upper:]' <<<"$verdict")" \
    "$(jq 'length' <<<"$DRY_VARIANTS")/$N_VAR" "${W_SITE_REPORT:-?}")"
  if [ "$verdict" = "pass" ]; then
    tail="$(printf 'milestones %s/%s clean-at-t0  guards %s/%s under-cap' \
      "$(jq '[.[].milestones[] | select((.true_at_t0 | not) and ((.free_at_t0 // false) | not))] | length' <<<"$DRY_VARIANTS")" \
      "$(jq '[.[].milestones[]] | length' <<<"$DRY_VARIANTS")" \
      "$(jq '[.[].guards[] | select(.over_max_at_t0 | not)] | length' <<<"$DRY_VARIANTS")" \
      "$(jq '[.[].guards[]] | length' <<<"$DRY_VARIANTS")")"
  else
    tail="$(jq -r 'join(" ")' <<<"$reasons")"
  fi
  printf '%s  %s  (%ss, report %s)\n' "$head" "$tail" \
    "$(( $(date +%s) - DRY_START ))" "$DRY_REPORT"

  [ "$verdict" != "fail" ]
}

# ---- rollout loop, double-buffered -------------------------------------------
# While rollout N runs on one side, the next side tears down its old world
# and generates rollout N+1's fresh one in the background. prepare_server is
# self-contained (container + world dir + readiness), so `&` + wait is the
# whole trick — correctness over cleverness. With a single owned side there is
# nothing to overlap: each world prepares inline before its rollout.
PREP_PID=""

# --dry-scaffold is the other end of the script: one world per variant, probes
# read once, no rollout at all. Exits non-zero only on `fail`, so CI can gate
# on it; `warn` and `skip` are visible in the report and pass the build.
if [ "$DRY_SCAFFOLD" = "1" ]; then
  DRY_RC=0
  run_dry_scaffold || DRY_RC=$?
  exit "$DRY_RC"
fi

ROLLOUT_END=$(( ROLLOUT_START + ROLLOUTS - 1 ))
prepare_server 0 "$(seed_for "$ROLLOUT_START")" "$RUN_ID-r$ROLLOUT_START"

for N in $(seq "$ROLLOUT_START" "$ROLLOUT_END"); do
  SIDE=$(( (N - ROLLOUT_START) % N_SIDES ))
  NEXT_SIDE=$(( (N - ROLLOUT_START + 1) % N_SIDES ))
  if [ "$N" -lt "$ROLLOUT_END" ] && [ "$N_SIDES" -gt 1 ]; then
    # set -m gives the background prepare its OWN process group, so cleanup
    # can TERM the group and take any in-flight `docker compose up` child
    # down with it (a pid-only kill lets that child finish after cleanup's
    # compose stop and leave a stray sandbox server running).
    set -m
    prepare_server "$NEXT_SIDE" "$(seed_for $((N + 1)))" "$RUN_ID-r$((N + 1))" \
      >>"$RESULTS_DIR/prepare.log" 2>&1 &
    PREP_PID=$!
    set +m
  fi
  run_rollout "$N" "$SIDE" "$(seed_for "$N")"
  if [ "$N" -lt "$ROLLOUT_END" ]; then
    if [ "$N_SIDES" -gt 1 ]; then
      wait "$PREP_PID" || die "background prepare for rollout $((N + 1)) failed — see $RESULTS_DIR/prepare.log"
      PREP_PID=""
    else
      prepare_server 0 "$(seed_for $((N + 1)))" "$RUN_ID-r$((N + 1))"
    fi
  fi
done

log "done. $ROLLOUTS result row(s) in $RESULTS_JSON"
