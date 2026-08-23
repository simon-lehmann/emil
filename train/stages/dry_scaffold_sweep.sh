#!/usr/bin/env bash
# Registry-wide --dry-scaffold sweep: BREADTH_PLAN.md §4 W4, made repeatable.
#
# run_stages.sh --dry-scaffold answers two questions about ONE stage: can the
# world this scenario claims actually be built on Paper 26.2, and does any
# milestone or guard already read TRUE on that untouched world (a completion
# predicate that does is a BROKEN PREDICATE — the drill scores the empty
# trajectory, and the linter structurally cannot catch it because it is a
# statement about the world, not about the JSON).
#
# This script asks those questions of the WHOLE REGISTRY, in parallel, and
# aggregates the per-stage reports into one machine-readable record plus a
# human summary. It is written to be run by cron: no TTY, no prompts, no LLM
# (the sweep never contacts LLM_BASE_URL — see run_stages.sh), a stable exit
# code, and every artifact under --out.
#
#   ./train/stages/dry_scaffold_sweep.sh                       # every stage, 16 sides
#   ./train/stages/dry_scaffold_sweep.sh --sides a,b,c,d       # narrower, e.g. a loaded box
#   ./train/stages/dry_scaffold_sweep.sh --families mine,farm
#   ./train/stages/dry_scaffold_sweep.sh --stages chop_clean_t1,craft_pickaxe_t2
#   ./train/stages/dry_scaffold_sweep.sh --out /path/dir --resume
#   ./train/stages/dry_scaffold_sweep.sh --list                # print the plan, run nothing
#
# DISABLED STAGES ARE SWEPT ON PURPOSE. --dry-scaffold writes no rows, no
# episode and no decisions, so it runs a disabled stage deliberately: the
# stages authored-and-blocked behind a runner blocker are exactly the ones
# whose scaffolds have never been proven, and the day the blocker lifts they
# turn on with no design work. They are reported as swept-with-enabled:false,
# never skipped silently. Filter with --enabled-only if you want the other
# behaviour.
#
# WHAT ONE GREEN SWEEP IS WORTH. Every stage carries `world.seed: "random"`, so
# each sweep draws new worlds and each verdict is ONE SAMPLE. A t0 leak that
# fires in one world in five reads PASS most of the time (measured:
# arena_clear_t0, 3 of 14). Treat a single green sweep of a stage as weak
# evidence and re-run — which is exactly why this is a script and not a
# hand-driven loop.
#
# ---- parallelism, and why it is shaped like run_parallel.sh ------------------
# A --dry-scaffold invocation takes exactly ONE side (it has nothing to
# double-buffer: one world per kit variant and no rollout after it), so a lane
# here is one side, not the pair run_parallel.sh hands a rollout lane. Every
# other piece of run_parallel.sh's collision discipline is reused rather than
# reinvented:
#   * one lane OWNS its side exclusively for the whole sweep — run_stages.sh's
#     per-side flock is the enforcement, this script just never deals a side
#     to two lanes;
#   * each lane gets a distinct --run-tag (d1..d16), which rides in the
#     runner's log prefix and side-lock holder note;
#   * the work is partitioned so no two lanes ever touch the same unit. In
#     run_parallel.sh the unit is a rollout number (--rollout-start carves
#     disjoint ranges); here the unit is a STAGE, and a stage's report file
#     ($OUT/reports/<id>.json) and work dir ($OUT/reports/work/<id>) are named
#     after it — so a disjoint stage split is the same guarantee by the same
#     means, and --rollout-start is not passed because a dry sweep has no
#     rollout numbers to collide;
#   * one `cargo build` up front, because run/npc.sh rebuilds on launch and
#     sixteen cold lanes would serialize on the cargo target-dir lock at the
#     worst possible moment;
#   * lane starts are staggered, here for the game servers rather than for
#     vLLM: sixteen simultaneous worldgens is the burst that cost two lanes to
#     `<no reply>` at load 65 (run_stages.sh's rcon_expect now retries an empty
#     reply three times, which is the other half of that fix).
#
# The split itself is run_parallel.sh's "as evenly as possible over the lanes
# in use", with one correction for what a dry sweep actually costs: the unit of
# cost is a VARIANT-WORLD (~26 s of worldgen + join + probes), not a stage, and
# stages carry 1..n variants. So lanes are balanced greedily on variant count,
# largest first, ties broken by stage id. Deterministic, so --list prints
# exactly what a run will do and a re-run repeats it.
#
# ---- safety -------------------------------------------------------------------
# Sides a..p only (mc-stage-a..p, :25567-25583, 25570 is ViaProxy). The live
# server (:25565, container `minecraft`) and the bench (:25566, `mc-training`)
# are refused by name and by value here as well as inside run_stages.sh —
# defense in depth, because this script is the thing a cron job runs unattended.
# No GPU container is started, stopped or touched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNNER="$SCRIPT_DIR/run_stages.sh"
REGISTRY="${STAGE_REGISTRY:-$SCRIPT_DIR/stages.json}"
COMPOSE="$REPO_DIR/server/compose.yml"

log()  { echo "[sweep $(date +%H:%M:%S)] $*"; }
die()  { echo "[sweep ABORT] $*" >&2; exit 2; }

ALL_SIDES=(a b c d e f g h i j k l m n o p)

SIDES_ARG=""
FAMILIES=""
STAGE_LIST=""
OUT=""
VARIANT_0_ONLY=0
ENABLED_ONLY=0
RESUME=0
LIST_ONLY=0
STAGGER="${SWEEP_STAGGER:-8}"
# Per-stage wall-clock ceiling. A dry sweep of one stage is ~26 s per variant
# world plus a cold `cargo build`; the runner's own internal waits (150 x 2 s
# for server readiness, 300 x 2 s for the join) cap a single stage near 900 s
# even when everything hangs. 1800 s is therefore "this stage is wedged", not
# "this stage is slow", and a hit is reported as a timeout finding rather than
# being allowed to stall the lane forever.
TIMEOUT_S="${SWEEP_TIMEOUT_S:-1800}"

while [ $# -gt 0 ]; do
  case "$1" in
    --sides)          SIDES_ARG="${2:-}"; shift 2 ;;
    --families)       FAMILIES="${2:-}"; shift 2 ;;
    --stages)         STAGE_LIST="${2:-}"; shift 2 ;;
    --out)            OUT="${2:-}"; shift 2 ;;
    --variant-0-only) VARIANT_0_ONLY=1; shift ;;
    --enabled-only)   ENABLED_ONLY=1; shift ;;
    --resume)         RESUME=1; shift ;;
    --list)           LIST_ONLY=1; shift ;;
    --stagger)        STAGGER="${2:-}"; shift 2 ;;
    --timeout)        TIMEOUT_S="${2:-}"; shift 2 ;;
    -h|--help)
      awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

command -v jq >/dev/null      || die "jq not found on PATH"
command -v docker >/dev/null  || die "docker not found on PATH"
command -v flock >/dev/null   || die "flock not found on PATH"
command -v timeout >/dev/null || die "timeout not found on PATH"
[ -x "$RUNNER" ] || die "runner missing or not executable: $RUNNER"
[ -f "$REGISTRY" ] || die "stage registry missing: $REGISTRY"
[ -f "$COMPOSE" ] || die "compose file missing: $COMPOSE"
[[ "$STAGGER" =~ ^[0-9]+$ ]] || die "--stagger must be an integer number of seconds"
[[ "$TIMEOUT_S" =~ ^[0-9]+$ ]] && [ "$TIMEOUT_S" -ge 60 ] || die "--timeout must be >= 60 seconds"

# ---- sides -------------------------------------------------------------------
LANE_SIDE=()
if [ -n "$SIDES_ARG" ]; then
  IFS=',' read -ra req <<<"$SIDES_ARG"
  declare -A seen=()
  for s in "${req[@]}"; do
    s="${s// /}"
    [ -n "$s" ] || continue
    # The whole refusal, stated once: a side is a single letter a..p and
    # nothing else. This is what keeps a typo from becoming a container name.
    [[ "$s" =~ ^[a-p]$ ]] || die "illegal side '$s' — stage sides are single letters a..p (mc-stage-a..p). The real server (:25565) and the bench (:25566) are not sides and are never touched."
    [ -z "${seen[$s]:-}" ] || die "side '$s' listed twice"
    seen[$s]=1
    LANE_SIDE+=("$s")
  done
  [ "${#LANE_SIDE[@]}" -ge 1 ] || die "--sides named no usable side"
else
  LANE_SIDE=("${ALL_SIDES[@]}")
fi
# Defense in depth: prove the resolved targets against the forbidden values as
# well as the letter grammar, so a future edit to either list still trips here.
for s in "${LANE_SIDE[@]}"; do
  ctr="mc-stage-$s"
  [ "$ctr" != "minecraft" ]  || die "refusing container 'minecraft' (LIVE server)"
  [ "$ctr" != "mc-training" ] || die "refusing container 'mc-training' (bench)"
  case "$ctr" in mc-stage-[a-p]) ;; *) die "only mc-stage-a..p are legal targets" ;; esac
done
N_LANES="${#LANE_SIDE[@]}"

# ---- stage selection ---------------------------------------------------------
# One jq pass over the registry: id, family, enabled, and the variant-world
# count that the balancer spends. Sorted by id so the plan is deterministic
# regardless of authoring order in the file.
SEL="$(jq -c --arg fams "$FAMILIES" --arg ids "$STAGE_LIST" --argjson enabled_only "$ENABLED_ONLY" '
  ($fams | split(",") | map(select(length > 0))) as $F
  | ($ids  | split(",") | map(select(length > 0))) as $I
  | [ .stages[]
      | {id, family, enabled: (.enabled != false),
         variants: (1 + ((.kit.variants // []) | length))}
      | select(($F | length) == 0 or (.family as $f | $F | index($f)))
      | select(($I | length) == 0 or (.id as $i | $I | index($i)))
      | select($enabled_only == 0 or .enabled) ]
  | sort_by(.id)' "$REGISTRY")"
N_STAGES="$(jq 'length' <<<"$SEL")"
[ "$N_STAGES" -gt 0 ] || die "no stages selected (families='$FAMILIES' stages='$STAGE_LIST')"

# --stages naming something the registry does not have is a typo, not an empty
# result — say so instead of quietly sweeping fewer stages than asked for.
if [ -n "$STAGE_LIST" ]; then
  missing="$(jq -rn --arg ids "$STAGE_LIST" --argjson sel "$SEL" \
    '($ids | split(",") | map(select(length > 0))) - ($sel | map(.id)) | join(", ")')"
  [ -z "$missing" ] || die "unknown stage id(s): $missing"
fi
if [ -n "$FAMILIES" ]; then
  missing="$(jq -rn --arg fams "$FAMILIES" --argjson sel "$SEL" \
    '($fams | split(",") | map(select(length > 0))) - ($sel | map(.family) | unique) | join(", ")')"
  [ -z "$missing" ] || die "no stages in family/families: $missing"
fi

# ---- output ------------------------------------------------------------------
[ -n "$OUT" ] || OUT="$SCRIPT_DIR/results/dry-sweep-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
REPORTS="$OUT/reports"      # run_stages.sh --dry-dir: one <stage>.json each
LOGS="$OUT/logs"            # one <stage>.log + <stage>.rc each
mkdir -p "$REPORTS" "$LOGS"

# One sweep per --out at a time. The side flocks inside run_stages.sh already
# stop two sweeps from fighting over a container; this stops them from
# interleaving reports into one directory and producing a summary that
# describes neither run.
exec {sweep_lock_fd}>>"$OUT/.sweep.lock"
flock -n "$sweep_lock_fd" \
  || die "another sweep already owns $OUT — holder: $(cat "$OUT/.sweep.lock" 2>/dev/null || echo '<unknown>')"
printf 'pid %s host %s since %s\n' "$$" "$(hostname)" "$(date -Is)" > "$OUT/.sweep.lock"

# Hygiene, stated rather than assumed: a sweep of 68 stages keeping every world
# is 68 worlds of disk. The runner deletes them unless told otherwise.
if [ "${STAGE_KEEP_WORLDS:-0}" = "1" ]; then
  log "WARNING: STAGE_KEEP_WORLDS=1 is set — every swept world is kept on disk. That is $(jq '[.[].variants] | add' <<<"$SEL") worlds for this selection."
else
  export STAGE_KEEP_WORLDS=0
fi

# ---- partition ---------------------------------------------------------------
# Greedy longest-processing-time on variant-world count (see the header). With
# --variant-0-only every stage costs exactly one world, and this degenerates to
# run_parallel.sh's plain even split.
PLAN="$(jq -c --argjson lanes "$N_LANES" --argjson v0 "$VARIANT_0_ONLY" '
  (if $v0 == 1 then map(.cost = 1) else map(.cost = .variants) end)
  | sort_by([-.cost, .id])
  | reduce .[] as $s ([range($lanes) | {load: 0, stages: []}];
      # Least-loaded lane wins; the lane index breaks ties, so the plan is a
      # pure function of the selection and --list tells the truth.
      (to_entries | min_by([.value.load, .key]) | .key) as $k
      | .[$k].load += $s.cost
      | .[$k].stages += [$s])' <<<"$SEL")"

log "sweep plan: $N_STAGES stage(s), $(jq '[.[].variants] | add' <<<"$SEL") variant-world(s), $N_LANES lane(s) on sides ${LANE_SIDE[*]}"
for i in $(seq 0 $(( N_LANES - 1 ))); do
  printf '[sweep]   lane %-2s side %s  cost %-3s  %s\n' \
    "d$(( i + 1 ))" "${LANE_SIDE[$i]}" \
    "$(jq -r --argjson i "$i" '.[$i].load' <<<"$PLAN")" \
    "$(jq -r --argjson i "$i" '[.[$i].stages[].id] | join(" ")' <<<"$PLAN")"
done
if [ "$LIST_ONLY" = "1" ]; then
  log "--list: nothing was run"
  exit 0
fi

# ---- one cargo build up front ------------------------------------------------
# run/npc.sh rebuilds emil-bot on launch and every lane launches it: sixteen
# cold lanes serialize on the cargo target-dir lock, each one holding a fresh
# world open while it waits. Release profile is the default everywhere else in
# run/ (the 2026-08-05 thermal fix) and is the default here for the same reason.
log "pre-building emil-bot once (lanes would otherwise serialize on the cargo lock)"
# Build output goes to a file, not to stdout: this script's stdout is what a
# cron job mails, and rustc's warning wall would bury the sweep's own result.
( cd "$REPO_DIR/bot" && cargo build --quiet --profile "${EMIL_CARGO_PROFILE:-release}" ) \
  >"$LOGS/cargo-build.log" 2>&1 \
  || die "cargo build failed (see $LOGS/cargo-build.log) — a dry sweep still joins a real body, so there is no sweeping without it"

# ---- run ---------------------------------------------------------------------
LANE_PIDS=(); LANE_LABELS=()
cleanup() {
  local pid
  for pid in "${LANE_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  # Belt and braces behind the runner's own cleanup: stop only the sides this
  # sweep owns, never a side another lane may still hold.
  local ctrs=()
  for s in "${LANE_SIDE[@]}"; do ctrs+=("mc-stage-$s"); done
  docker compose -f "$COMPOSE" stop "${ctrs[@]}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

run_lane() {  # lane-index
  local i="$1" side="${LANE_SIDE[$i]}" tag="d$(( i + 1 ))"
  local sid rc t0 t1
  while IFS= read -r sid; do
    [ -n "$sid" ] || continue
    if [ "$RESUME" = "1" ] && jq -e '.verdict' "$REPORTS/$sid.json" >/dev/null 2>&1; then
      echo "[$tag] resume: $sid already has a report — skipping"
      continue
    fi
    t0="$(date +%s)"
    rc=0
    # --sides takes exactly one letter: a dry sweep uses one side and the
    # runner would otherwise print a truncation warning and drop the rest.
    timeout -k 30 "$TIMEOUT_S" "$RUNNER" \
      --stage "$sid" --dry-scaffold --sides "$side" --run-tag "$tag" \
      --dry-dir "$REPORTS" \
      $( [ "$VARIANT_0_ONLY" = "1" ] && echo --variant-0-only ) \
      >"$LOGS/$sid.log" 2>&1 || rc=$?
    t1="$(date +%s)"
    jq -nc --arg stage "$sid" --arg lane "$tag" --arg side "$side" \
      --argjson rc "$rc" --argjson wall_s "$(( t1 - t0 ))" \
      --arg started "$(date -Is -d "@$t0")" \
      '{stage_id: $stage, lane: $lane, side: $side, rc: $rc, wall_s: $wall_s, started: $started}' \
      > "$LOGS/$sid.rc"
    printf '[%s] %-30s rc=%-3s %4ss  %s\n' "$tag" "$sid" "$rc" "$(( t1 - t0 ))" \
      "$(jq -r '.verdict // "NO-REPORT"' "$REPORTS/$sid.json" 2>/dev/null || echo NO-REPORT)"
  done < <(jq -r --argjson i "$i" '.[$i].stages[].id' <<<"$PLAN")
}

SWEEP_T0="$(date +%s)"
for i in $(seq 0 $(( N_LANES - 1 ))); do
  n_in_lane="$(jq -r --argjson i "$i" '.[$i].stages | length' <<<"$PLAN")"
  [ "$n_in_lane" -ge 1 ] || continue
  run_lane "$i" &
  LANE_PIDS+=($!); LANE_LABELS+=("d$(( i + 1 )) (side ${LANE_SIDE[$i]})")
  # Stagger: sixteen simultaneous worldgens is the burst that lost two lanes to
  # `<no reply>` at load 65. After the ramp the lanes desync on their own.
  [ "$i" -lt $(( N_LANES - 1 )) ] && [ "$STAGGER" -gt 0 ] && sleep "$STAGGER"
done

LANE_FAIL=0
for i in "${!LANE_PIDS[@]}"; do
  wait "${LANE_PIDS[$i]}" || { log "lane ${LANE_LABELS[$i]} exited non-zero"; LANE_FAIL=1; }
done
LANE_PIDS=()
SWEEP_WALL=$(( $(date +%s) - SWEEP_T0 ))

# ---- aggregate ---------------------------------------------------------------
# One row per selected stage, whether or not it produced a report: a stage this
# sweep could not answer for is a HOLE and has to be visible as one, never
# quietly absent from the denominator.
ROWS="$OUT/.rows.jsonl"
: > "$ROWS"
while IFS= read -r sid; do
  rep="null"; [ -s "$REPORTS/$sid.json" ] && jq -e . "$REPORTS/$sid.json" >/dev/null 2>&1 && rep="$(cat "$REPORTS/$sid.json")"
  rcj="null"; [ -s "$LOGS/$sid.rc" ] && rcj="$(cat "$LOGS/$sid.rc")"
  # Log forensics the report does not carry. rcon_expect/rcon_scaffold check
  # every reply and die on a bad one, so these lines are not failures — they
  # are the places where a reply was empty or a silence had to be diagnosed,
  # and a stage that needed them repeatedly is a stage to look at.
  notes="$(jq -Rn '[inputs
      | select(test("no reply after|answered nothing under its fork|Unknown or incomplete command|Expected |Incorrect argument"))
      | .[0:400]] | unique' < "$LOGS/$sid.log" 2>/dev/null || echo '[]')"
  jq -nc --arg id "$sid" --argjson report "$rep" --argjson run "$rcj" \
    --argjson notes "${notes:-[]}" --arg log "$LOGS/$sid.log" \
    --argjson sel "$(jq -c --arg id "$sid" '.[] | select(.id == $id)' <<<"$SEL")" \
    '{stage_id: $id, family: $sel.family, enabled: $sel.enabled,
      variants_in_registry: $sel.variants,
      run: $run, report: $report, log: $log, log_notes: $notes}' >> "$ROWS"
done < <(jq -r '.[].id' <<<"$SEL")

# The classifier. Every kind here is a statement about what the sweep found,
# and the two that matter most are named exactly as BREADTH_PLAN.md names them:
#   probe_true_at_t0      a COMPLETION predicate already reads true (or the
#                         world reaches it for free) on the untouched world.
#                         This is the failure the sweep exists to catch.
#   guard_tripped_at_t0   a guard is already past its max before the first
#                         turn — the rollout starts disqualified.
# The rest classify why a stage could not be answered for at all.
AGG="$OUT/sweep.json"
jq -s --argjson wall "$SWEEP_WALL" --arg out "$OUT" \
  --argjson registry_version "$(jq '.registry_version' "$REGISTRY")" \
  --arg registry_dirty "$(git -C "$REPO_DIR" status --porcelain -- "$REGISTRY" 2>/dev/null | grep -q . && echo true || echo false)" \
  --arg runner_rev "$(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo unknown)" \
  --arg sides "$(IFS=,; echo "${LANE_SIDE[*]}")" \
  --argjson all_variants "$([ "$VARIANT_0_ONLY" = "1" ] && echo false || echo true)" \
  --arg at "$(date -Is)" '
  def reasons: (.report.reasons // []);
  def err: (.report.error // "");
  def classify:
    if .report == null then
      (if (.run.rc // 0) == 124 then
         [{kind: "timeout", detail: ("no report; killed after the per-stage timeout (rc 124)")}]
       else
         [{kind: "env_fail", detail: ("no report was written; runner rc=" + ((.run.rc // "n/a") | tostring))}] end)
    elif .report.verdict == "skip" then []
    else
      # t0 findings first — they are the point of the sweep.
      [ reasons[] | select(startswith("completion-true-at-t0:") or startswith("completion-free-at-t0:"))
        | {kind: "probe_true_at_t0", detail: .} ]
      + [ reasons[] | select(startswith("guard-over-max-at-t0:"))
          | {kind: "guard_tripped_at_t0", detail: .} ]
      # Probes that produced no value rather than a value: an unknown type
      # reaches dry_units as "unknown/unknown/unknown" and its number means
      # nothing, which is a defect in the report and not in the world.
      + [ (.report.variants // [])[] as $v
          | ($v.milestones // [])[]
          | select(.probe == "unknown" or .value_unit == "unknown")
          | {kind: "probe_error",
             detail: ("milestone " + .id + " (type " + .type + ") has no probe this runner knows @v" + ($v.idx | tostring))} ]
      + [ (.report.variants // [])[] as $v
          | ($v.guards // [])[]
          | select(.probe == "unknown" or .value_unit == "unknown")
          | {kind: "probe_error",
             detail: ("guard " + .id + " (type " + .type + ") has no probe this runner knows @v" + ($v.idx | tostring))} ]
      # Scaffold-side failures, split by what the runner named.
      + (if .report.verdict == "fail" and (err | length) > 0 then
           (if (err | test("variant scaffold command failed|kit give failed|kit scaffold")) then
              [{kind: "scaffold_failed", detail: err}]
            elif (err | test("^site |site '\''|site_|platform fill|clearance fill|could not|structure")) then
              [{kind: "site_failed", detail: err}]
            # Scaffolding failures are env_fail and never the scenarios fault
            # (drill-design: "a dead mock or companion records a scaffolding
            # outcome, not a capability outcome"). "never settled before go" is
            # one of these: the body did not come to rest inside the runners
            # settle window, which is a statement about the join, not about the
            # predicate — and it is the one that gets load-sensitive first.
            elif (err | test("did not join|exited before joining|never settled|did not become ready|no readable Pos|cargo|docker")) then
              [{kind: "env_fail", detail: err}]
            elif (reasons | any(startswith("completion-true-at-t0:") or startswith("completion-free-at-t0:") or startswith("guard-over-max-at-t0:"))) then
              []
            else [{kind: "other", detail: err}] end)
         else [] end)
      # A `fail` with no error string and no t0 reason must never vanish.
      + (if .report.verdict == "fail"
            and (err | length) == 0
            and (reasons | any(startswith("completion-") or startswith("guard-over-max-at-t0:"))) == false
         then [{kind: "other", detail: ("fail with reasons " + (reasons | join(" ")))}] else [] end)
    end;
  def warns:
    [ reasons[] | select(startswith("milestone-true-at-t0:") or startswith("milestone-free-at-t0:")
                         or startswith("variants-not-swept:")) ];
  map(. + {findings: classify, warnings: warns})
  | {schema: "dry_scaffold_sweep/1",
     at: $at, out: $out, wall_clock_s: $wall,
     registry_version: $registry_version, registry_dirty: ($registry_dirty == "true"),
     runner_rev: $runner_rev, sides: ($sides | split(",")), all_variants: $all_variants,
     totals: {
       stages: length,
       enabled: [.[] | select(.enabled)] | length,
       disabled: [.[] | select(.enabled | not)] | length,
       variant_worlds_swept: (([.[] | (.report.variants // []) | length] | add) // 0),
       # `wall_clock_s` above is THIS INVOCATION wall, so a --resume
       # re-aggregation reports its own few seconds rather than the whole
       # sweep. The per-stage times come from the .rc files, which survive a
       # resume, so this total keeps describing the run that built the worlds.
       stage_wall_s_total: (([.[] | .run.wall_s // 0] | add) // 0),
       pass:  [.[] | select(.report.verdict == "pass")]  | length,
       warn:  [.[] | select(.report.verdict == "warn")]  | length,
       fail:  [.[] | select(.report.verdict == "fail")]  | length,
       skip:  [.[] | select(.report.verdict == "skip")]  | length,
       no_report: [.[] | select(.report == null)] | length,
       with_findings: [.[] | select(.findings | length > 0)] | length},
     by_family: (group_by(.family)
       | map({family: .[0].family, stages: length,
              pass: [.[] | select(.report.verdict == "pass")] | length,
              warn: [.[] | select(.report.verdict == "warn")] | length,
              fail: [.[] | select(.report.verdict == "fail")] | length,
              skip: [.[] | select(.report.verdict == "skip")] | length,
              no_report: [.[] | select(.report == null)] | length})
       | sort_by(.family)),
     findings: [ .[] | . as $s | .findings[]
                 | {stage_id: $s.stage_id, family: $s.family, enabled: $s.enabled,
                    kind: .kind, detail: .detail, log: $s.log} ],
     skipped: [ .[] | select(.report.verdict == "skip")
                | {stage_id, family, enabled,
                   why: ((.report.reasons // []) | join(" "))} ],
     stages: map({stage_id, family, enabled,
                  verdict: (.report.verdict // "no-report"),
                  site: (.report.site // null),
                  dimension: (.report.dimension // null),
                  variants_swept: ((.report.variants // []) | length),
                  variants_in_registry,
                  reasons: (.report.reasons // []),
                  warnings, findings,
                  rc: (.run.rc // null), wall_s: (.run.wall_s // null),
                  lane: (.run.lane // null), side: (.run.side // null),
                  log_notes, log})}' \
  "$ROWS" > "$AGG"
rm -f "$ROWS"

# ---- human summary -----------------------------------------------------------
SUMMARY="$OUT/SUMMARY.txt"
{
  echo "dry-scaffold sweep — $(jq -r .at "$AGG")"
  echo "registry v$(jq -r .registry_version "$AGG")$(jq -r 'if .registry_dirty then " (DIRTY)" else "" end' "$AGG")  runner $(jq -r .runner_rev "$AGG")"
  echo "sides: $(jq -r '.sides | join(",")' "$AGG")   all_variants=$(jq -r .all_variants "$AGG")   wall $(jq -r .wall_clock_s "$AGG")s"
  echo
  jq -r '.totals | "stages \(.stages)  (enabled \(.enabled), disabled \(.disabled))   variant-worlds swept \(.variant_worlds_swept)",
                   "pass \(.pass)  warn \(.warn)  FAIL \(.fail)  skip \(.skip)  no-report \(.no_report)",
                   "per-stage time summed: \(.stage_wall_s_total)s (survives --resume; the wall above is this invocation)"' "$AGG"
  echo
  echo "-- findings (the sweeps own question first) --"
  jq -r 'if (.findings | length) == 0 then "  none" else
           (.findings | group_by(.kind) | .[] |
             "  " + (.[0].kind) + " x" + (length | tostring),
             (.[] | "      " + .stage_id + (if .enabled then "" else " [disabled]" end) + "  " + .detail))
         end' "$AGG"
  echo
  echo "-- warnings (non-completion milestone true at t0, partial coverage) --"
  jq -r 'if ([.stages[] | select(.warnings | length > 0)] | length) == 0 then "  none" else
           (.stages[] | select(.warnings | length > 0)
            | "  " + .stage_id + "  " + (.warnings | join(" "))) end' "$AGG"
  echo
  echo "-- skipped (runner feature absent) --"
  jq -r 'if (.skipped | length) == 0 then "  none" else
           (.skipped[] | "  " + .stage_id + "  " + .why) end' "$AGG"
  echo
  echo "-- by family --"
  jq -r '.by_family[] | "  \(.family)\tstages \(.stages)\tpass \(.pass)\twarn \(.warn)\tfail \(.fail)\tskip \(.skip)\tno-report \(.no_report)"' "$AGG"
  echo
  echo "-- rcon notes seen in lane logs (not failures; every reply was checked) --"
  jq -r 'if ([.stages[] | select(.log_notes | length > 0)] | length) == 0 then "  none" else
           (.stages[] | select(.log_notes | length > 0)
            | "  " + .stage_id + " x" + (.log_notes | length | tostring)) end' "$AGG"
  echo
  echo "report: $AGG"
} > "$SUMMARY"
cat "$SUMMARY"

# Exit code is what CI and a cron job key on: non-zero if any stage FAILED or
# could not be answered for. `warn` and `skip` are visible and pass, exactly as
# run_stages.sh --dry-scaffold treats them.
BAD="$(jq '[.totals.fail, .totals.no_report] | add' "$AGG")"
[ "$LANE_FAIL" = "0" ] || log "note: at least one lane exited non-zero (expected when a stage FAILs)"
if [ "$BAD" -gt 0 ]; then
  log "$BAD stage(s) failed or produced no report — see $SUMMARY"
  exit 1
fi
log "no failures. $SUMMARY"
exit 0
