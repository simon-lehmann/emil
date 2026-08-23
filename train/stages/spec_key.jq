# spec_key — the BEHAVIORAL identity of one stage (SPEC_HASH_DECISION.md §5).
#
# Canonical form: the stage object with the descriptive DENYLIST removed and
# every criteria_set reference expanded inline into its milestone's/guard's own
# `criteria` (merged, sorted, reference dropped) — so a set RENAMED with
# identical content is a no-op and a set whose CONTENT changes invalidates
# exactly the stages that reference it. Piped through `jq -cS`, so neither key
# order nor set-entry order can ever change the hash.
#
# This file is the single statement of the algorithm. Three consumers run it
# byte-identically:
#   * run_stages.sh computes SPEC_KEY through it beside SPEC_HASH;
#   * gen_spec_key_backfill.py replays it over committed registry history;
#   * train/tests/test_stage_spec_key.py pins the denylist below to this
#     file's text — removing a field from the hash means editing BOTH files,
#     on purpose. A NEW field is hashed by default (denylist, not allowlist).
#
# DENYLIST (descriptive only — verbatim from SPEC_HASH_DECISION.md §5):
#   title, comment, tags, capability, ladder, requires, lanes_max,
#   budgets.par_turns, budgets.calibrated_from
#
# Usage: jq -cS --arg id <stage_id> -f spec_key.jq stages.json | sha256sum
.criteria_sets as $sets
| .stages[] | select(.id == $id)
| del(.title, .comment, .tags, .capability, .ladder, .requires, .lanes_max)
| (if .budgets then .budgets |= del(.par_turns, .calibrated_from) else . end)
| def expand: map(
    if .criteria_set
    then (.criteria = (((.criteria // []) + ($sets[.criteria_set] // [])) | sort)
          | del(.criteria_set))
    else . end);
  (if .milestones then .milestones |= expand else . end)
| (if .guards then .guards |= expand else . end)
