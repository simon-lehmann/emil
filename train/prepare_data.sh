#!/usr/bin/env bash
# prepare_data.sh — the data-prep pipeline in one command (README step 1).
#
# Runs, in order, the steps that were manual (and partially forgotten) for v8:
#   0. distill thinks from the CURRENT episode pool (era-matched sidecar —
#      v8's sidecar was era-1-keyed, matched nothing, and silently trained
#      empty-think targets); then, OPT-IN (SYNTH_THINKS=1), synthesize genuine
#      decision reasoning for the ~87% of turns that logged no reasoning (else
#      they train _fallback_think's action-RESTATEMENT — patterns, not decisions)
#   1. build the dataset against the cumulative curation store, emitting a
#      review queue of never-reviewed example ids
#   2. review new items with a haiku pass (train/review_dataset.py) and
#      rebuild so fresh drop verdicts take effect
#   3. hard-fail if episodes made it into the mix but zero thinks attached
#      (the exact v8 gap: NO_THINK stays required forever if this slips)
#
# Extra args pass through to build_dataset.py (e.g. --sources episodes).
# Env: SKIP_THINKS=1 (no server available), SKIP_REVIEW=1 (build only),
#      ALLOW_UNREVIEWED=1 (train despite failed review batches),
#      SYNTH_THINKS=1 (also synthesize decision reasoning for reasoning-less turns
#      — EXPENSIVE, and the server on :8000 MUST be the untuned base, never a
#      finetune authoring its own next-cycle targets).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CURATION=data/review/curation.jsonl
QUEUE=train/data/review_queue.jsonl
die() { echo "[prepare_data ABORT] $*" >&2; exit 1; }

# ---- 0. distilled thinks (idempotent; needs the OpenAI-compat server) -------
if [ "${SKIP_THINKS:-0}" != "1" ]; then
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null \
    || die "no model serving on :8000 — distill_thinks.py needs it. Start one (serve/nemotron.sh) or SKIP_THINKS=1."
  python3 train/distill_thinks.py
  # 0b. OPT-IN decision-reasoning synthesis. Runs AFTER distill so authentic
  #     distilled thinks always win the (ep_id,turn) gap-fill; only turns distill
  #     left empty get a synthesized decision think. Action-blind forward
  #     derivation + agreement filter (train/synthesize_thinks.py). One forward
  #     pass per turn → SLOW over the full pool, but idempotent/incremental.
  #     PRECONDITION: :8000 must serve the UNTUNED BASE, not a finetune.
  if [ "${SYNTH_THINKS:-0}" = "1" ]; then
    python3 train/synthesize_thinks.py
  fi
else
  echo "[prepare_data] SKIP_THINKS=1 — thinks sidecar not refreshed"
fi

# ---- cumulative curation store (seeded once from the manual v8 review) ------
if [ ! -f "$CURATION" ]; then
  cp data/review/v8-curation.jsonl "$CURATION"
  echo "[prepare_data] seeded $CURATION from v8-curation.jsonl"
fi

# ---- 1. build + emit review queue -------------------------------------------
python3 train/build_dataset.py --curation "$CURATION" --emit-review-queue "$QUEUE" "$@"

# ---- 2. review new items, then rebuild with their verdicts ------------------
if [ -s "$QUEUE" ] && [ "${SKIP_REVIEW:-0}" != "1" ]; then
  rc=0
  python3 train/review_dataset.py --queue "$QUEUE" --curation "$CURATION" || rc=$?
  if [ "$rc" -ne 0 ] && [ "${ALLOW_UNREVIEWED:-0}" != "1" ]; then
    die "review left items unverdicted (rc=$rc). Re-run, or ALLOW_UNREVIEWED=1 to train them untagged."
  fi
  python3 train/build_dataset.py --curation "$CURATION" --emit-review-queue "$QUEUE" "$@"
fi

# ---- 3. the v8 gap guard: episodes in mix => thinks must have attached ------
python3 - <<'EOF'
import json, sys
m = json.load(open("train/data/MANIFEST.json"))
eps = m["mix"]["train"].get("episodes", 0)
attached = m["drops"]["episodes"].get("short_thinks_attached", 0)
if eps > 0 and attached == 0:
    sys.exit("[prepare_data ABORT] mix has %d episode example(s) but "
             "short_thinks_attached=0 — the thinks sidecar matched nothing "
             "(stale era keys?). Re-run train/distill_thinks.py against the "
             "current episode pool; this exact gap made npc-v8 train "
             "empty-think targets." % eps)
print(f"[prepare_data] OK: episodes={eps}, short_thinks_attached={attached}")
EOF

echo "[prepare_data] dataset ready: $(python3 -c "import json; print(json.load(open('train/data/MANIFEST.json'))['dataset_id'])")"
