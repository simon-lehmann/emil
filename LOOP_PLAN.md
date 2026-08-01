# LOOP_PLAN — close the loop once: calibrated instrument → judged representation → one drill-trained checkpoint

Status: DRAFTED 2026-07-30 (external review synthesis). Companion to
STAGE_PLAN.md (data generation) and eval/BENCH_PLAN.md (measurement). This
document is about *sequencing*: the shortest path from "instruments built"
to "one calibrated reading of one drill-trained checkpoint," with nothing
new built along the way that the path doesn't need.

## Why this order

The 2026-07-30 review found the same pattern in all three subsystems
(train/, bot/, eval/): instrumentation at research-lab standard, statistics
lagging behind it. Concretely:

- Every model-vs-model comparison to date is n=1 on one seed, while the
  measured no-model noise floor is ~10% (BENCH_PLAN §6C: two identical
  oracle runs, 187 s vs 206 s first_log).
- Only s2 has valid v3 calibration. s1/s3/s4 oracle scripts still call
  `mine_block` (deleted 2026-07-26) and s3's additionally leans on
  `underfoot` (deleted 2026-07-29b); their v3 zeros validate nothing.
  The canopy start_pos defect (§4f-bis) rode into v3 unchanged.
- bench.sh runs config.rs defaults (2048 output tokens / 20480 window)
  while live.sh exports 6144 / 36000 — the bench measures a think-truncated
  model that live doesn't run. Neither value lands in meta.json; serve
  images are mutable nightly tags with no digest recorded; calibration runs
  inherit lineage from whatever container answers on :8000.
- The drill selector implements only the golden path: no recovery
  admission (K_rec unimplemented), par_turns null everywhere (efficiency
  selection vacuous, no anti-exploit floor), ranking variant-blind.
- Drills record obs_v2; the gate excludes obs_v2 — everything collected is
  inventory for a judgment not yet made.

Dependency chain, therefore: **fix the instrument (P0) → use it to judge
obs_v2 (P1) and the base (P2) → finish the selector's statistics (P3) →
run one small drill-inclusive cycle end-to-end (P4).** Debt that now
affects data quality (P5) runs alongside, never blocking.

Standing rule for this plan: no new stages, senses, or roster growth until
P4's exit criterion is met. The loop proven once beats the roster grown 5×.

## P0 — bench v4: make the instrument trustworthy

1. **mock_llm.py: position-relative binding.** The dig-down stages became
   inexpressible for scripts when `underfoot` was cut: the model digs by
   reading its own coordinates and hitting `x,y-1,z`, and the mock needs
   the same eyes. Add `$rel:dx,dy,dz` — bound against the newest
   observation's position exactly as `$object:` binds against `objects`
   (skip-if-unresolvable semantics identical). A reference, not a policy:
   the script still decides what to do with the cell.
2. **Port s1/s3/s4 oracle scripts to the controls-1 surface.** `hit{}` +
   `$object:`/`$rel:` forms; species fallbacks survive only where the
   objects layer can express them (block-by-kind targeting no longer
   exists — that's a surface fact, the scripts follow it). s3's leaf-sweep
   workaround dies with the canopy start_pos (item 5).
3. **bench.sh: config contract.** One sourced env fragment
   (`run/serve_env.sh` or similar) owns LLM_MAX_TOKENS / LLM_CONTEXT_WINDOW
   for BOTH live.sh and bench.sh — drift becomes impossible rather than
   discouraged. meta.json additionally records: both budgets, the serving
   image digest (`docker inspect --format '{{index .Image}}'` resolved to
   a repo digest), and `mode: model|oracle|floor` with the script dir
   basename. Calibration mode skips the lineage autodetect (a floor sweep
   attributed to npc-v10's dataset is false lineage) and stamps
   model/lineage as null explicitly.
4. **Trials + CI.** `eval/bench_sweep.sh` runs N trials (default 3) of
   bench.sh back-to-back on the same seed + suite; `eval/bench_ci.py`
   aggregates per-stage and suite scores with a bootstrap CI (sweep rows go
   to results/sweeps.jsonl — a separate ledger, so per-run tooling never
   guesses at row shapes). The promotion rule becomes "CI excludes zero,"
   owned in exactly one place: `bench_ci.py --compare A B` is the verdict
   path, and it refuses cross-seed/suite/obs comparisons outright.
   (BUILT 2026-07-30 with mixed-condition refusal, unclean propagation,
   missing-row-scores-zero parity; test_e11.) Multi-seed stays out of
   v4 scope: start_pos is seed-calibrated by design, so seed expansion is
   its own item (per-seed start_pos table) and lands with P3/P4 where
   drill-overfit detection needs it. Same-seed repeat trials already
   capture the measured noise floor, which is run-to-run, not seed-to-seed.
5. **v4 world fix.** Probe seed emil-bench-1 on :25566 for a ground-level
   start (same spruce cluster, y at terrain — rcon `execute if block`
   walk down the column at/near -51,~,-24), set start_pos, bump
   suite_version to 4 (content change ⇒ bump; v3 scores void per the
   standing rule). par_s stays null until the v4 oracle writes it.
6. **v4 calibration sweep.** Oracle + floor × 5 stages × 3 trials via the
   sweep runner. calibrate.py verdicts decide s5: if the smelt-collect
   deadlock doesn't fall out of the s5 oracle rewrite, s5 leaves
   `stages_expected` for v4 (honest 4-stage denominator > fake 5-stage
   one) and gets its own fix item.

   *2026-07-30, first sweep's verdicts → suite v5.* The v4 oracle sweep
   (sweep-20260730-205951) went s1 3/3, s2 2/3, s3 3/3, s4 **0/3 at exactly
   0.25**, s5 0/3 at ~0.2. Two deterministic failures, two real defects
   (BENCH_PLAN.md §10 has the evidence): (a) terrain persisted across
   stages — s4 teleported into s3's dig shaft; bench.sh now runs
   `cycle_world()` before every stage, and s4's oracle is single-phase to
   fit the timeout; (b) s5's smelt reports loading fuel that never lands in
   the furnace (the live "furnace transfer misreport", now bench-confirmed)
   — s5 is `parked` in bench_scenarios.json until that bot fix, and the fix
   item lives in P3/P5 land, not P0. suite_version 5; no v4 pars existed,
   nothing comparable lost.

**Exit criterion:** every stage in v5's `stages_expected` shows oracle ≈ 1
/ floor ≈ 0 with non-overlapping CIs, par_s written by calibrate.py, and
two identical untuned-base sweeps produce overlapping CIs. Until then, no
number from this bench supports a decision.

**✅ MET 2026-07-31** (BENCH_PLAN.md §10): oracle [1.00,1.00] /
floor [0.00,0.00]; pars s1=12 s2=140 s3=517 s4=659; base repeatability
delta +0.021 [-0.031,+0.063] within noise. Caveat: the six base runs are
stamped dirty-tree — commit before quoting their capability numbers in P2.

## P1 — the obs_v2 judgment (upstream gate on all drill data)

Protocol, so it stops being an open-ended judgment call:

1. **Facts audit (eyes):** ~50 rendered obs_v2 observations sampled across
   the existing drill rollouts, checked against the dash camera. Question
   per observation: is anything stated false, missing, or misleading?
   (The honest-harness bar — the only part that needs a human.)
2. **Behavior A/B (instrument):** untuned base on bench v4, EMIL_OBS_V2=0
   vs 1, same seed, sweep CIs. obs_v2 must not regress decision quality.
3. **Cost:** tokens/observation, v1 vs v2, on the same turns — feeds the
   context-horizon budget (the 4-chars/token estimator is known-coarse;
   measure with the served tokenizer).

Output: a decision memo appended to OBSERVATION_OVERHAUL.md, then flip
`episode_gate.py`'s obs_v2 exclusion. Every drill rollout already recorded
becomes admissible inventory the same day. If the audit fails, the fix
list IS the memo, and the gate stays shut — that outcome is cheaper now
than three checkpoints later.

## P2 — the base decision (before mass rollout generation)

Qwen3.6-35B-A3B `-Fast` vs Nemotron 3 Nano on bench v4, sweep CIs, same
serve-recipe rules (serve/qwen.sh vs serve/nemotron.sh as blessed;
bench.sh asserts the digest it fingerprinted matches the recipe's image).
Do this BEFORE scaling rollouts: drill trajectories are self-distilled
from the rolling checkpoint, so data generated on the losing base is
partially sunk cost — and NEXT_STEPS already notes the capability eval
doubles as stage rollouts.

Plus one measurement nobody has yet: **turn-latency composition** — a
scripted sample of live-shaped turns, timed as prefill / think tokens /
decode / body settle. Every combat finding points at 5–10 s per decision;
know which term dominates before crediting the 108-vs-63 tok/s decode win
as the fix. If Qwen wins: explicit era cut, per the standing discipline.

## P3 — finish the drill selector's statistics

The plumbing exists (STAGE_PLAN §12 built log); the selection math is the
unimplemented half:

1. Par + floor scripts per stage (STAGE_PLAN §9) via the same mock
   mechanism as P0.1-2 — a stage the oracle can't beat 5/5 is a broken
   stage, and rollouts against it select for exploits.
2. **Recovery admission path** — K_rec, setback markers, the
   `tight recovery` class of P3-the-principle. This is the data class the
   stage pivot exists for; until it lands the pipeline manufactures the
   golden-path brittleness its own design doc warns about. Ranked above
   any new stage.
3. Variant-aware selection: rank/cap within kit variant, not across —
   raw-turns ranking preferentially keeps easiest-kit trajectories and
   silently undoes P6-the-principle.
4. Runner contract fixture: run_stages.sh smoke emits a golden
   results.jsonl; a train/tests test consumes it. A bash field rename must
   fail Python CI, not pass it.
5. combat_retreat + combat_drowned enablement, and the A5 check (does the
   Threat event actually render into observations — 1/12 first
   observations is a bug smell; combat data is unusable until wakes are
   reliable).

## P4 — one drill-inclusive cycle, end to end, small

DRILL_MAX_FRAC ≈ 0.2, **one family: shelter/recovery** (the death-ledger
killers; no dependency on combat-engine maturity). Build (scrub auditor
green) → train → bench v4 sweep gate → attribution.py answers the question
the lineage chain was built for: did shelter drills move survival without
regressing s2. 

**Exit criterion (the whole plan's):** a drill-trained checkpoint with a
CI-backed non-regression verdict on bench v4 and a positive attribution on
its target family. Only after that: raise the frac, add stages, combat
family, seed expansion.

*Status 2026-08-01 — dataset built, training HELD for more dojo data.*
P2 was closed the same day by Simon's fiat (Qwen3.6-35B-A3B stays, Nemotron
retired — no bench A/B; the latency-composition measurement survives as an
optional item). First drill-inclusive build = **ds-5c08fff6f048**: 6
trajectories (recovery 4/8 from run 195338, shelter v7 2/8 from 212538; the
v6 free-dawn run 202601 is poison, never admit it), par null → all
admitted `uncalibrated`, per-variant par deferred. The build surfaced and
fixed three data-path defects (review-sample truncation that dropped a real
completion, system-prompt shingles that emptied val, drills stranded in
val — drills now always train). Decision: 247 drill rows ≈ 1% of the mix is
too thin a dose for a readable attribution verdict — farm more batches of
the SAME two stages first (~15–20 trajectories), rebuild, then run the
cycle. The full step sequence, spike checklist, and MTP-head survival
guards live in **train/README.md § npc-v11 runbook** — that section is the
execution document for this P4.

## P5 — debt that now affects data quality (parallel, non-blocking)

1. Tick-thread sim harness: extend the FakeWorld pattern
   (percept.rs/swim) to activity phase stepping + reflex/engine interlocks.
   Justification changed class: combat-engine correctness is now
   *training-data correctness* (reflex-vs-brain attribution, A1).
2. `Shared` decomposition — start with the combat/threat/hold cluster
   (the interlock comments in reflexes.rs:150,318 are the map). Chip, not
   rewrite.
3. Exit-42 path parity with SIGTERM (flush_and_lock + handoff note) —
   small, real, found in review.

## What this plan does NOT change

- Live stays canon; nothing here touches :25565 or his live memory.
- Bench stays held out from stages (STAGE_PLAN P4 untouched).
- harness-not-oracle, corpus-names-no-tools: untouched.
- The base-model question is decided by P2's instrument, not by this
  document.
