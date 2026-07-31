# The obs_v2 judgment (LOOP_PLAN P1) — memo

**Status: CLOSED 2026-07-31 — GATE FLIPPED (Simon's call, this memo's
recommendation).** `train/episode_gate.py`: `allow_obs_v2` defaults True,
`OBS_V2_EPISODES=0` is the explicit pre-judgment escape hatch; pinned by
`test_obs_v2_is_admissible_by_default_since_the_p1_judgment` and the
updated system-prompt era test. P3/P4 are unblocked.

The question, from LOOP_PLAN: is the obs_v2 representation *good* — factually
honest, behaviorally at-least-neutral, affordably priced — such that drill
data recorded under it may enter training?

## Leg 1 — facts audit (machine finds, human adjudicates)

Method revised 2026-07-31 after two rounds of human-first UX: reading ~50
rendered observations is judging a day by a transcript of a minute, and
most of each observation is terrain render (see composition below). The
audit inverted: **`eval/audit_obs.py` reads every consecutive turn pair in
bulk and emits evidence-backed findings** (data/review/obs_findings.jsonl);
the human adjudicates FINDINGS on the dash `/obsaudit` queue — confirm
defect / not a defect — and confirmations land in obs_audit.jsonl as
defect ratings. Checks are conservative: unparseable evidence → silence
(v1 of the goto check produced 77 false positives by counting honest
"already walking" acks as movement claims; the rewrite produced 3 real
stalls).

First machine pass (26 episodes: pre-restart live, 6 v2 bench trials, the
fresh live episode): **20 findings, 3 classes** —
- `obs_name_unaddressable` ×16: the obs offered a name and targeting it
  bounced `no_target` — boats (the known trap) AND bare mobs (Zombie,
  Skeleton, Enderman), a CraftingTable, and — most seriously — `#N` object
  ids, the era's sanctioned addressing form. Mob cases may be honest LOS
  races; the queue exists to sort those.
- `stuck_walking` ×3: 3+ consecutive turns of "already walking to (X)"
  with you.pos frozen — a body stall the observation never surfaces AS a
  stall (two at the bench start column, plausibly part of s3's
  bimodality; one in the live episode within 30 min of restart).
- `arrived_but_elsewhere` ×1: goto said "arrived", next obs stands 5
  blocks away.

Where the 1110 tokens go (composition, 40-obs sample, served tokenizer):
`surface` 38.1% + `objects` 23.9% = **62% terrain render**; `you` 9.3%,
`distant` 6.2%, `recent_chat` 6.0%; everything else ≤4%. `memories` is
0.4% — the felt "wall of text" is the surface layer. This is the obs_v2.1
trim map if the cost leg's 2.41× needs paying down.

**The corpus correction that settled it (Simon, 2026-07-31 evening): the
training data comes from the DRILL WORLDS — that is the entire point of the
stage pivot — so the audit corpus is the drill rollouts, and live findings
are context, not verdict.** Machine pass over ALL 32 existing drill
episodes (16 combat_zombie_1v1, 11 combat_skeleton_cover, 3
combat_zombie_pack, 2 shelter_nightfall; 101 turns, 69 transitions):
**ZERO findings.** The manufactured trajectories do not contain the defect
classes that riddle live data — measured, not assumed.

Honest bounds on that zero: (a) six mechanical check classes, not
omniscience; (b) drills are short by design (combat 1–3 turns), so the
per-episode surface is small; (c) shelter/recovery — the P4 targets — have
only 2 rollouts so far. The auditor is one command
(`eval/audit_obs.py --glob 'train/stages/results/*/rollout-*/episodes/*.jsonl'
--write`), so every future drill run should be re-audited as the corpus
grows; a finding appearing IN drill data reopens this leg.

The 20 live/bench findings stand as HARNESS fix items, not gate blockers
(live data is not in the training path): the unaddressable-name family —
boats (known), bare mob names, `#N` ids going stale, a CraftingTable —
plus stalls the obs never surfaces, and one false "arrived". Filed in
NEXT_STEPS.md alongside the furnace-fuel misreport.

- Leg 1 verdict: **PASS for the drill corpus** (0 findings / 69
  transitions), with the live-data defect list filed as bot work.

## Leg 2 — behavior A/B (bench v5, untuned Qwen3.6 -Fast)

Same seed, same suite, same base; only the observation package differs.
NOTE the deliberate pairing: EMIL_OBS_V2=0 brings
EMIL_PROGRESSION_IMPERATIVES=1 by the model_env.sh derivation — the
comparison is "the v1 condition as it actually ran" vs "the v2 condition as
it actually runs", not a single-variable isolate.

- obs_v2=1: sweep-20260731-115103 suite 0.562 [0.562, 0.562] and
  sweep-20260731-132302 suite 0.583 [0.531, 0.625] (6 trials total;
  s1/s2 pass 6/6, s3 bimodal 1/4|3/4, s4 ≤1/4).
- obs_v2=0: sweep-20260731-154614 suite 0.554 **[0.319, 0.812]** — trials
  0.319 / 0.531 / 0.812. s1 2/3, s2 3/3, s3 0/3, s4 1/3 — including the
  ONLY s4 completion any condition has produced (t3, 380s).
- **Verdict (2026-07-31): WITHIN NOISE — obs_v2 does not regress decision
  quality.** Both compares (`--allow-differ obs_v2`):
  115103 vs 154614: suite delta -0.008 [-0.243, +0.250]; 132302 vs 154614:
  suite delta -0.029 [-0.254, +0.218]; every per-stage delta also within
  noise. The A/B bar ("must not regress") is met.
- The texture that isn't in the verdict: v1 is WILDLY variable (0.32→0.81,
  CI spanning half the scale) where v2 is tight and reproducible
  ([0.562,0.562] on one sweep). A representation that makes behavior
  repeatable is worth something the delta CI can't price — and v1's lone
  s4 pass happened under progression_imperatives, the coupled variable.
- Caveat carried from BENCH_PLAN §10: all these runs are dirty-tree stamped;
  the A/B delta is still valid (both sides equally dirty, same code), but
  the absolute numbers should not be quoted as capability results.

## Leg 3 — token cost (served tokenizer, `eval/obs_token_cost.py`)

Measured against vLLM /tokenize (the tokenizer the brain actually pays),
observations collected from the A/B sweeps' own bench episodes — same
stages, same seed.

- obs_v2=1 (from sweep-115103-t1 + sweep-132302-t1): n=96, **mean 1110
  tokens/obs**, p50 1173, p90 1312, max 1417, **chars/token 2.53**.
- obs_v2=0 (from sweep-154614-t1..t3): n=89, **mean 461 tokens/obs**,
  p50 508, p90 630, max 680, chars/token 3.14.
- **obs_v2 costs 2.41× per observation** (2.31× at the median): ~650 extra
  tokens per turn. Over a ~30-turn context window that is ~19.5k tokens of
  additional observation weight — the LLM_CONTEXT_WINDOW budget (a
  4-chars/token estimate) must be re-derived with measured ratios before
  the next context-horizon complaint gets blamed on the model.
- Context-budget implication: LLM_CONTEXT_WINDOW counts a 4-chars/token
  estimate; the real ratio on observations is ~2.53, so the estimator
  under-counts obs weight by ~1.6×. Whatever this leg concludes about
  v1-vs-v2 cost, the budget arithmetic in run/model_env.sh should be
  re-derived from measured ratios (follow-up, not a blocker).

## Decision

All three legs concluded 2026-07-31. **Recommendation: FLIP THE GATE.**

- Leg 1: drill corpus clean — 0 machine findings over all 32 drill
  episodes / 69 transitions (live-data defects filed as bot work; live is
  not in the training path).
- Leg 2: A/B within noise on suite and every stage — obs_v2 does not
  regress decision quality, and it makes behavior dramatically more
  repeatable (v2 CI width 0.00–0.09 vs v1's 0.49).
- Leg 3: 2.41× tokens/obs is the price; the composition map (62% terrain
  render) is the obs_v2.1 trim path if the context horizon demands it.
  Not a gate blocker.

Standing condition: re-run the auditor over every new drill run; a finding
appearing IN drill data reopens leg 1. The flip itself =
train/episode_gate.py obs_v2 admission + DRILL_EPISODES opt-in at the next
build (P4's DRILL_MAX_FRAC 0.2 cycle).
