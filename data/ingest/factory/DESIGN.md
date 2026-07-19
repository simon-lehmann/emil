# Scenario Factory — design (Stream E)

Verified synthetic decision-data generation for emil, following the APIGen-style funnel:
**taxonomy × situation cards → mass generation → mechanical gates → LLM judge → refute pass →
dedup/balance → promote**. Target: 3,000–6,000 verified scenario examples. Literature anchor:
unverified synthetic data *hurts* small models (−4…−12 BFCL pts in APIGen ablations); verified
beats volume (5k verified trajectories > GPT-4o-scale teachers, APIGen-MT).

## Files here

- `taxonomy.json` — machine-readable decision taxonomy: 17 leaves, each with situation
  dimensions, expected tools, a correctness rubric, and known distractor answers. The sampler
  iterates leaves; the judge reads the leaf rubric.
- `exemplars/gold.jsonl` — hand-written gold scenarios in the **exact live scenario schema**
  (same shape as `data/datasets/scenarios/*.jsonl`). Used as in-context examples (6-gold+2-recycled
  pattern) and as the style anchor. Must pass `validate_scenarios.py` before use.
- (phase 2) `sampler.py` — situation-card generator; `generate.py` — batch driver; `judge.py` —
  gate stages c/d.

## Output contract (frozen)

One JSON line per scenario, identical to the live bank:

```json
{"id":"factory-<leaf>-<n>","situation":{"health":int,"hunger":int,"inventory":{"Kind":n},
 "holding":"Kind","position":{"x":int,"y":int,"z":int},"time_of_day":str,
 "nearby_blocks":["Kind DIR n"],"nearby_mobs":["Kind DIR n"],"items_on_ground":[],
 "recent_chat":[],"events":[str]},"context":str,
 "ideal_actions":[{"tool":str,"args":{},"why":str}],"teach":[str],"tags":["difficulty:x","phase:y","leaf:z","gen:factory-v1"]}
```

Hard rules the generator must obey (mechanical gate rejects violations):
- **Tools**: only the frozen 12 — chat, hunt_player, hunt_mob, goto, follow_player, wait,
  mine_block, eat, craft, equip, place_block, remember. Arg shapes as in `bot/TOOLS.md`.
- **Names**: PascalCase azalea Debug form (`OakLog`, `IronOre`, `CookedBeef`); every name must
  fold-resolve against `data/ingest/item_names.json`.
- **craft() whitelist**: the bot knows only the ~24 curated recipes in `bot/src/skills.rs`
  RECIPES (planks/sticks/crafting table/torch/furnace/chest/bread/shield, wood/stone/iron
  pickaxe/axe/sword, smelts IronIngot←RawIron, CookedBeef←Beef, CookedPorkchop←Porkchop).
  A generated `craft` call outside that table is an auto-reject. **Regenerate this whitelist
  from skills.rs at factory-build time — do not trust this prose.**
- **Direction math**: E=+x, W=−x, S=+z, N=−z. Any `ideal_actions` coordinate must be derivable
  from `position` + a `nearby_blocks`/`nearby_mobs` compass entry (gate checks consistency).
- **Rationale style**: `why` is one short situated sentence referencing obs facts — match the
  logged-episode register, never teacher-verbose.
- **hunt_mob exists.** Older bank scenarios teach "no mob-attack tool"; that is stale
  (pre-2026-07-17). Never generate that pattern; a cleanup pass over the live bank is pending.

## The funnel

1. **Situation sampler** (code, free): draw a card = biome/locale × time × health/hunger band ×
   inventory archetype × threat set × goal phase × optional distractor percept, crossed with a
   taxonomy leaf. Randomize the number of in-context seeds per prompt (APIGen); include 6 gold +
   2 recycled-verified exemplars; temperature 0.7–1.0. A slice of cards is seeded from **real
   episode observation snapshots** (`data/episodes/`) to stay near on-policy.
2. **Mass generation** — Haiku 4.5 via Batch API (50% off), rubric+exemplar prefix under
   `cache_control` (stable prefix first, card last). Overgenerate 1.5–2×. An Evol pass mutates a
   subset: add hazard / degrade inventory / add distractor / break the obvious tool.
3. **Gates, cheap→expensive**:
   a. schema + name-fold vs `item_names.json` + craft-whitelist + direction-math consistency;
   b. `validate_scenarios.py` (real build gates, obs schema, frozen vocab);
   c. LLM judge (Sonnet, batch; judge ≠ generator) scoring 5 factors: salience (addresses the
      most pressing need in obs), argument validity vs obs, best-tool-in-kit (not merely legal),
      ordering soundness (safety before greed), rationale groundedness/brevity;
   d. refute pass on borderline scores only: judge argues the action is *wrong* (wasted
      resources, ignored hazard, wrong phase); drop if the refutation sticks.
   **Rejects are never trained on.**
4. **Dedup + balance**: key = (leaf, situation-delta digest, tool sequence + args) — the JSON
   template makes whole-line lexical dedup blind, so hash semantic fields only. MinHash ~0.85
   Jaccard + embedding min-neighbor distance. Cap every (leaf × difficulty × phase) cell at
   ~5–8% of the set; backfill thin cells with targeted generation, not global overgeneration.
5. **Promote**: survivors land in `data/datasets/scenarios/` as `factory-*.jsonl`;
   `build_dataset.py` (with its dedup gate) assembles the final mix. Real episode rows stay
   ≥10–20% of train tokens per epoch (`--real-floor`).

## Cost/tiering

Design (this doc + taxonomy + exemplars): frontier, one-time — done in-session.
Generation: Haiku 4.5 ($1/$5 per MTok, batch −50%, cached prefix). Judging: Sonnet
($3/$15, intro $2/$10 through 2026-08-31, batch −50%). ~10k candidates ≈ $50–150 all-in.
The DGX stays out of the loop (serving/eval/training only).
