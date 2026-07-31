# emil — next steps

North star: a **fully autonomous AI agent living in the Minecraft world** —
interacts with people, has its own goals and memories, lives its life on the
server. Intermediate goal: **beat the game** (Ender Dragon), because it forces
the complete survival skill set and is objectively measurable. Capabilities
come from optimizing the model, never from scripting behavior (README "The
goal").

Base model: **Nemotron 3 Nano 30B-A3B** (pivoted 2026-07-20 — 2.3× decode over
the previous base, stronger agentic benchmarks, and the full
LoRA → merge → NVFP4 → serve flywheel is verified end-to-end on it, spike run
`nemotron-spike`). The episode pool is sanitized and structurally guarded
(sandbox stamps, eval episodes out of the pool, `eval/audit_episodes.py`).

## P0 — npc-v7: clean start on the honest harness (RUNNING 2026-07-22)

The live audit (FINDINGS.md §11) changed the v6.1 plan: the "day+ of real
post-era episodes" it wanted to anchor on were recorded against a lying
harness (frozen clock, phantom yields, stale inventory, dead mobility) and
are now ALL quarantined. v7 flips to a clean start:

1. ✅ **Harness made honest first** (TOOLS.md amendment 2026-07-22): live day
   clock, drop-settle yields, result inventory deltas, plan
   [done]/[next]/provenance + `plan_step_done`, memory refutation on
   kind+coords mismatch, goto stuck classifier, `horizon` sightlines,
   symmetric persistence (spatial + plan), SIGTERM handoff, rule-cited
   errors, retry nudge + window-clamped boost.
2. ✅ **Training data cleaned**: 39 poisoned episodes quarantined (MANIFEST),
   episode source EMPTY this cycle by design; new
   `honest-world-affordances.jsonl` scenario bank teaches the affordances no
   recorded data could contain; builder knows the new obs fields + tools.
   3,123 train / 339 val (qa 1785 / scenarios 879 / andy4 459).
3. ⏳ **npc-v7 LoRA running** (`train/checkpoints/npc-v7.log`) — v6.1's
   gentler-training lessons applied. Then: merge → NVFP4 (`NVFP4A16`) →
   serve → **real-surface bench gate + eval A/B vs base** (same seed) before
   it takes over live. NO_THINK serve config decision re-checked against the
   distilled-thinks question below.
4. **v8 returns to the real-episode anchor**: v7 on the honest harness
   regenerates the episode stream (~40 turns/h at the new cadence); next
   cycle trains on behavior worth imitating, per the original v6.1 design.

## P0-was — npc-v6: first real checkpoint on the new base (postmortem kept)

1. ☠️ **v6.0 POSTMORTEM (2026-07-21 morning).** The pipeline worked; the model
   didn't. Training completed (778 steps; two chain bugs fixed en route:
   BATCH_SIZE=1 GRAD_ACCUM=8 for the activation-peak OOM, LOAD_BEST env
   forwarding), merge+quantize clean, but the checkpoint is DEGENERATE:
   * **Empty-think targets broke think-closing** — with thinking on, tool
     calls land inside an unterminated `<think>` and the parser drops them
     (0/6 bench). `NO_THINK=1` in serve/nemotron.sh rescues the format
     (`--default-chat-template-kwargs '{"enable_thinking": false}'`)…
   * …but the real loop then shows **repetition collapse + memorization**:
     identical remember/goto loops within a turn, hallucinated equips,
     knowledge-corpus text regurgitated into `remember` bodies. Purely
     synthetic data (58% knowledge_qa), 2 epochs @ 2e-4 = overfit.
   Untuned base is back on live; the degenerate-window live episode is
   quarantined (ep-1784612359). v6.0 checkpoint kept for A/B forensics only.
2. **v6.1 — the actual fix list** (train only after a day+ of real post-era
   episodes):
   * **Real episodes as the anchor** (collecting now on base) + short-think
     targets from `train/distill_thinks.py` — teaches think-close AND keeps
     deliberation, fixing v6.0's root break.
   * **Rebalance sources**: cap knowledge_qa well below its 58% share (it is
     the memorization source); real+scenario examples carry the behavior.
   * **Gentler training**: 1 epoch first, LR ≤1e-4; judge by eval, not loss.
   * **Bench gate must use the real serve surface** (real system prompt + obs
     + 15-tool set): the toy-prompt bench both under- and over-reads a
     specialized checkpoint (memory rule from 07-20, now proven twice).
   * Then the morning checklist as before: eval A/B vs base (same seed) and
     the stream-dispatch A/B on multi-call-trained weights.
4. ✅ **Movement yields the turn — the body action queue** (shipped 2026-07-20,
   TOOLS.md Phase 6 amendment). Movement tools enqueue and return acks; the
   tick pump executes the plan and posts `BodyDone` wake events; a failure
   flushes the plan; new-turn enqueues supersede old plans; awaited quick
   actions pause-and-resume a walk. Movement budget DELETED (was ~27% of eval
   errors as rational model behavior vs an invisible gate). The `body` obs
   field + prompt teach the contract. Turn-abort of in-flight generation was
   deliberately NOT built — with short turns the wake channel covers it.
   ⚠️ ERA BOUNDARY for SFT: bump `--episode-min-epoch` past the last
   await-semantics episode before the npc-v6 build.
5. **Queued tool calls: make stream-dispatch actually pay.** Shipped
   2026-07-20 (research basis: AsyncLM 2412.07017, Speculative Interaction
   Agents 2605.13360, PASTE 2603.18897): the decoder emits each tool call the
   moment its args JSON completes and the agent loop executes it while the
   response still streams (`EMIL_STREAM_DISPATCH`, default on; history shape
   proven byte-identical, live smoke clean). The first A/B (2×~10 min arms,
   n=3 vs n=2) was **inconclusive** — and the reason is the roadmap item:
   Nemotron emits *reasoning → one call → stop*, so there is usually no
   generation left to overlap. Levers, in order of leverage:
   * **(a) Multi-call rounds via the dataset renderer.** ✅ Shipped 2026-07-20:
     `_merge_runs` in `build_dataset.py` merges honest consecutive calls
     (never across errored/informative results; `wait` is a barrier; chat
     only opens a run) into one assistant message with multiple `tool_calls`;
     `--no-multicall` builds the A/B control dataset. Template-verified.
     Re-run the stream-dispatch A/B after npc-v6 trains on it (same tellraw
     scenario, `EMIL_STREAM_DISPATCH=0` vs `1`, metric: first `action.ts_ms`
     − `turn.ts_ms`).
   * **(b) Thinking budget** (item 2 above) attacks the 20–100 s pre-call
     reasoning that dominates turn latency — stream-dispatch cannot touch it.
   * **(c) Acting-from-reasoning SFT (the big one, later).** `speculation`
     episode rows (recognizer in `bot/src/speculate.rs`, `EMIL_SPECULATE`)
     measure the gap between intent-visible-in-reasoning and call-committed —
     one live match showed a **74.6 s** headstart. Once enough rows accumulate
     from live, synthesize SFT targets that move calls to the earliest
     justifiable point (SIA's method). Needs its own accuracy eval: both
     AsyncLM and SIA saw accuracy dips from earlier calls.
   Related shipped machinery to keep in mind for cycle hygiene: name repairs
   auto-apply (unique edit-distance-1) and are logged as `repair` rows;
   `build_dataset.py` rewrites applied repairs to canonical names in SFT
   targets (`repair_rewrites` stat) so the crutch trains away — check that
   stat each cycle, and demote Edit1 back to suggest-only if `edit1` repairs
   correlate with errored follow-ups.

## P1 — The survival skill body

6. **More senses**: salience ledger shipped (perception Phase 2 —
   novelty/recency/IOR ranking in `observe.rs`); remaining phases of
   `PERCEPTION_ATTENTION.md` (wide capture: items/animals/environment, wake
   triggers, interruptible turns) are the path.
   * **Time-of-day: DONE 2026-07-21 (integration hardening).** The
     `Event::Packet` hook in `main.rs` (same template as `MerchantOffers`)
     parses `ClientboundSetTime`'s overworld clock into `Shared.day_time`;
     the observation renders it as `"time": "night (tick 14200/24000 — …)"`
     (see `observe::time_of_day`). Real server time only — never faked from
     wall clock.
   * **Still deferred: light level.** Genuinely blocked upstream: azalea rev
     c35b57e processes no Update Light packet anywhere, so the value doesn't
     exist client-side. Needs an azalea upgrade/patch, not a packet hook.
7. Track progress with the **advancement log** — the built-in eval for the
   beat-the-game arc. Advancements are per-player, so the goal survives other
   players finishing first; if the dragon is already dead, the eval includes
   the respawn ritual (4 end crystals → ghast tears, eyes of ender, glass).

## P2 — The model program (the actual research)

8. **Version-current Minecraft knowledge.** RAG-first corpus built
   (`data/datasets/knowledge/`, via `data/ingest/`); continued-training /
   knowledge-SFT sources staged (`data/ingest/STAGED.md`: qa-700k, voyager,
   craftassist, arqade, andy4) for a later cycle.
9. **Synthetic training data.** Scenario factory (`data/ingest/factory/`,
   generate → gates → judge → refute → promote) + curated QA + converted sets
   feed `build_dataset.py`; real episodes filtered+scored. Remaining:
   corrected replays of the bot's own mistakes (`build_from_replays` stub).
10. **Flywheel cadence**: continuous live run (`run/live.sh`) collects data;
   each cycle re-runs sanitization gates (`sandboxed_episodes` drop,
   `diary_recall_turns` drop, `eval/audit_episodes.py` on anything odd)
   before `build_dataset.py`. Checkpoint metrics stay eval-only.
11. **Vision (exploratory)**: the evaluated alternate base (Gemma 4 26B-A4B,
    `serve/gemma.sh`) is multimodal; if perception work ever wants
    screenshots, that path exists — its fine-tune pipeline is documented but
    it decodes no faster than the old 9B on this box, so text-only Nemotron
    stays the base.

## P3 — Server & society

12. **Security before more bots on the exposed server**: Velocity proxy
    (online-auth humans + offline localhost bots) vs. FastLogin+SkinsRestorer
    (15.12.4 verified/staged).
13. **Multi-NPC society** once one NPC is stable (azalea `SwarmBuilder`; watch
    pathfinding CPU).

## 2026-07-30 — training stages: the data factory (STAGE_PLAN.md)

The live flywheel hit a structural wall (death-ledger analysis: 151 deaths,
120 in one day, median 18s apart — respawn chains; and no mid-game data can
exist for states he never reaches). Pivot: **training stages** — drill
worlds that manufacture trajectories, with world-truth selection
(turns-to-outcome vs par, guards as disqualifiers) and a scrub auditor
guaranteeing zero stage references in anything that trains. Designed, built,
and smoke-proven in one day; STAGE_PLAN.md §12 carries the build log and the
amendments the rollouts forced. First selectable combat data exists
(ds-ed9f875ed7ed and successors).

Sequencing for everything below now lives in **LOOP_PLAN.md** (2026-07-30):
bench v4 first (the instrument), then the obs_v2 judgment and the base
decision *with* it, then the selector's missing statistics, then one small
drill-inclusive cycle. Standing rule: no new stages/senses/roster until
that cycle closes.

Now blocking, in order:
1. **obs_v2 representation judgment** — drills record obs_v2; the gate keeps
   ALL of it out of training until the representation is judged good. This
   decision is upstream of the entire stage pipeline.
2. **Turn latency** — every combat finding points at the same number (~5-10s
   per decision vs ~5s encounter physics). The Qwen3.6 -Fast candidate
   (108 tok/s, branch qwen36-35b-a3b) is the lever; capability eval doubles
   as stage rollouts.
3. **combat_retreat enablement** — the pack stage proved avoidance is his
   actual (correct) 3v1 behavior; retreat is the frame that scores it.
4. Par calibration + floor scripts (STAGE_PLAN.md §9), then the first
   drill-inclusive dataset build behind DRILL_MAX_FRAC.
5. **Furnace fuel transfer misreport** (bot) — bench-confirmed 2026-07-30:
   `smelt` answers ok:true "loaded 8x BirchLog + BirchLog into furnace,
   ~80s to finish" while the furnace stays "not lit; fuel slot empty"
   forever (sweep-20260730-205951-t*/s5_torches/mock.jsonl — 3/3 trials).
   Success-shaped lie, same family as TOOLS.md §Amendment 2026-07-29. It
   parks s5_torches out of the bench (suite v5) until fixed.
6. **Unaddressable-name family** (bot) — machine audit 2026-07-31
   (eval/audit_obs.py over live/bench episodes, 16 findings): the obs
   offers names the targeting layer refuses — boats (known,
   `vehicles` list), bare mob names after LOS races, `#N` object ids gone
   stale by action time, a CraftingTable. Contract fix: every string the
   renderer emits as an entity must resolve, or not be emitted (lockstep,
   like the tool table). Not a training-data blocker — drill episodes
   show 0 hits — but every live turn it burns is a wasted decision.
7. **Stalls invisible in the obs** (bot) — 3× "already walking to (X)"
   for 3+ turns with you.pos frozen and nothing in the observation saying
   so (one within 30 min of the 07-31 live restart). The obs should
   surface "no progress toward X for Ns" — states facts, not advice.
