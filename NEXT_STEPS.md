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

## P0 — npc-v6: first real checkpoint on the new base

1. 🌙 **v6.0 IN FLIGHT (overnight chain, launched 2026-07-20 ~21:00).**
   Detached (`setsid`, survives SSH loss); log:
   `<scratchpad>/npc-v6-chain.log`, final line `CHAIN-RESULT: SUCCESS` or
   `FALLBACK`. Steps: train 2 epochs on 3111 purely-synthetic async-contract
   examples → `merge_lora.py` (expert-verified) → NVFP4A16 quantize (size
   gate) → serve as `nemotron-nano` → bench gate (≥5/6 tool calls, else
   fallback to the untuned base) → `run/live.sh` collects all night either way.
   Era cutoff is `1784568188` (first Phase-6 episode); the await-semantics
   eras never mix into v6+.
2. **Morning checklist**: chain log tail → live episode health → **eval A/B**
   npc-v6 vs untuned base, same seed (`EVAL_MINUTES=30 LLM_MODEL=nemotron-nano
   ./eval/run_eval.sh`; baseline runs exist for seed emil-baseline-1). Watch
   tool calls/turn, tool-error rate (untuned base is 33% post-Phase-6, all
   grounding-class), deaths, advancements, malformed tool-call rate, and turn
   cadence. Then the **stream-dispatch A/B** (`EMIL_STREAM_DISPATCH=0` vs `1`)
   — v6's multi-call training is what should finally make it pay.
3. **v6.1 — the think lever.** v6.0 ships with EMPTY-think targets (episodes=0
   in its build: the sole post-era episode was diary-filtered, so
   `short_thinks_attached=0`). Once tonight's collection yields real
   async-contract episodes: re-run `train/distill_thinks.py` (compresses each
   turn's own logged reasoning to 1–2 sentences → `reasoning_content`
   targets), rebuild, retrain — v6.1 learns think-briefly-then-act rather
   than not-thinking-at-all. Server-side thinking budget stays in reserve if
   cadence still isn't <~30 s/turn. Also consider scenario-think synthesis
   (LLM-authored 1–2-sentence thinks for the scenario bank) if episode volume
   stays thin.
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
