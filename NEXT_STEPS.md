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

1. **Full training run** on the complete sanitized dataset
   (`train/data/train.jsonl`, 3121 examples): `TRAIN_IMAGE=emil-train
   LOAD_BEST=0 ./train/sft_lora.sh`, then `merge_lora.py` →
   `quantize_nvfp4.py` (QUANT_SCHEME=NVFP4A16) → `serve/nemotron.sh
   MODEL=<merged-nvfp4>`. All steps proven on the spike; this is the first
   run at scale.
2. **Turn cadence.** The base thinks long (~500 tokens/round) and prefills
   slowly (hybrid Mamba + Marlin dequant); eval turns run ~2.7 min. Two
   levers, in order: (a) npc-v6 SFT itself — our data renders with empty
   `<think>`, which trains deliberation down; (b) a server-side thinking
   budget if SFT alone doesn't get turns under ~30 s.
3. **Eval A/B**: npc-v6 vs. untuned base, same seed
   (`EVAL_MINUTES=30 LLM_MODEL=nemotron-nano ./eval/run_eval.sh`). Watch tool
   calls/turn, tool-error rate, deaths, advancements — and the malformed
   tool-call rate (1/9 seen once on the untuned base; must not grow).
4. **Movement must yield the turn.** Unchanged priority from before the pivot:
   an invisible, un-yieldable movement budget reads to the model as random
   tool failure — the root cause of the high eval tool-error rate. Real fix:
   interruptible turns (`PERCEPTION_ATTENTION.md` Phase 6). Mid-turn event
   injection (`[meanwhile]` lines) already ships as partial relief.

## P1 — The survival skill body

5. **More senses**: salience ledger shipped (perception Phase 2 —
   novelty/recency/IOR ranking in `observe.rs`); remaining phases of
   `PERCEPTION_ATTENTION.md` (wide capture: items/animals/environment, wake
   triggers, interruptible turns) are the path.
6. Track progress with the **advancement log** — the built-in eval for the
   beat-the-game arc. Advancements are per-player, so the goal survives other
   players finishing first; if the dragon is already dead, the eval includes
   the respawn ritual (4 end crystals → ghast tears, eyes of ender, glass).

## P2 — The model program (the actual research)

7. **Version-current Minecraft knowledge.** RAG-first corpus built
   (`data/datasets/knowledge/`, via `data/ingest/`); continued-training /
   knowledge-SFT sources staged (`data/ingest/STAGED.md`: qa-700k, voyager,
   craftassist, arqade, andy4) for a later cycle.
8. **Synthetic training data.** Scenario factory (`data/ingest/factory/`,
   generate → gates → judge → refute → promote) + curated QA + converted sets
   feed `build_dataset.py`; real episodes filtered+scored. Remaining:
   corrected replays of the bot's own mistakes (`build_from_replays` stub).
9. **Flywheel cadence**: continuous live run (`run/live.sh`) collects data;
   each cycle re-runs sanitization gates (`sandboxed_episodes` drop,
   `diary_recall_turns` drop, `eval/audit_episodes.py` on anything odd)
   before `build_dataset.py`. Checkpoint metrics stay eval-only.
10. **Vision (exploratory)**: the evaluated alternate base (Gemma 4 26B-A4B,
    `serve/gemma.sh`) is multimodal; if perception work ever wants
    screenshots, that path exists — its fine-tune pipeline is documented but
    it decodes no faster than the old 9B on this box, so text-only Nemotron
    stays the base.

## P3 — Server & society

11. **Security before more bots on the exposed server**: Velocity proxy
    (online-auth humans + offline localhost bots) vs. FastLogin+SkinsRestorer
    (15.12.4 verified/staged).
12. **Multi-NPC society** once one NPC is stable (azalea `SwarmBuilder`; watch
    pathfinding CPU).
