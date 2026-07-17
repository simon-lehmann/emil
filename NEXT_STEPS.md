# craftnpc — next steps

The scripted-hunter phase is closed (see `FINDINGS.md` §9). The brain is now the
lc-agent loop from lehmann-code; the project goal is an **interactable NPC living
its own life**. Ordered by what unblocks the next milestone: the model actually
driving the bot on the server.

## P0 — First life: the model drives

1. **Serve Ornith-1.0-9B** on the Spark via vLLM (`serve/ornith.sh`; cu130-nightly,
   `--gpu-memory-utilization ≤0.4` alongside the game server — dgx-spark runbook).
2. **First live loop**: `run/npc.sh` against the training server. Watch a full
   session: greet, follow, goto, idle self-wake behavior. Fix the prompt/observation
   where the 9B stumbles (tool-call formatting, over-chatting, wait misuse).
3. **Restart continuity**: verify `data/sessions/<npc>.jsonl` reload — the NPC
   should remember players and unfinished plans across restarts.

## P1 — Richer life (skills + senses)

4. **Survival skills**: `eat` (hunger is now observed), `mine_block`, pick up items,
   `place_block`. Each is a tick-driven Activity like `goto` — the pattern is set.
5. **More senses**: nearby block summary (what's under/around), time of day,
   weather, light level. Keep the observation compact — prompt tokens are latency.
6. **Long-term memory**: swap `lc_rag::NoopMemory` for a real store (the NPC's
   diary) so "remember that cave we found" survives compaction.

## P2 — The research arc (unchanged)

7. **Log everything** (already wired): `data/episodes/*.jsonl` turn/action/result
   lines + `data/sessions/` message-shaped history — SFT is a filter, not a reformat.
8. **SFT loop**: Claude-as-teacher filters/scores episodes + synthesizes
   corrections → LoRA on the Spark (arm64/cu130) → serve via vLLM `--enable-lora`.
   Eval: survival time, goals completed, player-interaction quality.
9. **Multi-NPC society** once one NPC is stable (SwarmBuilder for many bots in one
   process; watch CPU on pathfinding).

## P2 — Security before more bots on the exposed server

10. Decide **Velocity proxy** (online-auth humans + offline localhost bots) vs.
    **FastLogin + SkinsRestorer** (lighter patch). SkinsRestorer 15.12.4 verified/
    staged. Needed before scaling NPC count on the internet-exposed server.
