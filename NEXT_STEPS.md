# craftnpc — next steps

North star: a **fully autonomous AI agent living in the Minecraft world** —
interacts with people, has its own goals and memories, lives its life on the
server. Intermediate goal: **beat the game** (Ender Dragon), because it forces
the complete survival skill set and is objectively measurable. Capabilities
come from optimizing the model, never from scripting behavior (README "The
goal"). The hunter phase is closed (`FINDINGS.md` §9); the lc-agent brain is
live and verified (spoke, acted, remembered across restarts — 2026-07-17).

## P0 — Make the live loop good enough to live with

1. **Turn latency**: one turn can chain 10 blocking `goto`s (≤120 s each), so a
   chat reply can lag minutes. Shorten goto timeouts for short hops, or cap
   per-turn movement time; keep the model in charge of *what*, make *doing* cheap.
2. **Tell the brain it died.** Respawn currently happens silently; deaths are
   the most important event in its life. Add a died/respawned GameEvent.
3. **Watch a long session** (hours) for context-window compaction behavior
   (`HorizonCompressor`), session-file growth, and model drift; tune the prompt
   where the 9B stumbles (it needed "players come first" spelled out).

## P1 — The survival skill body (primitives for beating the game)

4. **eat** (hunger is already observed), **mine_block**, **place_block**,
   **collect items**, **craft**, **smelt**, **equip** — each a thin tick-driven
   Activity like `goto`. No progression logic in Rust: the model decides what
   to make and when.
5. **More senses**: nearby blocks summary, time of day, light level, biome,
   weather — compact; prompt tokens are latency.
6. Track progress with the **advancement log** — it's the built-in eval for the
   beat-the-game arc. Advancements are per-player, so the goal survives other
   players finishing first; if the dragon is already dead, the eval includes
   the respawn ritual (4 end crystals → ghast tears, eyes of ender, glass).

## P2 — The model program (the actual research)

7. **Version-current Minecraft knowledge.** Ornith's pretraining is stale for
   MC 26.2. Build a current-version corpus (wiki dump, changelogs, progression
   guides) → continued training / knowledge SFT on the Spark (arm64/cu130).
8. **Synthetic training data.** Claude-as-teacher synthesizes decision traces
   in the exact served message/tool format; filter+score real episodes from
   `data/episodes/`; corrected replays of the bot's own mistakes. SFT stays a
   filter, not a reformat.
9. **RAG, two stores** (swap `lc_rag::NoopMemory` for the real engine):
   *knowledge* (recipes, mobs, progression — retrieved on demand) and
   *memories* (places, people, promises, deaths — the NPC's diary surviving
   compaction).
10. **Train → serve → eval flywheel**: LoRA → vLLM `--enable-lora` (runtime
    adapter swap already wired in `serve/ornith.sh`) → eval on advancement
    progress, survival time, interaction quality vs. previous checkpoint.

## P3 — Server & society

11. **Security before more bots on the exposed server**: Velocity proxy
    (online-auth humans + offline localhost bots) vs. FastLogin+SkinsRestorer
    (15.12.4 verified/staged).
12. **Multi-NPC society** once one NPC is stable (azalea `SwarmBuilder`; watch
    pathfinding CPU).
