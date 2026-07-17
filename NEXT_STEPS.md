# craftnpc — next steps

Prioritized from where the session ended: the scripted hunter joins a live server,
finds and engages players, but can't kill equipped players who fight back (landed
31 hits on M1neBot and broke off at low health). See `FINDINGS.md` for full context.
Ordered by "what unblocks a live kill" first, then the research arc.

## P0 — Win a real PvP fight (the direct blocker)

1. **Don't retreat while winning.** The low-health retreat reflex fires mid-fight even
   when the target is nearly dead. Make retreat context-aware: hold if the target's
   health is low and ours is above a hard floor, or if we're clearly out-trading.
   (`reflexes.rs` low-health branch + track target health in the hunt loop.)
2. **Gear the hunter.** No armor = it loses every trade. On join, equip armor + a good
   sword (creative-give via rcon for tests, or loot/craft later). Add an `equip` step
   that auto-wears the best armor in inventory. This alone may flip the M1neBot fight.
3. **Real combat tactics** in the `hunt` activity: sprint-hit (sprint→attack→reset for
   knockback), keep the target in range without overshooting, optionally shield/block.
   Fixed stand-and-swing is the current ceiling.
4. **Commit vs. retreat judgment** — a small policy: if target HP < X and my HP > floor,
   commit; else disengage and heal (eat golden apple / regen) then re-engage.

## P1 — Swarm (out-DPS a single player's healing)

5. **Focus-fire coordination.** `run/hunt-swarm.sh` already runs N independent hunters;
   make them *agree on one target* (shared "current kill" via a tiny coordinator or a
   deterministic pick) so combined DPS beats a player's healing. This is the tactical
   answer to equipped targets even without per-bot combat upgrades.
6. **Scale efficiently.** N processes is fine for a handful; move to azalea's
   `SwarmBuilder` (many bots in one process) for dozens. Watch CPU (pathfinding) on the
   Spark; bots don't use GPU.

## P1 — Terrain robustness (reach the target)

7. **Path-obstruction recovery**: on repeated `path obstructed`, try pillar-up / dig-to
   /jump-bridge toward an elevated target instead of giving up.
8. **Fall-damage avoidance**: a big source of self-inflicted death off flat ground —
   the hunter fell to y=52 and died before engaging in one live attempt. Add a reflex
   that refuses drops above a safe height unless pathing down safely.
9. **Dynamic target location**: the seek waypoint is static. Feed last-known positions
   (from view + tab list) so the hunter tracks players who move across the map.

## P2 — Bring the model brain online (the actual research)

10. **Serve Ornith-1.0-9B** on the Spark via vLLM (`serve/ornith.sh`; cu130-nightly,
    gpu-mem-util ≤0.4, per the dgx-spark runbook). Run a hunt with `BRAIN=llm` — first
    time the model drives the skills instead of the scripted policy.
11. **Log episodes** in the served message/tool format (already wired: `data/episodes/`).
    Every decision is logged so SFT is a filter, not a reformat.
12. **SFT loop**: Claude-as-teacher filters/scores logged hunts + synthesizes
    corrections → LoRA on the Spark (arm64/cu130) → serve adapter via vLLM
    `--enable-lora`. **Eval = kill-rate + time-to-kill vs the scripted baseline** — the
    scripted hunter is the number to beat.

## P2 — Security before scaling bots on an exposed server

13. Decide **Velocity proxy** (online-auth humans + offline localhost bots; robust,
    scalable, restores skins natively) vs. **FastLogin + SkinsRestorer** (lighter patch
    on the single server). SkinsRestorer 15.12.4 is already verified/staged. Do this
    before running many bots on the internet-exposed server (impersonation risk).

## Housekeeping
- Commit the working tree (bot, server tooling, run scripts, FINDINGS.md, this file) —
  the earlier commit got classifier-blocked, so the repo is currently uncommitted.
- `run/hunt-live-offline.sh` and `run/hunt-swarm.sh` are the live/swarm entry points;
  live-server changes (whitelist, restart) remain Simon's to run.
