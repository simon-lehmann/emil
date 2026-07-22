# Perception & Attention — design proposal

> Synthesized 2026-07-18 from a multi-agent research + design workflow: a prior-art
> sweep (cognitive architectures, game-AI needs/utility + sensory systems, LLM-agent
> salience/memory, attention neuroscience), grounded in emil's code, then hardened
> against four adversarial critiques (feasibility/latency, autonomy, preemption/
> deadlock, completeness). **Status: proposal.** The open decisions in §10 await a
> call before build; §8 is the phased path. Supersedes the ad-hoc movement-budget
> patch — that mechanic is subsumed by the wake channel (§4) + interruptible turns
> (Phase 6).

---

### 1. The problem

emil systematically misses things it should perceive, and has no principled way to decide what deserves the model's limited attention. Concretely:

- **Perception is narrow.** The per-tick snapshot carries self-state, players, *hostile mobs only*, ~6 notable blocks, and recent chat. Passive animals, **dropped items**, and the **environment** (time-of-day, light, weather, biome) are not perceived at all. The agent cannot act on, or be interrupted by, a signal the snapshot never carries.
- **Attention is a single bit.** Arbitration today is the 20 Hz reflexes plus one `interrupt: AtomicBool` (types.rs:36) and an event channel. There is no salience scoring, no goal-modulated filtering, no contextual trigger. Everything the snapshot holds is serialized into the prompt unconditionally (observe.rs:9-49).
- **The box makes this a real constraint.** On the DGX Spark, prompt tokens *are* latency (single-user, ~273 GB/s memory-bandwidth-bound, ~1 s/call). We cannot "just send everything." And perception runs inside an exclusive `bot.ecs.write()` on the 20 Hz tick (activity.rs:1620), gated by `tick_gate.try_lock()` (main.rs:105) — so any overrun *skips ticks and delays the survival reflexes*, the one thing on this box that must never lag.

### 2. The key insight

**Capture wide, score once, surface narrow.** These are three separable stages on three separable clocks:

1. **Capture** everything relevant into the *snapshot buffer* — decision-free sensory transduction. The buffer is emil's blackboard; it is **not** the prompt and is not token-costed.
2. **Score** each percept with a single scalar **priority** — cheap Rust, no LLM, no embeddings on the hot path.
3. **Surface** a bounded, salience-ranked observation into the prompt (the same compact JSON shape as today, but ranked-and-capped rather than fixed-cap-only), plus a set of **wake triggers** that decide when to re-enter the model.

The load-bearing structural choice, convergent across cognitive science, game AI, and LLM-agent prior art, is to build a **priority map, not a saliency map** (Fecteau & Munoz 2006): one scalar combining *bottom-up conspicuity/surprise* with *top-down, model-declared goal-relevance*, plus a coarse *safety* signal kept separate from both. That single structure feeds **two independent channels** (Corbetta & Shulman 2002, dorsal/ventral):

- a **top-down FILTER** — what enters the token-limited prompt (ranking + bandwidth);
- a **bottom-up WAKE** — what re-enters the model between turns (triggers), and, for survival only, what preempts the running skill.

emil is *already* a subsumption architecture (Brooks 1986): `reflexes.rs` is a fixed-priority layer that inhibits the skill layer via the `interrupt` flag and `activity::abort`. What is missing is the retina/thalamus between the reflexes and the model — a gain-control stage that shapes bandwidth without choosing goals.

### 3. Perception layer — capture wide (map to the stack)

All capture reuses the single ECS reader, `build_snapshot` (activity.rs:1606-1706), which the brain and skills only ever *read a clone of* — never the ECS directly (the deadlock discipline documented at types.rs:50-53).

**The two-cadence invariant (this is a hard structural rule, not prose).** The 20 Hz `ecs.write()` path carries **only what the reflexes consume** — self-state (health) and monsters. Everything else — animals, dropped items, environment, and the full priority ranking — runs on the **throttled slow cadence** (~2–5 Hz) behind the existing `nearby_scan_at` + `nearby_cache` seam (activity.rs:1711-1720), with hard entity caps and an early-break like the block sweep's `examined > 96` guard (activity.rs:1733). This one rule is written as a comment at the `build_snapshot` seam and resolves the single sharpest feasibility risk.

- **Why it matters (adopting the feasibility critique's blocker):** dropped items are the most numerous entity class in Minecraft and have no server cap comparable to the ~70 mob cap. Mirroring the monster query (activity.rs:1669-1681) for `Item`-marker entities would iterate hundreds-to-thousands of entities under `ecs.write()` *every tick* after any vein-mine or mob fight — blowing the ~50 ms tick budget, causing `tick_gate.try_lock()` to skip ticks, and **delaying the low-health flee and melee swing exactly when the world is most dangerous.** Items/animals are not survival-critical and do not need 20 Hz freshness. They go on the slow cadence, capped.

New captured modalities:

- **Passive animals** — a `With<AbstractAnimal>` query mirroring the monster query, but on the slow cadence + capped. New `AnimalSnap` + `Snapshot` field.
- **Dropped items** — the azalea `Item` marker query, slow cadence + hard-capped nearest-K. New `ItemSnap` + field.
- **Self-hazards / homeostatic state** — status effects (poison/fire/wither), air/drowning, inventory-fullness, added to the snapshot from the self-read already done at activity.rs:1607-1648. Cheap; closes the "gradual signal is invisible until it's an emergency" gap (§6).
- **Player intent/dynamics** — held-item, facing, and coarse velocity/approach-rate added to `PlayerSnap` (and velocity to `MonsterSnap`). Cheap ECS reads. Feeds a *looming* term so a closing threat outranks a static one, and lets a player drawing a bow raise salience before the first hit — relevant to the PvP north-star ("hunt_player is your choice").
- **Environment** — time-of-day is trivial: a `SetTime` packet-capture into a `day_time` atomic (one write, no world read). **Light and biome are folded into the existing `nearby_blocks` world sweep** (activity.rs:1722-1749) so there is exactly *one* throttled `world.read()` per cycle, not two.
- **Sound / non-line-of-sight (Phase 5, important).** The canonical creeper is a **sound cue before it is a visual one**. A `ClientboundSound` packet-capture (same pattern as `SetTime`) writes typed sound events (kind, direction, coarse distance-from-volume) into the buffer — the only route to representing off-screen/beyond-radius danger.

### 4. Attention layer — score once, surface narrow

**Scoring lives on the brain thread, not the tick.** The full priority map — `distance-attenuation (weak prior) + surprise + recency`, reweighted by the top-down focus gains — is computed in `observation()` (observe.rs:9-49), which runs at most ~once per turn. The only thing computed on the 20 Hz tick is a **single threat-preempt scalar over the already-cheap monster set** (what the reflex wake reads). This keeps both the ~1 s model loop and the 20 Hz tick clean.

**Two cross-turn clocks for "surprise" (adopting the completeness blocker).** Novelty must be diffed against *the last thing the model saw*, not the last 50 ms tick — otherwise, by the time the brain reads it, everything is "old." So:

- **Tick clock (threat scalar only):** "is a hostile mob newly in range since last tick." Tick-owned, timestamped (normalized by elapsed time so skipped ticks are tolerated), self-decaying.
- **Decision clock (the priority map):** a small **persistent per-percept salience ledger** in `Shared`, keyed by entity/block identity, updated in `observation()` each brain turn — `first-seen-turn`, `last-surfaced-turn`, `acted` flags. Novelty = diff vs the last *observation*; inhibition-of-return and habituation are decay on `last-surfaced`. This is the state the ranking, IOR, and anti-thrash machinery silently assumed and that does not exist today.

**Channel 1 — top-down FILTER (what enters the prompt).**
The model declares a `focus` via a new `set_focus` tool registered in `skills::all` (skills.rs:414-428), writing a new `Shared` focus field. `observation()` reads it and reweights per-channel gains. It **reweights, never censors** (biased competition, Desimone & Duncan 1995): a strong enough off-focus percept still breaks through, and focus is refreshed every wake so it cannot go stale unboundedly.

Three corrections fold in the autonomy critique here:

- **Safety is a VISIBILITY FLOOR, not a rank weight.** Hostile mobs (the `AbstractMonster` class the snapshot already carries) are **guaranteed surfaced and never truncated** — but they are **not** pushed above opportunities on the list. Threat-*class membership* is a legitimate bottom-up perceptual flag (like motion or novelty); "danger outranks opportunity" is a **value the model must weigh**, not a designer constant. This keeps the creeper always visible while letting the model decide whether the ore or the creeper wins its attention this turn (and permits the north-star playstyles a hardcoded rank would foreclose — farming gunpowder off a creeper, a reckless disposition).
- **Identity-preserving truncation.** The tail is not a bare count. `animals: Cow N8, +2 far` preserves minimal identity/position so the one cow you were herding or the chicken on a diamond is not made unactionable. **Any surprising/novel/newly-appeared instance escapes truncation regardless of distance** (surprise floor). Distance-attenuation is only a weak prior (near ≠ important), overridable by surprise and focus.
- **Neutral default, not "sensible."** Before the model declares a focus (spawn, every fresh session), the filter applies *only* goal-independent bottom-up salience — distance + surprise + the threat-class visibility floor. No goal up-weighting. The model's first `set_focus` is then the first goal signal in the system; no designer goal is smuggled in ahead of it. In-Rust focus *decay toward neutral* as time since declaration grows, plus a surfaced "focus age," bounds staleness between wakes; a strong surprise transiently neutralizes focus gains so a stale goal cannot suppress a genuinely new situation.

**Channel 2 — bottom-up WAKE (what re-enters the model).**
This is the biggest correctness+autonomy convergence in the design: **non-survival salience wakes the model; it does not abort the model's plan.** Only two tiers now:

- **(i) Survival floor — reflex motor override (unchanged spinal cord).** Melee swing (reflexes.rs:50-56) and low-health flee (reflexes.rs:58-75) act *model-free*, survival only, exempt from focus and hysteresis. This is the sole sanctioned act-without-the-model exception, already framed to the model at prompt.rs:15. It keeps its own dedicated `interrupt` path.
- **(ii) Salience/contextual WAKE (new, no abort).** A percept crossing a focus-conditioned wake threshold, a homeostatic deficit worsening past a soft band, `NightFell` at dusk, or a threat-sound — each fires an **unconditional `shared.send(GameEvent::…)`** issued *by the reflex layer itself*, surfacing the interrupting percept at high priority. It takes **no goal action**: it wakes and surfaces; the *model* calls `abort` if it agrees. Plan-destroying `abort` is reserved for the survival floor and the model — because abort *is* a goal-affecting action (it discards the plan the model committed to), it is not latency-bound, and the model can make that call in the next turn.

This resolves four separate problems at once:

- It removes the need to overload the single `interrupt` bool with tiered semantics — which would otherwise poison the rest of a turn (every subsequently installed activity aborts with "interrupted by reflex" until the turn top clears the flag at brain.rs:52).
- It removes the "idle-bot wake is silently lost" bug: `activity::abort` does everything, *including its wake `send`, inside* `if let Some(mut old) = slot.take()` (activity.rs:1862-1876) — so when the bot is idle the abort is a total no-op and no wake fires. The unconditional `shared.send` never piggybacks on `slot.take()`.
- It moves the "abort the model's committed plan" decision back to the model for every non-lethal case.
- The reflex's own abort (survival tier) is made to **carry the interrupting percept in its detail string**, so the model learns *why* it was interrupted rather than seeing a bare "activity_aborted."

**Salience/priority scores are embedded IN the `Snapshot` struct**, riding the single whole-struct swap under one mutex (activity.rs:1693-1705). A second parallel `Shared` cell would let a reader pair snapshot N+1 with scores for snapshot N — a torn read that could mis-fire a preempt.

**Social salience (players first).** Chat is not one undifferentiated modality. Each line is scored by *addressed-to-me* (name mention / direct reply), *directedness* (question/imperative), and speaker history. In the event-burst ranking, **directed speech ranks high — not blanket-below world events** — so the prompt's "Players come first" (prompt.rs:12) survives the flattening fix. Ambient chatter down-weights to a summarized tail.

### 5. The autonomy line — resolved explicitly

**Filter = bandwidth. Model = decider. Reflex = spinal cord.**

The filter's authority is **ranking, bandwidth, and when-to-wake**. It MAY decide how many tokens a percept gets, the salience order of what is surfaced, when to wake the model, and (survival only) whether the reflex tears down an activity. It MAY NOT choose a goal, choose the next skill, take any in-world action, or hard-delete a category. Only reflexes act model-free, and only for survival. This is the pulvinar/thalamic gain-control line (Saalmann et al. 2012): legitimate gating modulates gain and routing; it never selects action.

**The honest tension, stated as first-class.** The filter is load-bearing for decisions — a percept it drops cannot be acted upon — so "gating is not deciding" is a line that must be *defended*, not assumed (rational inattention, Sims 2003: the token budget is a genuine information channel). The adversarial review was right that the original design under-defended it in three places; each is now fixed:

1. **The safety prior is a visibility floor, not a value rank** (§4) — so the filter no longer decides "danger > opportunity" *for* the model.
2. **The safety/goal separation is made enforceable, not conventional.** Today's plain `Shared`-atomic config (types.rs:404-424) makes "chicken gain = 0" exactly as easy to add as a threat flag, and nothing types them apart — the architecture *as originally specified* would let the team quietly script behavior under the banner of "attention." Fix: the **only** designer-authored per-kind constant permitted is a boolean threat-class flag derived from `AbstractMonster`; **all** other per-kind/per-channel weights must originate from the model-declared focus (or Option C's learned table), enforced *by type* (distinct types, no free-form per-kind number reachable from the goal path) and covered by a test asserting no neutral entity kind carries a nonzero designer weight. Every applied weight is logged with its **provenance** (`safety | focus | learned`) so a smuggled goal weight shows up in the audit trail.
3. **Non-survival abort belongs to the model** (§4, Channel 2) — the filter no longer discards a committed plan on a non-lethal percept.

**The remaining honest caveat about Option B.** Even with model-declared focus, if the Rust layer expands a bare focus *keyword* into a designer-authored channel-gain map ("forage means up-weight animals/logs/food"), that map is still a *designer theory of what each goal means* — soft-scripting one indirection away, and relevance (a goal signal) computed before the model sees the percepts. We do not paper over this. The recommended shape (below) has `set_focus` accept an **optional explicit weight/keyword list** so the model can supply its own relevance, with the keyword→gain map as a *convenience default* until the model is trained to drive it. We state plainly: **the autonomy claim is only fully earned at Option C** (learned relevance); Option B is the honest, shippable approximation.

### 6. The three motivating cases, end-to-end

**A. Chicken vs. creeper (bottom-up interrupt while fleeing).**
Perception: the chicken is now captured (slow-cadence `AbstractAnimal`), the creeper on the 20 Hz monster path. Attention: the model's focus is `flee` (or the survival floor is engaged). The chicken has *zero* focus gain under flee and is not threat-class, so it sinks to the identity-preserving tail (`animals: +1 far`) and generates **no wake** — the running flee is never interrupted by it. The creeper is threat-class → visibility floor (always surfaced); if it closes to melee, the survival reflex owns the sub-second motor response. *Result:* not distracted by the chicken, because the filter neither surfaces it as salient nor wakes on it — and this falls out of one focus-conditioned rule, not a hardcoded "ignore chickens."

**B. Low health in combat (same signal, context-dependent salience).**
The identical health value behaves differently by context. *Safe/idle at health 5, no threat:* the survival floor's flee condition (`health < 6 AND a monster < 10`, reflexes.rs:59-61) does **not** fire; low health contributes only a *standing homeostatic salience term* — surfaced, not preemptive. *Fighting, monster in range:* below the hard floor, the reflex flees (tier i, model-free, latency-justified); *above* the floor, the homeostatic deficit combined with threat-context crosses the focus-conditioned **wake** threshold, waking the brain to re-decide (heal / retreat / press on) *before* it becomes an emergency. Same signal, opposite outcome, because the threshold and standing gain are conditioned on focus + threat presence — not because a designer wired "low HP → flee when fighting."

**C. Nightfall → home (temporal/contextual trigger).**
Perception: time-of-day is now a percept (`SetTime` → `day_time` atomic; one env line in the observation). Attention: a `NightFell` soft-trigger fires a `GameEvent` when `day_time` crosses dusk, waking the brain with "it is night and you are N blocks from home" at high priority. The **model** decides to head home; the filter only raised the time percept's visibility and fired the wake — it never sends the bot anywhere. *Honest caveat:* mid-turn, nightfall queues until the next turn boundary (dusk is not sub-second, so this latency is acceptable until Phase 6). "Home" must be a *model-declared* concept (via `set_focus`/a `set_home`), not a designer-fixed coordinate — otherwise the trigger smuggles in a goal.

**Scope honesty across all three:** Phases 1–5 deliver perception + salience + triggers **at turn boundaries**, plus the reflex's sub-second survival floor. A turn is an unbounded span (up to `MAX_ROUNDS = 50` rounds, each a multi-second activity), and the observation is built exactly once per turn (brain.rs:55). So a *new* threat appearing mid-turn on a long mine sweep is covered **only by the reflex** until Phase 6 makes the in-flight turn interruptible. We do **not** claim Phases 1–5 deliver mid-turn preemption for the three cases; they deliver turn-boundary salience + reflex survival.

### 7. Design options

**Option A — hand-tuned deterministic priority map (heuristic-first).**
Cheap Rust scoring in `observation()`: distance-attenuation + threat-class visibility floor + recency + fixed thresholds. No model declaration to start.
*Pros:* cheapest; zero added hot-loop latency; deterministic and debuggable; a pure additive change to `observe.rs`/`reflexes.rs`; immediate legibility win.
*Cons:* per-kind priors and focus gains are designer-authored — the soft-scripting anti-pattern the pivot deleted; a single fixed priority cannot express context-dependent salience (subsumption's structural limit). Acceptable **only** as machinery whose goal-shaped weights are handed to the model (Option B).

**Option B — model-declared focus tuning the filter (autonomy-first). [RECOMMENDED, built on A's machinery]**
Add `set_focus`; the model's declared focus supplies the top-down gains and the focus-conditioned wake thresholds; only the coarse **safety visibility floor** stays hardwired. `set_focus` accepts an optional explicit weight/keyword list (§5) so relevance can be the model's, with a keyword default as scaffolding.
*Pros:* draws the autonomy line cleanly (filter = preprocessing tuned by the model); resolves both motivating salience cases from one focus-conditioned rule; deterministic and LLM-free on the hot path (focus is set on a normal turn, not per-percept); the survival floor guarantees a stale focus can never hide a lethal signal.
*Cons:* adds a tool + the real cost of *teaching* the model to set focus usefully (until trained, a *neutral* default carries the load); a keyword→gain map still contains designer authorship of goal semantics until the model supplies its own weights; slightly more moving parts than A.

**Option C — learned / LLM-scored salience (Generative Agents; slow path only).**
Salience = recency + importance + relevance, with importance model-assigned/trained and relevance an embedding-or-symbolic match to focus; longer term, a trained Agent-Omit-style keep/drop policy.
*Pros:* most faithful to "capabilities from optimizing the model, not scripting"; importance is model-derived; sets up a data flywheel from the existing episode logs; **the only place the autonomy claim is fully earned.**
*Cons:* per-percept LLM/embedding calls are unaffordable on this box's hot loop — must live on the **slow write/reflection path only**; needs a training pipeline + a KL guard against reward-hacking; slowest to first value. Use it to back-fill Option B's priors offline, never as the live filter.

**Recommendation:** build **Option A's deterministic machinery, driven by Option B's model-declared focus**, with only the safety visibility floor hardwired; reserve Option C for the slow reflection path.

### 8. Phased build path (first slice = biggest legibility win, lowest risk)

- **Phase 0 — Bound and coalesce the events list (do this now).** The current dominant token consumer is *already* the flattened events list (brain.rs:83-90 pushes one `describe()` per drained event, no coalescing — the largest observed observation is almost entirely repeated damage lines). Collapse runs (`took 4 hits, health now 1.3`), rank the burst (death > reflex > directed-speech > ambient), cap it. Independent of everything else; the biggest immediate token win. *(The feasibility critique is right that this should not wait for Phase 6.)*
- **Phase 1 — Widen cheap capture on the slow cadence.** `AbstractAnimal` + `Item` queries, hard-capped + throttled via `nearby_scan_at`; new `AnimalSnap`/`ItemSnap` + `Snapshot` fields; self-hazards/status effects; `PlayerSnap` held-item/facing/velocity. Render with `compass()` (activity.rs:1755). Enforce the two-cadence invariant with a comment at the seam. No salience yet — just stop missing animals, drops, and self-hazards.
- **Phase 2 — Priority map + identity-preserving top-K in `observation()`.** Distance-attenuation (weak) + decision-cadence surprise (the persistent ledger) + recency; threat-class **visibility floor**; homeostatic standing gains; identity-preserving tail; provenance logging. *Biggest legibility win + auditability from day one*, a pure additive seam with zero added hot-loop latency.
- **Phase 3 — Model-declared focus (Option B).** `set_focus` in `skills::all` writing a `Shared` focus field; `observation()` reweights Phase-2 gains; neutral default; typed safety/goal separation + the "no neutral kind carries a designer weight" test; `set_focus` accepts optional explicit weights. Where the two salience cases get their real mechanism.
- **Phase 4 — Bottom-up wake channel (reflex layer, no non-survival abort).** Keep the survival floor verbatim. Add the tick-side threat scalar (in-snapshot) + **unconditional** `shared.send(ThreatAppeared)`; homeostatic soft-trigger wakes; make the reflex abort carry the interrupting percept. Add hysteresis/IOR as tick-owned, self-decaying state (never brain-reset). Delivers the creeper-while-fleeing and low-HP-while-fighting *wakes*.
- **Phase 5 — Environment + sound plumbing (the bigger lift).** `SetTime` → `day_time` atomic; light/biome folded into the single existing `nearby_blocks` sweep; `ClientboundSound` → typed sound events (NLOS threat alerting); `NightFell` + threat-sound triggers. Delivers the nightfall case and the off-screen creeper.
- **Phase 6 (later) — Interruptible turn, learned salience, spatial memory.** Make the in-flight turn abortable — but on any turn-abort, call `activity::abort` on the tick thread *first* to stop the orphaned activity (a cancelled `agent.turn()` drops the awaiting skill, yet the installed `ActivityRun` keeps being stepped and keeps pathfinding/digging), reset interrupt/budget as a fresh turn does, and treat vLLM abort as best-effort behind a timeout (guard the prefix cache at main.rs:185). Move importance and keep/drop to a trained slow-path policy (Option C) back-filling Option B's priors. Add a decaying "recently-seen landmarks" buffer + a model-invoked `recall_place` tool so "I saw diamonds back there" can fire. Multi-goal ordered focus.

**Hard invariants for any new brain-side tool (`set_focus`, future `inspect`/`scan`):** touch only plain `Shared` atomics/mutex cells, never the ECS, and **never hold any `Shared` lock across an `.await`** (a brain-side tool holding `shared.snapshot.lock()` across an installed-activity await deadlocks the tick thread at activity.rs:83). On-demand perception is served from the last snapshot clone or by installing a tick-thread activity that returns through the oneshot. Add a lint/test asserting no `MutexGuard` is live across an `.await` in skills.

### 9. Prior art (strongest, load-bearing)

- **Priority map, not saliency map** — Fecteau & Munoz 2006 (salience + relevance; same signal, different priority by context = case B).
- **Two-channel split** — Corbetta & Shulman 2002 (dorsal goal-filter vs. ventral "circuit breaker" that fires only for behaviorally-relevant surprises).
- **Model-parameterized top-down attention** — Folk, Remington & Johnston 1992 (contingent capture: the chicken captures only under focus=forage); Friston et al. 2017 (active inference: the goal sets channel *precision*, i.e. gain).
- **Reweight, don't censor** — Desimone & Duncan 1995 (biased competition).
- **The autonomy warrant** — Saalmann et al. 2012 (pulvinar gating modulates gain/routing, never selects action); Sims 2003 / Lieder & Griffiths 2020 (rational inattention: the token budget is a real information channel, so what is omitted genuinely constrains action — the reason the line must be *defended*).
- **Bottom-up primitive + its negative lesson** — Itti, Koch & Niebur 1998 (cheap conspicuity, winner-take-all, inhibition-of-return; salience-only surfaces the chicken while fleeing).
- **Keep value separate from salience** — Wolfe's Guided Search 6.0 (2021) — here realized as a *visibility floor* rather than a rank weight.
- **Composite salience + the learned path** — Park et al. 2023, Generative Agents (recency + importance + relevance; importance model-assigned to keep the model the decider) → Option C; Agent-Omit 2025 (trainable keep/drop; observations dominate token cost; KL guard).
- **Subsumption & preempt templates** — Brooks 1986 (emil *is* subsumption; reflex = fixed-priority inhibition and its context-blind limit); Behavior Trees / observer-aborts (Isla 2005; Colledanchise & Ögren 2018); GOAP/F.E.A.R. Working Memory (Orkin 2006) as the decoupled per-tick sensor buffer.
- **Arbitration vocabulary** — SayCan (Ahn et al. 2022): the world raises salience, the model keeps goal selection; BDI intention reconsideration (Rao & Georgeff 1995): the filter is a *when-to-wake* trigger; IAUS (Mark & Lewis, GDC 2015): momentum bonus to damp thrash, interrupt channel exempt.
- **Game-AI perception filters** — Halo 2 knowledge model / decaying "props" (Isla, GDC 2005): decaying sensory memory for transient entities and bounded-window interrupts that preempt without seizing the goal.
- **Compact structured perception validated** — GITM (2023), DEPS (2023, event-triggered descriptor = emil's event channel), Voyager (2023, attention-blindness motivates the separate bottom-up channel).

### 10. Open decisions for you

**D1. How expressive should `set_focus` be — a single keyword, a designer-authored keyword→gain map, model-supplied explicit weights, or an ordered multi-focus?**

- *Options:* (a) single keyword the Rust layer expands via a designer gain map (simplest, but the gain map is designer-authored goal semantics); (b) keyword + optional explicit per-channel weight/keyword list the model supplies (keyword as convenience default, model can override — earns more of the autonomy claim); (c) an ordered primary+secondary focus set so concurrent drives (low food AND nightfall AND a player request) can share the token budget instead of one goal starving the rest.

- *Recommendation:* Ship (b): a single primary focus with an OPTIONAL model-supplied weight list, keyword→gain map as the scaffold default until the model is trained to drive it. Defer (c) ordered multi-focus to a later refinement, but design the field to accept it so it is not a breaking change. Rationale: (b) draws the autonomy line as cleanly as is shippable now and keeps the hot loop LLM-free.

**D2. Is the coarse safety/threat signal a VISIBILITY FLOOR (threats always surfaced, never truncated, but not pushed above opportunities) or a RANK WEIGHT (a creeper outranks an ore in the list)?**

- *Options:* Floor: threat-class membership only guarantees visibility; 'danger > opportunity' is left for the model to weigh, preserving reckless/gunpowder-farming playstyles. Rank: a hardwired value ordering that makes threats dominate the list unconditionally, above the model's focus.

- *Recommendation:* Visibility FLOOR. A rank weight is a hardcoded value judgment the model cannot override and forecloses valid dispositions the 'live its own life' north-star should permit; a floor keeps the creeper always visible while leaving the danger-vs-opportunity call to the model. This is the single most important autonomy correction and it is cheap to implement.

**D3. Where does 'home' (and similar goal anchors the nightfall trigger references) come from?**

- *Options:* (a) model-declared via `set_focus`/a `set_home` tool, neutral until declared — the trigger only says 'it is night, you are N blocks from your declared home / from spawn'; (b) a designer-fixed home coordinate baked into the trigger.

- *Recommendation:* Model-declared, neutral until declared. A designer-fixed home smuggles a goal into what is supposed to be a pure temporal *wake*; the trigger must surface the fact (night + distance) and let the model decide, or it re-scripts the very decision the pivot deleted.

**D4. Do we accept turn-boundary + reflex-only preemption for v1 (Phases 1-5), or build interruptible in-flight turns now?**

- *Options:* Defer: mid-turn context changes (new threat, nightfall) are seen at the next turn boundary; only the sub-second survival reflex preempts mid-turn, and its abort is made to carry the interrupting percept. Build now: refresh the observation between rounds on `event_pending` and/or abort the in-flight generation — needs lc-agent support and careful orphaned-activity/vLLM-abort handling.

- *Recommendation:* Defer to Phase 6. The reflex already owns the lethal sub-second case; interruptible turns add real complexity (orphaned activities keep pathfinding after a cancelled turn; vLLM prefix-cache/stream hazards). Do NOT frame Phases 1-5 as delivering mid-turn preemption of the three cases — they deliver turn-boundary salience + reflex survival.

**D5. Is non-line-of-sight sound capture (the ClientboundSound packet system) in scope for the first perception pass, or a later add?**

- *Options:* In Phase 5 alongside SetTime: the canonical creeper is a sound cue before a visual one, and NLOS sound is the only channel for off-screen/beyond-radius danger. Deferred: ship visual perception first and add sound once the deterministic filter is proven.

- *Recommendation:* Include it in Phase 5 (it rides the same packet-plumbing as time-of-day), but treat it as the deferrable half of Phase 5 if that phase slips — the visual monster path + reflex already covers in-radius creepers; sound extends coverage to the beyond-radius/behind-a-wall case.

**D6. When do we invest in learned/LLM-scored salience (Option C) and the episode-log flywheel?**

- *Options:* Now: start collecting importance/keep-drop training signal immediately from the episode logs. Later: keep the hot loop fully deterministic; use Option C only on the slow write/reflection path to back-fill Option B's priors once the deterministic system is proven.

- *Recommendation:* Later (Phase 6), slow-path only. Per-percept LLM/embedding calls are unaffordable on this box's ~1 s hot loop; Option C is where the autonomy claim is fully earned, but it must never be the live filter. Start logging provenance-tagged weights now so the training data accrues for free.


### 11. Top risks

- Widened capture on the wrong cadence degrades the survival reflexes. If any implementer mirrors the monster query literally for dropped items (the most numerous entity class, uncapped), the per-tick `ecs.write()` blows the ~50 ms budget, `tick_gate.try_lock()` skips ticks, and the low-health flee / melee swing lag exactly when the world is most dangerous. Mitigation: the two-cadence invariant (20 Hz path carries only self-state + monsters; everything else throttled + hard-capped via `nearby_scan_at`), written as a comment at the `build_snapshot` seam and covered by a tick-budget check.
- Prefix-cache invalidation adds pure latency on a bandwidth-bound box. Volatile per-turn text (a focus echo, an active-perception channel advertisement, an env block) placed in the observation forces recompute of that span every turn against the cache key at main.rs:185. Mitigation: put the STATIC channel advertisement in the system prompt (cached prefix), keep env to one short line, and keep the focus echo minimal.
- The safety/goal separation is a discipline that can erode. The reused `Shared`-atomic config pattern makes a forbidden goal weight ('chicken gain = 0') exactly as easy to add as the permitted threat flag, and review will read it as 'attention tuning.' Mitigation: enforce by type (no free-form per-kind number reachable from the goal path), a test asserting no neutral kind carries a designer weight, and provenance-logging every applied weight (safety|focus|learned). Residual risk if the typed boundary is bypassed under deadline pressure.
- Turn-boundary-only perception means mid-turn context changes are up to a full turn late. A turn is an unbounded multi-round span; the observation is built once per turn (brain.rs:55). A new threat or nightfall appearing mid-turn is covered only by the sub-second survival reflex until Phase 6. Risk: the three motivating cases can feel like they underdeliver versus a naive reading of 'preemption' until interruptible turns land. Mitigation: honest framing + the reflex abort carrying the interrupting percept.
- Stale focus between wakes mis-gates the non-lethal tail. The model's single top-down knob has up to ~45 s (IDLE_WAKE) of latency; during that window designer-default/neutral gains dominate what the model will next see. Mitigation: in-Rust decay toward neutral, surfaced focus-age, surprise-triggered gain neutralization, and refresh-on-wake; the survival floor covers the lethal case but not this systematic non-lethal window. Residual risk remains.
- Teaching the model to set focus usefully is real, unbudgeted model work. Until trained, a NEUTRAL default (not a goal-loaded 'sensible' one) carries the load, which is honest but may under-focus the prompt and delay the payoff of Option B. This is aligned with 'capabilities from optimizing the model' but is not free.
- Deadlock / torn-read hazards from the new machinery. Any brain-side tool that touches the ECS or holds a `Shared` lock across an `.await` deadlocks the tick thread; salience scores stored outside the `Snapshot` reintroduce a torn read against the whole-struct swap; a Phase-6 turn-abort orphans a still-stepping activity. Mitigation: the hard brain-side-tool rule + a no-MutexGuard-across-await lint, scores embedded in the `Snapshot`, and abort-on-tick-thread-first for turn cancellation.
- Scope creep from the completeness gaps. Sound, homeostatic drives, social salience, spatial landmark memory, player intent/dynamics, and multi-goal focus are all genuine and additive, but folding them in at once risks never shipping the first slice. Mitigation: Phase 0/1/2 each deliver standalone value (bounded events, wider capture, ranked observation) before any of the richer modalities are required; the rest are sequenced behind them.

---

### Addendum 2026-07-19 — line-of-sight landed ahead of schedule

Honest perception (LOS occlusion) was pulled forward and implemented, sitting
between Phase 1 (capture) and Phase 2 (salience): `bot/src/visibility.rs`
(Amanatides–Woo voxel raycast from the eye; full-cube occluders minus a
see-through family list; unloaded chunks occlude; omnidirectional — no FOV
cone) now gates the entire `Snapshot` (players, monsters, animals, items),
the `nearby_blocks` sweep, and every block-targeting tool (mine kind+exact,
find_station, use_block/use_chest). Capture-wide → LOS gate → salience rank →
surface narrow. Sound (Phase 5) is now the *only* channel for off-screen
danger, exactly as §D5 framed it — the LOS gate raises its priority, since
reflexes no longer see the through-wall creeper. Details: `bot/TOOLS.md`
amendment 2026-07-19.

### Addendum 2026-07-19 (2) — wake channel opened, injection landed

Two follow-ups the same day, both brain/observe-side:

- **`LostSight` events** (early Phase-4 slice): a hostile mob or player that
  leaves the snapshot *behind cover* (ray to its last position blocked) emits
  an orienting cue — `lost sight of Creeper — slipped behind cover NE7`,
  ranked above ambient chat, below directed speech and the survival cluster,
  10s per-target cooldown. Visible-and-absent means it left/died — no cue.
  The same visible-vs-blocked rule fixed `hunt_mob`'s melee-range kill
  inference (a mob sidestepping a pillar is no longer reported killed).
- **Mid-turn event injection**: `Shared.event_buf` + `drain_events()` (the
  brain channel is now a pure waker) and `Agent::set_midturn_injector` in the
  vendored lc-agent. Events drained between tool rounds render through the
  same `summarize_events` path and are appended to the round's last tool
  result as `[meanwhile]` lines — each event seen exactly once (mid-turn OR
  next observation). This is the resolution of "is turn-based the only way?":
  granularity, not architecture. Reaction latency is now per tool round.
  What remains for Phase 6 is strictly *preemption* — aborting an in-flight
  generation/walk — and its trigger channel (this wake path) now exists.

## Addendum 2026-07-20 — Phase 6 shipped as the body action queue

Phase 6 landed, but NOT as the in-flight turn-abort this doc sketched. The
queued-tool-calls architecture (stream-dispatch + multi-call SFT rounds) made a
simpler shape strictly better: **movement yields the turn** (the direction
memo's framing). Movement tools enqueue body actions and return immediate acks;
the tick pump executes the plan and posts `BodyDone` wake events; a failure
flushes the plan; a newer turn's first enqueue supersedes the old plan; awaited
quick actions pause-and-resume an in-flight walk. The per-turn movement budget
is deleted. Details: TOOLS.md §7 amendment 2026-07-20.

Consequences for this doc:
- Turns are now short (the model plans, then yields), so the wake channel (§4)
  covers almost everything turn-abort was for: mid-walk events wake a fresh
  turn immediately while the body keeps working. Aborting an in-flight
  *generation* (vLLM stream cancel, prefix-cache hazards) was deliberately not
  built; revisit only if eval shows reaction latency still bounded by
  generation length.
- The activity.rs:81 hazard is fixed: `activity::abort` wakes unconditionally
  (idle abort is no longer a silent no-op) and flushes the queue.
- D4 is resolved: reflex floor + wake channel + short turns; no tiered
  interrupt semantics needed.

## Status addendum 2026-07-22 — spatial memory + long-range sight shipped early

Two items this design deferred to "Phase 6 (later)" landed ahead of schedule via the
honest-world package (TOOLS.md amendment 2026-07-22), in a simpler form than the
learned-policy version sketched above:

- **Spatial landmark memory v1**: `known_places` (freshest LOS-verified sighting per
  notable kind) + the `explored` sector ledger, both now PERSISTED across restarts
  (`{npc}.spatial.json`, saved on SIGTERM, sightings resume with age; >1 h expire). The
  model-invoked `recall_place` tool from the sketch is still unbuilt — `known_places`
  renders into the obs instead, which covers the "I saw diamonds back there" case
  passively.
- **`horizon`**: 8-direction eye-height sightlines to 96 blocks, sky-gated, same
  occlusion rule as all perception (leaves see-through → forests read as trunks). This
  is the long-range half of "perceive everything, filter by salience" — cheap (8 rays /
  2 s throttle) and honest (no x-ray: unloaded chunks occlude).
- Related honesty fixes that perception consumers should know about: observation
  `time` now advances within a session (SetTime rate-anchor extrapolation), and world
  refutations of remembered facts flow back as teaching errors (mine kind+coords
  mismatch), which keeps the sighting ledger and diary self-correcting.
