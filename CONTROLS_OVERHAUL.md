# Controls overhaul — the tool surface as player controls

Status: **P0–P4 SHIPPED 2026-07-26** (hard cut, no flag — Simon's call), P5 open.
Written after the live-log audit that produced the round-abort fix. Sibling to
`OBSERVATION_OVERHAUL.md` (which gives the referenceable objects this depends
on) and prerequisite for re-baselining `eval/BENCH_PLAN.md`.

The one-sentence version: **Emil's tools should be the controls a player has,
not a catalogue of the nouns the world contains — and a call should declare only
what the game itself leaves ambiguous.**

> **Correction, 2026-07-26.** The first draft of this doc had
> `hit {intent: "mine" | "dig"}` and a 13-value `use` intent enum. Both were
> wrong, and wrong in the same way: they asked Emil to classify his own goals,
> which is not what a control is. **There is no mine-vs-dig distinction in
> Minecraft** — left-click breaks a block, and whether the drop mattered is
> something the harness can simply *report*. And "eat vs place vs till vs fill"
> is decided by the item and the target, not by a declaration.
>
> Exactly one thing in the controls is genuinely ambiguous, and it is vanilla's
> own right-click priority: when the crosshair is on a block that has an
> interaction, the block consumes the click and the held item is never used.
> That is why you cannot eat while facing your crafting table. So `use` carries
> `intent: "hand" | "focus"` — two values, one rule — and `hit` carries no
> intent at all. §5 below is the rewritten version; the shipped code is the
> authority.

---

## 1. Why

### (a) The surface is a noun catalogue, and it grows with the game

24 tools today. Nine of them are variants of *right-click something*:

```
use_block  use_chest  use_item  use_item_on_block  use_item_on_entity
interact_entity  place_block  pillar_up  eat
```

There is nothing to stop that list growing: a furnace got `smelt`, a chest got
`use_chest`, a bed or a brewing stand or a lectern each imply another tool.
Meanwhile a human plays all of it with one button. The surface is modelling the
world's objects instead of the player's hands, which is why it can never be
finished.

### (b) Calls describe searches, not actions

From the live log, 2026-07-26:

```
mine_block(count: 8, kind: Cobblestone, radius: 16)
```

Three of the four arguments are hopes, not facts, and the result can only ever
be a summary of a hunt. Worse, `Cobblestone` is a *product*: you break `Stone`
to get it. The harness knows, and compensates with a hand-written paragraph
telling him so (`activity.rs`: *"cobblestone is mined, not crafted: with a
pickaxe equipped, mine_block …"*). `mine_block` also carries **three mutually
exclusive addressing modes** — `target` / `x,y,z` / `kind+count+radius` — so
"which thing am I acting on" is itself ambiguous at the schema level.

`hunt_mob(kind, radius)` and `interact_entity(name, radius)` have the same
shape.

### (c) Success is asserted, not verified

Of the 13 awaited verbs, **6 report what the body issued rather than what
happened**: `equip` (inventory pre-check, held slot never re-read), `use_block`,
`use_item`, `use_item_on_block`, `use_item_on_entity`, `pillar_up` (its own
counter), `drop_item` (counts its own drops). `mine_block` verifies the
inventory side via loot tables (`drops.rs`, 2026-07-26) but **never checks
whether the targeted blocks are gone**.

The live consequence, and the reason this doc exists: breaking stone bare-handed
produced

```
mined 3 Stone (got 0 — stone-type blocks drop nothing without a pickaxe…)
```

as a **success** row. The chain that depended on those items carried on, and the
first thing that actually said "no" was a craft three calls later.

### (d) The harness cannot check outcomes generically, so it hand-writes hints

Because a call never states what "work" would look like, verification cannot be
derived — it has to be guessed per case, in English, by hand. `zero_drop_note`
is a hand-maintained list of ore names whose own comment admits it:

> Hand-authored for the tool-tier cases that stall progression; the proper
> data-driven fix reads the match_tool conditions in `data/mc/loot_tables.json`
> (dumped 2026-07-21, not yet parsed for this).

Every such hint is a guess about what he meant. Intent replaces the guess with a
declaration.

### (e) JSON in, prose out

Calls are strict JSON; results are English sentences with the facts and the
advice fused into one string (`"mined 3 SpruceLog — none left in sight within 32
blocks (got 3)"`). Nothing marks which part is a world fact, which is a
diagnosis, and which is a suggestion — for the model, for the bench, or for
`build_dataset.py`.

---

## 2. Principles

Inherited from `OBSERVATION_OVERHAUL.md` §2 and still binding: *the harness may
improve what Emil can see; it must never say what Emil should do*, and *one
source of truth*.

Added here:

1. **Tools are controls.** One verb per thing a player's hands can do. A new
   block in the game must never imply a new tool.
2. **A call declares only what the game leaves ambiguous, and the declaration is
   a rule the harness can check.** Not a taxonomy of goals: `use`'s two intents
   exist because vanilla resolves a right-click by priority, and the harness
   validates the focus against the declaration and repairs it by sneaking. Every
   other outcome is derived from the item and the target, then reported.
3. **Focus is visible state, not a harness guess.** What the crosshair is on,
   and what a click would do to it, belongs in the observation.
4. **Body owns mechanism, brain owns intent.** Pathfinding, jump timing and
   hotbar slot selection are the body's business — the same standing position
   that keeps `goto` a macro instead of WASD.
5. **No unverifiable outcome ships.** If a call's success cannot be read back
   from the world or the inventory, it either gets a postcondition or it does
   not exist.

---

## 3. Research grounding

| finding | source |
| --- | --- |
| Native Minecraft action space *is* the controls: camera + attack/use/jump/inventory keys | [MineRL](https://minerl.readthedocs.io), [MineDojo](https://docs.minedojo.org/sections/core_api/action_space.html) |
| A policy learned directly from human keyboard+mouse play reaches diamond tools — the control space is learnable and is what human priors are recorded in | [VPT](https://arxiv.org/abs/2206.11795) |
| Voyager's action space is a JS skill API (`mineBlock`, `craftItem`, `placeItem`) — a noun catalogue, and the closest analogue to Emil's current surface | [Voyager](https://github.com/MineDojo/Voyager) |
| GITM decomposes structured goals down to keyboard/mouse operations rather than exposing per-object verbs | [GITM](https://arxiv.org/abs/2305.17144) |

The pretraining prior for "Minecraft" is right-click, left-click, crosshair,
hotbar — wikis, videos, forum posts and tutorials all describe the game that
way. A control-shaped surface is *prior-aligned*; a per-object verb surface asks
the model to learn a private vocabulary. Protecting the prior is exactly the
lesson of the empty-think regression, so it is worth this much churn.

---

## 4. Shipped surface — 24 → 16

**Controls (focus-driven, faithful)**

| tool | args | replaced |
| --- | --- | --- |
| `hit` | `target`, `count?` | `mine_block` (all three addressing modes), the in-reach swing |
| `use` | `intent`, `item?`, `target?`, `count?` | `use_block`, `use_item`, `use_item_on_block`, `use_item_on_entity`, `interact_entity`, `place_block`, `pillar_up`, `eat`, and `use_chest`'s opening half |
| `equip` | `item?` | `equip` (a real control: hotbar slot select) |
| `drop` | `item`, `count?` | `drop_item` |
| `transfer` | `target?`, `put?`, `take?` | `use_chest`'s item-movement half |

**Body macros (deliberately not controls)**

| tool | args | why it stays a macro |
| --- | --- | --- |
| `goto` | `target` / `x,y,z` | pathfinding is body, not brain |
| `follow` | `name` | a sustained movement loop |
| `hunt` | `target` | chase + swing loop; takes a **reference**, never `kind+radius`. Merged `hunt_player` + `hunt_mob` |
| `craft` | `item`, `count?` | the recipe book is a real vanilla affordance |
| `smelt` | `item`, `count?` | furnace UI macro; same reasoning |

**No world effect (unchanged)**

`chat` · `wait` · `remember` · `set_plan` · `plan_step_done` · `end_turn`

Sixteen, verifiable from `skills::all`. `pillar_up` disappeared without its
technique being lost: the model asks for
`use {intent:"hand", item:"Dirt", target:"underfoot"}` and the **body** owns the
jump timing, exactly as it owns pathfinding. Descending is the mirror image,
`hit {target:"underfoot", count:N}`.

### One target field, several syntaxes

`hit`/`use`/`transfer`/`hunt` all take one `target` string
(`skills::resolve_hit_target`), which keeps each call one grammar-enforceable
shape while still letting the model name what it is looking at:

```
"#3"        a numbered object from the observation's `objects` layer
"underfoot" the column under Emil's feet — the one percept a by-kind
            reference could never reach, and the whole mechanism for descending
"12,68,-4"  bare coordinates, for a remembered spot
"Zombie"    a mob kind or player name the observation listed
```

Every form REFERS to something already perceived. None searches — which is why
"no X in sight within 32 blocks" is now structurally unreachable rather than
merely fixed.

---

## 5. The one intent, and what replaced the rest

### `hit {target, count?}` — no intent

Left-click has no ambiguity: the crosshair decides block-or-entity. Before
swinging, the body equips the best tool Emil is **carrying** — `controls::
best_tool_for` ranks anything that unlocks the block's drop above anything that
merely digs faster, and the candidate list is the whole inventory, backpack
included (azalea's own `best_tool_in_hotbar_for_block` sees nine slots, so a
pickaxe one row up used to be a pickaxe Emil could not use).

`ok` is "did anything break", because breaking is what a left-click does. The
acquisition half is reported as fact:

```jsonc
{"ok": true, "block": "Stone", "broke": [[30,68,0],[30,68,1]], "got": 0,
 "still_there": [[31,68,0]], "wanted": 3, "tool": "WoodenSword",
 "hint": "Stone needs a wooden pickaxe or better to drop anything"}
```

`"got": 0` sitting in a fixed field is the signal the old prose buried inside
`"mined 3 Stone (got 0 — stone-type blocks…)"`. Digging down through stone
bare-handed is a perfectly good swing and reports `ok: true`; the hint says what
would change the `got`. Nobody has to declare which they meant.

### `use {intent: "hand" | "focus"}`

| intent | the rule the harness checks | the repair |
| --- | --- | --- |
| `hand` | the block the click lands on must not run its own interaction, or it swallows the item | **sneak** — vanilla's own suppressor, exactly what a player does to place a block against a chest |
| `focus` | the crosshair must be on the named target | the body aims at it |

`hand` covers eat, place, bucket fill/empty, till, bone meal, flint & steel, bow
— the *item* decides which, and the harness reads the outcome back afterwards.
`focus` covers open, lever, door, bed, mount, trade. `controls::
intercepts_hand_use` is the whole precondition, derived from the server's own tag
families (`doors`, `trapdoors`, `fence_gates`, `buttons`, `beds`, `cauldrons`,
`crops`, …) so it moves with the server instead of rotting in a hand-kept list.

A `focus` intent aimed at something with no interaction at all (plain stone) is
**refused**, not guessed at: there is no reading of "operate this", so there is
nothing to nudge into place.


## 6. Focus

The body already resolves a crosshair hit before every interaction —
`types.rs:696`:

> Look at the target and wait for the crosshair hit-result to settle on the face
> we're clicking (raycast miss ⇒ no line of sight).

It is simply never shown to the model and never compared against what he meant.

**In the observation** (one line, from the same single visibility pass as
`objects`):

```
focus  #3 CraftingTable (30,68,1) 2.1m — right-click would OPEN it
focus  none (nothing within 4.5m of your crosshair)
```

**Resolution order for a call**

1. explicit `target` — `"#3"`, coords, or an entity reference: the body re-aims,
   which is what a player does.
2. no `target` — the ambient focus above is used.
3. no `target` and nothing focusable — the held item is used on self (`eat`,
   `drink`), matching vanilla.

**Mismatch policy** — settled, and much smaller than the proposal it replaces.
The old version of this section was a three-row table over 13 intents, deciding
per pair whether to autocorrect. With two intents there is one rule each:

| case | action |
| --- | --- |
| `intent:"hand"`, focus runs its own interaction (chest, door, lever, crop, …) | **sneak** and carry on — the click reaches the item |
| `intent:"focus"`, crosshair not on the named target | **aim at it** (the body already does) |
| `intent:"focus"`, target has no interaction at all | **refuse** — there is no reading of "operate this" to nudge toward |

Sneaking is not a workaround; it is what a player does, and azalea already sends
`using_secondary_action` from the same crouch state with every block interaction,
so it is what the click genuinely carries. Held for the activity's duration and
released at the one site where every activity ends — a crouch that outlives its
activity would silently halve walking speed for the rest of the session.

Every nudge is logged as a `repair` episode row (`{"tool":"use","raw":
"focus=CraftingTable","fixed":"sneak","how":"nudge","applied":true}`) — the
mechanism that already exists for name repairs, where `build_dataset.py` rewrites
applied repairs into the SFT targets. The next model generation then sneaks (or
aims) natively instead of leaning on the harness forever, which is the only
version of autocorrect that does not violate principle §2 of
`OBSERVATION_OVERHAUL.md`.

---

## 7. Result shape

Calls are JSON; results become JSON. Fixed keys, so a field means the same thing
in every result: `ok`, the world facts, a machine `cause`, and `hint` for the one
piece of prose that is genuinely advice.

```jsonc
// hit {target:"#7", count:3} — a swing that broke two of three and yielded nothing
{"ok": true, "block": "Stone",
 "broke": [[30,68,0], [30,68,1]], "got": 0,
 "still_there": [[31,68,0]], "wanted": 3, "tool": "WoodenSword",
 "hint": "Stone needs a wooden pickaxe or better to drop anything"}

// hit {target:"#7"} — nothing broke, and there is a named reason
{"ok": false, "block": "IronOre", "broke": [], "got": 0,
 "cause": "unreachable"}

// use {intent:"hand", item:"OakPlanks", target:"15,68,18"}
{"ok": true, "intent": "hand", "at": [15,68,18], "left": 3}

// use {intent:"focus"} with the crosshair on nothing
{"ok": false, "intent": "focus", "focus": "none",
 "cause": "no_target",
 "hint": "your crosshair is not on anything — name a target like \"#3\", or look at something first"}
```

Note what `ok` means for `hit`: **the block broke**. The acquisition half lives
in `got`, as a fact. That is what replaces the mine/dig declaration the first
draft wanted — the harness reports both halves and lets the model decide which
one it cared about.

`cause` is a closed enum — `controls::Cause`: `wrong_tool_tier`, `unreachable`,
`out_of_reach`, `missing_item`, `missing_station`, `focus_mismatch`,
`screen_closed`, `no_target`, `no_effect`, `interrupted`, `timeout`, `bad_call`.
The bench scores against `cause`, not against English.

Key order is insertion order, not alphabetical: `serde_json::Map` is a
`BTreeMap` in this build, which would put `at`/`broke` ahead of `ok`, and a
result the model reads dozens of times a turn should open with the verdict.

**Costs, stated honestly.** JSON is more tokens per result than the sentence it
replaces, and the measured comparison this section promised **has not been run** —
it needs a live turn (see P3). And the shape change is an **era boundary**: every existing episode
has prose results, so the episode header gains `result_shape` and
`tool_surface` versions and `build_dataset.py` filters on them, exactly as tool
shapes were versioned on 2026-07-23.

---

## 8. What this deletes

Net-negative code is the point:

Net-negative code was the point, and it delivered — all of the following are
gone from the tree, not deprecated:

- 9 use-family tools collapsed into `use`, `mine_block` into `hit`, the two
  `hunt_*` into one `hunt` — and `mine_block`'s three addressing modes with
  them. Net 24 → 16, with `transfer` as the only addition.
- `zero_drop_note`'s hand-maintained ore list → `controls::tier_hint`, derived
  from the item rules.
- The hand-written "cobblestone is mined, not crafted" paragraph →
  `drops::block_dropping`, the loot tables read backwards.
- The `exact`-flag inference about whether drops mattered, along with `expect`,
  `radius` and `replans` on `Activity::Mine`.
- **`MinePhase::Plan` and the whole by-kind search**: `resolve_visible`,
  `MINE_REPLAN_CAP`, `VisiblePass::resolve_kind`, `KindResolution`,
  `KIND_BUDGET`, `VisibleSet::positions_of_kind`. The compiler proved every one
  of them dead the moment no tool could search by kind — an earned deletion, not
  an asserted one.
- With them went the occlusion-hint branches ("they are BELOW you: dig down…",
  "get to open ground…", "you remember seeing one at…"). Those existed to
  explain a failed *search*. With reference-only addressing there is no search to
  fail, so the explanation has nothing to explain — which is the cleanest way a
  hint can die (`OBSERVATION_OVERHAUL.md` P4 wanted exactly this).

The two-paths invariant test in `percept.rs` went too, replaced by a note: with
every tool reading `VisibleSet::blocks` — the list the renderer prints — a tool
and the observation can no longer disagree about what is visible. It is
structural now, not tested.

---

## 9. Phases — status

All of P0–P4 landed on 2026-07-26 in one pass, as a hard cut (Simon's call: no
`EMIL_CONTROLS_V2` flag, both surfaces never coexist). 119 bot tests + 11 test
binaries green, nothing committed yet, live run NOT restarted.

### P0 — Focus channel ✅

`controls::Focus` + `focus_from`, filled in `build_snapshot` from the same
`bot.hit_result()` `PlacePhase::Look` clicks with, rendered as one `focus` line
in the v2 observation.

*Done when — met:* `focus_from` is **pure** and takes the hit, so there is no
second ray-cast that could disagree; `controls::tests::
focus_is_the_hit_result_and_nothing_else` pins that the focus IS the hit
(position, air ⇒ `None`, miss ⇒ `None`, object id linked only when the pass
grouped it). The live half — watching it change as he turns — is still owed, and
waits on the restart.

### P1 — `hit` replaces `mine_block` ✅ *(no intent; see the correction at the top)*

Per-target verification (`broke` holds only positions re-read as air), the
best-carried-tool equip including the backpack, and the `Activity::Mine` variant
stripped of `expect`/`exact`/`radius`/`replans` — with `MinePhase::Plan` gone,
because a body phase that re-derives its own targets is a body phase that can
disagree with the observation.

**The stated prerequisite was void.** This doc claimed the extractor had to dump
block tags first, because the tier data lives in `needs_stone_tool` and friends.
It does — but the *pinned azalea rev already carries those tag sets resolved*,
baked into each item's default `Tool` component (`INCORRECT_FOR_STONE_TOOL`,
`MINEABLE_PICKAXE`, …) from the same server version. So `controls::yields_drops`
is vanilla's own predicate, read from data that was in the process the whole
time, and "stone drops nothing by hand" is derived with no new dump at all.
(`scripts/extract_mc_data.py` now dumps `data/mc/block_tags.json` regardless —
265 families — because the `use` **affordance** rules genuinely need it.)

*Done when — met:* `controls::tests::the_tool_pick_prefers_the_drop_then_the_speed`
and `tier_ladder_is_derived_not_hand_written` cover the ladder end to end
(hand → wooden → stone → iron → diamond, plus axe/shovel/hoe/shears fallbacks).
A break that collects nothing reports `got: 0` with a derived tier hint, and
`ok: true`, because the block did break.

### P2 — `use {intent}` absorbs the nine, plus `transfer` ✅

One `use` dispatching to the existing activities, with `sneak` threaded into
`Activity::UseItem`/`PlaceBlock` and released at the single site where every
activity ends. The nine tools are **deleted**, not deprecated;
`hunt_player` + `hunt_mob` merged into `hunt`, `follow_player` → `follow`,
`drop_item` → `drop`.

### P3 — JSON result shape ⚠️ partial

`controls::Outcome` renders the fixed-key shape with insertion-ordered keys
(`serde_json::Map` is a `BTreeMap` here, which would alphabetize `at`/`broke`
ahead of `ok` — a result the model reads dozens of times a turn should start with
the verdict). `hit` and every `use`/`transfer` refusal emit it; `cause` is the
closed enum. Episode headers carry `tool_surface: "controls-1"` and
`result_shape: "json-1"`, and `build_dataset.py` drops era-mismatched episodes
(`TOOL_SURFACE=controls-1` to opt in).

`eval/bench_score.py` now **reads** `cause` instead of substring-matching English
(`cause_of` + `CAUSE_CLASSES`), falling back to the regex taxonomy for prose rows;
an unrecognized cause surfaces as `cause:<name>` rather than being swallowed into
`other`, so an enum that grows louder than the table does not go quiet. It also
stopped counting `cancelled:true` rows as tool errors.

**The shape is now universal.** Rather than editing ~140 result sites (98 in
`activity.rs`, ~40 in `skills.rs`), a `Shaped` wrapper sits outside every tool —
outside `Guarded`, so even the circuit breaker's refusals are shaped — and
applies `as_result`. It is **idempotent**: anything that already built an
`Outcome` passes through untouched. So a turn can no longer show the model two
result shapes, and per-family fact-lifting becomes an incremental change instead
of a flag day. Queued acks got their own shape (`queued`/`position`, never
`ok:true` with facts) because reading an ack as a completion is the standing
failure mode that this whole overhaul started from.

**Still owed — the facts, not the shape.** The awaited families (craft, smelt,
equip, chest, place, use-block, use-item, interact, goto, hunt, drop, eat) still
carry their outcome as a prose `note` rather than as named fields. Those results
are also SFT surface, so each family needs a deliberate choice of which facts to
expose — `{"ok":true,"crafted":"WoodenPickaxe","count":1,"used":{…}}` rather than
a mechanical `format!` → `json!` rewrite. Deliberately, a wrapped failure carries
**no `cause`**: nothing classified it, and the bench falls back to its regexes for
exactly those rows rather than being handed a machine field with a guess inside.

The measured token comparison still waits on a live turn — note the circularity,
since that needs the restart this doc gates.

### P4 — Retire the hand-written hints ✅

`zero_drop_note`'s ore list is gone (replaced by `controls::tier_hint`, derived).
The "cobblestone is mined, not crafted" paragraph is now derived from the loot
tables read backwards — `drops::block_dropping`, with
`drops::tests::the_source_block_is_derived_from_the_tables` pinning
cobblestone/raw_iron/coal/diamond and, importantly, that a pickaxe has no source
block. `resolve_visible`, `MINE_REPLAN_CAP`, `VisiblePass::resolve_kind`,
`KindResolution`, `KIND_BUDGET` and `positions_of_kind` were deleted **because
the compiler proved them dead** once no tool could search by kind — the deletion
was earned, not asserted.

### P5 — A/B and the cut ⏳ open

The cut already happened. What remains is measurement: bench the control surface
at a fresh `suite_version` and record whether a 2-value `use` intent costs or
saves accuracy against the old nine narrow verbs.

*Done when:* a decision is recorded here with the numbers behind it.

---

## 10. First live run — what it caught (2026-07-26)

Restarted the same day with the session archived (54 calls to now-dead tools),
the plan file cleared, and the diary/spatial memory kept. Four bugs surfaced in
the first minutes, all fixed and tested:

1. **The live run had `EMIL_OBS_V2=0`.** The controls surface addresses things
   by the number the `objects` layer prints, and `use {intent:"focus"}` acts on
   the `focus` line — neither of which v1 renders. The object ids existed inside
   the `VisibleSet` the whole time; nothing ever told him what they were. Fixed
   by defaulting `EMIL_OBS_V2=1` in `run/live.sh`: the two overhauls are one era
   and shipping controls against v1 is broken by construction.
2. **`"#1 CraftingTable"` was refused while `#1 CraftingTable` was listed as in
   view.** The model copied the whole rendered line back as the target — the most
   natural reference it could make — and `object_by_ref` parsed only a bare
   number. Now the leading id is what counts, with `"3rd tree"` still rejected as
   prose.
3. **`goto` had its own target resolver.** `hit`/`use`/`hunt`/`transfer` took
   `"#3"`, `"x,y,z"` and names; `goto` took `"#3"` only, so
   `goto{target:"-16,53,22"}` failed for no reason the model could see. A model
   that learns a syntax from one tool uses it on the next. Unified — and the
   ordering bug that unification introduced (`"12 68 -4"` parsing as object #12)
   was caught by the overlap test, which is why that test exists.
4. **The derived hint said "Cobblestone is not crafted, it is broken out of
   Cobblestone."** True, useless, and hiding the answer: `block_dropping` now
   prefers a block OTHER than the item itself, so it says Stone. The self-drop
   remains the answer where nothing else yields the item (a log).

Worth noting what did NOT go wrong: the JSON shape held everywhere, the queued
ack read as `queued` rather than a completion, and the round abort behaved. Three
of the four bugs were in *addressing* — which is the part of this design with the
least prior art, and the part a bench would have been slowest to find.

---

## 11. Risks and open questions

- **The cut is done and unmeasured.** Under `EMIL_TOOL_CHOICE=required` the
  xgrammar constraint means the model can only emit the shapes we ship, so there
  was never a period where both surfaces coexist — Simon chose the hard cut over
  a flag. The consequence is that P5 now measures a decision already taken
  rather than informing it, and the bench it needs is itself mid-redesign
  (`eval/BENCH_PLAN.md`). **The live run has NOT been restarted**; the next
  restart is when this reaches Emil.
- **Wide schema vs "one shape per verb" — largely defused.** The 2026-07-23
  redesign deliberately went narrow, and the first draft here would have
  reopened that with a 13-intent `use`. Two values does not. What remains is
  `use`'s four optional args (`item`, `target`, `count` alongside `intent`),
  which is a wider shape than the verbs it replaced; whether the model
  slot-fills them wrongly is a real question for P5.
- **The model must now learn a mechanic, not just a vocabulary.** `intent:
  "hand"` vs `"focus"` is only obvious if you know that a right-click on a chest
  opens it rather than using what you hold. That knowledge IS in the pretraining
  prior (§3) — it is how every wiki and tutorial describes the game — which is
  the whole bet. If the model gets it wrong, the failure will look like `use`
  calls with the wrong intent, and the `repair`-row rate is the metric.
- **Partially verifiable outcomes.** Feeding and trading cannot be fully checked
  from the client (love/growth and merchant state are server-side). The dropped
  13-intent design was going to flag these per intent; with two intents the
  honest report is what the client can see — the item left the hand. Not solved,
  just no longer pretending to be.
- **`hit` on a distant entity queues a chase.** Naming a mob 15 m away routes to
  the `HuntMob` activity, which walks to it — arguably `hunt`'s job, and a
  quiet way for `hit` to become a search after all. The boundary as shipped:
  `hit` is one target, `hunt` is pursuit-until-dead. Worth watching in the logs.
- **P3 is half-done.** The awaited activities (craft, smelt, equip, chest, place,
  use) still return prose; only `hit` and the `use` refusals emit JSON. A model
  reading two result shapes in one turn is exactly the mixed-signal problem §1e
  complains about, so this should not sit half-finished for long.
- **Interim edits resolved.** The two uncommitted `activity.rs` edits from
  earlier on 2026-07-26 (zero-drop mine → `is_error`, no-hunger eat → error) are
  **gone**, replaced rather than extended: the mine arm was rewritten wholesale
  and the zero-drop case is now a reported `got: 0` with a derived hint, not a
  guess keyed off the `exact` flag.
- **Sibling work queued.** `BODY_QUEUE_OVERHAUL.md` (design only) proposes that a
  queued body step stop waking the brain on success unless the queue drains, plus
  named handles and `wait{for}`/`cancel{id}`. Its B1 phase wants this doc's P3
  JSON underneath, so the two are ordered: finish P3, then B0/B1.
