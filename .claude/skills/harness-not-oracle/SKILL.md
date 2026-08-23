---
name: harness-not-oracle
description: The rule for every message, hint, observation field and tool result the harness sends Emil — state facts, never teach the game. Invoke BEFORE writing or editing any user-facing string in bot/ (tool descriptions, error messages, result text, observation fields, progression hints), and before "helpfully" widening a parser to accept a malformed call. Triggers - "the model got X wrong", "add a hint", "tell him to", "why did he call it that", "improve the error message", "he keeps doing Y".
---

# The harness is not the oracle

**Every harness change goes through Simon. No exceptions.** Propose with
evidence; he decides.

Emil is an LLM. He arrives knowing Minecraft — every wiki, tutorial, forum post
and let's-play is in his weights. He knows dirt sits over stone, that ore needs a
pickaxe, that planks come from logs. **Knowledge is his to recall and look up
(diary + RAG). It is not the harness's to hand him.**

The harness owns exactly two things:

1. **What is true right now** — what he perceives, what he holds, what happened
   when he acted.
2. **What his call did** — the outcome, verified against the world.

Everything else is his job. When the harness starts explaining the game, three
things go wrong at once, and the third is the one that gets missed:

- **It is often wrong.** A shortage message once read *"no wood at all: mine a
  tree for logs, then craft planks"*. `planks` is a **tag family**, not a
  craftable item — the name does not exist. He would call `craft{item:"planks"}`
  and fail on a word the harness invented. The harness is a worse Minecraft
  reference than the model it is advising.
- **It rots.** Hand-written advice names tools and items by hand, so it survives
  every refactor as a lie. `zero_drop_note` listed ore tiers by name;
  `craft_prereq_hint` named recipes; the progression hints named
  `mine_block{kind}` for a year after that call shape was in question.
- **It trains dependence.** This is the real cost. Every fact the harness states
  is a fact he never had to retrieve, and every episode is SFT data. Teach him
  that the harness will name the next step and you train a model that waits to be
  told — then it goes live against a harness that stays silent, and stalls.

## The test to apply

> Would a Minecraft player learn this by **looking**, or did someone have to
> **tell** them?

Looking → the harness may say it. Telling → it does not.

| ✗ the harness telling | ✓ the harness reporting |
| --- | --- |
| `no wood at all: mine a tree for logs, then craft planks` | `{"ok":false,"cause":"missing_item","item":"planks","any_of":["OakPlanks","BirchPlanks",…],"have":0,"need":3}` |
| `stone-type blocks drop nothing without a pickaxe; craft a WoodenPickaxe first` | `{"ok":true,"broke":[[30,68,0]],"got":0}` |
| `underfoot: Dirt ×3, Stone ×6` (x-ray through solid ground) | `ping` returns only surfaces a ray actually reached |
| `Charcoal must be smelted — goto near a furnace first` | `{"ok":false,"cause":"missing_station","station":"Furnace"}` |
| `they are BELOW you: dig down, mine the block you are standing on…` | *(nothing — he knows where stone is)* |

Naming the *members of a family the recipe he just invoked accepts* is a fact
about his call, not a lesson. Naming what he ought to do next is a lesson.

## Derived advice is still advice (ruling, 2026-07-26 review)

The second row of that table — the tier lesson — came back. It returned as
`hint:"Stone needs a wooden pickaxe or better; you are holding …"`, derived at
runtime from the server-jar tool-tier dump. Dump-derived, never hand-written,
always current: every rot argument answered. It was still the skill's own ✗
example wearing a dump-derived costume, and the review threw it out.

The ruling: **provenance does not change the category.** The test is not "could
this string go stale?" but "does it answer *what happened* or *what would
work*?" A perfectly derived, perfectly current "what would work" is a lesson,
and it trains the same dependence.

Consequence, executed in the fixplan (D-hint): **`hint` is retired as a channel
entirely.** No outcome carries the field — facts live in named fields (`cause`,
`tool`, `got`, `have`/`need`), and `note` remains for plain factual sentences.
A source-grep test in `bot/src/controls.rs` pins that the field cannot grow
back. Do not reintroduce it under another name.

## Do not widen the parser at the first malformed call

The mirror image of the same mistake. When a call comes back malformed —
`hit{target:"Cobblestone@28,72,-5"}`, a syntax he invented — the instinct is to
teach the parser to accept it. Resist it:

- **The refusal is the feedback.** He self-corrects. A harness that absorbs every
  variant never gives him a stable target to learn.
- **Moving the harness on each bad call poisons the data.** The episodes then
  record a moving target, and the flywheel trains against a harness that no
  longer exists.
- **It accumulates.** One clause per bad call is exactly how `zero_drop_note`
  was born.

**Fix the harness when the harness is wrong**, not when *he* is:

| fix it | leave it |
| --- | --- |
| A self-contradicting message (*"#1 isn't in view — in view now: #1"*) | A made-up argument syntax |
| Two tools taking different syntaxes for the same concept | A misspelled item name that the resolver already reports |
| A tool addressing something the observation never renders | A call that was simply wrong |
| A message that states a falsehood | A call that was wrong twice |

## Applying it to observations

Same rule, and it is where the worst leaks hide, because an observation field
feels passive. Ask whether a **player standing there** would have that
information:

- Sees, unoccluded, within range → fine.
- Remembers having seen → fine (`known_places`).
- Is inside solid rock / behind him with no way to look → **not fine**.

Of the two leaks this section used to name, both are now closed:

- `underfoot`'s buried composition is **gone with its channel** — `ping`'s rays
  stop at the first surface. "What is under this dirt" is unanswerable until he
  digs, structurally.
- The omnidirectional-entity leak is **closed by construction** (2026-08-09,
  the sight cut promoted to the implementation): the observation renders
  nothing seen at all — no blocks, no creatures, no players. Entities reach
  him passively only as **hearing** (`sounds`: kind, direction, loudness band,
  earshot-bounded — the game gives players mob audio) and the vanilla locator
  bar (`player_locator`: name and direction). The old sight cone survives only
  as the reflex layer's aggro gate, never as an observation channel.

`ping` remains the pattern to copy when adding any observation channel — rays
that stop at the first surface, so what is hidden stays hidden.

## Every surface change ships with its interaction eval (MANDATORY, 2026-08-07)

This skill governs what the harness says. Whether Emil *reads* it right is
measured, never assumed — that is the other half of the same contract, and
it has its own tooling (eval/INTERACTION_EVAL_PLAN.md). History says the
halves fail independently: a perfectly honest `unreachable` was answered by
a verbatim retry 40% of the time, and 39 identical hits once queued against
one honest ack. A surface change that "reads better" to you and worse to
him is a regression this file cannot see.

So any change to a harness→Emil surface — a result string or field, an obs
field, the ack shape, a refusal/breaker message, `[meanwhile]` injections —
is not done until:

1. **`eval/interaction_scorecard.py` ran on a real batch before and after**
   (latest live episodes or the stage batch that motivated the change), and
   the diff of the touched touchpoint's numbers is stated in the commit or
   review note. No GPU needed; there is no excuse to skip it.
2. **Probe cases cover the changed surface** — `eval/mine_probes.py`
   re-mined so cases carry the new shape; a genuinely NEW channel ships
   with its miner or predicate in the same commit, or it is born
   unmeasurable and stays that way.

The scorecard is also the arbiter for this skill's own disputes: when
someone claims a message "confuses him", the adaptation table for that
cause class is the evidence — not an anecdote from one transcript.

## When you catch yourself

The tell is a sentence with an imperative verb in a result string: *first*,
*then*, *try*, *use X*, *equip*, *goto*, *craft Y*. Delete the sentence. Keep the
fact. If deleting it leaves the result empty, the result was advice.
