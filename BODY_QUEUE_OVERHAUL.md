# Body queue overhaul — queued actions as background shells

Status: **design only**, written 2026-07-26; B0–B5 unshipped. Sibling to
`CONTROLS_OVERHAUL.md` and layered **on top of** it: the control surface
(`hit`/`use`/`equip`/`drop`/`transfer` + the body macros) is what gets queued,
and `controls::Outcome` is what carries the acks and completions described
here. Read that doc first.

> **Correction pass, 2026-07-27 (HARNESS_FIXPLAN.md lane D, task D3).** The
> example payloads in §4 were written pre-fixplan and carried three things the
> merged code (gate f2e0da7) forbids, fixed in place below:
>
> - **Advice in a result.** The failure-completion example ended with
>   `hint: "…approach from another side"`. The `hint` channel is retired
>   (D-hint): the field no longer exists on any outcome, and pathfinding
>   advice is exactly the string class the fixplan stripped (C-O2). No
>   B-phase may ship an example, let alone a payload, with advice in it.
> - **A stale call shape.** `hit` carries **no intent** (see the correction at
>   the top of `CONTROLS_OVERHAUL.md`); the examples said
>   `hit {intent:"mine"}`. Also `got` is an integer fact, not a map.
> - **`cause` by vibes.** `cause` values here now anchor to the shipped
>   closed enum `controls::Cause` (14 variants — `CONTROLS_OVERHAUL.md` §7),
>   which queued completions share with awaited results (C6). The values used
>   below (`unreachable`, `interrupted`, `bad_call`) are all real variants.

The one-sentence version: **a queued body action should behave like a
background shell in a Claude Code session — you get a handle, not a result; the
chain runs `&&`-style and stops at the first failure; and you hear from it when
it fails or when the whole chain is done, not on every step.**

---

## 1. Why

### (a) The queue is chatty on success, so a plan costs a turn per step

`Shared::send` (types.rs:1077) sets `event_pending` and rings the wake channel
for **every** event, and the activity pump posts `GameEvent::BodyDone` on every
queued completion (activity.rs:288). So a four-step plan buys four inference
turns, three of whose entire content is *"carry on"*. At ~20 s of inference per
act turn that is the dominant cost of having a plan at all — and the model pays
it precisely when it is doing the right thing.

Compare the session you are reading this in: a background `Bash` re-invokes the
agent **when it exits**, not every time it prints a line.

### (b) A queued step cannot be named, so it cannot be talked about

`QueuedBody` (types.rs:626) carries `kind`, `tool`, `label`, `turn_seq`. There
is no id. The consequences are all workarounds:

- "don't re-issue the walk" is enforced by prose plus a same-destination
  distance guard (skills.rs:1405-1423) instead of by Emil referring to the walk.
- the dedupe acks (`Ack::AlreadyRunning`, `Ack::AlreadyQueued`,
  activity.rs:4276) match on *tool name + rendered label strings*.
- "issuing new movement replaces the remaining plan" (the supersede rule,
  activity.rs:4272) is `kill` by side effect — there is nothing to kill *by*.
- a failure reports "*plan abandoned, 3 queued action(s) dropped*"
  (activity.rs:281) — a count, because the dropped steps have no names.

Emil already has a referencing convention for percepts (`#3`, from
`OBSERVATION_OVERHAUL.md` §5). Body steps have none.

### (c) The `&&` rule is already right — and already stated twice

Two independent places implement stop-at-first-failure:

- **lc-agent's round abort** (2026-07-26): a response's tool calls are one plan;
  the first failure cancels the rest with "*not executed*".
- **the queue flush** (activity.rs:270-288): a queued step's failure clears the
  remaining queue.

Same rule, two timescales, two different vocabularies and no shared handle
namespace. Unifying the wording is most of the comprehension win the shell
analogy buys, and it costs nothing to state.

### (d) A queued dependency is inexpressible, so the prompt forbids it

`prompt.rs:18` has to say, in English: *"never craft, place, smelt or equip what
a queued action is supposed to fetch — end the turn and act on the outcome when
you wake."* That is a real constraint being taught as a prohibition because
there is no verb for *"wait for that step, then continue"*. In this session that
verb is `Monitor`/`BashOutput`; Emil has `wait{seconds}`, which is tied to
nothing (skills.rs:1509-1521).

---

## 2. Principles

Inherited and still binding: *body owns mechanism, brain owns intent*
(`CONTROLS_OVERHAUL.md` §2.4) and *one source of truth*.

Added here:

1. **A handle is not a result.** An ack says work was accepted and names it. It
   must be impossible to read as "it happened".
2. **Quiet on success, loud on failure.** A wake is an interruption of the
   model's attention and costs a turn; spend it on news, not on confirmation.
3. **One chain rule, one vocabulary.** Round abort and queue flush say the same
   thing about the same kind of mistake, in the same words, naming the same kind
   of handle.
4. **Foreground vs background is a fact about distance, not a flag.** Whether a
   control blocks or queues is mechanism — the body decides from reach, and the
   *shape of the ack* tells Emil which happened. No `background: true` argument.
5. **Nothing waits forever.** Every join is bounded and returns a real verdict.

---

## 3. The mapping

| this session | Emil |
| --- | --- |
| foreground `Bash` — result inline | awaited controls: `use`, `equip`, `drop`, `transfer`, `craft`, `smelt`, and `hit` on a target already in reach |
| `Bash(run_in_background: true)` | queued body work: `goto`, `follow`, `hunt`, and `hit` on a *block* that needs walking (an entity beyond ~6 m is refused `out_of_reach` — D-hitent) |
| shell id `bash_1` | step handle `b7` |
| harness re-invokes you when it exits | `BodyDone` wake — **on failure, or when the queue drains** |
| `BashOutput(bash_id)` | the `body` observation layer — free, every turn, no tool call |
| `Monitor` / wait-for-condition | `wait {for:"b7", seconds:N}` |
| `KillShell(shell_id)` | `cancel {id:"b7"}` |
| `cmd_a && cmd_b && cmd_c` | the queue: first failure cancels the rest |

Two entries deserve their reasoning spelled out.

**Emil needs no `BashOutput`.** A shell streams; a body step produces one final
outcome. And the observation already renders `body.doing` and `body.queued`
every turn (observe.rs:365-381). So the poll is *passive* — it costs no tool
call and no turn, which is strictly better than the thing it imitates. `check`
was considered and rejected on those grounds; what the body layer is missing is
only the **`done`** half (§4).

**Foreground/background is not Emil's choice.** In this session the model passes
`run_in_background`. For Emil that would be exposing mechanism, so the body
decides: target within `REACH_DIST` ⇒ run it awaited and return the real result;
otherwise queue it and return a handle. Emil can predict which, because
`objects`/`focus` carry the distance — and the ack shape is unambiguous either
way.

---

## 4. Target shape

### The ack (a handle, never a result)

```jsonc
// hit {target:"#3"} — 21 m away, so it queues
{"ok": true, "queued": "b7", "position": 2, "after": ["b6"]}

// hit {target:"#3"} — 2 m away, so it runs now
{"ok": true, "block": "Stone", "broke": [[30,68,0]], "got": 1}

// the dedupe acks, by handle instead of by label string
// (same fact keys the shipped label-based ack already uses — C11)
{"ok": true, "already_running": "b7", "seconds_in": 12}
```

`position: 0` means "starting now". The `after` list is what makes the chain
visible at the moment it is created rather than only when it breaks.

### The completion (loud only when it matters)

```jsonc
// a step failed: the wake fires, and it names what it killed
{"ok": false, "id": "b7", "tool": "hit", "target": [30,68,0],
 "cause": "unreachable", "cancelled": ["b8", "b9"]}

// the chain drained: one wake for the whole plan
{"ok": true, "id": "b9", "tool": "goto", "finished": ["b7","b8","b9"]}
```

The failure carries the facts — which step, what it was acting on, the cause,
what it killed — and stops. (The first draft appended
`hint:"…approach from another side"`; see the correction block at the top.
If deleting the advice had left the result empty, the result was advice.)

`cause` is `controls::Cause` — the same closed enum the synchronous controls
already use, so the bench scores queued and awaited failures the same way.

### The observation's `body` layer

```jsonc
"body": {
  "doing":  "b7 mining #3 (12s in)",
  "queued": ["b8 walking to (120,64,-30)", "b9 mining #5"],
  "done":   ["b6 arrived at (117,64,-28)"]     // quiet successes, drained once
}
```

`done` is the only new field. It is what "quiet" means: the success is still
*reported*, it just does not buy a turn of its own.

### The two new verbs

| tool | args | semantics |
| --- | --- | --- |
| `wait` | `for?`, `seconds?` | with `for`: block until that handle finishes, is cancelled, or `seconds` elapses. Without `for`: today's plain sleep. |
| `cancel` | `id` | drop a queued step, or stop the running one. Also accepts `"all"`. |

`wait {for}` returns the step's real outcome, so
`hit → wait{for} → craft` becomes a legal single-response chain — which is
exactly the dependency `prompt.rs:18` currently has to forbid.

---

## 5. Implementation

Deliberately small. There is no new state machine and no new channel; the
lifecycle work is three fields and one policy branch.

### Handles

- `Shared::body_seq: Arc<AtomicU32>` + `next_body_id()`; render as `b{n}`.
  Session-scoped, not turn-scoped, so a handle is never ambiguous.
- `QueuedBody { id, .. }` (types.rs:626).
- `ActivityRun::from_queue: Option<(&'static str, u64)>` → `(tool, seq, id)`
  (types.rs:619).
- `GameEvent::BodyDone { tool, msg, is_error }` →
  `{ id, tool, outcome: String, is_error, cancelled: Vec<String> }`
  (types.rs:36), where `outcome` is rendered `controls::Outcome` JSON.
- `Ack` (activity.rs:4276) carries the id; `enqueue_body` (skills.rs:877)
  renders the JSON acks above.

### The wake policy — the one behavioral change

`Shared::send` (types.rs:1077) gains a sibling:

```rust
/// Buffer an event WITHOUT waking the brain: it rides the next turn that
/// happens for another reason, or the next mid-turn injection. The wake is
/// what costs a turn of inference; a step that did what it was told is not
/// worth one.
pub fn post_quiet(&self, ev: GameEvent) {
    if self.tx.lock().is_some() {
        self.event_buf.lock().push(ev);   // no event_pending, no tx.send
    }
}
```

Then at the single site that already computes `dropped` (activity.rs:270-288):

- success **and** the queue is non-empty → `post_quiet` (this is the `&&` chain
  continuing);
- success **and** the queue is empty → `send` (the chain drained: that is the
  join point, and it is news);
- failure → `send`, always, with the drained ids as `cancelled`.

Reusing the existing buffer is the whole trick: `drain_events`,
`log_life_events`, `summarize_events`, the `Rank` ordering and the
**exactly-once** invariant (mid-turn injection *or* next observation, never
both — brain.rs:71-91) all keep working untouched. A quiet event is an ordinary
event that simply did not ring the bell.

### The join

`Wait` (skills.rs:1497) gains `for`. It polls the queue and the activity slot
for the handle rather than watching `event_pending`, and returns:

- the step's outcome once it completes;
- `{"ok":false,"cause":"interrupted","cancelled_by":"b6"}` if an earlier
  failure cancelled it — **it must never hang on a handle the flush already
  killed**;
- `{"ok":true,"still_running":"b7","waited_s":20}` at the `seconds` bound;
- `{"ok":false,"cause":"bad_call"}` for a handle that never existed.

It cuts short on **loud** events only, which the `send`/`post_quiet` split gives
for free: a creeper or a directed chat line interrupts the wait, a sibling step
finishing does not.

### Cancel

`cancel {id}` removes a queued entry, or — for the running one — sets the same
path the supersede rule uses today (activity.rs:4238-4257). Once `cancel` exists,
the implicit supersede-on-new-movement becomes a *bug surface* rather than a
feature (§7).

---

## 6. Phases

Numbered `B*` so they never read as `CONTROLS_OVERHAUL.md`'s `P*`. B0 is
independent; B1 wants P3's JSON results underneath it, since the ack, the
completion and the awaited result should land in one shape.

### B0 — handles *(no behavior change)*

Ids on `QueuedBody`/`from_queue`/`BodyDone`, rendered in `body.doing`/`queued`
and returned in every ack. Dedupe acks answer by handle.

*Done when:* an ack's id appears in the next observation's body layer and again
in that step's eventual completion — one id, three places, checked by a test
that walks a two-step plan.

### B1 — quiet success, loud failure

`post_quiet` plus the three-way policy branch. `body.done` in the observation.

*Done when:* a 3-step queued plan produces **one** wake instead of three, shown
by turn count in a bench trace at fixed seed; and every quiet completion still
appears exactly once in the following observation.

### B2 — cancelled handles in the failure path

Replace the dropped-count with the id list; align the wording with lc-agent's
`cancelled_result()` so both timescales say the same thing.

*Note (2026-07-27):* the wording to match is now pinned — lc-agent's shipped
`cancelled_result` reads *"not executed — '{failed_tool}' failed earlier in
this same response, so every call after it was cancelled: they assumed a state
that never happened."* The queue's completion must say the same thing at its
timescale (a queued step's premise died, not a call's), and the current
prose-suffix *"— plan abandoned, N queued action(s) dropped"* (merged as
`note` since C1, never glued after the brace) is what this phase replaces
with the id list.

*Done when:* a mid-chain failure's episode row carries the cancelled ids, and
`eval/bench_score.py` can exclude them from error counts the way it already
excludes `cancelled:true` rows.

### B3 — `wait {for, seconds}`

The join, with the cancelled-handle and timeout verdicts above.

*Done when:* `hit → wait{for} → craft` succeeds as a single response, the
prohibition in `prompt.rs:18` is replaced by the verb, and a wait on a
flush-killed handle returns immediately.

### B4 — `cancel {id}`, and retiring implicit supersede

*Done when:* re-issuing movement no longer silently clears the queue; changing
the plan requires `cancel`, and the re-plan rule's comment
(activity.rs:4272-4276) is deleted rather than reworded.

### B5 — prompt, episodes, bench

One paragraph teaching the chain rule at both timescales; `queue_model` in the
episode header; bench accounting for wakes-per-plan.

*Done when:* the measured wakes-per-plan and the turn-latency delta are recorded
here.

---

## 7. Risks and open questions

- **Silent slow failure.** A plan failing *without erroring* — pathfinding 60 s
  in the wrong direction — now runs longer before Emil hears anything. The
  per-action wall-clock caps (`cap_ms`, `goto_timeout_s`) and the reflexes stop
  being belt-and-braces and become the only backstop. They exist and are
  bounded, but B1 should not ship without re-reading them as load-bearing.
- **Lost outcomes.** If successes do not wake, a quiet completion must survive
  until some turn consumes it. Reusing `event_buf` + `drain_events` is what
  makes this safe; a separate `body_log` with its own lifecycle would have
  re-opened the exactly-once question, which is why §5 does not add one.
- **`wait {for}` spends the reaction window.** Up to `seconds` of not answering
  a player. Bounded + loud-event cutoff is the mitigation; survival is already
  the tick thread's job, not the turn's. Whether the default bound should be
  ~15 s or ~30 s is unresolved and wants a live trace.
- **Fewer turns is also fewer chances to clobber.** `current_turn_seq()` advances
  per brain turn, and the supersede flush keyed on it caused the 143-`hit`-calls/
  zero-blocks-mined live bug (2026-07-22). Quiet successes mean fewer turns,
  which *reduces* that pressure — a bonus, but it also means B4 is less urgent
  than it looks, and the two should be measured separately.
- **The dataset shape changes.** Acks that were followed by a wake now are not,
  so the turn-to-turn structure of episodes differs. This is an era boundary in
  the same sense as `tool_surface`: stamp `queue_model` in the episode header and
  filter on it in `build_dataset.py`.
- ~~**Open: does `hit` on an entity ever queue?**~~ **Resolved 2026-07-27 by
  the fixplan (D-hitent/C8), in exactly the direction this bullet guessed:**
  a swing at an entity beyond `HIT_ENTITY_BOUND` (arm's reach + 2 m) is
  refused with `cause:"out_of_reach"` — never a queued walk-and-swing — and
  within the bound `hit` lands exactly its `count` swings. `hunt` stays the
  pursuit loop. Only block targets queue a walk for `hit`.
- **Open: is `position`/`after` worth its tokens?** It makes the chain visible
  at creation, which is where the `&&` rule becomes intuitive. But it is two
  extra fields on every ack, and `body.queued` already shows the order next
  turn. Decide with B5's token measurement.
