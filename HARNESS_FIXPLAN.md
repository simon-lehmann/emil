# Harness fix plan — 2026-07-26 brutal review, all findings

Status: **Stages 0–2 EXECUTED and merged on master** (integration gate green
at f2e0da7; see "Execution status" below). Written 2026-07-26 from the
four-lane review (agent loop, observation surface, tool/skills layer,
training/eval pipeline); findings archived pre-fix at
`data/review/brutal-2026-07-26/`. Sibling to `CONTROLS_OVERHAUL.md` /
`OBSERVATION_OVERHAUL.md` / `BODY_QUEUE_OVERHAUL.md`; supersedes none of
them, but Lane D corrects the claims in all three.

The one-sentence version: **enforce every invariant at the layer where it
binds — loss/tokens for training, history bytes for recorded=served, one
constructor for causes, one visibility pass for perception — and batch every
model-visible change into a single era cut instead of dribbling them.**

Three review theses this plan is organized around:

1. **The recorded episode is not the served distribution** (six independent
   mechanisms in lc-agent/brain).
2. **The loss is not computed on what the builder curated** (sft_lora trains
   full-sequence, masks `<|im_end|>`, truncates labels, omits the tools block;
   the builder's tool table is an era behind the bot).
3. **The harness is still the oracle** (progression ladder, night/death
   tutorials, brain coaching, circuit-breaker advice, tier hints, five strings
   naming deleted tools — all riding into SFT every turn).

---

## Execution status — 2026-07-27

| stage | status | refs |
| --- | --- | --- |
| Stage 0 (interfaces + tools dump) | **done** | 326b2a7 (`docs/INTERFACES.md` contracts), 26f2ead (types.rs hooks), merged at 8eae2e7; T0 dump `data/mc/tools_controls1.json`, regenerated for the lane-C surface at a669b1e |
| Stage 1 (five worktree lanes) | **done** | per-lane V1 gates green before merge |
| Stage 2 (serial merges) | **done** | A 46b6718 → C d8cba55 → P 2fb7fc6 → T 1f6f444 → E d67c0ef, integration-only fixes between (e.g. 1ff467f, a535db5); **gate green at f2e0da7** |
| Stage 3 (docs + GPU-free bench) | in progress | Lane D: D1–D3 + this status landed 2026-07-27; D4–D8 pending |
| Stage 4 (V5 re-review → V6 era cut) | open | |

**Correction found during execution — the surface is 17 tools, not 16.**
T0's "all 16 tools" repeated `CONTROLS_OVERHAUL.md` §4's stale count:
`skills::all` has registered **17** since the controls cut (the doc's table
omitted `ping`; `plan_step_done` rounds out the no-effect group). The dump is
the authority — `data/mc/tools_controls1.json` carries 17 entries — and
CONTROLS_OVERHAUL §4 is corrected. Read every "16" below as 17.

Also landed as specified in §0: bench `suite_version` = **3**
(`eval/bench_scenarios.json`; v2 scores void, `bench_trend.py` refuses
cross-version trends), and D-hint executed to the letter — the `hint` field
no longer exists on any outcome (pinned by a source-grep test in
`controls.rs`).

**Still open — manual, GPU, or live-session items:**

- **V6, the era cut** — the live restart is Simon's call. Until it,
  `run/live.sh` keeps serving the pre-fixplan surface and no episode carries
  the new stamps; the merged code on master is not yet what Emil plays on.
- **T16 re-train smoke** — needs the GPU free (serving container down) for a
  short LoRA run on the rebuilt controls-1 set.
- **Real-tokenizer masking check** —
  `train/tests/test_real_tokenizer_masking.py` skips cleanly on the host (no
  transformers); it must be run once inside the emil-train container to pin
  the prompt-prefix assumption on the real Nemotron chat template.
- **A16 live smoke** — D-text shipped (rounds speak their text via
  `speak_round_text`), but "mid-round text reaches game chat; recorded ==
  spoken" needs a live session to confirm.
- **lc-rag `EMIL_DIARY_LIVE_WINDOW`** — still read via `std::env::var` in
  `crates/lc-rag/src/diary.rs`; A12's env-var consolidation swept `bot/`
  only. Move it into `Config` (or exempt it with a dated note) before the
  A12 grep gate is called fully honest.
- **P15 cone scope (residue round 1, 2026-07-27)** — the sight cone gates
  `hostile_mobs` ONLY; players, animals, dropped items, villagers and
  vehicles still render omnidirectionally. The docs (visibility.rs, the
  harness-not-oracle skill) are scoped honestly and pinned by
  `observe::tests::sight_cone_scope_matches_what_the_docs_claim`; extending
  the cone to the other entity channels needs the per-channel audio design
  D-cone specified for hostiles alone — deliberately NOT done piecemeal.

---

## 0. Ground rules for the whole plan

- **One era cut.** Every model-visible change (observation strings, result
  shapes, prompt text, tool schema wording) lands in ONE deploy. Until that
  deploy, live keeps running the current surface; after it, episode headers
  stamp the new era. No intermediate states reach the model —
  `harness-not-oracle`: a moving target poisons the data.
- **Era stamps.** Episode header gains `harness_rev` (git describe),
  `result_shape: "json-2"`, `prompt_rev`, and the FULL serialized `Config`
  (closing the EMIL_TURN_FUSE / EMIL_CRAFT_CHAIN provenance hole). Bench
  `suite_version` → **3**; v2 scores are void across the cut.
- **Lane = file ownership.** A workflow agent owns its lane's files
  exclusively. Shared files are assigned to exactly one lane (see §8 conflict
  matrix). Lanes run in worktrees; merges happen at stage gates only.
- **Every task ships its test.** A fix without a regression test pinned to the
  finding is not done. Test names must not overclaim (two current tests are
  named for behavior they don't test — that pattern is itself a finding).
- **No parser widening, no new advice.** Fix strings by deleting the lesson and
  keeping the fact. If deleting leaves the result empty, the result was advice.

### Decisions taken (defaults — veto before Stage 1 starts)

| # | decision | default |
| --- | --- | --- |
| D-hint | Retire `hint` as an advice channel entirely. Facts move to named fields; `note` stays for plain factual sentences. Derived advice is still advice. | retire |
| D-nudge | The empty-retry nudge becomes a real, recorded user message (recorded=served by construction) instead of a phantom on a cloned history. Reworded to a fact ("the last response contained no tool call and no text"). | record it |
| D-text | Intermediate-round assistant text is spoken (chat) at the end of its round, so recorded speech = actual speech. | speak it |
| D-recall | Retrieval blocks stay IN the rebuilt SFT example verbatim (recorded=served); completion masking keeps them out of the loss. episode.rs's "excluded from SFT" comment is retired. | include+mask |
| D-qa | Knowledge-QA rows leave the SFT mix (they are RAG-first corpus anyway); channel shape was wrong. | cut from SFT |
| D-followup | Synthesized scenario follow-up observations are dropped (they fabricate state). Scenarios become single-target-turn examples. | drop |
| D-trade | Villagers/vehicles become addressable now; trade-fill/dismount machinery stays but specs stop advertising what isn't wired end-to-end until it is. | resolve now, de-advertise rest |
| D-cone | The omnidirectional mob gate is replaced by a sight cone + `sounds` entries for audible-but-unseen hostiles (footsteps ≤ ~8 m). Model-visible → era cut. | ship in era cut |
| D-hitent | `hit` on an entity honors `count`, approaches only within a short bound, and refuses beyond reach with `cause:"out_of_reach"` (no pointer to `hunt` — he knows his tools). `hunt` stays pursuit-until-dead. | bound it |

---

## 1. LANE T — training pipeline (`train/*`, no era impact, START FIRST)

Nothing else matters until the loss layer is honest. Pure Python, fully
parallel with the Rust lanes.

### Stage T-0 (blocking prerequisite for T4/T5)

| id | task | done when |
| --- | --- | --- |
| T0 | **Bot exports the live tool surface.** A cargo test (`skills::dump_tool_schemas`) writes `data/mc/tools_controls1.json` — name, description, JSON schema for all 17 tools *(corrected from "16" — see Execution status)*, exactly what lc-provider puts in `body["tools"]`. Single source of truth for builder AND trainer. | Byte-identical to a captured live request's `tools` array; regenerating is deterministic. |

### Stage T-1 (parallel tasks)

| id | finding | task | done when |
| --- | --- | --- | --- |
| T1 | no loss masking; empty-think targets at token level; eval_loss on obs JSON | **Completion-only masking via a custom collator.** Builder guarantees every example ends with the target assistant message; multi-turn rows are split into one example per target turn (context = everything before). Trainer computes `prompt_len` by rendering `messages[:-1]` + generation prompt, labels `-100` for `[0..prompt_len)`, loss on the completion **including its `<|im_end|>`**. Historical collapsed `<think></think>` (template `truncate_history_thinking`) is thereby context, never target — matching serve. | A unit test renders a 3-turn example and asserts: zero label tokens in system/obs/results/recall; `<|im_end|>` of the target labeled; target think region labeled; a scenario-with-followup fixture produces N single-target examples with no `<think></think>` target. |
| T2 | pad=eos masks every `<|im_end|>` | **Pad by attention mask, not token id.** Padding positions get label −100 positionally; no `labels[labels==pad_id]` anywhere. Keep tokenizer pad token distinct or irrelevant. | Test: a batch with real `<|im_end|>` mid-sequence keeps those labels. |
| T3 | 15% of rows silently right-truncated through the label region | **Truncation policy.** Measure rendered token length per example; overlong rows are LEFT-compacted (drop oldest context messages, keep system + target — mirrors the live window backstop) or dropped if the target alone exceeds the cap. Counts reported in MANIFEST; zero silent truncation (`truncation=False`, assert max length). | MANIFEST reports `compacted`/`dropped` counts; assertion fires on any over-length batch; the 103k-char row either compacts cleanly or is excluded with a logged id. |
| T4 | training render omits serve-time tools block | **`apply_chat_template(..., tools=json.load(tools_controls1.json))`** in trainer AND in any render-verification path. | `train/verify_render.py` (see V2) shows byte-identical prompts vs a captured serve request. |
| T5 | TOOL_SCHEMAS an era behind; scenarios/QA unstamped; default surface silently discards live episodes | **Generate the builder's tool table from `tools_controls1.json`** (delete the hand-written dict). Default `TOOL_SURFACE=controls-1`. Every synthetic source (scenarios, converted corpora) carries an explicit `tool_surface` stamp; unstamped = rejected, not defaulted. Legacy episodes remain buildable with `TOOL_SURFACE=legacy` for archaeology only. | A controls-1 build ingests a current live episode end-to-end; a legacy scenario is rejected from a controls-1 build with a counted reason; lockstep test asserts table == dump. |
| T6 | `cancelled:true` never read; `_merge_runs` fabricates a re-emit shape | **Reconstruct cancelled rounds faithfully**: one assistant message with all its calls, cancelled results rendered as the model saw them, never split/merged into fresh assistant messages. `_merge_runs` becomes structural (consumes the episode's round boundaries — see A10's round markers) instead of substring-dependence heuristics. | Fixture episode with a mid-chain abort rebuilds to exactly one assistant message + N results (cancelled ones intact); the `"100" in "1000"` false-positive test passes because the heuristic is gone. |
| T7 | synthesize_thinks not action-blind; errored-primary accepted; vacuous causal gate | `render_obs` for the generator strips `plan`, `[next]`, `progression`, `craftable_now`. Turns whose primary call errored are excluded (filter on `primary_error`). `actions_agree` compares tool name + normalized args (target refs, coords, counts), not substring. `_CAUSAL_RE` drops `to|so|for|have|no` — a think passes the gate only on a real causal connective. | Blind-check test: an obs containing "PLAN: 1. craft planks [next]" renders without it; an agreement fixture where names match but coords differ is rejected. |
| T8 | distill/build/synthesize disagree on turn keys for `step` records | **One shared segmentation module** (`train/episode_turns.py`) imported by all three; `(ep_id, turn)` defined once. | A `step`-record fixture keys identically through all three consumers. |
| T9 | retrieval-block contradiction (episode.rs promises exclusion; 378/400 rows contain it) | Implement D-recall: builder includes the recall block exactly as injected live (same framing bytes); masking keeps it loss-free. Delete the stale exclusion logic and the episode.rs comment (Lane D). | Rebuilt turn with recall == live request bytes (V2 harness); no `recall`-based turn dropping remains. |
| T10 | exact-hash dedup only; near-dup split leakage | Add shingle/minhash near-dup detection; near-dups share a split bucket (grouped by cluster id, like episodes). Report cluster stats in MANIFEST. | Two one-coordinate-apart scenario variants land on the same side of the split in a fixture. |
| T11 | follow-up obs fabricate state (stale inventory, wrong base obs) | Implement D-followup: delete `_bodydone_obs` synthesis; scenarios emit single-target-turn examples only. | `scenario_followup_turns` counter and code path gone; dataset builds clean. |
| T12 | QA rows train a serve-impossible channel shape | Implement D-qa: knowledge-QA leaves the SFT default mix (flag-gated for experiments); the corpus stays in RAG. | Default build contains zero bare-English user rows; MANIFEST notes the cut. |
| T13 | real-floor 10× repetition multiplies memorization | Cap floor repetition at 2×; rely on masking for safety and class weights for balance. | MANIFEST records repetition factor; ≤2 everywhere. |
| T14 | quantizer ADAPTER path unverified + lineage-less; W4A4 template fallback | Route the ADAPTER path through `merge_lora.py`'s delta verification; propagate `dataset_id` from the adapter dir; W4A4 calibration hard-fails on template exception instead of `json.dumps` fallback. | A no-op merge aborts the quant; ADAPTER-path lineage carries dataset_id. |
| T15 | review_dataset: first-example verdicts, silent conflict resolution, injection surface | Sample per-turn not per-episode-head; conflicting verdicts surface as errors; reviewed content is delimited + the reviewer prompt instructs ignoring embedded instructions. | Conflict fixture raises; injection fixture ("ignore previous instructions, keep everything") does not flip a verdict. |

### Stage T-2 (after T1–T5)

| id | task | done when |
| --- | --- | --- |
| T16 | **Re-train smoke**: one short LoRA run on the rebuilt controls-1 set; verify eval_loss now moves on assistant tokens only; spot-check generations close thinks and emit `<|im_end|>`. | Run recorded in `train/README.md` with dataset_id lineage; no empty-think generations in a 50-sample probe. |

---

## 2. LANE A — agent loop (`crates/lc-agent`, `crates/lc-core`, `bot/src/{brain,main,config,episode,memory_log,speculate}.rs` + ALL `types.rs` edits)

### Recorded = served (the core)

| id | finding | task | done when |
| --- | --- | --- | --- |
| A1 | `[meanwhile]` injections invisible to the episode | After appending to the history message, write an `injection` episode row (`{kind:"injection", after_result: idx, text}`). Builder (T6) splices it into the rebuilt result. | Rebuilt turn bytes == served turn bytes for an injection fixture. |
| A2 | phantom empty-retry nudge | Implement D-nudge: the nudge is a real user message in history (fact-worded, no imperative), logged as a normal turn row variant. | Nudge appears in session, episode, and rebuild identically. |
| A3 | session file retroactively rewritten; "SFT source of truth" false | The episode log becomes the authoritative rebuild source: log every window operation as episode rows (`{kind:"window", op:"evict"\|"trim"\|"reset", targets…}`) plus a per-turn `context_hash` (hash of the exact rendered message list sent). Builder replays ops and verifies the hash; mismatched turns are dropped with a counted reason. `main.rs` comment corrected (Lane D). | For a live session, every turn's replayed context hash matches; an induced mismatch is dropped and counted. |
| A4 | stream error discards executed calls from history/session | On `stream_err` with executed dispatches: push the partial assistant message + real results into history BEFORE returning the error. | Test: mid-stream error after one executed call leaves history/world/episode consistent; next turn's context contains the action. |
| A5 | mid-turn hard reset erases executed rounds | `enforce_window` stage 5 preserves the newest user message AND everything after it (current turn's rounds). | Test: reset at round 3 keeps rounds 1–2. |
| A6 | `end_turn` fires even when cancelled | Terminal check consumes only `Dispatch::Ran` calls. | Test: `[craft(fails), end_turn]` yields a next round; episode shows cancelled end_turn + subsequent round. |
| A10 | truncated calls recorded as `{}` | Episode row keeps the raw partial JSON (`{kind:"event", event:"truncated_call", raw}`); history keeps `{}` for API validity; builder may drop the pair. | Fixture round-trips. |

### Loop correctness

| id | finding | task | done when |
| --- | --- | --- | --- |
| A7 | outage stacks ≤10 stale user observations | Build the request without pre-pushing the user message; push only on successful send — each retry rebuilds a FRESH observation replacing the pending one. | Test: 3 consecutive transport failures leave exactly one (fresh) user message. |
| A8 | fuse and escalation streak keys diverge | One shared normalizer (digit-strip) in types.rs used by the fuse, `note_tool_result`, and escalation. | Test: "no OakLog within 7m/12m" x3 fires the escalation before the fuse ends the turn. |
| A9 | `event_pending` clear/set race; `wait` depends on it | Flag becomes an epoch counter bumped under the buffer lock; `drain_events` snapshots the epoch; brain's unconditional clear deleted; `wait` cuts on epoch change. | Loom-style or interleaved test: a send between drain and clear still wakes `wait`. |
| A11 | `RECALL_BUDGET` const beats the env knob | Plumb `memory_recall_budget` from `Config` into the agent; delete the const. | Env knob observably changes recall size in a test. |
| A12 | knobs bypass Config + silent parse fallback + missing provenance | `EMIL_TURN_FUSE`, `EMIL_CRAFT_CHAIN` move into `Config`; every `parse().unwrap_or` logs a WARN naming the var and both values; episode header serializes the whole `Config`. | grep: zero `std::env::var` outside config.rs; malformed `LLM_CONTEXT_WINDOW` produces a WARN line; header contains all knobs. |
| A13 | round-1 window stop mislabeled "after max_rounds" | Distinct stop reason string + episode event. | Fixture asserts the label. |
| A14 | SIGTERM races in-flight episode writes | Handler flushes/locks the episode file before `exit(143)`. | Kill test leaves a valid last JSONL line. |
| A16 | intermediate-round text recorded but never spoken | Implement D-text: each round's text is chatted when the round completes. | Live smoke: mid-round text reaches game chat; recorded == spoken. |
| A17 | harness writes first-person diary advice on reset | Delete the diary write; keep the `event` row only. Diary is Emil's, full stop. | grep: no `diary` writes outside the `remember` tool. |
| A18 | `parse_death` misses common causes | Extend the phrase list from the vanilla death-message translation keys (dump-derived if available, else complete the list with a source comment). | Table test over the vanilla message set. |
| A19 | speculate: apostrophes parse as quotes; `_ => true` matches | Quote scanner requires matching quote chars not preceded by alphanumerics; nameless-call match requires arg overlap. | "I'll craft a Stick. Let's go" produces no quoted-span candidate. |
| A20 | latent coding-agent strings (read-budget note, DENY_MSG) + dead lc-core residue | Delete `SubagentSpec`/`SubagentRunner`/`ToolPreset`/`CcrStore`/spill code and both strings; fix `token_estimate` unit mix (chars vs bytes); hoist `over()`'s context assembly out of the eviction loop. | lc-core compiles minus the residue; estimator unit test; eviction is O(n). |

### Oracle strip owned by this lane (era cut)

| id | finding | task |
| --- | --- | --- |
| A-O1 | brain.rs coaching (plan nudge, escalation, idle wake, disconnect, RESET_NOTE) | Rewrite as facts: `"safe moment — nothing urgent is happening"` (period, no instructions); escalation → `"the last N calls failed with the same premises; last error: X"`; idle wake → `"(idle wake)"`; disconnect → what was lost, not what to do; RESET_NOTE → `"your conversation history overflowed and was reset; older context is gone"`. |
| A-O2 | truncated-call result "resend the call…" | → `"the response ended mid-call; the call did not run"`. |
| A-O3 | circuit-breaker paragraphs (types.rs:1310, 1340) | → facts: call name, identical-failure count, last error verbatim. New `cause:"repeated_call"` (see C6) instead of `bad_call`. |

---

## 3. LANE C — controls/skills (`bot/src/{controls,activity,skills,recipes,reflexes,drops}.rs`)

### Structural honesty

| id | finding | task | done when |
| --- | --- | --- | --- |
| C1 | `with_note` nests JSON in JSON on the busiest paths | `Outcome` gains `note`/`repair` fields; the three concat sites (skills.rs:1267, :2079-2085, activity.rs:288-293) merge into the JSON before rendering. Extend the idempotence test to cover noted results and the plan-abandoned suffix. | A name-repaired craft failure renders as ONE flat JSON object with `cause` intact. |
| C2 | `hit`/`hunt` on animals never swings; "Cow escaped" lie | `HuntMob` resolves its target through one unified entity lookup (monsters + animals + players + villagers); "escaped" requires an actual pursuit that lost sight. | Cow fixture: swing lands, kill completes, result reports the kill. |
| C3 | negative/garbage `got` on underfoot/coordinate digs | Baseline the tally only once the kind is known; per-kind and whole-inventory counters never mix; clamp ≥ 0 with a debug assert. | Dig-down with a full inventory reports the true pickup count. |
| C4 | villagers/vehicles unaddressable; dead trade/dismount machinery; specs over-promise | Implement D-trade: `resolve_named_entity` covers `snap.villagers` + `snap.vehicles`; specs advertise only wired behavior; unreachable trade-fill/dismount code either gains its caller or moves behind a `#[cfg(test)]`/TODO with a dated note. | `use{intent:"focus",target:"Villager"}` opens the trade screen in a fixture; no spec sentence describes an unreachable path. |
| C5 | station bootstrap matches deleted prose | Retry keys on `cause == "missing_station"` structurally. | Missing-table craft auto-places the carried table again. |
| C6 | cause taxonomy mostly unwired; five phrasings per failure | **One error-constructor module**: every failure site builds `Outcome::fail(Cause, facts)`; free-prose failures are compile-time discouraged (constructor takes the enum). Wire `WrongToolTier`, `OutOfReach`, `ScreenClosed`, `Interrupted`; add `RepeatedCall`; one phrasing per cause across all tools; goto timeout → `cause:"timeout"`. Bench regex fallback shrinks per family (E-lane consumes). | grep test: every `Cause` variant constructed outside tests; a table test pins one phrasing per cause. |
| C7 | asserted successes (pillar, use_block, use_item, drop, hunt-got, interact speculation) | Postcondition reads where the client can see (pillar re-reads the block; use_block re-reads state where stateful); where it can't, report the click as a click: `verified:false` field, no speculation text. Hunt kill drops attributed via pickup events during the kill window or the `got` claim dropped. `drop` reports clicks as `dropped_clicks` unless entity-spawn is confirmed. | Each family's test asserts either a world read or an explicit `verified:false`; the "(unconfirmed); …may be fed/tamed" string is gone. |
| C8 | `hit`-on-entity is unbounded `hunt`; `count` dropped; specs lie | Implement D-hitent: honor `count` swings, approach bound ≈ reach + 2 m, beyond → `cause:"out_of_reach"`. Spec text matches code. | Fixture: `hit` at 15 m refuses; at 3 m lands exactly `count` swings. |
| C9 | LOS asymmetry: `hit` x-ray-mines coordinates `use` refuses | `hit` on coordinates requires the target visible from the dig position (reuse the VisiblePass predicate at Dig time); remembered-but-unseen coords fail with the same vocabulary `use` uses (one phrasing, per C6). | X-ray fixture: buried ore at remembered coords is refused for both verbs. |
| C10 | movement semantics per-verb chaos; `follow` is `goto` in a trenchcoat | One policy: in-reach executes awaited; beyond reach queues (ack shape says which). `follow` takes `target`, scales its timeout by distance, and dedupes like `goto`. | Semantics table test across hit/use/transfer/goto/follow. |
| C11 | queue ack asserts pre-fix restart behavior | Reword to the fact (“already running — N s in”). | String test. |
| C12 | 8 spellings for 2 intents | Schema enum accepts exactly `hand`/`focus` (grammar already constrains; parser aliases deleted). | Alias fixture fails with `bad_call`. |
| C13 | CRAFT_PROBE hand-writes 3 plank species | Derive the probe set from the recipe dump's plank family. | Jungle fixture lists JunglePlanks. |
| C14 | `count` means 5 things | Per-tool spec text states its unit and cap explicitly (facts about the call, not advice); caps rationalized where free. | Spec review checklist in PR. |
| C15 | `left_note` misses NBT-suffixed keys | Normalize inventory keys (strip annotations) before the count. | Damaged-pickaxe fixture counts correctly. |
| C16 | `goto` invents y=64 | Resolve surface height at (x,z) from the world, else refuse `bad_call`. | Fixture. |
| C17 | recipes `dedup` on unsorted vecs | Sort before dedup (or use a set). | Nested-tag fixture. |
| C18 | `smelt` grid-crafts; verbs cosmetically distinct | `smelt` accepts only smelting recipes (`cause:"bad_call"` otherwise); `craft` only grid recipes. | `smelt{item:"WoodenPickaxe"}` refuses. |
| C19 | reflex swing silent + wrenches aim | Defensive swing emits a `Reflex` event; suppressed (or activity paused) during Look/aim phases. | Aim-phase fixture: no crosshair wrench; event visible next turn. |
| C21 | ping cause bent; spec claims free | No-position ping → `cause:"interrupted"`/`"timeout"` as fits; spec drops "costs nothing" or the implementation stops pausing walks (prefer: don't pause the walk). | Walk continues through a ping in a fixture. |
| C22 (drops.rs, from P-lane review) | `tag`/`dynamic`/`loot_table` entries return `Some(&[])` → `got:0` forever | Resolve tag entries against the tag dump; unresolvable → `None` (inventory-delta fallback), never an empty allowlist. | Tag-droppng block reports real pickups. |

### Oracle strip owned by this lane (era cut)

| id | finding | task |
| --- | --- | --- |
| C-O1 | five result strings name deleted tools (activity.rs:496, 1117, 1158, 3007; skills.rs:1117) | Delete the lessons; keep the facts ("the target is N m underground", "that block is a container", cause fields). No current-tool substitution — naming the right tool is still telling. |
| C-O2 | goto water/underground/allow_break advice; eat/place/station tutorials; "try again" family; chat-guard "go act on your plan" | Same treatment: state what is true (`cause:"unreachable"`, `"blocked_by":"water"`) and stop. |
| C-O3 | smelt fuel list (hand-written, names a tag family as an item) | `cause:"no_fuel"` + `have:{...}` facts. Fuel knowledge is his. |
| C-O4 | tier hint ("Stone needs a wooden pickaxe or better…") — the skill's own ✗ example | Delete. `got:0` + `tool:"..."` already state the fact. `controls.rs:665`'s test updates to pin the absence. |
| C-O5 | `interact` speculation, `"is that actually a chest?"` prose question | Facts + cause only. |

---

## 4. LANE P — perception (`bot/src/{percept,visibility,ping,observe,block_tags}.rs`)

### Engineering

| id | finding | task | done when |
| --- | --- | --- | --- |
| P1 | notable budget starved by fluids (256 nearest) | Bulk fluids get their own candidate budget/summary channel; solids compete only with solids. | Pond+forest fixture: trees render. |
| P2 | object ids renumber under partial occlusion | Registry matches components by member-set overlap with last turn's members, not lowest-visible anchor. | Partial-occlusion fixture: `#3` survives hiding the trunk base. |
| P3 | bottom faces invisible | Mirror the grazing-face case for downward faces (eye below block). | Ceiling-ore fixture. |
| P4 | `block_sightings` never expire/disproven; test name lies | On a re-visit where the eye resolves the position and the block is gone → remove; render age ("seen ~20m ago") — a fact of memory. Rename/extend the test to actually disprove. | Chopped-birch fixture drops the sighting. |
| P5 | fingerprint has no kind; v2 habituates unrendered percepts | Fingerprint gains `kind`; under obs_v2 the dead block-ranking arm is skipped entirely (no scoring, no provenance rows for never-rendered percepts). | Kind-change fixture scores surprise; v2 provenance contains only rendered percepts. |
| P6 | `sounds` skips the kind when nearest instance is visible | Candidate = nearest UNSEEN instance of the kind. | Visible-pond/hidden-water fixture. |
| P7 | HashMap order in prompt-visible strings | Total ordering everywhere (distance, then pos tiebreak) for known_places, ping, any map-fed render. Determinism test: render the same world twice, assert byte-equality. | Test green 100 consecutive runs. |
| P8 | pos-None fallback emits v1 keys under v2 from a stale cache | v2 pos-None renders the v2 empty shape; stale-cache reuse gated out. | Respawn fixture. |
| P9 | `column()` probes through unloaded voxels | Unloaded occludes, consistently with the module rule. | Fixture. |
| P10 | ping's second DDA + dead surface check | Reuse the visibility traversal; delete the dead `surface` comparison. | One ray implementation in the tree. |
| P11 | known_places dedupes against the wrong set under v2 | Dedupe against `VisibleSet` (the rendered truth). | 28 m fixture: appears in exactly one section. |
| P12 | mixed epochs in entity lines | Compass and distance computed from the same snapshot pair. | Sprint fixture. |
| P13 | `nearest_log` fakes 0.0 distances on pos-None | Guard pos-None (v1 path; keep consistent until v1 retires). | Fixture. |
| P15 | omnidirectional sight gate (known leak) | Implement D-cone: FOV cone for visual entries; hostiles within earshot surface as `sounds` entries (direction + rough loudness, no coords). Model-visible → era cut. | Behind-the-back creeper appears in `sounds`, not `hostile_mobs`; skill doc's "still a leak" list updated (Lane D). |

### Oracle strip owned by this lane (era cut)

| id | finding | task |
| --- | --- | --- |
| P-O1 | progression ladder ungated in v1 AND v2 (observe.rs:132-155,387) | `progression` becomes a world-truth stage pointer only (inventory-derived milestone name + counts). All recipe/tool/y-level prose deleted. The old ladder survives only under `EMIL_PROGRESSION_IMPERATIVES=1` for a final A/B, then dies. The side-by-side test asserting `"punch trees"` is inverted. |
| P-O2 | night tutorial (observe.rs:379-386) | Delete. `time` + `hostile_mobs` + `sounds` are the facts. |
| P-O3 | death-site imperative + despawn mechanics (observe.rs:367-377) | → facts: where he died, how long ago, what was dropped (if seen). No "FIRST", no "goto", no despawn timer. |
| P-O4 | time_of_day mechanics lessons (observe.rs:818-828) | → `"night (tick 14200/24000)"`. |
| P-O5 | engine-speak ("unloaded terrain", "chunks are not loaded") | → player terms ("too far to see", "haze"). |

---

## 5. LANE E — eval (`eval/*`)

| id | finding | task | done when |
| --- | --- | --- | --- |
| E1 | suite denominator = surviving rows; died stages earn partial credit | Denominator = the suite's expected stage list; missing row → score 0 + `died:true`; `history.jsonl` rows carry `died_stages`; `bench_trend.py` renders the flag. | Crash-one-stage fixture lowers the suite score and flags the trend point. |
| E2 | inventory milestones never validated | Extend the register-probe to item ids (server registry check at suite start); unknown id aborts the run loudly. | Typo'd item id fails fast. |
| E3 | mock_llm advances on stale events; global cursor | `SETTLED_RX` matches only events issued after the step's dispatch (track per-step issuance cursor); per-stage state made explicit rather than restart-dependent. | Stale-event fixture holds. |
| E4 | `seconds` KeyError; 0.0 s renders as "—" | `.get` with counted malformed rows; falsy-vs-None fixed. | Fixtures. |
| E5 | attribution regressed to pass/fail counts | Compare `suite_score` (v2+ metric); pass counts remain as secondary detail. | Ledger renders scores. |
| E6 | `par_s` decorative | Either consumed (latency-normalized column in bench_score) or removed with a dated note. Default: consume. | Par shows up in the report. |
| E7 | audit MIN_EPOCH comment false | Import the cutoff from `train/build_dataset.py` (single definition). | grep: one definition. |
| E8 | bench era hygiene | `suite_version=3` scaffolding: meta stamps `harness_rev`, obs/result/prompt revs; scorer refuses to trend v2 vs v3. | Cross-version trend attempt errors. |

---

## 6. LANE D — docs & comments aligned with implementation

Runs AFTER the code lanes merge (docs describe what shipped, not what was
planned). Every item below corrects a claim the review proved false, then
updates it to the post-fix truth.

| id | doc | corrections |
| --- | --- | --- |
| D1 ✅ 2026-07-27 | `CONTROLS_OVERHAUL.md` | §7: cause taxonomy was mostly unwired at review time — record that + the C6 constructor fix. Replace both `hint` examples (tier hint, "name a target like #3") with post-D-hint result shapes. §9 P3: note the `with_note` nesting defect and its fix; mark the awaited-family fact-lifting progress. §11: `hit`-on-entity boundary now real (D-hitent). *(Also corrected the tool count to 17 and the two `tier_hint` mentions — the derived hint died with C-O4.)* |
| D2 ✅ 2026-07-27 | `OBSERVATION_OVERHAUL.md` | §9 P4 claimed the imperatives were retired — the ladder, night, death, and time strings were never gated; correct the record, then document P-O1..O4 as the actual retirement. Add P1 (notable starvation) and P2 (anchor ids) as post-review fixes with test names. Close §8.3 (object persistence) if P2/P4 settle it. *(Closed — P2 identity + P4 disproof/age settle it.)* |
| D3 ✅ 2026-07-27 | `BODY_QUEUE_OVERHAUL.md` | Its example completion carries `hint:"…approach from another side"` — rewrite all example payloads advice-free before any B-phase ships; align `cause` usage with the C6 enum; note the B2 cancelled-ids wording must match lc-agent's cancelled_result (already planned there). *(Also fixed the stale `hit{intent:"mine"}` call shapes and recorded the D-hitent answer to the doc's open hit-at-15m question.)* |
| D4 | `.claude/skills/harness-not-oracle/SKILL.md` | Add the ruling this review forced: **derived advice is still advice** (the tier hint was the skill's own ✗ example wearing a dump-derived costume); `hint` is retired as a channel. Update the "still a leak" list after P15 (sight gate) and the underfoot note if changed. |
| D5 | `bot/src/prompt.rs` | System-prompt pass (era cut, with O-items): delete "`hint` is advice"; re-verify every prose constant against code ("~45 seconds", "~96 blocks", cap counts); drop rules made obsolete by fixes (e.g. if D-text ships, the speech rules simplify). Both PERCEPTION variants re-read for claims the fixes changed. |
| D6 | code comments & test names that lie | `episode.rs` recall-exclusion comment (→ D-recall truth); `main.rs` "SFT source of truth" (→ A3 journal); `types.rs` `load_spatial` citing a nonexistent "1h window"; `audit_episodes.py` MIN_EPOCH comment (E7); test renames: `block_sightings_remember_dedupe_and_forget_disproven` (P4 makes it true), `resolve_coal_vs_coral_edge_is_pinned` (pin one behavior or rename), `object_ids_are_stable_…` (extend per P2). |
| D7 | `train/README.md`, `eval/README.md`, `eval/BENCH_PLAN.md` | Masking/collator design, tools.json flow, truncation policy, MANIFEST fields (compaction counts, near-dup clusters, repetition factor), the v3 era table (what changed, why v2 scores are void), E1 scoring semantics. |
| D8 | memory (auto-memory dir) | After the era cut: update bench-ladder/bench-redesign entries (v3), empty-think entry (token-level fix), NVFP4/serving entry if T14 changes flows, new entry for the era cut date + stamps. |

---

## 7. LANE V — verification gates & the era cut

| id | gate | contents |
| --- | --- | --- |
| V1 | per-lane, pre-merge | `cargo test` + `cargo clippy` green (Rust lanes); `pytest`/fixture scripts green (T/E lanes); every task's named regression test present. |
| V2 | **render-diff harness** (new, `train/verify_render.py`) | Rebuild N live turns from episode rows (post-A3 journal) → render with template + tools → byte-diff against captured vLLM request bodies (add a debug knob in lc-provider to dump request JSON). ZERO diffs required. This is the single most important new artifact: it converts "recorded=served" from a hope into a CI check. |
| V3 | human checkpoint | Side-by-side obs render (existing `side_by_side` test) with post-O strings: Simon reads it and judges "could you play Minecraft from this, with nothing telling you what to do?" |
| V4 | GPU-free bench | Floor + oracle + mock-LLM calibration at `suite_version=3`; record the new baseline in BENCH_PLAN. Expect a real-model score drop at the next GPU bench (the P4 prediction, now actually happening) — budget for it, don't revert on it. |
| V5 | adversarial re-review | Re-run the four review lanes as verification agents against the merged diff with the original findings list; every finding must map to fixed / consciously-deferred-with-note. Zero unaddressed criticals to pass. |
| V6 | **the era cut** | One commit series; `run/live.sh` restart with archived session; episode headers stamp `harness_rev`/`result_shape:"json-2"`/`prompt_rev`/full config; builder defaults flip (TOOL_SURFACE=controls-1 + new stamps); MANIFEST notes the boundary. Pre-cut controls-1 episodes (current live) remain buildable but are a separate sub-era (they contain the oracle strings). |

---

## 8. Workflow mapping

### File-ownership / conflict matrix

| file | lane | note |
| --- | --- | --- |
| `types.rs` | **A** | all three touch-points (fuse normalizer, breaker strings, sightings API) — sightings API change is coordinated: A exposes the mutation hook, P calls it (interface agreed in Stage 0). |
| `drops.rs` | C | (finding surfaced in P-lane review; file owned by C). |
| `observe.rs`, `percept.rs`, `visibility.rs`, `ping.rs` | P | |
| `controls.rs`, `activity.rs`, `skills.rs`, `recipes.rs`, `reflexes.rs` | C | |
| `lc-agent`, `lc-core`, `brain.rs`, `main.rs`, `config.rs`, `episode.rs`, `memory_log.rs`, `speculate.rs` | A | |
| `prompt.rs` | D (Stage 3) | after code truth settles. |
| `train/*` | T | independent of Rust lanes except T0/T5 need the tools dump (Stage 0). |
| `eval/*` | E | E8 stamps depend on A12/V6 naming — interface agreed in Stage 0. |

### Stages

```
Stage 0  ✅ 326b2a7+26f2ead (merged 8eae2e7): T0 tools dump · interface notes
Stage 1  ✅ five worktree lanes: T · E · A · C · P
   gate: V1 per lane — green
Stage 2  ✅ serial merges 46b6718 → d8cba55 → 2fb7fc6 → 1f6f444 → d67c0ef;
            cross-lane integration fixes only
   gate: V1 on merged tree + V2 render-diff (start version) — green at f2e0da7
Stage 3  ⏳ D lane (D1–D3 done 2026-07-27; D4–D8 pending) · V4 GPU-free bench
   gate: V3 human checkpoint (Simon)
Stage 4  ⏳ V5 adversarial re-review → fix residue → V6 era cut (MANUAL)
```

### Workflow skeleton (for the run, when triggered)

```js
export const meta = {
  name: 'harness-fixplan',
  description: 'Execute HARNESS_FIXPLAN.md: 5 code lanes, docs lane, verify gates, era cut prep',
  phases: [
    { title: 'Stage0', detail: 'tools dump + interfaces' },
    { title: 'Lanes',  detail: 'T/E/A/C/P in worktrees' },
    { title: 'Merge',  detail: 'serial merges + render-diff' },
    { title: 'Docs',   detail: 'D lane + GPU-free bench' },
    { title: 'Verify', detail: 'adversarial re-review' },
  ],
}
// Stage 0 inline (small), then:
//   parallel worktree lane agents, each fed its § of HARNESS_FIXPLAN.md +
//   the relevant findings text, schema-forced to return
//   {tasks: [{id, status: done|deferred, test, note}]}
//   → merge serially with a gate agent running cargo test between merges
//   → D-lane agent + verify agents (one per original review lane, prompt:
//     "refute that finding X is fixed") → residue loop until zero criticals.
// Era cut (V6) stays MANUAL — live restart is Simon's call.
```

Sizing honestly: the five Stage-1 lanes are each multi-thousand-line efforts;
this exceeds a default-size workflow. Run lanes as separate workflow
invocations (one per lane) or raise the size guideline for the run. T is the
highest-value lane and is safe to start alone today — nothing in it touches
the live bot.

### Deferred (explicitly out of scope, with owners)

- `BODY_QUEUE_OVERHAUL.md` B0–B5 — separate effort; D3 fixes its examples first.
- Trade-fill / dismount end-to-end (D-trade wired the addressing only).
- v1 observation retirement (obs_v2 is the live default; v1 dies when the A/B
  era ends — tracked in OBSERVATION_OVERHAUL.md).
- lc-core `over()` O(n²) beyond the hoist in A20 (measure first).
