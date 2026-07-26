# Stage-0 interfaces — HARNESS_FIXPLAN.md §8

Normative. Lanes run in separate worktrees and code against THIS page; a lane
that needs something different marks its task blocked instead of inventing a
variant. Everything here exists so that "recorded = served" can be checked by
byte comparison (V2), never argued from memory.

## 1. The tool-surface dump (T0)

`data/mc/tools_controls1.json` is the live tool surface as request bytes: the
exact `body["tools"]` value of an API request, pretty-printed, trailing
newline. It is produced by ONE serialization path — specs from `skills::all`,
name-sorted (lc-agent's tool registry is a `BTreeMap` keyed by spec name, so
requests carry specs in name order, not registration order), serialized by
`lc_provider::tools_json`, the same function `build_body` calls for
`body["tools"]`.

- Regenerate: `EMIL_DUMP_TOOLS=1 cargo test -p emil-bot dump_tool_schemas`.
  Never regenerated silently — a surface change is model-visible (era cut).
- Lockstep: `skills::tests::tools_controls1_dump_matches_live_surface` (Rust
  side); T5 asserts builder table == this file (Python side).
- Consumers: T4 (`apply_chat_template(..., tools=json.load(...))`), T5 (the
  builder's tool table is GENERATED from this file), V2 render-diff.

`lc_provider::messages_json(system, messages)` is the sibling helper: the
exact `body["messages"]` value (system prompt at `[0]`). Both are the ONLY
sanctioned way to produce request-shaped bytes outside lc-provider.

## 2. New episode rows (A1/A3/A10 write, T6 replays)

All rows are JSONL lines in the episode log, `ts` in epoch seconds (and
`ts_ms` where noted). Consumers MUST ignore row kinds they don't know.
Indices below are 0-based positions in the agent's in-memory history `Vec`
**at the moment the operation ran** (the system prompt is NOT part of that
vec; it is prepended only at request serialization).

- **injection** — `{"kind":"injection","ts":…,"ts_ms":…,"text":…}`
  Written immediately after the result row whose history message the injected
  text was appended to (lc-agent appends mid-turn events to the round's last
  `Role::Tool` message via raw `push_str` — no separator). Rebuild:
  concatenate `text` onto that result's content, byte-for-byte.

- **round** — `{"kind":"round","ts":…,"n":…}`
  Written at the start of each model round, before that round's request is
  assembled. `n` is 1-based and resets each turn. These are the structural
  round boundaries T6's `_merge_runs` replacement consumes; substring
  heuristics over result text are retired.

- **window** — `{"kind":"window","ts":…,"op":…,…}` — one row per history
  mutation the window backstop performs, in execution order:
  - `"op":"evict"` + `"targets":[{"i":…,"stub":…},…]` — tool messages whose
    content was replaced in place; `stub` is the exact replacement string
    (rows carry the bytes so replay never depends on a constant shared
    across languages).
  - `"op":"trim"` + `"targets":[0,…,n-1]` — messages dropped from the front
    (always a contiguous front run; whole tool-call groups). lc-agent's
    stage-2 "compact" under the bot's `HorizonCompressor` is a front-trim
    and is recorded as a `trim` row too. A compressor whose compaction is
    not expressible in these ops cannot ship until the vocabulary grows.
  - `"op":"reset"` + `"targets":[…]` + `"note":…` — hard reset: `targets`
    are the removed indices (everything except the kept newest user
    message), `note` is the exact marker user-message text inserted before
    it.
  The builder replays these ops against its rebuilt history and verifies the
  context hash; a turn whose replay cannot reproduce the hash is dropped
  with a counted reason — never patched.

- **context** — `{"kind":"context","ts":…,"hash":…,"est_tokens":…}`
  One per turn, written when the turn's FIRST request is sent (post-recall,
  post-window-enforcement). `hash` = sha256, full 64 lowercase hex chars,
  over the UTF-8 bytes of `serde_json::to_string(&messages_json(system,
  messages))` for exactly the message list that request carried — i.e. the
  request body's `"messages"` array, compact serialization, system message
  included. `est_tokens` = `lc_core::Context::token_estimate()` of the same
  assembled context. This row is the recorded=served anchor V2 diffs
  against.

## 3. Era stamps (A12 implements, E8/V6/T5 consume)

Post-era-cut `session` header row — the four stamps are top-level fields,
siblings of `npc`/`model`:

```json
{"kind":"session","ts":…,"npc":…,"model":…,"system_prompt":…,
 "sandboxed":…,"mc_port":…,
 "harness_rev":"<git describe --always --dirty>",
 "result_shape":"json-2",
 "prompt_rev":"<12 hex>",
 "tool_surface":"controls-1",
 "bot_built":…,
 "config":{…}}
```

- `harness_rev` — `git describe --always --dirty`, captured at BUILD time
  (build-script env), never at runtime: a restart from a different checkout
  must not restamp a stale binary.
- `result_shape` — `"json-2"` from the era-cut deploy onward. Pre-cut
  episodes keep `"json-1"` (inside `config`, where it lives today) and are a
  separate sub-era.
- `prompt_rev` — first 12 lowercase hex chars of sha256 over the exact
  `system_prompt` string of the same header (UTF-8 bytes). Derivable, so E8
  can verify it; identical prompt text ⇒ identical rev across binaries.
- `config` — the FULL serialized `Config` (serde, snake_case field names),
  every field except `llm_api_key` (secret, omitted). Knobs read outside
  `Config` are invisible to this stamp — that is why A12 moves
  `EMIL_TURN_FUSE` / `EMIL_CRAFT_CHAIN` into it.

Bench (E8): `suite_version: 3`; meta stamps `harness_rev` and `prompt_rev`
with the same names and derivations. The scorer refuses cross-version trends.

## 4. Shared types.rs hooks

- `types::normalize_failure_key(&str) -> String` — THE failure-signature
  normalizer: digits stripped, then capped at 120 chars. Every repeated-
  failure key (turn fuse, error breaker, escalation streak) derives through
  it (A8 finishes the unification; the error breaker already delegates).
- `Shared::remove_block_sighting(kind: BlockKind, pos: BlockPos) -> bool` —
  removes one remembered sighting at a position (disproof support, P4).
  Returns whether anything was removed; the last sighting of a kind removes
  the kind's entry entirely. Pure mutation hook — the perception pass owns
  the disproof decision; nothing in types.rs decides when a memory is wrong.
