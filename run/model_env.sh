# run/model_env.sh — the model-facing run configuration, owned ONCE.
#
# Sourced by BOTH run/live.sh and eval/bench.sh (LOOP_PLAN.md P0.3). A bench
# that runs different budgets than live measures a model live never ships:
# before this file existed, live exported 6144/36000 while bench ran the
# config.rs defaults — 2048 output tokens (which live.sh's own history says
# truncated most turns: 94+83 retries, 70 dead turns in the 07-20/21
# episodes) and a 20480 window. Every knob here stays ${VAR:-default} so one
# side can still be A/B'd deliberately; bench.sh records the effective values
# in meta.json either way, so a divergent run is at least a LABELED divergent
# run.
#
# This file is sourced, not executed. It only exports; it must never print,
# exit, or depend on the caller's working directory.

# The four-layer observation is REQUIRED by the controls surface, not optional
# alongside it (2026-07-26). `hit`/`use`/`transfer`/`hunt` address things by
# the number the `objects` layer prints (`#3`), and `use {intent:"focus"}`
# acts on the `focus` line — neither of which v1 renders. Running controls-1
# against the v1 observation ships a tool whose primary addressing mode the
# model cannot see: the object ids exist inside the VisibleSet either way,
# but nothing ever tells him what they are. The two overhauls are one era;
# keep them together. EMIL_OBS_V2=0 only makes sense paired with a
# pre-controls binary.
export EMIL_OBS_V2="${EMIL_OBS_V2:-1}"
# The progression imperatives were the v1 observation's training wheels; on
# the v2 surface they default off (matches bot/src/config.rs — meta records
# the effective value).
export EMIL_PROGRESSION_IMPERATIVES="${EMIL_PROGRESSION_IMPERATIVES:-$([ "$EMIL_OBS_V2" = "0" ] && echo 1 || echo 0)}"

# Output headroom for the reasoning base: thinks grew with the world — ~1.9-2.2k
# tokens on the 15-tool surface (2048 truncated most turns: 94+83 retries, 70
# dead turns in the 07-20/21 episodes), ~4.1k median after the 2026-07-21
# forever-hardening merge (17 tools, richer obs; 13/21 rounds hit the 4096 cap
# in ep-1784662370 and turns ended as "empty response" freezes). Budget: see
# the LLM_CONTEXT_WINDOW block below — context + this output cap must fit the
# serve-side --max-model-len. Raise --max-model-len before going higher.
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-6144}"
# CAREFUL: this is denominated in ESTIMATED tokens, and the estimate is a fixed
# 4-chars-per-token heuristic (lc-core char_estimate) that never sees the
# tokenizer. So the REAL size of this window changes when the base model does,
# silently, and the safe value is a property of the pair (harness, base) — not
# of the harness alone.
#   Nemotron : ~15% under real  -> 18000 est ≈ 21k real
#   Qwen3.6  : ~48% under real  -> 18000 est ≈ 26.6k real
# Measured on live content, Qwen3.6 is 2.60-3.41 chars/token where this assumes
# 4.00 (densest on exactly what dominates the window: tool results and call
# args). On 2026-07-27 that pushed 26625 input + 6144 output past a 32768 serve
# and 400'd every turn in a retry loop that never shrank — the backstop thought
# it had already trimmed to fit.
# Budget against the serve-side 65536 window (serve/qwen.sh --max-model-len,
# free because KV is pinned by bytes): 36000 est ≈ 53k real on Qwen3.6's densest
# content + 6144 output = ~59k, ~6k slack. At the old 18000 the window ladder
# fired an op:trim of ~78 messages every ~90s-3min under activity
# (ep-1785263636), leaving Emil a ~2-minute memory horizon — he kept "forgetting
# what he was working on". If you point a run at a serve with a 32768 ceiling
# AND a dense tokenizer, drop this to ~12000 instead.
export LLM_CONTEXT_WINDOW="${LLM_CONTEXT_WINDOW:-36000}"
