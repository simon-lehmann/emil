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

# The v2 observation + controls-1 surface is the only era since the
# 2026-08-09 knob cull: EMIL_OBS_V2 / EMIL_PROGRESSION_IMPERATIVES no longer
# exist as knobs (the header stamps obs_v2:true as a constant).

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
# Per-action-turn output cap, thinking included. A cap raise is NOT the lever
# for a model that thinks past it: Qwen3.8 at its default reasoning effort
# fills ANY act budget (1024 and 2048 both pinned, ep-1786858450 /
# ep-1786870625, 2026-08-16) because xhigh effort is calibrated for ~262k-token
# thinks. The lever is reasoning_effort (bot/src/main.rs lane params); with
# act turns at "low" a think concludes in ~100-200 tokens, so 1024 is ample
# and keeps any residual repetition spiral half as expensive as 2048 did.
export EMIL_ACT_MAX_TOKENS="${EMIL_ACT_MAX_TOKENS:-1024}"
