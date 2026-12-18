#!/usr/bin/env bash
# Launch one NPC. Clef (serve/clef.sh, :11437) drives his body; the thought
# lane LLM (serve/qwen.sh, :8000) writes his thoughts. Defaults target the
# training server (:25566). Env:
#
#   MC_USERNAME=Emil MC_HOST=127.0.0.1 MC_PORT=25566 MC_AUTH=offline
#   EMIL_CLEF_URL=http://127.0.0.1:11437 EMIL_EYE_ASSETS=../data/mc/eye
#   LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=emil-base LLM_API_KEY=none
#   EPISODE_DIR=../data/episodes
#
# Real server: MC_PORT=25565 MC_USERNAME=<name> run/npc.sh
#
# Isolation: unless MC_PORT is 25565 (the real server), the death ledger
# defaults to data/sandbox/ (see bot/src/config.rs).
set -euo pipefail
cd "$(dirname "$0")/../bot"

# Release by default: a debug emil-bot burns ~40% of a core around the clock
# on the live box (dev profile only optimizes deps, not the bot's own code).
# EMIL_CARGO_PROFILE=dev restores the old debug-assert build.
EMIL_CARGO_PROFILE="${EMIL_CARGO_PROFILE:-release}"
cargo build --profile "$EMIL_CARGO_PROFILE"
exec cargo run --quiet --profile "$EMIL_CARGO_PROFILE"
