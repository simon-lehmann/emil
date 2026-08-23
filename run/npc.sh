#!/usr/bin/env bash
# Launch one LLM-driven NPC. Defaults target the training server (:25566) and
# a locally served model (vLLM on :8000). Every knob is an env var:
#
#   MC_USERNAME=Emil MC_HOST=127.0.0.1 MC_PORT=25566 MC_AUTH=offline
#   LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=emil-base LLM_API_KEY=none
#   LLM_CONTEXT_WINDOW=32768 EPISODE_DIR=../data/episodes SESSION_DIR=../data/sessions
#
# Real server: MC_PORT=25565 MC_USERNAME=<name> run/npc.sh
#
# Memory isolation: unless MC_PORT is 25565 (the real server), session + diary
# default to data/sandbox/ — test/eval runs can never plant memories in the
# live NPC (see bot/src/config.rs).
set -euo pipefail
cd "$(dirname "$0")/../bot"

# Release by default: a debug emil-bot burns ~40% of a core around the clock
# on the live box (dev profile only optimizes deps, not the bot's own code).
# EMIL_CARGO_PROFILE=dev restores the old debug-assert build.
EMIL_CARGO_PROFILE="${EMIL_CARGO_PROFILE:-release}"
cargo build --profile "$EMIL_CARGO_PROFILE"
exec cargo run --quiet --profile "$EMIL_CARGO_PROFILE"
