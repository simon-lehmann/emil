#!/usr/bin/env bash
# lint.sh — the whole static-analysis battery in one shot. Run from anywhere;
# exits non-zero if any tool complains, so it can gate commits or CI later.
#
#   cargo clippy   Rust lints (deny-level lints fail the build)
#   cargo machete  unused Cargo dependencies
#   ruff           Python lints (config in pyproject.toml)
#   vulture        Python dead code (config in pyproject.toml)
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

rc=0
run() { echo; echo "== $* =="; "$@" || rc=1; }

run cargo clippy --workspace --all-targets
run cargo machete
run ruff check .
run vulture

exit $rc
