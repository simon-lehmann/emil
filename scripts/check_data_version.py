#!/usr/bin/env python3
"""Guard against the P0-3 knowledge-gap regressing silently: assert data/mc/VERSION
matches the server version pinned in server/compose.yml, and that the two jar-derived
dumps (recipes.json, loot_tables.json) exist. Exits non-zero with a clear message on any
mismatch or missing file; exits 0 (and prints the confirmed version) otherwise.

Run after any server upgrade, right after re-running scripts/extract_mc_data.py:

    python3 scripts/check_data_version.py

Wired into run/live.sh's startup preflight (2026-07-21): a failure there prints a loud
warning but does NOT block the run (stale recipe data degrades crafting knowledge, it
doesn't make the live run useless). This script alone is safe to run any time.
"""
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
COMPOSE = REPO / "server" / "compose.yml"
MC_DIR = REPO / "data" / "mc"


def compose_version(text: str) -> str | None:
    m = re.search(r'VERSION:\s*"([^"]+)"', text)
    return m.group(1) if m else None


def main() -> int:
    problems = []

    version_file = MC_DIR / "VERSION"
    data_ver = None
    if not version_file.exists():
        problems.append(f"{version_file} missing (run scripts/extract_mc_data.py)")
    else:
        data_ver = version_file.read_text().strip()
        if not data_ver:
            problems.append(f"{version_file} is empty")

    for name in ("recipes.json", "loot_tables.json"):
        path = MC_DIR / name
        if not path.exists():
            problems.append(f"{path} missing (run scripts/extract_mc_data.py)")

    if not COMPOSE.exists():
        problems.append(f"{COMPOSE} missing — cannot verify server version")
    else:
        server_ver = compose_version(COMPOSE.read_text())
        if server_ver is None:
            problems.append(f'could not find VERSION: "..." in {COMPOSE}')
        elif data_ver is not None and server_ver != data_ver:
            problems.append(
                f"data/mc/VERSION ({data_ver!r}) != server/compose.yml VERSION "
                f"({server_ver!r}) — server was upgraded; re-run "
                "scripts/extract_mc_data.py against the current server jar to refresh "
                "data/mc/* and the gen/recipes-reference.md + gen/loot-reference.md "
                "sheets (data/ingest/fetch_minecraft_data.py)."
            )

    if problems:
        print("check_data_version: FAILED", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(f"check_data_version: OK (version {data_ver})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
