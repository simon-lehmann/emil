#!/usr/bin/env python3
"""Guard against the P0-3 knowledge-gap regressing silently: assert data/mc/VERSION
matches the server version pinned in server/compose.yml, that the two jar-derived
dumps (recipes.json, loot_tables.json) exist, AND that the RAG-served sheets generated
from those dumps (data/datasets/knowledge/recipes-reference.md, loot-reference.md)
were regenerated for the same version — re-extracting the dumps but forgetting
data/ingest/fetch_minecraft_data.py would leave stale sheets confidently claiming
"exact ground truth" for the wrong version, undetectable by the dump-level check alone.
Exits non-zero with a clear message on any mismatch or missing file; exits 0 (and
prints the confirmed version) otherwise.

Run after any server upgrade, right after re-running scripts/extract_mc_data.py and
data/ingest/fetch_minecraft_data.py:

    python3 scripts/check_data_version.py

Wired into run/live.sh's startup preflight (2026-07-21): a failure there prints a loud
warning but does NOT block the run (stale recipe data degrades crafting knowledge, it
doesn't make the real-server run useless). This script alone is safe to run any time.
"""
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
COMPOSE = REPO / "server" / "compose.yml"
MC_DIR = REPO / "data" / "mc"
# Generated sheets live at the TOP level of the knowledge dir (2026-07-31: moved out
# of gen/ — KnowledgeStore::open never descends into subdirectories, so the gen/-era
# sheets were never retrievable).
GEN_DIR = REPO / "data" / "datasets" / "knowledge"
# Sheets generated from the jar dumps by data/ingest/fetch_minecraft_data.py; each embeds
# its source version in the version note this exact phrase comes from (_jar_version_note).
JAR_SHEETS = ("recipes-reference.md", "loot-reference.md")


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

    # The generated RAG sheets must have been rebuilt from the CURRENT dump: each
    # embeds "Minecraft <version> server's own jar data" in its version note.
    if data_ver:
        marker = f"generated directly from the Minecraft {data_ver} server's own jar data"
        for name in JAR_SHEETS:
            sheet = GEN_DIR / name
            if not sheet.exists():
                problems.append(
                    f"{sheet} missing (run data/ingest/fetch_minecraft_data.py)"
                )
            elif marker not in sheet.read_text(encoding="utf-8"):
                problems.append(
                    f"{sheet} was not regenerated from the {data_ver} dump (its version "
                    f"note names a different version) — the sheet claims exact ground "
                    f"truth while serving stale data; re-run "
                    f"data/ingest/fetch_minecraft_data.py after extract_mc_data.py"
                )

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
                "data/mc/* and the recipes-reference.md + loot-reference.md "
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
