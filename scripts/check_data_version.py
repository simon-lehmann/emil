#!/usr/bin/env python3
"""Guard against the P0-3 knowledge-gap regressing silently: assert data/mc/VERSION
matches the server version pinned in server/compose.yml, that EVERY jar-derived dump
exists, carries a payload and names the same version (2026-08-02: widened from two
files to all seven — any of them can be left behind at an older version by an
interrupted extraction, and registries.json additionally needs the containerised
data generator), that advancements.json's `criteria` block covers every id it lists
(a partial block is a gate that reports 'checked' and skips), AND that the
RAG-served sheets generated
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
import json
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

# Every dump the extractor writes, with the key its payload hangs off. All of
# them carry a `version` field, and 2026-08-02 that field became the only thing
# standing between a half-regenerated data/mc/ and a gate that silently answers
# name questions about the WRONG game version: `train/stages/lint_stages.py`
# hard-depends on registries.json (exit 2 without it) and reads the name
# universe, the tag universe and the advancement criteria out of this directory.
# Existence alone was never the question — every one of these files can sit at
# an older version without going missing, because a run with --no-reports, a box
# without docker, or an interrupted extraction leaves the previous ones in place.
DUMPS = {
    "recipes.json": "recipes",
    "block_tags.json": "tags",
    "loot_tables.json": "loot_tables",
    "advancements.json": "advancements",
    "stats.json": "custom_stats",
    "registries.json": "registries",
    "tags.json": "tags",
}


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

    # EVERY dump, checked for existence, a non-empty payload AND its own
    # embedded version. registries.json is the one that needs the containerised
    # data generator, so it is the most likely to be left behind at an older
    # version by `--no-reports` or a box with no docker — but a stale name
    # universe is the worst kind of stale (it refuses ids the new version added
    # and accepts ids it removed), and the same is true of the tag universe and
    # the advancement criteria, so all of them are checked the same way rather
    # than trusted because they are usually rewritten together.
    for name, payload_key in DUMPS.items():
        path = MC_DIR / name
        if not path.exists():
            extra = " --reports" if name == "registries.json" else ""
            problems.append(
                f"{path} missing (run scripts/extract_mc_data.py{extra})")
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{path} is unreadable: {exc}")
            continue
        if not doc.get(payload_key):
            problems.append(
                f"{path} has no `{payload_key}` payload — the dump is truncated or "
                f"was written by an older extractor. Re-run "
                f"scripts/extract_mc_data.py --reports"
            )
        dump_ver = doc.get("version")
        if data_ver and dump_ver != data_ver:
            problems.append(
                f"{path} carries version {dump_ver!r} but data/mc/VERSION says "
                f"{data_ver!r} — data/mc/ is half-regenerated, so the name universe "
                f"the stage linter gates on describes a different game version. "
                f"Re-run scripts/extract_mc_data.py --reports"
            )

    # PARTIAL, not stale: advancements.json's `criteria` block is what
    # lint_stages.py's R2.advancement_true_at_t0 reads, and its fallback is the
    # bundler jar under server/data/cache/ — which is GITIGNORED. Without the
    # block a fresh clone does not fail, it degrades to a note and says nothing
    # about the one completion predicate no other layer of the gate can check.
    # An id with no entry is worse still: the linter returns silently for it.
    advancements = MC_DIR / "advancements.json"
    if advancements.exists():
        try:
            doc = json.loads(advancements.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        ids = set(doc.get("advancements") or [])
        criteria = set(doc.get("criteria") or {})
        if ids and criteria != ids:
            problems.append(
                f"{advancements}: the `criteria` block covers {len(criteria)} of "
                f"{len(ids)} advancement ids — a partial block reads as 'checked' "
                f"while lint_stages.py silently skips the uncovered ids "
                f"({', '.join(sorted(ids - criteria)[:3])}…). Re-run "
                f"scripts/extract_mc_data.py"
            )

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
