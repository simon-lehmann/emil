#!/usr/bin/env python3
"""Extract the server's own recipe + tag + loot-table data into data/mc/.

The authoritative crafting/loot data lives inside the running server's vanilla
jar (Mojang bundler: mojang_<ver>.jar → META-INF/versions/<ver>/server-<ver>.jar
→ data/minecraft/recipe/*.json + data/minecraft/tags/item/*.json +
data/minecraft/tags/block/*.json + data/minecraft/loot_table/**.json). The bot
loads the recipe dump at startup (bot/src/recipes.rs), so crafting always
matches the server version Emil actually plays on; the block-tag dump gives
`bot/src/controls.rs` the interaction families (doors, trapdoors, buttons,
crops, tillable dirt, beds) so `use {intent}` decides what a right-click can do
from server data instead of a hand-kept list; the loot dump feeds the generated
knowledge sheet (data/datasets/knowledge/gen/loot-reference.md via
data/ingest/fetch_minecraft_data.py). Re-run after a server upgrade:

    python3 scripts/extract_mc_data.py                # default container 'minecraft'
    python3 scripts/extract_mc_data.py mc-training    # or any container name
    python3 scripts/extract_mc_data.py --jar /path/to/mojang_<ver>.jar  # no docker needed

Writes:
  data/mc/recipes.json      {"version", "recipes": {name: raw}, "tags": {name: [ids]}}
  data/mc/block_tags.json   {"version", "tags": {name: [ids]}}
  data/mc/loot_tables.json  {"version", "loot_tables": {path: raw}}
  data/mc/VERSION           bare version string (e.g. "26.2")
Names/paths are bare (no 'minecraft:' prefix, no .json suffix); payloads are
verbatim jar JSON. Tag values keep their `#minecraft:other_tag` references
verbatim — the Rust loaders resolve them (nested, cycle-guarded), so a value
list here is exactly what the jar shipped.
"""
import argparse
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_RECIPES = REPO / "data" / "mc" / "recipes.json"
OUT_BLOCK_TAGS = REPO / "data" / "mc" / "block_tags.json"
OUT_LOOT = REPO / "data" / "mc" / "loot_tables.json"
OUT_VERSION = REPO / "data" / "mc" / "VERSION"


def _extract(server: zipfile.ZipFile, version: str) -> None:
    recipes, tags, block_tags, loot_tables = {}, {}, {}, {}
    for n in server.namelist():
        if n.startswith("data/minecraft/recipe/") and n.endswith(".json"):
            recipes[pathlib.Path(n).stem] = json.loads(server.read(n))
        elif n.startswith("data/minecraft/tags/item/") and n.endswith(".json"):
            # Tag files may live in subdirs (e.g. enchantable/); key by the
            # jar-relative path minus prefix/suffix so refs resolve exactly.
            key = n[len("data/minecraft/tags/item/"):-len(".json")]
            tags[key] = json.loads(server.read(n))["values"]
        elif n.startswith("data/minecraft/tags/block/") and n.endswith(".json"):
            # Same convention — and the subdir case is load-bearing here:
            # `mineable/pickaxe` etc. are the tool families.
            key = n[len("data/minecraft/tags/block/"):-len(".json")]
            block_tags[key] = json.loads(server.read(n))["values"]
        elif n.startswith("data/minecraft/loot_table/") and n.endswith(".json"):
            # Same convention: key by jar-relative path so entities/, chests/
            # (incl. chests/village/*, chests/trial_chambers/*) all round-trip.
            key = n[len("data/minecraft/loot_table/"):-len(".json")]
            loot_tables[key] = json.loads(server.read(n))

    OUT_RECIPES.parent.mkdir(parents=True, exist_ok=True)
    OUT_RECIPES.write_text(json.dumps(
        {"version": version, "recipes": recipes, "tags": tags},
        separators=(",", ":"), sort_keys=True,
    ))
    OUT_BLOCK_TAGS.write_text(json.dumps(
        {"version": version, "tags": block_tags},
        separators=(",", ":"), sort_keys=True,
    ))
    OUT_LOOT.write_text(json.dumps(
        {"version": version, "loot_tables": loot_tables},
        separators=(",", ":"), sort_keys=True,
    ))
    OUT_VERSION.write_text(version + "\n")
    print(f"{OUT_RECIPES}: version {version}, {len(recipes)} recipes, {len(tags)} item tags")
    print(f"{OUT_BLOCK_TAGS}: version {version}, {len(block_tags)} block tags")
    print(f"{OUT_LOOT}: version {version}, {len(loot_tables)} loot tables")
    print(f"{OUT_VERSION}: {version}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("container", nargs="?", default="minecraft",
                    help="docker container to pull the bundler jar from (default: "
                         "'minecraft'); ignored if --jar is given")
    ap.add_argument("--jar", metavar="PATH",
                    help="read the bundler jar directly from a local path instead of "
                         "docker exec/cp — use this to re-extract without touching a "
                         "running server container, e.g. "
                         "server/data/cache/mojang_26.2.jar")
    args = ap.parse_args()

    if args.jar:
        jar_path = pathlib.Path(args.jar)
        if not jar_path.is_file():
            sys.exit(f"--jar {jar_path}: not found")
        m = re.search(r"mojang_(.+)\.jar", jar_path.name)
        if not m:
            sys.exit(f"--jar {jar_path}: filename must match mojang_<version>.jar")
        version = m.group(1)
        bundler = zipfile.ZipFile(jar_path)
        inner_name = f"META-INF/versions/{version}/server-{version}.jar"
        server = zipfile.ZipFile(io.BytesIO(bundler.read(inner_name)))
        _extract(server, version)
        return

    container = args.container
    jars = subprocess.run(
        ["docker", "exec", container, "sh", "-c", "ls /data/cache/mojang_*.jar"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    jar = sorted(jars)[-1]  # newest version wins
    version = re.search(r"mojang_(.+)\.jar", jar).group(1)

    with tempfile.TemporaryDirectory() as td:
        local = pathlib.Path(td) / "server.jar"
        subprocess.run(["docker", "cp", f"{container}:{jar}", str(local)], check=True)
        bundler = zipfile.ZipFile(local)
        inner_name = f"META-INF/versions/{version}/server-{version}.jar"
        server = zipfile.ZipFile(io.BytesIO(bundler.read(inner_name)))
        _extract(server, version)


if __name__ == "__main__":
    main()
