#!/usr/bin/env python3
"""Extract the server's own recipe + item-tag data into data/mc/recipes.json.

The authoritative crafting data lives inside the running server's vanilla jar
(Mojang bundler: mojang_<ver>.jar → META-INF/versions/<ver>/server-<ver>.jar →
data/minecraft/recipe/*.json + data/minecraft/tags/item/*.json). The bot loads
the combined dump at startup (bot/src/recipes.rs), so crafting always matches
the server version Emil actually plays on. Re-run after a server upgrade:

    python3 scripts/extract_mc_data.py                # default container 'minecraft'
    python3 scripts/extract_mc_data.py mc-training    # or any container name

Writes: data/mc/recipes.json  {"version", "recipes": {name: raw}, "tags": {name: [ids]}}
Names are bare (no 'minecraft:' prefix); recipe/tag payloads are verbatim jar JSON.
"""
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "mc" / "recipes.json"


def main() -> None:
    container = sys.argv[1] if len(sys.argv) > 1 else "minecraft"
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

        recipes, tags = {}, {}
        for n in server.namelist():
            if n.startswith("data/minecraft/recipe/") and n.endswith(".json"):
                recipes[pathlib.Path(n).stem] = json.loads(server.read(n))
            elif n.startswith("data/minecraft/tags/item/") and n.endswith(".json"):
                # Tag files may live in subdirs (e.g. enchantable/); key by the
                # jar-relative path minus prefix/suffix so refs resolve exactly.
                key = n[len("data/minecraft/tags/item/"):-len(".json")]
                tags[key] = json.loads(server.read(n))["values"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"version": version, "recipes": recipes, "tags": tags},
        separators=(",", ":"), sort_keys=True,
    ))
    print(f"{OUT}: version {version}, {len(recipes)} recipes, {len(tags)} item tags")


if __name__ == "__main__":
    main()
