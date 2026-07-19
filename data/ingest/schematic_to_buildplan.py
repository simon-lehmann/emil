#!/usr/bin/env python3
"""
schematic_to_buildplan.py — turn a Minecraft schematic (or a hand-authored block list) into
a build plan the emil agent can use: a compact layer-by-layer markdown block-list (for the
RAG knowledge doc) + an ordered place_block sequence (for seed SFT scenarios).

The agent builds via `place_block(item, x, y, z)` with azalea PascalCase names, so the whole
job is: any source -> normalized `[(block, x, y, z)]` -> corner-origin coords, bottom-up
order -> validate every name against data/ingest/item_names.json -> emit.

INPUT FORMATS (auto-detected by extension):
  * .litematic   via `litemapy`      (pip install litemapy)      — optional import
  * .nbt         via `nbtlib`        (pip install nbtlib)        — optional import
  * .json        a hand-authored block list, either
        {"blocks": [{"block":"Cobblestone","x":0,"y":0,"z":0}, ...]}
     or {"blocks": [["Cobblestone",0,0,0], ...]}
The .json path needs no third-party libs, so this script is testable and usable for the
hand-authored headline farms without installing anything.

OUTPUTS (stdout unless --md/--placements given):
  * markdown: "## Layer y+N" sections, each a compact "count× Block @ (x,z)…" list
  * placements JSON: [{"tool":"place_block","args":{"item":..,"x":..,"y":..,"z":..}}, ...]
    in bottom-up, row-major order — ready to splice into a scenario's ideal_actions.

NAME HANDLING: minecraft ids ("minecraft:oak_planks", "oak_planks") -> PascalCase
("OakPlanks"); air/void blocks are skipped. Validation folds back to snake_case and checks
membership in the allowlist (the same fold the bot does), so an unknown block fails loudly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALLOWLIST = os.path.join(REPO_ROOT, "data", "ingest", "item_names.json")

_AIR = {"air", "cave_air", "void_air", "structure_void"}


# --------------------------------------------------------------------------------------
# Name helpers (mirror bot/src/skills.rs fold_name + azalea Debug PascalCase)
# --------------------------------------------------------------------------------------
def strip_ns(name: str) -> str:
    """'minecraft:oak_planks[facing=north]' -> 'oak_planks' (drop namespace + blockstate)."""
    name = name.split("[", 1)[0]
    if ":" in name:
        name = name.split(":", 1)[1]
    return name


def fold_name(name: str) -> str:
    """Anything (PascalCase, snake_case, mixed) -> snake_case, matching the bot's fold_name
    (skills.rs:34): insert underscores before capitals, lowercase, collapse repeats."""
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return re.sub(r"__+", "_", s).strip("_")


def to_pascal(name: str) -> str:
    """-> azalea Debug PascalCase. Canonicalizes through the snake fold first so an
    already-PascalCase hand-authored name ('OakFence') round-trips instead of collapsing to
    'Oakfence'."""
    return "".join(p.capitalize() for p in fold_name(name).split("_"))


def load_allowlist() -> set[str] | None:
    if not os.path.exists(ALLOWLIST):
        print(f"WARN: no allowlist at {ALLOWLIST}; run fetch_minecraft_data.py first. "
              "Skipping name validation.", file=sys.stderr)
        return None
    d = json.load(open(ALLOWLIST, encoding="utf-8"))
    return set(d.get("placeable", [])) | set(d.get("blocks", [])) | set(d.get("items", []))


# --------------------------------------------------------------------------------------
# Readers -> list of (pascal_block, x, y, z), air skipped
# --------------------------------------------------------------------------------------
def read_json_blocklist(path: str) -> list[tuple[str, int, int, int]]:
    data = json.load(open(path, encoding="utf-8"))
    blocks = data.get("blocks", data) if isinstance(data, dict) else data
    out = []
    for b in blocks:
        if isinstance(b, dict):
            name, x, y, z = b["block"], b["x"], b["y"], b["z"]
        else:
            name, x, y, z = b[0], b[1], b[2], b[3]
        snake = strip_ns(str(name))
        if snake in _AIR:
            continue
        out.append((to_pascal(snake), int(x), int(y), int(z)))
    return out


def read_litematic(path: str) -> list[tuple[str, int, int, int]]:
    try:
        from litemapy import Schematic  # type: ignore
    except ImportError:
        sys.exit("litemapy not installed (pip install litemapy) — needed for .litematic")
    schem = Schematic.load(path)
    out = []
    for region in schem.regions.values():
        for x in region.xrange():
            for y in region.yrange():
                for z in region.zrange():
                    state = region[x, y, z]
                    snake = strip_ns(state.blockid if hasattr(state, "blockid")
                                     else str(state))
                    if snake in _AIR:
                        continue
                    out.append((to_pascal(snake), int(x), int(y), int(z)))
    return out


def read_nbt_structure(path: str) -> list[tuple[str, int, int, int]]:
    try:
        import nbtlib  # type: ignore
    except ImportError:
        sys.exit("nbtlib not installed (pip install nbtlib) — needed for .nbt structures")
    nbt = nbtlib.load(path)
    root = nbt if "palette" in nbt else nbt.get("", nbt)
    palette = [strip_ns(str(p["Name"])) for p in root["palette"]]
    out = []
    for entry in root["blocks"]:
        snake = palette[int(entry["state"])]
        if snake in _AIR:
            continue
        pos = entry["pos"]
        out.append((to_pascal(snake), int(pos[0]), int(pos[1]), int(pos[2])))
    return out


def read_any(path: str) -> list[tuple[str, int, int, int]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return read_json_blocklist(path)
    if ext == ".litematic":
        return read_litematic(path)
    if ext == ".nbt":
        return read_nbt_structure(path)
    sys.exit(f"unsupported extension {ext!r} (want .json/.litematic/.nbt)")


# --------------------------------------------------------------------------------------
# Normalize + emit
# --------------------------------------------------------------------------------------
def normalize_origin(blocks: list[tuple[str, int, int, int]]):
    """Shift so the minimum corner is (0,0,0): coords become relative to the SW-bottom
    corner, which is how the build docs describe an origin."""
    if not blocks:
        return blocks
    mx = min(b[1] for b in blocks)
    my = min(b[2] for b in blocks)
    mz = min(b[3] for b in blocks)
    return [(n, x - mx, y - my, z - mz) for (n, x, y, z) in blocks]


def validate(blocks, allow: set[str] | None) -> list[str]:
    if allow is None:
        return []
    bad = sorted({n for (n, *_r) in blocks if fold_name(n) not in allow})
    return bad


def to_placements(blocks) -> list[dict]:
    """Ordered place_block actions: bottom-up (y), then row-major (z, x)."""
    ordered = sorted(blocks, key=lambda b: (b[2], b[3], b[1]))
    return [{"tool": "place_block",
             "args": {"item": n, "x": x, "y": y, "z": z}}
            for (n, x, y, z) in ordered]


def to_layer_markdown(blocks) -> str:
    layers: dict[int, dict[str, list[tuple[int, int]]]] = {}
    for (n, x, y, z) in blocks:
        layers.setdefault(y, {}).setdefault(n, []).append((x, z))
    out = []
    for y in sorted(layers):
        out.append(f"## Layer y+{y}")
        for name in sorted(layers[y], key=lambda k: (-len(layers[y][k]), k)):
            spots = sorted(layers[y][name])
            coords = ", ".join(f"({x},{z})" for x, z in spots[:24])
            more = "" if len(spots) <= 24 else f", …(+{len(spots) - 24} more)"
            out.append(f"- **{len(spots)}× {name}**: {coords}{more}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="a .litematic / .nbt / .json block source")
    ap.add_argument("--md", help="write layer markdown here (else stdout)")
    ap.add_argument("--placements", help="write place_block JSON here (else skipped)")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    blocks = normalize_origin(read_any(args.input))
    if not blocks:
        sys.exit("no non-air blocks found")

    if not args.no_validate:
        bad = validate(blocks, load_allowlist())
        if bad:
            sys.exit(f"ERROR: {len(bad)} block name(s) not in allowlist: {bad[:20]}")

    md = to_layer_markdown(blocks)
    if args.md:
        open(args.md, "w", encoding="utf-8").write(md + "\n")
        print(f"wrote layer markdown -> {args.md}", file=sys.stderr)
    else:
        print(md)

    if args.placements:
        json.dump(to_placements(blocks), open(args.placements, "w", encoding="utf-8"),
                  indent=1)
        print(f"wrote {len(blocks)} placements -> {args.placements}", file=sys.stderr)

    print(f"OK: {len(blocks)} blocks, {len({b[2] for b in blocks})} layers",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
