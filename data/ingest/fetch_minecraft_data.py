#!/usr/bin/env python3
"""
fetch_minecraft_data.py — pull structured Minecraft facts from PrismarineJS/minecraft-data
(MIT) and turn them into (a) a name allowlist for validating ingested build-plans/scenarios
and (b) a few generated knowledge reference sheets for the RAG store.

WHY minecraft-data: it is the cleanest permissively-licensed source of *structured* facts
(item/block/entity names, recipes, food values, enchantments, biomes) and it is
version-tagged. This box's timeline runs Minecraft 26.2 (year-versioning), but the emil
knowledge corpus deliberately uses stable ~1.21-era Java as its factual baseline (see
data/datasets/knowledge/INDEX.md), so by default we auto-resolve the newest real release
minecraft-data fully carries (--version latest; falls back to the 1.21.11 pin if that
fails). Anything genuinely 26.2-specific is out of scope here and stays flagged as
unverified framing in the hand-authored sheets.

Outputs (all under the repo, CPU/IO only — no GPU, no training):
  * data/ingest/raw/<version>/*.json        cached upstream JSON (gitignored)
  * data/ingest/item_names.json             the allowlist (snake_case names) used by
                                             schematic_to_buildplan.py / scenario review to
                                             confirm a block/item name actually exists.
  * data/datasets/knowledge/gen/recipes-reference.md
  * data/datasets/knowledge/gen/foods-reference.md
  * data/datasets/knowledge/gen/enchantments-reference.md
  * data/datasets/knowledge/gen/mobs-roster-reference.md

NAME CONVENTION: minecraft-data uses snake_case, no namespace ("oak_planks"). The bot serves
and resolves azalea's PascalCase Debug form ("OakPlanks") via fold_name() -> from_str()
(bot/src/skills.rs). fold_name lowercases + snake_cases, so the snake_case set here is
exactly the post-fold vocabulary: to validate a PascalCase plan name, fold it and check
membership in item_names.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

RAW_BASE = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Resources we consume. minecraft-data resolves each via dataPaths.json (a resource can be
# pinned to an older version dir than the requested one — e.g. recipes for 1.21.x).
RESOURCES = ("items", "blocks", "entities", "foods", "enchantments", "biomes", "recipes")

# Pinned fallback when --version latest can't be resolved (network down, dataPaths moved).
FALLBACK_VERSION = "1.21.11"


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as fh:  # noqa: S310 (fixed trusted host)
        return json.loads(fh.read().decode("utf-8"))


def _release_key(version: str) -> tuple[int, ...] | None:
    """Numeric per-dot-segment sort key so 1.21.9 < 1.21.11; None for snapshots and other
    non-release identifiers ('24w14a', '1.21.5-rc1'), which we never want to pull."""
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        return None
    return tuple(int(p) for p in version.split("."))


def resolve_latest() -> tuple[str, dict] | None:
    """Newest release version whose dataPaths.json entry provides EVERY resource this
    script fetches. Returns (version, pc paths table) so the caller can reuse the table,
    or None when dataPaths.json can't be fetched / nothing qualifies."""
    try:
        paths = _get_json(f"{RAW_BASE}/dataPaths.json")["pc"]
    except Exception as exc:  # noqa: BLE001 — any failure means: fall back to the pin
        print(f"WARN: could not fetch dataPaths.json ({exc})", file=sys.stderr)
        return None
    best = None
    for ver, res_paths in paths.items():
        key = _release_key(ver)
        if key is None or not all(res_paths.get(r) for r in RESOURCES):
            continue
        if best is None or key > best[0]:
            best = (key, ver)
    return (best[1], paths) if best else None


def latest_cached_version(raw_root: str) -> str | None:
    """Newest fully-populated cache dir under raw/ (every resource JSON present)."""
    best = None
    for ver in (os.listdir(raw_root) if os.path.isdir(raw_root) else []):
        key = _release_key(ver)
        if key is None or not all(os.path.exists(os.path.join(raw_root, ver, f"{r}.json"))
                                  for r in RESOURCES):
            continue
        if best is None or key > best[0]:
            best = (key, ver)
    return best[1] if best else None


def resolve_paths(version: str, paths: dict | None = None) -> dict:
    """Map each resource -> its actual pc/<dir> per minecraft-data's dataPaths.json."""
    if paths is None:
        paths = _get_json(f"{RAW_BASE}/dataPaths.json")["pc"]
    if version not in paths:
        avail = sorted(v for v in paths if v.startswith("1.21"))
        sys.exit(f"version {version!r} not in minecraft-data; 1.21.x available: {avail}")
    return paths[version]


def fetch_all(version: str, raw_dir: str, paths: dict | None = None) -> dict:
    os.makedirs(raw_dir, exist_ok=True)
    paths = resolve_paths(version, paths)
    data = {}
    for res in RESOURCES:
        sub = paths.get(res)
        if not sub:
            print(f"WARN: no path for {res} at {version}; skipping", file=sys.stderr)
            continue
        obj = _get_json(f"{RAW_BASE}/{sub}/{res}.json")
        with open(os.path.join(raw_dir, f"{res}.json"), "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
        data[res] = obj
        print(f"  fetched {res} ({sub}): "
              f"{len(obj)} entries", file=sys.stderr)
    return data


# --------------------------------------------------------------------------------------
# Allowlist
# --------------------------------------------------------------------------------------
def build_allowlist(version: str, data: dict) -> dict:
    items = sorted({i["name"] for i in data.get("items", [])})
    blocks = sorted({b["name"] for b in data.get("blocks", [])})
    entities = sorted({e["name"] for e in data.get("entities", [])})
    return {
        "_note": ("snake_case names from PrismarineJS/minecraft-data (MIT). To validate a "
                  "PascalCase plan/scenario name, fold it to snake_case (bot fold_name) and "
                  "check membership. 'placeable' = items ∪ blocks."),
        "source": "PrismarineJS/minecraft-data",
        "minecraft_data_version": version,
        "items": items,
        "blocks": blocks,
        "entities": entities,
        "placeable": sorted(set(items) | set(blocks)),
    }


def merge_azalea_registry(allow: dict, path: str, auto: bool = False) -> None:
    """Union azalea's registry names ({"items":[...],"blocks":[...],"entities":[...]},
    snake_case) into the allowlist in place. Same file format — consumers
    (schematic_to_buildplan.py) keep reading items/blocks/entities/placeable as sorted
    snake_case lists; this only widens the sets to names azalea knows."""
    if not os.path.exists(path):
        print(f"WARN: --azalea-registry {path} not found; skipping", file=sys.stderr)
        return
    reg = json.load(open(path, encoding="utf-8"))
    deltas = []
    for kind in ("items", "blocks", "entities"):
        merged = sorted(set(allow[kind]) | set(reg.get(kind) or []))
        deltas.append(f"+{len(merged) - len(allow[kind])} {kind}")
        allow[kind] = merged
    allow["placeable"] = sorted(set(allow["items"]) | set(allow["blocks"]))
    print(f"{'auto-merged (default)' if auto else 'merged'} azalea registry {path}: "
          f"{', '.join(deltas)}", file=sys.stderr)


# --------------------------------------------------------------------------------------
# Markdown generation. Every sheet carries the corpus version-note so RAG chunks stay
# self-describing and consistent with the hand-authored sheets.
# --------------------------------------------------------------------------------------
def _version_note(version: str) -> str:
    return (
        "Version note: generated from PrismarineJS/minecraft-data (MIT) at Java "
        f"`{version}`. This server runs Minecraft 26.2, but the emil knowledge corpus uses "
        "stable ~1.21-era Java mechanics as its factual baseline (see INDEX.md); these "
        "numbers are reliable current-Java facts. Any claim specifically about a 26.2 "
        "change is out of scope for this generated sheet.\n"
    )


def _to_pascal(snake: str) -> str:
    return "".join(p.capitalize() for p in snake.split("_"))


def gen_foods(version: str, data: dict) -> str:
    foods = sorted(data.get("foods", []), key=lambda f: (-f["foodPoints"], f["name"]))
    lines = ["# Food & Saturation Reference", "", _version_note(version), "",
             "### How to read this",
             "- **Hunger** restored is in half-drumsticks (foodPoints); 20 = full bar.",
             "- **Saturation** is the hidden buffer drained before hunger drops; high-"
             "saturation foods keep you fed far longer per point of hunger.",
             "- Rule of thumb: cooked meats and golden foods are the best "
             "hunger-per-saturation value; prioritise them for long trips and the End "
             "fight.", "",
             "### Food values (best hunger first)",
             "",
             "| Food | Hunger | Saturation | Sat. ratio |",
             "| --- | --- | --- | --- |"]
    for f in foods:
        lines.append(f"| {_to_pascal(f['name'])} | {f['foodPoints']:g} | "
                     f"{f['saturation']:g} | {f.get('saturationRatio', 0):g} |")
    return "\n".join(lines) + "\n"


def gen_enchantments(version: str, data: dict) -> str:
    ench = {e["name"]: e for e in data.get("enchantments", [])}
    order = sorted(ench.values(), key=lambda e: (e["category"], e["name"]))
    lines = ["# Enchantment Reference", "", _version_note(version), "",
             "### How enchanting works (summary)",
             "- Enchant at an enchanting table; surround it with up to 15 bookshelves "
             "(1-block gap) to reach level-30 enchants. Each attempt costs XP levels + 1–3 "
             "lapis lazuli.",
             "- **Treasure** enchants (marked below) cannot be gotten from the table — only "
             "from villager trades, loot, or fishing.",
             "- **Curses** are downsides you don't want; **incompatible** enchants can't "
             "coexist on one item (combine via anvil fails).", "",
             "### Enchantments by slot",
             "",
             "| Enchantment | Applies to | Max lvl | Treasure | Curse | Incompatible with |",
             "| --- | --- | --- | --- | --- | --- |"]
    for e in order:
        excl = ", ".join(_to_pascal(x) for x in e.get("exclude", [])) or "—"
        lines.append(
            f"| {_to_pascal(e['name'])} | {e['category'].replace('_', ' ')} | "
            f"{e['maxLevel']} | {'yes' if e['treasureOnly'] else 'no'} | "
            f"{'yes' if e['curse'] else 'no'} | {excl} |")
    return "\n".join(lines) + "\n"


def gen_mobs(version: str, data: dict) -> str:
    ents = data.get("entities", [])
    by_cat: dict[str, list] = {}
    for e in ents:
        by_cat.setdefault(e.get("category", "Other"), []).append(e)
    # Categories most relevant to survival threat/awareness first.
    priority = ["Hostile mobs", "Passive mobs", "Neutral mobs", "Water creatures",
                "UNKNOWN", "Other"]
    cats = [c for c in priority if c in by_cat] + \
           [c for c in sorted(by_cat) if c not in priority]
    lines = ["# Mob Roster Reference", "", _version_note(version), "",
             "### Scope",
             "- This is the **roster** (which mobs exist, their category and hitbox size) "
             "from minecraft-data. Combat numbers (health, damage, XP, spawn light) are "
             "NOT in this source — see the hand-authored threats/combat sheet for those.",
             "- Hitbox size (width × height) matters for farm/shelter design and for "
             "whether a mob fits through a gap.", ""]
    for cat in cats:
        rows = sorted(by_cat[cat], key=lambda e: e["name"])
        lines.append(f"### {cat}")
        lines.append("")
        lines.append("| Mob | Width | Height |")
        lines.append("| --- | --- | --- |")
        for e in rows:
            lines.append(f"| {_to_pascal(e['name'])} | {e.get('width', '?'):g} | "
                         f"{e.get('height', '?'):g} |")
        lines.append("")
    return "\n".join(lines) + "\n"


# Curated progression items worth an explicit recipe line. Kept close to the bot's own
# RECIPES table (bot/src/skills.rs) plus the key gear/utility items an agent needs.
_RECIPE_PICKS = [
    "oak_planks", "stick", "crafting_table", "furnace", "chest", "torch", "ladder",
    "wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "diamond_pickaxe",
    "wooden_axe", "stone_axe", "iron_axe",
    "wooden_sword", "stone_sword", "iron_sword", "diamond_sword",
    "shield", "bucket", "flint_and_steel", "shears", "bow", "arrow",
    "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots",
    "iron_block", "brewing_stand", "blaze_powder", "ender_eye", "ender_chest",
    "enchanting_table", "bookshelf", "book", "anvil", "white_bed", "hopper", "composter",
    "cauldron", "campfire", "end_crystal", "glass", "smooth_stone",
]


# minecraft-data lists one recipe VARIANT per accepted tag material (e.g. 12–13 stick
# variants, one per plank/bamboo type; 3 furnace variants for cobblestone/cobbled_deepslate/
# blackstone), and its `inShape` names a single representative — alphabetically first, i.e.
# cherry_planks, cobbled_deepslate. Rendering recs[0] blindly therefore prints WRONG recipes
# ("Stick = 2× CherryPlanks", "Furnace = 8× CobbledDeepslate"). We collapse tag families to a
# canonical member and pick the dominant normalized variant so the sheet reads truthfully and
# matches the bot's own oak/cobblestone recipe table (bot/src/skills.rs).
_WOOD_SPECIES = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
                 "cherry", "pale_oak", "bamboo", "crimson", "warped")


def _canon_material(name: str) -> str:
    """Collapse a tag-family member to the canonical member the bot's recipe table uses, so
    the sheet reads truthfully instead of printing the alphabetically-first representative
    minecraft-data happens to store."""
    if name.endswith("_planks"):
        return "oak_planks"
    if name in {"cobblestone", "cobbled_deepslate", "blackstone"}:
        return "cobblestone"
    # any-log tag (logs / stems / hyphae / stripped or bark variants)
    if (name.endswith(("_log", "_wood", "_stem", "_hyphae"))
            or name.startswith("stripped_")):
        return "oak_log"
    # any wooden-slab tag (guard against stone/other slabs by requiring a wood prefix)
    if name.endswith("_slab") and name[:-5] in _WOOD_SPECIES:
        return "oak_slab"
    return name


def _recipe_counts(rec: dict, id2name: dict) -> dict[str, int] | None:
    """Normalized ingredient-count map for one recipe variant (families collapsed)."""
    cells = []
    if "inShape" in rec:
        for row in rec["inShape"]:
            cells.extend(row)
    elif "ingredients" in rec:
        cells = list(rec["ingredients"])
    else:
        return None
    counts: dict[str, int] = {}
    for c in cells:
        if c is None:
            continue
        cid = c["id"] if isinstance(c, dict) else c
        if cid is None:
            continue
        counts[_canon_material(id2name.get(cid, f"id{cid}"))] = \
            counts.get(_canon_material(id2name.get(cid, f"id{cid}")), 0) + 1
    return counts or None


def _dominant_recipe(recs: list, id2name: dict) -> tuple[dict[str, int], int] | None:
    """Pick the most common normalized variant across all listed recipe alternatives.
    Returns (ingredient counts, yield). The mode is the tag-family recipe (e.g. the plank
    variants outvote a lone bamboo alternative)."""
    sig_count: dict[tuple, int] = {}
    sig_data: dict[tuple, tuple] = {}
    for rec in recs:
        counts = _recipe_counts(rec, id2name)
        if not counts:
            continue
        sig = tuple(sorted(counts.items()))
        sig_count[sig] = sig_count.get(sig, 0) + 1
        sig_data[sig] = (counts, rec.get("result", {}).get("count", 1))
    if not sig_count:
        return None
    best = max(sig_count, key=lambda s: sig_count[s])
    return sig_data[best]


def _fmt_counts(counts: dict[str, int]) -> str:
    parts = [f"{n}× {_to_pascal(name)}" for name, n in
             sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return " + ".join(parts)


def gen_recipes(version: str, data: dict) -> str:
    id2name = {i["id"]: i["name"] for i in data.get("items", [])}
    name2id = {v: k for k, v in id2name.items()}
    recipes = data.get("recipes", {})
    lines = ["# Crafting Recipe Reference (key progression items)", "",
             _version_note(version), "",
             "### Notes",
             "- Ingredient counts are per single craft; `makes N` is the yield.",
             "- **`OakPlanks` stands for any wood's planks; `Cobblestone` for any stone-tier "
             "cobble** (cobblestone / cobbled deepslate / blackstone). The recipe accepts any "
             "member of that family — oak/cobblestone are shown because that's what the bot's "
             "curated recipe table uses.",
             "- Names are in the bot's PascalCase form. `craft` in the tool vocabulary only "
             "knows a small curated recipe table (early/mid game); recipes here beyond that "
             "table document the goal even when the agent must gather/smelt/trade the result "
             "instead of crafting it directly.", "",
             "| Item | Ingredients | Makes |",
             "| --- | --- | --- |"]
    for name in _RECIPE_PICKS:
        iid = name2id.get(name)
        recs = (recipes.get(str(iid)) or recipes.get(iid)) if iid is not None else None
        dom = _dominant_recipe(recs, id2name) if recs else None
        if not dom:
            lines.append(f"| {_to_pascal(name)} | *(not a craft — gather/smelt/trade)* | — |")
            continue
        counts, makes = dom
        lines.append(f"| {_to_pascal(name)} | {_fmt_counts(counts)} | {makes} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="latest",
                    help="minecraft-data pc version to pull, or 'latest' to auto-resolve "
                         "the newest release carrying every resource (default: latest)")
    ap.add_argument("--offline", action="store_true",
                    help="skip download; reuse cached data/ingest/raw/<version>/*.json")
    ap.add_argument("--azalea-registry", metavar="PATH",
                    help="azalea registry dump ({'items':[...],'blocks':[...],"
                         "'entities':[...]}, snake_case) to union into the allowlist "
                         "(default: raw/azalea/registry.json if present; pass '' or "
                         "--no-azalea-registry to disable)")
    ap.add_argument("--no-azalea-registry", action="store_true",
                    help="skip the azalea-registry union even if the default dump exists")
    args = ap.parse_args()

    version = args.version
    raw_root = os.path.join(REPO_ROOT, "data", "ingest", "raw")
    if args.offline:
        if version == "latest":
            version = latest_cached_version(raw_root)
            if not version:
                sys.exit(f"--offline latest, but no fully-populated cache under {raw_root}")
        print(f"resolved version: {version} (offline cache)", flush=True)
        raw_dir = os.path.join(raw_root, version)
        data = {}
        for res in RESOURCES:
            p = os.path.join(raw_dir, f"{res}.json")
            if os.path.exists(p):
                data[res] = json.load(open(p, encoding="utf-8"))
        if not data:
            sys.exit(f"--offline but no cache at {raw_dir}")
    else:
        paths = None
        if version == "latest":
            latest = resolve_latest()
            if latest:
                version, paths = latest
            else:
                print(f"WARN: could not resolve latest release; falling back to pinned "
                      f"{FALLBACK_VERSION}", file=sys.stderr)
                version = FALLBACK_VERSION
        print(f"resolved version: {version}", flush=True)
        raw_dir = os.path.join(raw_root, version)
        print(f"fetching minecraft-data pc/{version} ...", file=sys.stderr)
        try:
            data = fetch_all(version, raw_dir, paths)
        except OSError as exc:
            hint = (f"; cache exists — try: --offline --version {version}"
                    if os.path.isdir(raw_dir) else "; try --offline if you have a cache")
            sys.exit(f"ERROR: network failure fetching minecraft-data for {version} "
                     f"({exc}){hint}")

    # Guard: a partial cache or a version missing a resource must never silently produce
    # an empty allowlist / header-only sheets. Refuse to overwrite anything.
    missing = [r for r in RESOURCES if not data.get(r)]
    if missing:
        print(f"ERROR: missing/empty resources for {version}: {', '.join(missing)}; "
              f"not writing item_names.json or gen/ sheets", file=sys.stderr)
        return 2

    # Allowlist. The azalea union is sticky-by-default: a flagless run picks up the
    # standard registry dump if present, so it can't silently clobber a merged allowlist.
    allow = build_allowlist(version, data)
    az_path = args.azalea_registry
    if az_path is None and not args.no_azalea_registry:
        default_az = os.path.join(raw_root, "azalea", "registry.json")
        if os.path.exists(default_az):
            az_path = default_az
    if az_path and not args.no_azalea_registry:
        merge_azalea_registry(allow, az_path, auto=args.azalea_registry is None)
    allow_path = os.path.join(REPO_ROOT, "data", "ingest", "item_names.json")
    with open(allow_path, "w", encoding="utf-8") as fh:
        json.dump(allow, fh, indent=1)
    print(f"wrote allowlist: {len(allow['items'])} items, {len(allow['blocks'])} blocks, "
          f"{len(allow['entities'])} entities -> {allow_path}")

    # Generated knowledge sheets
    gen_dir = os.path.join(REPO_ROOT, "data", "datasets", "knowledge", "gen")
    os.makedirs(gen_dir, exist_ok=True)
    sheets = {
        "foods-reference.md": gen_foods,
        "enchantments-reference.md": gen_enchantments,
        "mobs-roster-reference.md": gen_mobs,
        "recipes-reference.md": gen_recipes,
    }
    for fname, fn in sheets.items():
        try:
            md = fn(version, data)
        except Exception as exc:  # noqa: BLE001 — one bad sheet shouldn't kill the rest
            print(f"WARN: failed to build {fname}: {exc}", file=sys.stderr)
            continue
        with open(os.path.join(gen_dir, fname), "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote knowledge sheet -> gen/{fname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
