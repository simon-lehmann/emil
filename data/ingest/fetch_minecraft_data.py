#!/usr/bin/env python3
"""
fetch_minecraft_data.py — pull structured Minecraft facts from PrismarineJS/minecraft-data
(MIT) and turn them into (a) a name allowlist for validating ingested build-plans/scenarios
and (b) a few generated knowledge reference sheets for the RAG store.

WHY minecraft-data: it is the cleanest permissively-licensed source of *structured* facts
(item/block/entity names, food values, enchantments, biomes) and it is version-tagged.
This box's timeline runs Minecraft 26.2 (year-versioning), but the emil knowledge corpus
deliberately uses stable ~1.21-era Java as its factual baseline (see
data/datasets/knowledge/INDEX.md), so by default we auto-resolve the newest real release
minecraft-data fully carries (--version latest; falls back to the 1.21.11 pin if that
fails). Anything genuinely 26.2-specific is out of scope here and stays flagged as
unverified framing in the hand-authored sheets.

RECIPES AND LOOT ARE THE ONE EXCEPTION: those two generated sheets no longer come from
minecraft-data at all. They are built from data/mc/recipes.json / data/mc/loot_tables.json
— the server's OWN jar data, extracted by scripts/extract_mc_data.py from
server/data/cache/mojang_<ver>.jar. That is exact ground truth for the version Emil
actually plays (see data/mc/VERSION), and the bot loads that same recipes.json at startup
(bot/src/recipes.rs), so the recipe sheet can never contradict the body's live recipe
table the way a minecraft-data-1.21.11 sheet could. Re-run scripts/extract_mc_data.py
after a server upgrade, then this script, to refresh both.

Outputs (all under the repo, CPU/IO only — no GPU, no training):
  * data/ingest/raw/<version>/*.json        cached upstream JSON (gitignored)
  * data/ingest/item_names.json             the allowlist (snake_case names) used by
                                             schematic_to_buildplan.py / scenario review to
                                             confirm a block/item name actually exists.
  * data/datasets/knowledge/foods-reference.md
  * data/datasets/knowledge/enchantments-reference.md
  * data/datasets/knowledge/mobs-roster-reference.md
  * data/datasets/knowledge/recipes-reference.md   (from data/mc/recipes.json)
  * data/datasets/knowledge/loot-reference.md      (from data/mc/loot_tables.json)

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
# pinned to an older version dir than the requested one). Recipes are NOT here — the
# recipes-reference.md sheet is generated from the server's own data/mc/recipes.json instead
# (see module docstring), so we never fetch minecraft-data's recipes resource at all.
RESOURCES = ("items", "blocks", "entities", "foods", "enchantments", "biomes")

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


# --------------------------------------------------------------------------------------
# Recipes + loot: sourced from the server's own jar dump (data/mc/), NOT minecraft-data.
# See the module docstring for why. This keeps the two generators fully independent of the
# RESOURCES/data dict above; they load their own files.
# --------------------------------------------------------------------------------------
def _jar_version_note(version: str, dump_name: str) -> str:
    extra = (", and the bot loads this same file at startup (bot/src/recipes.rs), so this "
             "sheet cannot drift from the body's live recipe table"
             if dump_name == "recipes.json" else "")
    return (
        f"Version note: generated directly from the Minecraft {version} server's own jar "
        f"data (data/mc/{dump_name}), extracted by scripts/extract_mc_data.py from "
        "server/data/cache/mojang_<ver>.jar — see data/mc/VERSION. This is exact ground "
        f"truth for the version Emil actually plays, not a minecraft-data/wiki "
        f"approximation{extra}.\n"
    )


def _load_mc_dump(name: str) -> dict | None:
    path = os.path.join(REPO_ROOT, "data", "mc", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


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


# The server jar already stores one recipe PER wood species for species-specific outputs
# (e.g. a whole "oak_planks" recipe file and a separate "birch_planks" one), so — unlike
# minecraft-data's inShape collapsing — there is no alphabetical-representative bug to work
# around: _RECIPE_PICKS names the exact jar recipe key directly. What still needs collapsing
# is the INGREDIENT side: shared tags like `#minecraft:planks` or `#minecraft:stone_crafting_
# materials` legitimately accept any family member, and we want that shown as "any species'
# planks" (OakPlanks) rather than the raw tag name — matching the bot's own oak/cobblestone
# recipe-table phrasing (bot/src/recipes.rs).
_WOOD_SPECIES = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
                 "cherry", "pale_oak", "bamboo", "crimson", "warped")


def _canon_material(name: str) -> str:
    """Collapse a tag-family member to one canonical member so the sheet reads as "any
    species' planks/logs/cobble" instead of enumerating every tag member."""
    if name.endswith("_planks"):
        return "oak_planks"
    if name in {"cobblestone", "cobbled_deepslate", "blackstone"}:
        return "cobblestone"
    if (name.endswith(("_log", "_wood", "_stem", "_hyphae"))
            or name.startswith("stripped_")):
        return "oak_log"
    if name.endswith("_slab") and name[:-5] in _WOOD_SPECIES:
        return "oak_slab"
    return name


def _bare_id(s: str) -> str:
    return s[len("minecraft:"):] if s.startswith("minecraft:") else s


def _tag_members(tag: str, tags: dict, seen: set) -> list[str]:
    """Fully resolve a jar tag to raw (bare) item ids, following nested `#tag` refs."""
    if tag in seen:
        return []
    seen.add(tag)
    out: list[str] = []
    for entry in tags.get(tag, []):
        if entry.startswith("#"):
            out.extend(_tag_members(_bare_id(entry[1:]), tags, seen))
        else:
            out.append(_bare_id(entry))
    return out


def _resolve_ingredient(spec, tags: dict) -> list[str]:
    """One recipe cell (`"minecraft:x"`, `"#minecraft:tag"`, a list of either, or the
    legacy `{"item": ...}` form) -> the bare item ids it accepts."""
    if isinstance(spec, str):
        if spec.startswith("#"):
            return _tag_members(_bare_id(spec[1:]), tags, set())
        return [_bare_id(spec)]
    if isinstance(spec, list):
        out = []
        for s in spec:
            out.extend(_resolve_ingredient(s, tags))
        return out
    if isinstance(spec, dict) and "item" in spec:
        return _resolve_ingredient(spec["item"], tags)
    return []


def _display_ingredient(raw_ids: list[str]) -> str:
    canon = sorted({_canon_material(rid) for rid in raw_ids})
    return "/".join(_to_pascal(c) for c in canon)


def _jar_recipe_counts(rec: dict, tags: dict) -> dict[str, int] | None:
    """Ingredient -> count for one server-jar recipe (already the exact recipe the bot
    loads — no variant selection needed, unlike the old minecraft-data path)."""
    ty = rec.get("type")
    cells = []
    if ty == "minecraft:crafting_shaped":
        key = rec.get("key", {})
        for row in rec.get("pattern", []):
            for ch in row:
                if ch != " " and ch in key:
                    cells.append(key[ch])
    elif ty == "minecraft:crafting_shapeless":
        cells = rec.get("ingredients", [])
    elif ty == "minecraft:smelting" and "ingredient" in rec:
        cells = [rec["ingredient"]]
    else:
        return None
    counts: dict[str, int] = {}
    for spec in cells:
        raw = _resolve_ingredient(spec, tags)
        if not raw:
            continue
        label = _display_ingredient(raw)
        counts[label] = counts.get(label, 0) + 1
    return counts or None


def _fmt_jar_counts(counts: dict[str, int]) -> str:
    parts = [f"{n}× {label}" for label, n in
             sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return " + ".join(parts)


def gen_recipes(mc: dict) -> str:
    version = mc.get("version", "?")
    recipes = mc.get("recipes", {})
    tags = mc.get("tags", {})
    lines = ["# Crafting Recipe Reference (key progression items)", "",
             _jar_version_note(version, "recipes.json"), "",
             "### Notes",
             "- Ingredient counts are per single craft; `makes N` is the yield.",
             "- **`OakPlanks` stands for any wood species' planks; `Cobblestone` for any "
             "stone-tier cobble** (cobblestone / cobbled deepslate / blackstone). The "
             "recipe accepts any member of that family — oak/cobblestone are shown because "
             "that's what the bot's curated recipe table uses.",
             "- Names are in the bot's PascalCase form. The bot's own crafting knows only a "
             "small curated recipe table (early/mid game); recipes here beyond that table "
             "document the goal even when the result must be gathered, smelted or traded "
             "for instead of crafted directly.", "",
             "| Item | Ingredients | Makes |",
             "| --- | --- | --- |"]
    for name in _RECIPE_PICKS:
        rec = recipes.get(name)
        counts = _jar_recipe_counts(rec, tags) if rec else None
        if not counts:
            lines.append(f"| {_to_pascal(name)} | *(not a craft — gather/smelt/trade)* | — |")
            continue
        makes = rec.get("result", {}).get("count", 1)
        lines.append(f"| {_to_pascal(name)} | {_fmt_jar_counts(counts)} | {makes} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Loot: mob drops (entities/*) + key chest loot (chests/* top level, incl. nether fortress
# == chests/nether_bridge). village/* and trial_chambers/* subtrees are summarized rather
# than enumerated (14 + 13 near-duplicate variant tables) — full detail lives in
# data/mc/loot_tables.json itself. Block-drop tables ("grass drops itself") are out of
# scope for this sheet entirely.
# --------------------------------------------------------------------------------------
_IGNORED_LOOT_CONDITIONS = {"minecraft:killed_by_player"}


def _loot_set_count(entry: dict) -> tuple[float, float]:
    for fn in entry.get("functions", []) or []:
        if fn.get("function") == "minecraft:set_count":
            c = fn.get("count", 1)
            if isinstance(c, dict):
                return c.get("min", 1), c.get("max", 1)
            return c, c
    return 1, 1


def _loot_condition(conditions) -> tuple[float | None, bool]:
    """(probability, situational) from a pool's or entry's `conditions` list. `killed_by_
    player` is ignored (near-universal, not worth flagging on every combat drop); anything
    else that isn't a plain random-chance condition marks the drop situational rather than
    inventing a false percentage for it."""
    prob = None
    situational = False
    for cond in conditions or []:
        c = cond.get("condition", "")
        if c == "minecraft:random_chance":
            prob = cond.get("chance")
        elif c == "minecraft:random_chance_with_enchanted_bonus":
            prob = cond.get("unenchanted_chance")
        elif c in _IGNORED_LOOT_CONDITIONS:
            continue
        else:
            situational = True
    return prob, situational


def _flatten_loot_entries(entries) -> list[dict]:
    """All weight-carrying leaves: 'minecraft:item' AND 'minecraft:empty'. Empty entries
    roll nothing but their weight (default 1) is part of the pool's denominator — dropping
    them inflated every gated chance (ancient_city Ward printed 80% vs the real 5%) and made
    single-item-plus-empty pools render as guaranteed (bastion NetheriteUpgrade template,
    real 1/10). The rare 'minecraft:loot_table'/'tag'/'dynamic' entry types stay out of
    scope for this summary."""
    out = []
    for e in entries or []:
        ty = e.get("type", "")
        if ty in ("minecraft:item", "minecraft:empty"):
            out.append(e)
        elif ty in ("minecraft:alternatives", "minecraft:group", "minecraft:sequence"):
            out.extend(_flatten_loot_entries(e.get("entries", [])))
    return out


def _fmt_loot_range(mn: float, mx: float) -> str:
    mn, mx = max(0, int(mn)), max(0, int(mx))
    return f"{mn}" if mn == mx else f"{mn}-{mx}"


def _summarize_loot_table(table: dict) -> str:
    pools = table.get("pools") or []
    if not pools:
        return "no direct drops (special mechanic)"
    parts = []
    for pool in pools:
        leaves = _flatten_loot_entries(pool.get("entries", []))
        # Weight denominator spans EVERY leaf (items + empties); only item
        # leaves render. `len(leaves) > 1` (not item count) decides whether a
        # sole item is truly guaranteed — an empty sibling gates it.
        item_leaves = [e for e in leaves if e.get("type") == "minecraft:item"]
        if not item_leaves:
            continue
        pool_prob, pool_situational = _loot_condition(pool.get("conditions"))
        total_w = sum(e.get("weight", 1) for e in leaves) or 1
        items: list[tuple[str, float | None]] = []
        for e in item_leaves:
            name = _to_pascal(_bare_id(e["name"]))
            rng = _fmt_loot_range(*_loot_set_count(e))
            entry_prob, entry_situational = _loot_condition(e.get("conditions"))
            situational = pool_situational or entry_situational
            probs = [p for p in (pool_prob, entry_prob) if p is not None]
            frac = e.get("weight", 1) / total_w
            if situational:
                chance = None
            elif probs:
                chance = frac
                for p in probs:
                    chance *= p
            elif len(leaves) > 1:
                chance = frac
            else:
                chance = None  # sole entry, no gate at all: guaranteed
            label = name if rng == "1" else f"{name} {rng}"
            if situational:
                label += " (situational)"
            items.append((label, chance))
        # Merge identical (label, both-numeric-or-both-None) pairs by summing chance — the
        # jar commonly splits one logical drop into enchanted/unenchanted weighted variants.
        merged: dict[str, float | None] = {}
        order: list[str] = []
        for label, chance in items:
            if label not in merged:
                order.append(label)
                merged[label] = chance
            elif chance is not None and merged[label] is not None:
                merged[label] += chance
        parts.append(", ".join(
            f"{label} ({merged[label] * 100:.1f}%)" if merged[label] is not None else label
            for label in order))
    return "; ".join(parts)


def gen_loot(mc: dict) -> str:
    version = mc.get("version", "?")
    tables = mc.get("loot_tables", {})
    entities = sorted(k for k in tables if k.startswith("entities/"))
    chests = sorted(k for k in tables
                     if k.startswith("chests/") and "/" not in k[len("chests/"):])
    lines = ["# Loot Table Reference (mob drops + key chest loot)", "",
             _jar_version_note(version, "loot_tables.json"), "",
             "### How to read this",
             "- **Chance** is the probability of that item from a *single roll* of its "
             "pool (item weight ÷ the pool's total weight, times any explicit "
             "random-chance condition on the pool/entry). Multiple rolls per pool and the "
             "Looting enchantment's bonus rolls are NOT compounded into one number here — "
             "read it as per-roll odds, and expect roughly +1 to the count max and a small "
             "chance bump per Looting level on top.",
             "- No `(...%)` suffix at all = **guaranteed** every time (the pool's only "
             "entry, no gate).",
             "- **(situational)** = drops only under a specific condition this sheet "
             "doesn't reduce to a flat percentage (e.g. \"only if riding a chicken\", "
             "\"only from a charged creeper explosion\") — see data/mc/loot_tables.json "
             "for the exact predicate.",
             "- Sheep are collapsed to one row (`Sheep`, any color) — only the wool color "
             "differs across the 16 per-color loot tables.",
             "- Chest loot below is the top-level chest tables only (nether fortress = "
             "`nether_bridge`). Village per-profession loot (14 tables) and Trial Chambers "
             "reward tiers (13 tables) exist in the full dump "
             "(data/mc/loot_tables.json, keys `chests/village/*` / "
             "`chests/trial_chambers/*`) but aren't enumerated here.", "",
             "### Mob drops", "",
             "| Mob | Drops |", "| --- | --- |"]
    # Group by display name so plain "sheep" (mutton, on death) and the 16 per-color
    # "sheep/<color>" tables (wool, collapsed to one white-wool representative) merge into
    # a single Sheep row instead of two.
    grouped: dict[str, list[str]] = {}
    seen_sheep_color = False
    for key in entities:
        if key.startswith("entities/sheep/"):
            if seen_sheep_color:
                continue
            seen_sheep_color = True
            base, table = "sheep", tables["entities/sheep/white"]
        else:
            base, table = _bare_id(key[len("entities/"):]), tables[key]
        grouped.setdefault(_to_pascal(base), []).append(_summarize_loot_table(table))
    for name, summaries in grouped.items():
        lines.append(f"| {name} | {'; '.join(summaries)} |")
    lines += ["", "### Key chest loot (structures)", "",
              "| Structure | Loot |", "| --- | --- |"]
    for key in chests:
        name = _to_pascal(_bare_id(key[len("chests/"):]))
        lines.append(f"| {name} | {_summarize_loot_table(tables[key])} |")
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
              f"not writing item_names.json or generated sheets", file=sys.stderr)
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

    # Generated knowledge sheets (minecraft-data sourced). These land at the TOP
    # level of the knowledge dir: KnowledgeStore::open walks it with a flat
    # read_dir and never descends, so a sheet in a subdirectory is silently
    # unretrievable (the gen/ era of these five sheets was never recalled once).
    gen_dir = os.path.join(REPO_ROOT, "data", "datasets", "knowledge")
    os.makedirs(gen_dir, exist_ok=True)
    sheets = {
        "foods-reference.md": gen_foods,
        "enchantments-reference.md": gen_enchantments,
        "mobs-roster-reference.md": gen_mobs,
    }
    for fname, fn in sheets.items():
        try:
            md = fn(version, data)
        except Exception as exc:  # noqa: BLE001 — one bad sheet shouldn't kill the rest
            print(f"WARN: failed to build {fname}: {exc}", file=sys.stderr)
            continue
        with open(os.path.join(gen_dir, fname), "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote knowledge sheet -> {fname}")

    # Generated knowledge sheets (server-jar sourced — see module docstring)
    jar_sheets = {
        "recipes-reference.md": ("recipes.json", gen_recipes),
        "loot-reference.md": ("loot_tables.json", gen_loot),
    }
    for fname, (dump_name, fn) in jar_sheets.items():
        mc = _load_mc_dump(dump_name)
        if mc is None:
            print(f"WARN: data/mc/{dump_name} missing; skipping {fname} "
                  f"(run scripts/extract_mc_data.py first)", file=sys.stderr)
            continue
        try:
            md = fn(mc)
        except Exception as exc:  # noqa: BLE001 — one bad sheet shouldn't kill the rest
            print(f"WARN: failed to build {fname}: {exc}", file=sys.stderr)
            continue
        with open(os.path.join(gen_dir, fname), "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote knowledge sheet -> {fname} (from data/mc/{dump_name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
