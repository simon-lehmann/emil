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
knowledge sheet (data/datasets/knowledge/loot-reference.md via
data/ingest/fetch_minecraft_data.py). Re-run after a server upgrade:

    python3 scripts/extract_mc_data.py                # default container 'minecraft'
    python3 scripts/extract_mc_data.py mc-training    # or any container name
    python3 scripts/extract_mc_data.py --jar /path/to/mojang_<ver>.jar  # no docker needed

Writes:
  data/mc/recipes.json      {"version", "recipes": {name: raw}, "tags": {name: [ids]}}
  data/mc/block_tags.json   {"version", "tags": {name: [ids]}}
  data/mc/loot_tables.json  {"version", "loot_tables": {path: raw}}
  data/mc/advancements.json {"version", "advancements": [path, ...],
                             "criteria": {path: {"criteria": {...}, "requirements": [[...]]}}}
  data/mc/stats.json        {"version", "stat_types": [...], "custom_stats": [...]}
  data/mc/registries.json   {"version", "sources": {...}, "registries": {name: [ids]}}
  data/mc/tags.json         {"version", "tags": {registry: {name: [values]}}}
  data/mc/VERSION           bare version string (e.g. "26.2")
Names/paths are bare (no 'minecraft:' prefix, no .json suffix); payloads are
verbatim jar JSON. Tag values keep their `#minecraft:other_tag` references
verbatim — the Rust loaders resolve them (nested, cycle-guarded), so a value
list here is exactly what the jar shipped.

The last two exist for train/stages/lint_stages.py, which had no way to check
either and said so in its own comments (2026-08-02, BREADTH_PLAN W0 verify):

  * ADVANCEMENTS. `advancement query` does not exist on this generation and an
    id the server does not know answers "Test failed" rather than erroring, so a
    typo in an `advancement` milestone is a predicate that can never fire and
    NOTHING downstream can see it. The ids are ordinary datapack files in the
    jar (data/minecraft/advancement/**.json), so the list is free.

    2026-08-02: the linter's question grew a second half — "is this advancement
    ALREADY GRANTED when the go signal fires". An unknown id and an ungranted id
    both answer "Test failed", so `--dry-scaffold` cannot separate them and lint
    time is the only place the question can be asked; asking it needs the
    CRITERIA, not just the paths. `lint_stages.py:load_advancement_specs()` was
    therefore reading them straight out of the bundler jar under
    `server/data/cache/`, which is GITIGNORED — so on a fresh clone the rule
    degraded to `R2.advancement_criteria_unavailable` and the one predicate with
    no downstream catcher went unchecked, silently. The `criteria` block below
    closes that: same walk, same 1688 files, payload kept VERBATIM
    (`{"criteria": {name: {trigger, conditions}}, "requirements": [[name, …]]}`,
    vanilla's own AND-of-ORs matrix). The `advancements` list is untouched and
    still answers the existence question on its own, so a consumer that only
    wants ids reads exactly what it read before.
  * STAT CRITERIA. Scoreboard criteria are the substance of most completion
    predicates and they name items, blocks and entities in a rigid grammar
    (`minecraft.<stat_type>:minecraft.<name>`). The stat types and the custom
    stat ids are not datapack data — they are registered in code — but they ARE
    string literals in net/minecraft/stats/Stats.class, and the jar on this box
    is Mojang-mapped, so they can be read exactly out of the class file's
    constant pool: only UTF8 entries referenced by a CONSTANT_String (tag 8) are
    `ldc` literals, which is what separates `jump` (a stat) from `formatter` (a
    field name). Nine of the literals are the stat TYPES and the rest are the
    custom stat ids; the split is stated below rather than guessed, and the
    extraction asserts every one of the nine was found. (2026-08-02: the
    registries dump below now confirms that split against the server's own
    `stat_type` / `custom_stat` registries — both sets match exactly, and
    `_check_report_against_jar` asserts it on every run.)

REGISTRIES (added 2026-08-02, W0_REPORT §9.4 / BREADTH_PLAN B4)
--------------------------------------------------------------
Everything above is DATAPACK data, and datapack data cannot answer "does this
id exist". A block with no loot table and in no block tag (`wall_torch`), an
item in no recipe, no loot table and no item tag (every spawn egg,
`dragon_breath`), an entity that drops nothing when it dies (every boat, raft
and minecart) are all invisible to it — while a recipe FILENAME
(`red_dye_from_tulip`) looks exactly like an item id. Measured against the real
26.2 registries, the guessed universe was wrong in both directions at once: 92
real items / 10 real blocks / 31 real entity types refused, 706 non-existent
item ids accepted. A gate that rejects correct input is worse than the hole it
closed, so the guessing stops here.

The complete registries are a REPORT the server jar generates about itself:

    java -DbundlerMainClass=net.minecraft.data.Main -jar mojang_<ver>.jar --reports

26.2 class files are version 69, so that needs Java 25 and this box has only
OpenJDK 8. The `--reports` path therefore runs the generator in an
`eclipse-temurin:25-jre` container (CPU only, --rm, non-root, the jar mounted
read-only); nothing is installed on the host, because `openjdk-21` outranks
Java 8 in update-alternatives and would silently become the default `java`.

Two registries are NOT in that report, and that is not an oversight: structures
and enchantments became DATAPACK registries in 1.21+, so they are ordinary JSON
inside the jar (`data/minecraft/worldgen/structure/`,
`data/minecraft/enchantment/`) and are walked exactly the way advancements
already are. `locate:<structure>` sites need those ids, so "the code report
does not carry it" would have left the hole open.

    python3 scripts/extract_mc_data.py                    # run the generator if it can
    python3 scripts/extract_mc_data.py --reports          # REQUIRE it; fail loudly
    python3 scripts/extract_mc_data.py --no-reports       # datapack dumps only
    python3 scripts/extract_mc_data.py --reports-cache P  # read an existing report JSON
"""
import argparse
import io
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_RECIPES = REPO / "data" / "mc" / "recipes.json"
OUT_BLOCK_TAGS = REPO / "data" / "mc" / "block_tags.json"
OUT_LOOT = REPO / "data" / "mc" / "loot_tables.json"
OUT_ADVANCEMENTS = REPO / "data" / "mc" / "advancements.json"
OUT_STATS = REPO / "data" / "mc" / "stats.json"
OUT_REGISTRIES = REPO / "data" / "mc" / "registries.json"
OUT_TAGS = REPO / "data" / "mc" / "tags.json"
OUT_VERSION = REPO / "data" / "mc" / "VERSION"

ADVANCEMENT_PREFIX = "data/minecraft/advancement/"

STATS_CLASS = "net/minecraft/stats/Stats.class"

# ---- the registries dump ---------------------------------------------------
#
# ONE file, not items.json + blocks.json + entities.json + …. Twenty-odd
# id lists whose only question is "does this name exist" are one concern with
# one provenance and one version stamp; splitting them would mean twenty
# `read()` calls in the linter and twenty chances for one of them to be stale
# against the others. The existing dumps are split because each carries a
# different SHAPE (raw recipe JSON, tag member lists, loot trees) and different
# readers (the Rust bot reads recipes.json and block_tags.json and must not pay
# for the rest); the registries are all the same shape and one reader.
#
# The payload is bare ids only — no protocol ids, no `default` markers. The
# numeric ids are a wire-protocol detail that changes every version and nothing
# in this repo speaks the protocol; keeping them would have quadrupled the file
# for zero readers. Ids are namespace-stripped (`minecraft:oak_boat` →
# `oak_boat`) to match every other dump in data/mc/; a non-`minecraft` id (there
# are none in vanilla) is kept whole so it can never collide with a bare one.

# From generated/reports/registries.json — registries that live in CODE and are
# therefore unreachable from the jar's datapack JSON. Each one is here because a
# stage scaffold command, a milestone spec or a scoreboard criterion can name
# it; this is not "every registry in the report" (there are 95, most of them
# type registries for JSON dispatch that no scenario can reference).
CODE_REGISTRIES = (
    # The three false-positive families of W0_REPORT §9.4: `give`/`clear`,
    # `setblock`/`fill`/`execute if block`, `summon`/`kill @e[type=]`.
    "item",
    "block",
    "entity_type",
    # The three the previous wave called uncheckable: `particle`, `playsound`,
    # `effect give|clear`.
    "particle_type",
    "sound_event",
    "mob_effect",
    # `give … potion_contents={potion:…}`, `attribute <target> <attr>`,
    # `gamerule <rule>`.
    "potion",
    "attribute",
    "game_rule",
    # Independent ground truth for stats.json, whose split between the two is
    # hand-named against a class constant pool. Checked, not just stored.
    "stat_type",
    "custom_stat",
    # `data merge entity … {VillagerData:{profession:…}}`.
    "villager_profession",
    # The 111 item COMPONENT ids — the `[...]` payload of an item stack in 26.2
    # (`give @s minecraft:diamond_sword[minecraft:enchantments={…}]`,
    # `minecraft:damage=5`, `minecraft:custom_name=…`). Added 2026-08-02,
    # W0_REPORT §10.4.1: components are the ONLY way to hand enchanted, damaged
    # or named gear on this generation, and 110 of the 111 were fatal in a
    # scaffold row because nothing in data/mc/ carried them, which made
    # `brew_enchant` and every enchanted-gear kit unauthorable. The ids exist
    # here now; whether the linter resolves them per-position is its business.
    "data_component_type",
)

# Registries that moved OUT of code into datapacks in 1.21+, so the code report
# does not carry them at all. They are plain JSON files in the jar, keyed by
# path exactly like advancements. `structure` is load-bearing: `site:
# locate:<structure>` names one, and `locate structure` also takes a `#tag`.
DATAPACK_REGISTRIES = {
    "structure": "data/minecraft/worldgen/structure/",
    "structure_tag": "data/minecraft/tags/worldgen/structure/",
    "biome": "data/minecraft/worldgen/biome/",
    "biome_tag": "data/minecraft/tags/worldgen/biome/",
    "enchantment": "data/minecraft/enchantment/",
    "damage_type": "data/minecraft/damage_type/",
}

# ---- the tag dump ----------------------------------------------------------
#
# EVERY tag namespace the jar ships, members included. Added 2026-08-02,
# W0_REPORT §10.4.2: a `#tag` in a scaffold row was checked against BLOCK tags
# alone, so `kill @e[type=#minecraft:skeletons]` was refused with a message
# naming the wrong registry, and 449 real 26.2 tags outside the block namespace
# — all 48 `entity_type` tags, the husbandry feeding tags, `#minecraft:arrows`,
# 33 damage_type, 22 enchantment — could not appear in a scenario at all.
#
# WHY A NEW FILE RATHER THAN A WIDENED OLD ONE. Two tag namespaces already have
# homes and both are read by the RUST bot: `block_tags.json` (controls.rs, the
# interaction families) and `recipes.json`'s `tags` block (recipes.rs, the item
# tags). Those two are the tree's ground truth and this dump may not rewrite
# them — but leaving the other 18 namespaces to be found in three different
# files with two different shapes is exactly how the checker got hardened
# against the wrong registry in the first place. So: ONE file that answers "what
# tags exist, in which registry, containing what", keyed by the registry the
# GAME names (`entity_type`, `worldgen/structure`) because it is the position in
# a command that decides which registry a `#tag` is resolved against.
#
# The overlap with the two older dumps is real and is made a CHECKED INVARIANT
# rather than a staleness risk: `_check_tags_against_dumps` refuses to write
# anything unless `tags["block"]` is identical to `block_tags.json`'s payload
# and `tags["item"]` identical to `recipes.json`'s, and unless the two tag id
# lists already in `registries.json` (`structure_tag`, `biome_tag`) name the
# same tags. Both halves come out of one jar in one pass, so a disagreement is
# a bug in this file and nothing else.
#
# Values are VERBATIM, `#minecraft:other_tag` references included, exactly like
# every other dump here — resolution (nested, cycle-guarded) belongs to the
# reader, and shipping a second pre-resolved view would be a second source of
# truth that could disagree with the first.
TAG_ROOT = "data/minecraft/tags/"

# NAMED, not inferred from the path: `tags/block/mineable/pickaxe.json` is the
# `block` tag `mineable/pickaxe`, and nothing in the path says whether the
# registry is `block` or `block/mineable`. `worldgen/*` registries genuinely do
# carry a slash. Every tag file must match exactly one entry below or the
# extraction aborts — a namespace this list has never heard of is a loud failure
# rather than a silently mis-split key.
TAG_REGISTRIES = (
    "banner_pattern",
    "block",
    "damage_type",
    "dialog",
    "enchantment",
    "entity_type",
    "fluid",
    "game_event",
    "instrument",
    "item",
    "painting_variant",
    "point_of_interest_type",
    "potion",
    "timeline",
    "villager_trade",
    "worldgen/biome",
    "worldgen/configured_feature",
    "worldgen/flat_level_generator_preset",
    "worldgen/structure",
    "worldgen/world_preset",
)

# The tag namespaces `registries.json` also carries as bare ID LISTS, under the
# names DATAPACK_REGISTRIES gave them. Kept because `lint_stages.py` reads
# `structure_tag` today (`locate structure #village`); checked because two
# spellings of one fact is how they drift apart.
TAG_REGISTRY_ALIASES = {
    "worldgen/structure": "structure_tag",
    "worldgen/biome": "biome_tag",
}

# The container that can read a version-69 class file. Pinned by tag on
# purpose: a JRE newer than the jar reads it fine, one older refuses the jar
# outright (Temurin 21 does), and a floating `:latest` would turn that into an
# intermittent failure.
DATAGEN_IMAGE = "eclipse-temurin:25-jre"
# Reused across runs so the generator's library downloads are paid once (~80 MB
# of jars and reports). Deliberately NOT under server/data/: that path is
# bind-mounted into the bench server container as /data, and a build cache does
# not belong inside a running server's data directory. build/ is gitignored and
# holds nothing this repo reads directly — the extracted result is
# data/mc/registries.json.
DEFAULT_REPORTS_WORKDIR = REPO / "build" / "mc-datagen"
REPORT_RELPATH = pathlib.Path("generated") / "reports" / "registries.json"

# The data generator writes the whole command tree beside the registries. Only
# its ROOT KEYS are taken: they are the set of commands that EXIST on 26.2, and
# that is a different question from the set whose argument shape lint_stages.py
# models. Conflating the two is what made five separate waves of the gate refuse
# real commands one verb at a time (W0_REPORT §11.4) — `enchant`, `loot`,
# `attribute`, `fillbiome`, `ride`, `worldborder`, ... 61 of the 92 roots were
# fatal on sight. With this list on disk the linter can say "real command, shape
# not modelled" (a note) instead of "not on my list" (a fatal), and the class
# cannot recur: a new verb is at worst unchecked, never refused.
COMMANDS_RELPATH = pathlib.Path("generated") / "reports" / "commands.json"

# The nine scoreboard stat types, i.e. the `<type>` in a
# `minecraft.<type>:minecraft.<name>` criterion. They are string literals in
# Stats.class alongside the custom stat ids and there is nothing in the class
# file that distinguishes the two, so the split is named here and the
# extraction fails loudly if the jar stops carrying one of them.
STAT_TYPES = (
    "mined", "crafted", "used", "broken", "picked_up", "dropped",
    "killed", "killed_by", "custom",
)


def _class_string_literals(data: bytes) -> set[str]:
    """Every `ldc` string constant in a .class file.

    Walks the constant pool and returns the UTF8 entries that a
    CONSTANT_String_info (tag 8) points at. Field names, method names,
    descriptors and class names live in the same pool but are NOT referenced
    that way, which is exactly the distinction needed here: `jump` is a literal
    passed to makeCustomStat, `formatter` is a field name.
    """
    count = struct.unpack_from(">H", data, 8)[0]
    offset, index = 10, 1
    utf8: dict[int, str] = {}
    refs: list[int] = []
    while index < count:
        tag = data[offset]
        offset += 1
        if tag == 1:  # CONSTANT_Utf8
            length = struct.unpack_from(">H", data, offset)[0]
            offset += 2
            utf8[index] = data[offset:offset + length].decode("utf-8", "replace")
            offset += length
        elif tag == 8:  # CONSTANT_String -> utf8 index
            refs.append(struct.unpack_from(">H", data, offset)[0])
            offset += 2
        elif tag in (7, 16, 19, 20):
            offset += 2
        elif tag == 15:
            offset += 3
        elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
            offset += 4
        elif tag in (5, 6):  # long/double take two pool slots
            offset += 8
            index += 1
        else:
            raise ValueError(f"unknown constant pool tag {tag}")
        index += 1
    return {utf8[r] for r in refs if r in utf8}


def _bare(identifier: str) -> str:
    """`minecraft:oak_boat` -> `oak_boat`; anything else kept whole.

    Every other dump in data/mc/ is namespace-free, and the linter compares
    against bare names. A hypothetical `somemod:x` keeps its namespace rather
    than becoming a bare `x` that could collide with a vanilla id.
    """
    return identifier.removeprefix("minecraft:")


def _report_registry(report: dict, name: str) -> list[str]:
    key = f"minecraft:{name}"
    entry = report.get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("entries"), dict):
        raise SystemExit(
            f"the data-generator report has no usable '{key}' registry — the report "
            "layout changed, or this is not a registries.json. CODE_REGISTRIES has "
            "to be re-read against the real report before the dump can be trusted"
        )
    return sorted(_bare(i) for i in entry["entries"])


def _datapack_registry(server: zipfile.ZipFile, prefix: str) -> list[str]:
    """Ids of a datapack registry, read off the jar the same way advancements are."""
    return sorted(
        n[len(prefix):-len(".json")]
        for n in server.namelist()
        if n.startswith(prefix) and n.endswith(".json")
    )


def _tag_registry_of(relpath: str) -> str | None:
    """Which TAG_REGISTRIES entry owns `banner_pattern/pillager_banner.json`.

    Longest match wins so a future `worldgen` bare registry could not swallow
    `worldgen/biome`. Returns None for a path no named registry owns, which the
    caller turns into an abort.
    """
    best: str | None = None
    for registry in TAG_REGISTRIES:
        if relpath.startswith(registry + "/") and (best is None or len(registry) > len(best)):
            best = registry
    return best


def _build_tags(server: zipfile.ZipFile) -> dict[str, dict[str, list]]:
    """{registry: {tag name: values verbatim}} for every tag file in the jar."""
    tags: dict[str, dict[str, list]] = {}
    unowned: list[str] = []
    for name in server.namelist():
        if not (name.startswith(TAG_ROOT) and name.endswith(".json")):
            continue
        relpath = name[len(TAG_ROOT):-len(".json")]
        registry = _tag_registry_of(relpath)
        if registry is None:
            unowned.append(relpath)
            continue
        tags.setdefault(registry, {})[relpath[len(registry) + 1:]] = json.loads(
            server.read(name))["values"]
    if unowned:
        raise SystemExit(
            f"{len(unowned)} tag file(s) belong to no registry in TAG_REGISTRIES "
            f"({', '.join(sorted(unowned)[:6])}"
            f"{', …' if len(unowned) > 6 else ''}). A tag namespace was added or "
            "renamed in this version; TAG_REGISTRIES has to be re-read against the "
            "jar before the dump can be trusted. Nothing was written."
        )
    missing = [r for r in TAG_REGISTRIES if r not in tags]
    if missing:
        raise SystemExit(
            f"TAG_REGISTRIES names {missing}, but this jar has no tag files under "
            "them — the namespace was removed or renamed. Nothing was written."
        )
    return tags


def _check_tags_against_dumps(tags: dict, block_tags: dict, item_tags: dict,
                              registries: dict | None) -> None:
    """Refuse to write a tags.json that disagrees with the dumps it overlaps.

    `block_tags.json` and `recipes.json` keep their own copies of two of these
    namespaces because the Rust bot reads them, and `registries.json` carries
    two more as bare id lists. Four duplications of one fact; all four come out
    of the same jar in the same pass, so any disagreement here is a bug in this
    file, caught before a single byte is written.
    """
    for registry, other, what in (("block", block_tags, "block_tags.json"),
                                  ("item", item_tags, "recipes.json's `tags`")):
        if tags[registry] != other:
            only_here = sorted(set(tags[registry]) - set(other))
            only_there = sorted(set(other) - set(tags[registry]))
            raise SystemExit(
                f"tags.json's `{registry}` namespace disagrees with {what} "
                f"(only in tags.json: {only_here[:6]}, only in {what}: "
                f"{only_there[:6]}; {len(only_here)}/{len(only_there)} total, and "
                "identical key sets can still differ in their values). Both are read "
                "from the same jar in the same pass, so this is a bug in "
                "extract_mc_data.py. Nothing was written."
            )
    if registries is None:
        return
    for registry, alias in TAG_REGISTRY_ALIASES.items():
        if sorted(tags[registry]) != registries[alias]:
            raise SystemExit(
                f"tags.json's `{registry}` namespace and registries.json's `{alias}` "
                "id list name different tags "
                f"({sorted(set(tags[registry]) ^ set(registries[alias]))[:6]}) — one of "
                "TAG_REGISTRIES / DATAPACK_REGISTRIES is reading the wrong jar path. "
                "Nothing was written."
            )


def _check_report_against_jar(registries: dict, jar_facts: dict) -> None:
    """Refuse a report that does not describe THIS jar.

    The report carries no version field, so `--reports-cache` (and a stale
    workdir) could otherwise hand us a different generation's registries and
    nothing would notice until a linter refused a real name — precisely the
    failure this dump exists to end. The jar's own datapack files are a second,
    independent statement about the same universe, and on 26.2 the containment
    is EXACT in all five directions below (measured, not assumed), so any
    inclusion failure means the two sources disagree about what game this is.

    Entity loot tables are the one place the two disagree by construction:
    `entities/sheep/black` is a colour SUB-table of one entity, so only the
    first path segment is an entity id.
    """
    checks = (
        ("every loot table under blocks/", jar_facts["loot_blocks"], "block"),
        ("every block-tag member", jar_facts["block_tag_members"], "block"),
        ("every loot table under entities/", jar_facts["loot_entities"], "entity_type"),
        ("every recipe result", jar_facts["recipe_results"], "item"),
        ("every item-tag member", jar_facts["item_tag_members"], "item"),
    )
    for what, observed, registry in checks:
        missing = sorted(observed - set(registries[registry]))
        if missing:
            raise SystemExit(
                f"the data-generator report does not match this jar: {what} must name "
                f"a `{registry}`, but {len(missing)} do not "
                f"({', '.join(missing[:6])}{', …' if len(missing) > 6 else ''}). "
                "The report is from a different version — re-run without "
                "--reports-cache, or clear the reports workdir. Nothing was written."
            )
    # stats.json's split between types and custom ids is hand-named against a
    # class constant pool; the server's own two registries settle it. If this
    # ever fires, STAT_TYPES is what is wrong, not the registries.
    if set(registries["stat_type"]) != set(STAT_TYPES):
        raise SystemExit(
            "the `stat_type` registry disagrees with STAT_TYPES "
            f"(registry-only: {sorted(set(registries['stat_type']) - set(STAT_TYPES))}, "
            f"STAT_TYPES-only: {sorted(set(STAT_TYPES) - set(registries['stat_type']))}) "
            "— the constant-pool split in this file has to be re-read before either "
            "dump can be trusted. Nothing was written."
        )


def _run_data_generator(jar_path: pathlib.Path, workdir: pathlib.Path) -> pathlib.Path:
    """Run the jar's own `--reports` data generator in a container; return the report.

    Java 25 is required (26.2 class files are version 69) and the host has only
    OpenJDK 8, so this is a container and stays one — installing a host JDK
    would outrank Java 8 in update-alternatives and silently become the default
    `java` for everything else on the box. CPU only, --rm, non-root, jar
    read-only.

    First run downloads the generator's libraries into the workdir (needs
    network, ~1 min); later runs reuse them.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    argv = [
        "docker", "run", "--rm",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{jar_path.parent.resolve()}:/jar:ro",
        "-v", f"{workdir.resolve()}:/out",
        "-w", "/out",
        DATAGEN_IMAGE,
        "java", "-Xmx2G", "-DbundlerMainClass=net.minecraft.data.Main",
        "-jar", f"/jar/{jar_path.name}", "--reports",
    ]
    print(f"data generator: {' '.join(argv)}", flush=True)
    subprocess.run(argv, check=True)
    report = workdir / REPORT_RELPATH
    if not report.is_file():
        raise SystemExit(
            f"the data generator exited 0 but wrote no {REPORT_RELPATH} under {workdir}"
        )
    return report


def _resolve_report(jar_path: pathlib.Path, args: argparse.Namespace) -> dict | None:
    """The registries report, or None when this run cannot produce one.

    None is deliberately all-or-nothing: a PARTIAL registries.json (datapack
    ids only) would refuse every real item, which is exactly the failure mode
    §9.4 is about. A missing file is honest; a half-empty one is a trap.
    """
    if args.no_reports:
        return None

    if args.reports_cache:
        cached = pathlib.Path(args.reports_cache)
        if not cached.is_file():
            raise SystemExit(f"--reports-cache {cached}: not found")
        print(f"data generator: skipped, reading {cached}")
        return _with_commands(json.loads(cached.read_text()),
                              cached.parent / COMMANDS_RELPATH.name)

    workdir = pathlib.Path(args.reports_workdir)
    try:
        report = _run_data_generator(jar_path, workdir)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        # Docker-less / offline fallback: a report the workdir already holds is
        # still checked against this jar by _check_report_against_jar, so a
        # stale one cannot pass silently.
        cached = workdir / REPORT_RELPATH
        if not args.reports and cached.is_file():
            print(f"data generator FAILED ({exc}) — falling back to the cached "
                  f"{cached}", file=sys.stderr)
            return _with_commands(json.loads(cached.read_text()),
                                  workdir / COMMANDS_RELPATH)
        if args.reports:
            raise SystemExit(
                f"--reports was requested and the data generator failed: {exc}. "
                f"Nothing was written."
            ) from exc
        print(f"data generator FAILED ({exc}) and {cached} does not exist — "
              f"{OUT_REGISTRIES} will NOT be written or updated. Every other dump "
              f"is unaffected; re-run with --reports (or --reports-cache PATH) once "
              f"docker is available.", file=sys.stderr)
        return None
    return _with_commands(json.loads(report.read_text()),
                          workdir / COMMANDS_RELPATH)


def _with_commands(report: dict, commands_path: pathlib.Path) -> dict:
    """Attach the command tree's ROOT KEYS to the report under `_commands`.

    Absence is tolerated and silent-but-reported: an older generator run, or a
    cache that predates this field, simply yields no `command` registry, and
    lint_stages.py degrades to a note. The one thing this must never do is
    invent a root list — a partial one would refuse real commands, which is the
    exact failure it exists to end.
    """
    try:
        tree = json.loads(commands_path.read_text())
    except (OSError, ValueError) as exc:
        print(f"no command tree at {commands_path} ({exc}) — data/mc/registries.json "
              f"will carry no `command` list and the linter will not be able to tell "
              f"an unmodelled real command from a typo.", file=sys.stderr)
        return report
    roots = sorted(k for k in (tree.get("children") or {}))
    if not roots:
        print(f"{commands_path} has no `children` — the generator's command-tree "
              f"layout changed. No `command` list written.", file=sys.stderr)
        return report
    report["_commands"] = roots
    return report


def _report_commands(report: dict) -> list[str]:
    """Root command names, from the generator's commands.json beside the report.

    Carried on the report dict by _resolve_report under a private key, so the
    all-or-nothing contract of _resolve_report still holds: no report, no
    commands, and the linter falls back to its own shape list with a note.
    """
    roots = report.get("_commands")
    return sorted(roots) if roots else []


def _tag_members(node: Any, out: set[str]) -> None:
    """Bare ids a tag's `values` name, ignoring `#other_tag` references."""
    if isinstance(node, dict):
        for value in node.values():
            _tag_members(value, out)
    elif isinstance(node, list):
        for value in node:
            _tag_members(value, out)
    elif isinstance(node, str) and not node.startswith("#"):
        out.add(_bare(node))


def _build_registries(server: zipfile.ZipFile, report: dict | None,
                      recipes: dict, item_tags: dict, block_tags: dict,
                      loot_tables: dict) -> dict[str, list[str]] | None:
    """The registries payload, or None when there is no report to build it from.

    All-or-nothing on purpose: see _resolve_report. The datapack half could be
    written without the report, but a registries.json carrying `structure` and
    no `item` would make the linter refuse every item name in the tree.
    """
    if report is None:
        return None

    registries = {name: _report_registry(report, name) for name in CODE_REGISTRIES}
    commands = _report_commands(report)
    if commands:
        registries["command"] = commands
    for name, prefix in DATAPACK_REGISTRIES.items():
        ids = _datapack_registry(server, prefix)
        if not ids:
            raise SystemExit(
                f"the jar has no files under {prefix} — the datapack registry "
                f"'{name}' moved again and DATAPACK_REGISTRIES has to be re-read. "
                "Nothing was written."
            )
        registries[name] = ids

    recipe_results: set[str] = set()
    for recipe in recipes.values():
        result = recipe.get("result")
        if isinstance(result, dict) and isinstance(result.get("id"), str):
            recipe_results.add(_bare(result["id"]))
        elif isinstance(result, str):
            recipe_results.add(_bare(result))
    item_tag_members: set[str] = set()
    _tag_members(item_tags, item_tag_members)
    block_tag_members: set[str] = set()
    _tag_members(block_tags, block_tag_members)

    _check_report_against_jar(registries, {
        "loot_blocks": {k.split("/", 1)[1] for k in loot_tables if k.startswith("blocks/")},
        # First path segment only: `entities/sheep/black` is a colour sub-table.
        "loot_entities": {k.split("/")[1] for k in loot_tables if k.startswith("entities/")},
        "block_tag_members": block_tag_members,
        "recipe_results": recipe_results,
        "item_tag_members": item_tag_members,
    })
    return registries


def _extract(server: zipfile.ZipFile, version: str,
             report: dict | None = None) -> None:
    recipes, tags, block_tags, loot_tables = {}, {}, {}, {}
    advancements = []
    advancement_criteria: dict[str, dict] = {}
    for n in server.namelist():
        if n.startswith(ADVANCEMENT_PREFIX) and n.endswith(".json"):
            key = n[len(ADVANCEMENT_PREFIX):-len(".json")]
            advancements.append(key)
            doc = json.loads(server.read(n))
            criteria = doc.get("criteria")
            if not isinstance(criteria, dict) or not criteria:
                continue
            requirements = doc.get("requirements")
            if not isinstance(requirements, list) or not requirements:
                # Vanilla's default when the field is absent: every criterion is
                # its own group, i.e. ALL of them. Written out rather than left
                # implicit so the dump path and lint_stages.py's jar fallback
                # produce the same Advancement for the same file.
                requirements = [[name] for name in criteria]
            advancement_criteria[key] = {
                "criteria": criteria, "requirements": requirements}
    # A PARTIAL criteria block is worse than none: lint_stages.py's
    # `advancement_specs.get(path)` returns None for a missing id and returns
    # silently, so an id with no entry would be un-checked with nothing said —
    # while an absent block at least reports advancement_criteria_unavailable.
    uncovered = sorted(set(advancements) - set(advancement_criteria))
    if uncovered:
        raise SystemExit(
            f"{len(uncovered)} advancement(s) carry no `criteria` object "
            f"({', '.join(uncovered[:6])}{', …' if len(uncovered) > 6 else ''}) — the "
            "advancement JSON layout changed, and a partial criteria block reads as "
            "'checked' while silently skipping those ids. Nothing was written."
        )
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

    # Built and CHECKED before the first write: a report that does not describe
    # this jar must abort while data/mc/ is still the last good ground truth.
    registries = _build_registries(
        server, report, recipes, tags, block_tags, loot_tables)
    all_tags = _build_tags(server)
    _check_tags_against_dumps(all_tags, block_tags, tags, registries)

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
    OUT_ADVANCEMENTS.write_text(json.dumps(
        {
            "version": version,
            # UNCHANGED, and deliberately still the whole answer to "does this
            # id exist": a consumer that only wants ids reads this key alone.
            "advancements": sorted(advancements),
            "criteria": advancement_criteria,
        },
        separators=(",", ":"), sort_keys=True,
    ))

    literals = _class_string_literals(server.read(STATS_CLASS))
    missing = [t for t in STAT_TYPES if t not in literals]
    if missing:
        raise SystemExit(
            f"{STATS_CLASS} does not carry the stat types {missing} as string "
            "literals — the class layout changed and the split in STAT_TYPES has "
            "to be re-read before this dump can be trusted"
        )
    # Everything else that looks like a registry id. The one non-id literal in
    # 26.2 is the translation-key template `stat_type.minecraft.`, which
    # the dot filter drops; keeping the filter (rather than a denylist) means a
    # new custom stat arrives here for free and a new translation key does not.
    custom = sorted(
        s for s in literals
        if s not in STAT_TYPES and re.fullmatch(r"[a-z][a-z0-9_]*", s)
    )
    OUT_STATS.write_text(json.dumps(
        {"version": version, "stat_types": list(STAT_TYPES), "custom_stats": custom},
        separators=(",", ":"), sort_keys=True,
    ))

    if registries is not None:
        OUT_REGISTRIES.write_text(json.dumps(
            {
                "version": version,
                "sources": {
                    "code_report": sorted(CODE_REGISTRIES),
                    "jar_datapack": sorted(DATAPACK_REGISTRIES),
                    # `command` comes from a DIFFERENT generator file
                    # (generated/reports/commands.json, not registries.json), so
                    # it gets its own provenance key rather than being folded
                    # into code_report — the whole point of `sources` is that a
                    # reader can tell where each list actually came from. Absent
                    # when the run had no command tree to read.
                    **({"command_tree": ["command"]} if "command" in registries else {}),
                },
                "registries": registries,
            },
            separators=(",", ":"), sort_keys=True,
        ))

    OUT_TAGS.write_text(json.dumps(
        {"version": version, "tags": all_tags},
        separators=(",", ":"), sort_keys=True,
    ))

    OUT_VERSION.write_text(version + "\n")
    print(f"{OUT_RECIPES}: version {version}, {len(recipes)} recipes, {len(tags)} item tags")
    print(f"{OUT_BLOCK_TAGS}: version {version}, {len(block_tags)} block tags")
    print(f"{OUT_LOOT}: version {version}, {len(loot_tables)} loot tables")
    print(f"{OUT_ADVANCEMENTS}: version {version}, {len(advancements)} advancements, "
          f"{len(advancement_criteria)} with criteria")
    print(f"{OUT_STATS}: version {version}, {len(STAT_TYPES)} stat types, "
          f"{len(custom)} custom stats")
    if registries is None:
        print(f"{OUT_REGISTRIES}: NOT WRITTEN (no data-generator report this run)")
    else:
        print(f"{OUT_REGISTRIES}: version {version}, {len(registries)} registries, "
              f"{sum(len(v) for v in registries.values())} ids — "
              + ", ".join(f"{k} {len(v)}" for k, v in sorted(registries.items())))
    print(f"{OUT_TAGS}: version {version}, {len(all_tags)} tag registries, "
          f"{sum(len(v) for v in all_tags.values())} tags — "
          + ", ".join(f"{k} {len(v)}" for k, v in sorted(all_tags.items())))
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
    ap.add_argument("--reports", action="store_true",
                    help="REQUIRE the jar's own `--reports` data generator (run in a "
                         f"{DATAGEN_IMAGE} container) and fail if it cannot run. "
                         "Without this flag the generator is still attempted; the "
                         "flag only turns a failure from a warning into an error")
    ap.add_argument("--no-reports", action="store_true",
                    help="skip the data generator entirely; leaves "
                         "data/mc/registries.json untouched")
    ap.add_argument("--reports-cache", metavar="PATH",
                    help="read an already-generated registries.json instead of running "
                         "the container (it is still checked against this jar)")
    ap.add_argument("--reports-workdir", metavar="DIR",
                    default=str(DEFAULT_REPORTS_WORKDIR),
                    help="where the data generator runs; keeps its downloaded "
                         f"libraries between runs (default: {DEFAULT_REPORTS_WORKDIR})")
    args = ap.parse_args()
    if args.reports and args.no_reports:
        sys.exit("--reports and --no-reports contradict each other")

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
        _extract(server, version, _resolve_report(jar_path, args))
        return

    container = args.container
    jars = subprocess.run(
        ["docker", "exec", container, "sh", "-c", "ls /data/cache/mojang_*.jar"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    jar = sorted(jars)[-1]  # newest version wins
    version = re.search(r"mojang_(.+)\.jar", jar).group(1)

    with tempfile.TemporaryDirectory() as td:
        # The bundler jar keeps its real NAME here, not "server.jar": the data
        # generator is handed `/jar/<name>` and the extractor derives nothing
        # from it, but a human reading `docker run` output should see which jar.
        local = pathlib.Path(td) / pathlib.Path(jar).name
        subprocess.run(["docker", "cp", f"{container}:{jar}", str(local)], check=True)
        bundler = zipfile.ZipFile(local)
        inner_name = f"META-INF/versions/{version}/server-{version}.jar"
        server = zipfile.ZipFile(io.BytesIO(bundler.read(inner_name)))
        _extract(server, version, _resolve_report(local, args))


if __name__ == "__main__":
    main()
