"""data/mc/ — the 26.2 name universe, and the extractor that makes it.

A gate which rejects correct input is worse than the hole it closed, so every
rule here has a PASSING twin on correct input — the `_present` tests — beside
the failing twin on bad input — the `_absent` and `_rejects` tests. A dump
that quietly lost the boats would pass a "ghosts are gone" test on its own.

It also covers the whole extractor, since the same class of refusal recurs on
input the shipped registry does not contain yet:

  * `advancements.json`'s `criteria` block — the reachability rule's data must
    come from committed extractor output, not a gitignored bundler jar; a
    fresh clone with no jar must still produce `R2.advancement_criteria_unavailable`
    rather than silently skip the predicate.
  * `data_component_type` — every real component id must be accepted in a
    scaffold row, or enchanted/damaged/named-gear kits become unauthorable.
  * `tags.json` — real tags outside the block namespace must be accepted, and
    a rejection must name the correct registry.

Dual mode: `python3 train/tests/test_mc_registries.py` (no pytest on this box),
or `python -m pytest` where it is installed.
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile

from _util import run_standalone, skip

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MC_DIR = os.path.join(REPO, "data", "mc")
REGISTRIES_PATH = os.path.join(MC_DIR, "registries.json")
ADVANCEMENTS_PATH = os.path.join(MC_DIR, "advancements.json")
TAGS_PATH = os.path.join(MC_DIR, "tags.json")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import extract_mc_data as X


def _load() -> dict:
    if not os.path.exists(REGISTRIES_PATH):
        skip(f"{REGISTRIES_PATH} not extracted yet "
             "(python3 scripts/extract_mc_data.py --reports)")
    with open(REGISTRIES_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _load_path(path: str) -> dict:
    if not os.path.exists(path):
        skip(f"{path} not extracted yet (python3 scripts/extract_mc_data.py)")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> dict:
    with open(os.path.join(MC_DIR, name), encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------
# The contract the linter codes against.
# --------------------------------------------------------------------------

def test_the_dump_has_the_documented_shape():
    doc = _load()
    assert set(doc) == {"version", "sources", "registries"}, sorted(doc)
    with open(os.path.join(MC_DIR, "VERSION"), encoding="utf-8") as handle:
        assert doc["version"] == handle.read().strip()
    # sources must ACCOUNT FOR every registry: a name in neither list has no
    # stated provenance, and provenance is the whole reason this file exists.
    # `command_tree`: the root command list comes from
    # generated/reports/commands.json, a different generator file from
    # registries.json, so it carries its own provenance key. It is optional
    # — a run with no command tree writes no `command` registry — but if the
    # registry is present its source must be stated like every other one.
    stated = (set(doc["sources"]["code_report"])
              | set(doc["sources"]["jar_datapack"])
              | set(doc["sources"].get("command_tree", ())))
    assert stated == set(doc["registries"]), (
        sorted(stated ^ set(doc["registries"])))
    assert not (set(doc["sources"]["code_report"])
                & set(doc["sources"]["jar_datapack"]))
    assert ("command" in doc["registries"]) == ("command_tree" in doc["sources"])
    assert set(doc["sources"]["code_report"]) == set(X.CODE_REGISTRIES)
    assert set(doc["sources"]["jar_datapack"]) == set(X.DATAPACK_REGISTRIES)


def test_every_registry_is_a_sorted_list_of_bare_ids():
    doc = _load()
    for name, ids in doc["registries"].items():
        assert isinstance(ids, list) and ids, name
        assert ids == sorted(ids), f"{name} is not sorted"
        assert len(ids) == len(set(ids)), f"{name} has duplicates"
        for i in ids:
            assert isinstance(i, str) and i, f"{name}: {i!r}"
            # Bare, like every other dump in data/mc/ — no namespace, no .json.
            assert not i.startswith("minecraft:"), f"{name}: {i}"
            assert not i.endswith(".json"), f"{name}: {i}"


def test_the_registries_the_gate_needs_are_all_here():
    doc = _load()
    for name in ("item", "block", "entity_type", "particle_type", "sound_event",
                 "mob_effect", "structure", "enchantment"):
        assert name in doc["registries"], name


def test_the_registries_the_scaffold_checker_resolves_per_position_are_all_here():
    """§10.4/§10.7: the scaffold checker is about to start resolving a token
    against the registry its POSITION names, and a registry that is absent
    becomes an over-rejection of correct input rather than a missing check.
    Every position the 26.2 command grammar can put a registry id in, that a
    scaffold row plausibly writes."""
    reg = _load()["registries"]
    for name, position in (
        ("data_component_type", "give @s minecraft:x[minecraft:<id>=…]"),
        ("enchantment", "enchant @s <id>, and the enchantments component payload"),
        ("potion", "give @s potion[minecraft:potion_contents={potion:<id>}]"),
        ("villager_profession", "data merge entity … {VillagerData:{profession:<id>}}"),
        ("damage_type", "damage @s 1 <id>"),
        ("game_rule", "gamerule <id> …"),
        ("mob_effect", "effect give @s <id>"),
        ("attribute", "attribute @s <id> …"),
    ):
        assert name in reg, f"{name} — needed for `{position}`"
        assert reg[name], name


# --------------------------------------------------------------------------
# The passing twin: correct input the OLD universe refused. Each group is a
# family measured as blocked, not a sample.
# --------------------------------------------------------------------------

def test_every_boat_raft_and_minecart_is_a_known_entity():
    """The refusal that blocked `water_ocean` outright the day B1 closed.

    Boats have no loot table (they drop their item in code), so the loot-table
    entity universe could not see one, and three separate rules fired on a
    correct `summon minecraft:oak_boat`.
    """
    entities = set(_load()["registries"]["entity_type"])
    boats = [f"{w}_boat" for w in ("oak", "spruce", "birch", "jungle", "acacia",
                                   "dark_oak", "mangrove", "cherry", "pale_oak")]
    boats += ["bamboo_raft"]
    for e in boats + [b.replace("_boat", "_chest_boat").replace("_raft", "_chest_raft")
                      for b in boats]:
        assert e in entities, e
    for e in ("minecart", "chest_minecart", "furnace_minecart", "hopper_minecart",
              "tnt_minecart", "spawner_minecart", "command_block_minecart"):
        assert e in entities, e
    # Ranged counter-play lost these the same way.
    for e in ("splash_potion", "lingering_potion", "ominous_item_spawner",
              "wither_skull"):
        assert e in entities, e


def test_every_spawn_egg_is_a_known_item():
    """88 of the 92 refused items. A spawn egg is the natural way to scaffold a
    husbandry / villager / enemies drill without a `summon`."""
    items = set(_load()["registries"]["item"])
    eggs = [i for i in items if i.endswith("_spawn_egg")]
    assert len(eggs) >= 80, len(eggs)
    for e in ("zombie_spawn_egg", "cow_spawn_egg", "villager_spawn_egg",
              "sheep_spawn_egg", "creeper_spawn_egg"):
        assert e in items, e


def test_the_items_in_no_recipe_no_loot_table_and_no_tag_are_known():
    items = set(_load()["registries"]["item"])
    for i in ("dragon_breath", "debug_stick", "elytra", "enchanted_book",
              "lava_bucket", "axolotl_bucket", "powder_snow_bucket"):
        assert i in items, i


def test_the_wall_torch_and_wall_head_blocks_are_known():
    """10 real blocks with neither a loot table nor a block tag. Breaking a wall
    torch is what increments `minecraft.mined:minecraft.wall_torch`, and placing
    one is an ordinary shelter row."""
    blocks = set(_load()["registries"]["block"])
    for b in ("wall_torch", "redstone_wall_torch", "copper_wall_torch",
              "skeleton_wall_skull", "wither_skeleton_wall_skull",
              "zombie_wall_head", "player_wall_head", "creeper_wall_head",
              "dragon_wall_head", "piglin_wall_head"):
        assert b in blocks, b


def test_every_item_component_id_the_kits_need_is_known():
    """§10.4.1, the BLOCKER: components are the only way to hand enchanted,
    damaged or named gear on 26.2, and 110 of the 111 real ids were fatal in a
    scaffold row because nothing in data/mc/ carried them. `brew_enchant` and
    every enchanted-gear kit were unauthorable."""
    reg = _load()["registries"]
    components = set(reg["data_component_type"])
    assert len(components) >= 100, len(components)
    for c in ("enchantments", "damage", "custom_name", "item_name", "lore",
              "unbreakable", "potion_contents", "attribute_modifiers",
              "custom_data", "max_stack_size"):
        assert c in components, c
    # The component PAYLOAD names ids from other registries, and the two must
    # stay separable: `minecraft:enchantments={"minecraft:sharpness":2}` has a
    # component id and an enchantment id in one token, resolved against
    # different registries.
    assert "sharpness" in set(reg["enchantment"])
    assert "sharpness" not in components
    assert "diamond_sword" not in components


def test_the_ordinary_names_did_not_regress():
    """The dumb half of the passing twin: the universe must still contain what
    the guessed one got right. A registry read from the wrong report key would
    pass every test above and fail this one."""
    reg = _load()["registries"]
    for b in ("stone", "dirt", "crafting_table", "furnace", "oak_log", "obsidian"):
        assert b in reg["block"], b
    for i in ("stick", "wooden_pickaxe", "bread", "water_bucket", "torch"):
        assert i in reg["item"], i
    for e in ("zombie", "sheep", "cow", "villager", "item", "experience_orb"):
        assert e in reg["entity_type"], e


# --------------------------------------------------------------------------
# The failing twin: input that must NOT be accepted.
# --------------------------------------------------------------------------

def test_recipe_filenames_are_not_items():
    """657 of the 706 accepted ghosts were recipe FILENAMES swept into the item
    set. A kit entry or a completion criterion naming one lints clean, reads 0
    for the whole rollout, and nothing anywhere says why."""
    items = set(_load()["registries"]["item"])
    for ghost in ("deepslate_brick_wall_from_deepslate_bricks_stonecutting",
                  "red_dye_from_tulip", "black_dye_from_wither_rose",
                  "baked_potato_from_smoking", "blasting", "smoking",
                  "iron_ingot_from_blasting_raw_iron"):
        assert ghost not in items, ghost


def test_loot_table_subpaths_are_not_entities():
    """`entities/sheep/black` is a colour sub-table of ONE entity; the old
    universe read all 16 as entity types."""
    entities = set(_load()["registries"]["entity_type"])
    for ghost in ("sheep/black", "sheep/white", "sheep/red"):
        assert ghost not in entities, ghost
    assert "sheep" in entities


def test_potion_is_not_an_entity_on_this_generation():
    """`potion` is in the linter's hand-kept ENTITY_EXTRAS and is NOT in 26.2's
    entity registry — the thrown potion split into splash_potion and
    lingering_potion. Pinned so the next agent retires the extras list rather
    than unioning it in."""
    reg = _load()["registries"]
    assert "potion" not in reg["entity_type"]
    assert "splash_potion" in reg["entity_type"]
    assert "lingering_potion" in reg["entity_type"]
    assert "potion" in reg["item"]  # the item of that name is real


# --------------------------------------------------------------------------
# Cross-source consistency: the check that makes a stale report loud.
# --------------------------------------------------------------------------

def test_the_registries_agree_with_the_datapack_dumps():
    """The registries come from a code report with no version field in it; the
    other dumps come from the jar. The five containments below are EXACT on
    26.2, so any failure means the two halves of data/mc/ describe different
    game versions — which is the only way `--reports-cache` can lie."""
    reg = _load()["registries"]
    loot = _read("loot_tables.json")["loot_tables"]
    recipes_doc = _read("recipes.json")
    block_tags = _read("block_tags.json")["tags"]

    blocks, items, entities = set(reg["block"]), set(reg["item"]), set(reg["entity_type"])
    assert {k.split("/", 1)[1] for k in loot if k.startswith("blocks/")} <= blocks
    assert {k.split("/")[1] for k in loot if k.startswith("entities/")} <= entities

    members: set[str] = set()
    X._tag_members(block_tags, members)
    assert members <= blocks

    members = set()
    X._tag_members(recipes_doc["tags"], members)
    assert members <= items

    results = set()
    for recipe in recipes_doc["recipes"].values():
        result = recipe.get("result")
        if isinstance(result, dict) and isinstance(result.get("id"), str):
            results.add(X._bare(result["id"]))
        elif isinstance(result, str):
            results.add(X._bare(result))
    assert results <= items


def test_stats_json_split_is_confirmed_by_the_registries():
    """stats.json's types-vs-custom split is hand-named against a class constant
    pool (`STAT_TYPES`). The server's own two registries settle it, and they
    agree exactly — so the constant-pool reading is not a guess any more."""
    reg = _load()["registries"]
    stats = _read("stats.json")
    assert sorted(stats["stat_types"]) == sorted(reg["stat_type"])
    assert sorted(stats["custom_stats"]) == sorted(reg["custom_stat"])


def test_the_runner_can_only_locate_structures_that_exist():
    """`run_stages.sh`'s LOCATE_STRUCTURES is a hand-kept list and `site:
    locate:<x>` dies on anything outside it. Every entry must be a real
    structure id, or a stage that lints clean dies in the scaffold."""
    path = os.path.join(REPO, "train", "stages", "run_stages.sh")
    known = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("LOCATE_STRUCTURES="):
                known = line.split("=", 1)[1].strip().strip('"').split()
                break
    assert known, f"no LOCATE_STRUCTURES= in {path}"
    structures = set(_load()["registries"]["structure"])
    assert set(known) <= structures, sorted(set(known) - structures)


def test_the_datapack_registries_carry_what_the_families_need():
    reg = _load()["registries"]
    for s in ("fortress", "bastion_remnant", "end_city", "stronghold", "monument",
              "mineshaft", "village_plains", "desert_pyramid", "buried_treasure",
              "ruined_portal", "ancient_city", "trial_chambers"):
        assert s in reg["structure"], s
    assert "village" in reg["structure_tag"]          # `locate structure #village`
    for e in ("mending", "silk_touch", "fortune", "efficiency", "unbreaking"):
        assert e in reg["enchantment"], e
    for d in ("lava", "drown", "fall", "in_fire", "cactus"):
        assert d in reg["damage_type"], d


# --------------------------------------------------------------------------
# The extractor's own rules.
# --------------------------------------------------------------------------

def _fake_report(registries: dict) -> dict:
    return {f"minecraft:{k}": {"entries": {f"minecraft:{i}": {"protocol_id": n}
                                           for n, i in enumerate(v)}}
            for k, v in registries.items()}


def test_report_registry_reads_bare_ids_and_refuses_a_missing_registry():
    report = _fake_report({"item": ["stick", "apple"]})
    assert X._report_registry(report, "item") == ["apple", "stick"]
    try:
        X._report_registry(report, "block")
    except SystemExit as exc:
        assert "block" in str(exc)
    else:
        raise AssertionError("a missing registry must abort, not return []")


def test_a_report_that_does_not_describe_this_jar_is_refused():
    """The failing twin of the consistency check, and its passing twin: the
    REAL dump must raise nothing, or the check is just noise."""
    reg = _load()["registries"]
    facts = {
        "loot_blocks": {"stone"},
        "loot_entities": {"zombie"},
        "block_tag_members": {"dirt"},
        "recipe_results": {"stick"},
        "item_tag_members": {"apple"},
    }
    X._check_report_against_jar(reg, facts)  # passing twin: no exception

    holed = dict(reg, block=[b for b in reg["block"] if b != "stone"])
    try:
        X._check_report_against_jar(holed, facts)
    except SystemExit as exc:
        assert "different version" in str(exc), str(exc)
    else:
        raise AssertionError("a registry missing a block the jar drops must abort")


def test_a_report_whose_stat_types_disagree_is_refused():
    reg = _load()["registries"]
    facts = {"loot_blocks": set(), "loot_entities": set(), "block_tag_members": set(),
             "recipe_results": set(), "item_tag_members": set()}
    holed = dict(reg, stat_type=[s for s in reg["stat_type"] if s != "mined"])
    try:
        X._check_report_against_jar(holed, facts)
    except SystemExit as exc:
        assert "STAT_TYPES" in str(exc), str(exc)
    else:
        raise AssertionError("a stat_type registry disagreeing with STAT_TYPES must abort")


def test_without_a_report_the_dump_is_not_written_at_all():
    """All-or-nothing. The datapack half could be written alone, but a
    registries.json carrying `structure` and no `item` would make the linter
    refuse every item name in the tree — a worse failure than a missing file."""
    assert X._build_registries(None, None, {}, {}, {}, {}) is None


def test_the_existing_dumps_are_untouched_by_the_reports_path():
    """`--reports` is an ADDED capability. The four jar-derived dumps are the
    tree's ground truth and this wave may not rewrite them, so their writers
    must not depend on the report at all."""
    import inspect
    source = inspect.getsource(X._extract)
    body = source.split("registries = _build_registries", 1)[1]
    for out in ("OUT_RECIPES", "OUT_BLOCK_TAGS", "OUT_LOOT", "OUT_ADVANCEMENTS",
                "OUT_STATS"):
        stanza = body.split(f"{out}.write_text", 1)[1].split("))", 1)[0]
        assert "registries" not in stanza, f"{out} payload reads the report"


# --------------------------------------------------------------------------
# data/mc/advancements.json — the id list AND the criteria block.
#
# The criteria exist for exactly one rule (R2.advancement_true_at_t0) and that
# rule was reading them out of the bundler jar under server/data/cache/, which
# is gitignored. On a fresh clone the rule did not fail — it degraded to a note
# and said nothing about the predicate, which is the failure mode the whole
# breadth gate is built to avoid.
# --------------------------------------------------------------------------

def test_advancements_json_has_the_documented_shape():
    doc = _load_path(ADVANCEMENTS_PATH)
    assert set(doc) == {"version", "advancements", "criteria"}, sorted(doc)
    with open(os.path.join(MC_DIR, "VERSION"), encoding="utf-8") as handle:
        assert doc["version"] == handle.read().strip()


def test_the_id_list_still_answers_the_existence_question_on_its_own():
    """The passing twin for "keep the existing id list working exactly as it
    does now": a consumer that only wants ids reads `advancements` and gets what
    it always got — bare, sorted, unique, .json-free paths."""
    ids = _load_path(ADVANCEMENTS_PATH)["advancements"]
    assert isinstance(ids, list) and len(ids) >= 1600, len(ids)
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids))
    for i in ids:
        assert isinstance(i, str) and i
        assert not i.startswith("minecraft:"), i
        assert not i.endswith(".json"), i
    for known in ("story/root", "story/mine_stone", "story/lava_bucket",
                  "nether/root", "adventure/root", "husbandry/breed_an_animal"):
        assert known in ids, known
    for ghost in ("story/mine_stones", "minecraft:story/root", "story/root.json"):
        assert ghost not in ids, ghost


def test_every_advancement_is_covered_by_the_criteria_block():
    """A PARTIAL criteria block is worse than none: the linter's
    `advancement_specs.get(path)` returns None for an uncovered id and returns
    silently, so the stage would read as checked. The extractor aborts rather
    than write one; this pins the result."""
    doc = _load_path(ADVANCEMENTS_PATH)
    assert set(doc["criteria"]) == set(doc["advancements"]), sorted(
        set(doc["criteria"]) ^ set(doc["advancements"]))[:8]


def test_every_criteria_entry_has_a_usable_requirement_matrix():
    """vanilla's AND-of-ORs: a list of groups, each group satisfied by ANY of
    the criterion names in it. Every name must BE a criterion of that same
    advancement, or the matrix cannot be evaluated."""
    doc = _load_path(ADVANCEMENTS_PATH)
    for path, spec in doc["criteria"].items():
        assert set(spec) == {"criteria", "requirements"}, (path, sorted(spec))
        crit = spec["criteria"]
        assert isinstance(crit, dict) and crit, path
        for name, body in crit.items():
            assert isinstance(body, dict), (path, name)
            assert isinstance(body.get("trigger"), str) and body["trigger"], (path, name)
        groups = spec["requirements"]
        assert isinstance(groups, list) and groups, path
        for group in groups:
            assert isinstance(group, list) and group, (path, group)
            for name in group:
                assert name in crit, (path, name)


def test_the_two_fields_the_t0_rule_reads_are_verbatim_jar_payload():
    """The rule reads `trigger` and `conditions` and nothing else. These two
    advancements are the exact shapes it acts on — a dimension change and an
    inventory change — so a summarised or re-keyed payload fails here."""
    crit = _load_path(ADVANCEMENTS_PATH)["criteria"]
    entered = crit["nether/root"]["criteria"]["entered_nether"]
    assert entered["trigger"] == "minecraft:changed_dimension"
    assert entered["conditions"]["to"] == "minecraft:the_nether"
    lava = crit["story/lava_bucket"]["criteria"]["lava_bucket"]
    assert lava["trigger"] == "minecraft:inventory_changed"
    assert lava["conditions"]["items"][0]["items"] == "minecraft:lava_bucket"


def test_the_linter_reads_the_dump_and_no_longer_needs_the_gitignored_jar():
    """The handshake, both ways round.

    PASSING TWIN: `load_advancement_specs` pointed at a repo that has no jar in
    it at all — a fresh clone — must still return all 1688 specs, from the dump.
    FAILING TWIN: the same call against a dump with no `criteria` block must
    return None, so the linter reports `advancement_criteria_unavailable`
    instead of passing the stage silently.
    """
    import tempfile

    sys.path.insert(0, os.path.join(REPO, "train", "stages"))
    import lint_stages as L

    _load_path(ADVANCEMENTS_PATH)  # skip cleanly if the dump is not extracted
    with tempfile.TemporaryDirectory() as empty_repo:
        specs = L.load_advancement_specs(mc_dir=MC_DIR, repo=empty_repo)
        assert specs is not None and len(specs) >= 1600, specs and len(specs)
        assert specs["nether/root"].criteria["entered_nether"]["conditions"]["to"] == (
            "minecraft:the_nether")
        assert specs["story/lava_bucket"].requirements == [["lava_bucket"]]

        with tempfile.TemporaryDirectory() as bare_mc:
            with open(os.path.join(bare_mc, "advancements.json"), "w") as handle:
                json.dump({"version": "26.2", "advancements": ["story/root"]}, handle)
            with open(os.path.join(bare_mc, "VERSION"), "w") as handle:
                handle.write("26.2\n")
            assert L.load_advancement_specs(mc_dir=bare_mc, repo=empty_repo) is None


# --------------------------------------------------------------------------
# data/mc/tags.json — every tag namespace, members included.
# --------------------------------------------------------------------------

def _tags() -> dict:
    return _load_path(TAGS_PATH)["tags"]


def test_tags_json_has_the_documented_shape():
    doc = _load_path(TAGS_PATH)
    assert set(doc) == {"version", "tags"}, sorted(doc)
    with open(os.path.join(MC_DIR, "VERSION"), encoding="utf-8") as handle:
        assert doc["version"] == handle.read().strip()
    assert set(doc["tags"]) == set(X.TAG_REGISTRIES), sorted(
        set(doc["tags"]) ^ set(X.TAG_REGISTRIES))
    for registry, tags in doc["tags"].items():
        assert isinstance(tags, dict) and tags, registry
        for name, values in tags.items():
            assert isinstance(name, str) and name and not name.endswith(".json"), name
            assert not name.startswith("minecraft:"), name
            assert isinstance(values, list), (registry, name)


def test_the_tag_namespaces_the_old_checker_refused_are_all_here():
    """§10.4.2's passing twin. 449 real tags outside the block namespace were
    fatal in a scaffold row, and the message named the wrong registry. One name
    per family the 290-stage wave writes routinely."""
    tags = _tags()
    for t in ("skeletons", "raiders", "zombies", "arrows", "boat", "aquatic"):
        assert t in tags["entity_type"], t
    for t in ("arrows", "cow_food", "chicken_food", "armadillo_food", "logs",
              "planks", "swords", "pickaxes"):
        assert t in tags["item"], t
    for t in ("is_fire", "is_fall", "is_drowning", "bypasses_armor"):
        assert t in tags["damage_type"], t
    for t in ("curse", "tooltip_order"):
        assert t in tags["enchantment"], t
    assert "village" in tags["worldgen/structure"]      # `locate structure #village`


def test_the_block_tags_did_not_regress():
    """The dumb half of the passing twin: a tags.json that lost the namespace
    that already worked would pass every test above."""
    blocks = _tags()["block"]
    for t in ("mineable/pickaxe", "mineable/axe", "logs", "leaves", "beds",
              "doors", "crops", "dirt", "wool"):
        assert t in blocks, t


def test_tags_json_agrees_exactly_with_the_two_dumps_that_predate_it():
    """`block_tags.json` and `recipes.json`'s `tags` keep their own copies
    because the RUST bot reads them, so one fact is now written twice. The
    duplication is only safe while it is CHECKED — this is that check, from
    outside the extractor."""
    tags = _tags()
    assert tags["block"] == _read("block_tags.json")["tags"]
    assert tags["item"] == _read("recipes.json")["tags"]
    reg = _load()["registries"]
    for registry, alias in X.TAG_REGISTRY_ALIASES.items():
        assert sorted(tags[registry]) == reg[alias], (registry, alias)


def test_tag_values_are_verbatim_and_resolve_inside_their_own_namespace():
    """Values keep `#minecraft:other_tag` references exactly as the jar shipped
    them, like every other dump here — so a reader must resolve, and the
    resolution must terminate inside one namespace.

    The `#minecraft:skeletons` case is the one §10.4.2 measured: the selector
    `kill @e[type=#minecraft:skeletons]` was judged able to hit a player. It
    provably cannot, and the proof is this member list.
    """
    tags = _tags()
    assert "#minecraft:logs_that_burn" in tags["item"]["logs"]  # verbatim, not resolved

    def resolve(registry: str, name: str, seen: frozenset = frozenset()) -> set[str]:
        if name in seen:
            return set()
        seen = seen | {name}
        out: set[str] = set()
        for value in tags[registry].get(name, []):
            if isinstance(value, dict):          # {"id": …, "required": false}
                value = value.get("id", "")
            if not isinstance(value, str) or not value:
                continue
            if value.startswith("#"):
                out |= resolve(registry, value[1:].split(":", 1)[-1], seen)
            else:
                out.add(value.split(":", 1)[-1])
        return out

    assert resolve("entity_type", "skeletons") == {
        "skeleton", "stray", "wither_skeleton", "skeleton_horse", "bogged", "parched"}
    assert "player" not in resolve("entity_type", "skeletons")
    entities = set(_load()["registries"]["entity_type"])
    for registry, name in (("entity_type", "skeletons"), ("entity_type", "raiders")):
        members = resolve(registry, name)
        assert members and members <= entities, sorted(members - entities)
    items = set(_load()["registries"]["item"])
    for name in ("logs", "arrows", "cow_food"):
        members = resolve("item", name)
        assert members and members <= items, sorted(members - items)


# --------------------------------------------------------------------------
# The extractor's own rules, for the two dumps this wave added to.
# --------------------------------------------------------------------------

def _zip_of(paths: dict[str, str]) -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as handle:
        for name, body in paths.items():
            handle.writestr(name, body)
    return zipfile.ZipFile(buf)


def test_build_tags_keys_by_registry_and_keeps_nested_tag_names():
    """The passing twin for the split: `tags/block/mineable/pickaxe.json` is the
    `block` tag `mineable/pickaxe`, and nothing in the path says the registry is
    not `block/mineable`. TAG_REGISTRIES names it; this proves the naming is
    applied and that a `worldgen/…` registry keeps its own slash."""
    jar = _zip_of({
        "data/minecraft/tags/block/mineable/pickaxe.json": '{"values":["minecraft:stone"]}',
        "data/minecraft/tags/entity_type/skeletons.json": '{"values":["minecraft:stray"]}',
        "data/minecraft/tags/worldgen/structure/village.json": '{"values":["minecraft:village_plains"]}',
    })
    real = X.TAG_REGISTRIES
    X.TAG_REGISTRIES = ("block", "entity_type", "worldgen/structure")
    try:
        built = X._build_tags(jar)
    finally:
        X.TAG_REGISTRIES = real
    assert built == {
        "block": {"mineable/pickaxe": ["minecraft:stone"]},
        "entity_type": {"skeletons": ["minecraft:stray"]},
        "worldgen/structure": {"village": ["minecraft:village_plains"]},
    }, built


def test_a_tag_namespace_nobody_named_aborts_instead_of_being_mis_split():
    """The failing twin. A namespace added in a future version must be a loud
    failure, not a key silently filed under the wrong registry — a mis-split
    key is exactly how the checker came to test the wrong namespace."""
    jar = _zip_of({
        "data/minecraft/tags/block/logs.json": '{"values":[]}',
        "data/minecraft/tags/brand_new_thing/x.json": '{"values":[]}',
    })
    real = X.TAG_REGISTRIES
    X.TAG_REGISTRIES = ("block",)
    try:
        X._build_tags(jar)
    except SystemExit as exc:
        assert "TAG_REGISTRIES" in str(exc) and "brand_new_thing/x" in str(exc), str(exc)
    else:
        raise AssertionError("an unowned tag namespace must abort")
    finally:
        X.TAG_REGISTRIES = real

    # And the mirror: a namespace TAG_REGISTRIES names that the jar no longer
    # ships would leave the checker silently blind to it.
    X.TAG_REGISTRIES = ("block", "entity_type")
    try:
        X._build_tags(_zip_of({"data/minecraft/tags/block/logs.json": '{"values":[]}'}))
    except SystemExit as exc:
        assert "entity_type" in str(exc), str(exc)
    else:
        raise AssertionError("a TAG_REGISTRIES entry with no files must abort")
    finally:
        X.TAG_REGISTRIES = real


def test_the_tag_dump_is_refused_when_it_disagrees_with_the_older_dumps():
    """Passing twin first — the REAL dumps must raise nothing, or the check is
    noise — then each of the three disagreements it exists to catch."""
    tags = _tags()
    block_tags = _read("block_tags.json")["tags"]
    item_tags = _read("recipes.json")["tags"]
    reg = _load()["registries"]
    X._check_tags_against_dumps(tags, block_tags, item_tags, reg)  # no exception

    holed = dict(tags, block={k: v for k, v in tags["block"].items() if k != "logs"})
    try:
        X._check_tags_against_dumps(holed, block_tags, item_tags, reg)
    except SystemExit as exc:
        assert "block_tags.json" in str(exc), str(exc)
    else:
        raise AssertionError("a block namespace that lost a tag must abort")

    holed = dict(tags, item=dict(tags["item"], arrows=["minecraft:stick"]))
    try:
        X._check_tags_against_dumps(holed, block_tags, item_tags, reg)
    except SystemExit as exc:
        assert "recipes.json" in str(exc), str(exc)
    else:
        raise AssertionError("an item tag whose VALUES differ must abort")

    holed = dict(tags, **{"worldgen/structure": dict(tags["worldgen/structure"], ghost=[])})
    try:
        X._check_tags_against_dumps(holed, block_tags, item_tags, reg)
    except SystemExit as exc:
        assert "structure_tag" in str(exc), str(exc)
    else:
        raise AssertionError("a tag namespace disagreeing with its id list must abort")

    # No registries this run (--no-reports): the two Rust-read dumps are still
    # checked and the alias check is simply not reachable.
    X._check_tags_against_dumps(tags, block_tags, item_tags, None)


def test_the_dumps_this_wave_did_not_touch_are_still_written_from_the_jar_alone():
    """`criteria` and `tags.json` are ADDED capabilities. recipes.json,
    block_tags.json and loot_tables.json are the tree's ground truth (the Rust
    bot reads two of them) and this wave may not rewrite them, so their writers
    must not read the tag dump or the report."""
    import inspect
    source = inspect.getsource(X._extract)
    body = source.split("all_tags = _build_tags", 1)[1]
    for out in ("OUT_RECIPES", "OUT_BLOCK_TAGS", "OUT_LOOT"):
        stanza = body.split(f"{out}.write_text", 1)[1].split("))", 1)[0]
        for forbidden in ("registries", "all_tags", "advancement_criteria"):
            assert forbidden not in stanza, f"{out} payload reads {forbidden}"


if __name__ == "__main__":
    raise SystemExit(run_standalone(globals()))
