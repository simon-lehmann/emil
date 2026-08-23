#!/usr/bin/env python3
"""lint_stages.py — the mechanical gate every drill scenario passes through.

BREADTH_PLAN section 1. This linter decides NOTHING about whether a drill is
good: no opinion on whether the predicate is gameable, whether the geometry
encodes the capability, whether the rung isolates one link. Those are the W3
critics' job and a human's. This file only answers "is this stage object
well-formed enough that it could run, and is it written in the vocabulary the
registry agreed on" — and it answers that the same way the runner does, by
mirroring run_stages.sh's own parse rather than inventing a second, kinder one.

Two authorities, and the linter has none of its own:

  * `taxonomy.json` — every controlled vocabulary (families, tags, tools,
    runner features, blockers, milestone types, guard types, and the reserved
    words a scripted character may not say). The taxonomy's own comment states
    the contract: "lint_stages.py reads it and nothing else, so a family, tag,
    tool, runner feature, milestone type or guard type that is not written down
    here does not exist". So no vocabulary is hardcoded below. Adding a value is
    an edit to that file with a definition and a version bump, never a quiet
    widening here.
  * `run_stages.sh` — the shape checks. Every regex in the MILESTONE/GUARD
    sections below is COPIED from the runner's validation block (L359-L470) and
    applied to the SAME flattened string the runner's jq builds, because a
    linter whose parse is merely similar to the runner's is a linter that passes
    stages the runner then dies on, hours later, mid-batch. Two enumerations are
    PARSED out of it rather than restated — the sites build_site() implements
    (`load_sites`), the dimensions enter_dimension() can reach
    (`load_dimensions`) and the structures a `locate:` site may be pointed at
    (`load_structures`) — so all three are legal here the moment they are legal
    there, and never a moment before.

  * `data/mc/*.json` — the 26.2 dumps, for rules 2, 3 and 7. Not a vocabulary
    we chose; the server's. Six of the seven files, all written by
    `scripts/extract_mc_data.py` out of the same bundler jar the server runs:
    `registries.json` (THE name authority — the server's own `item`, `block`,
    `entity_type`, `particle_type`, `sound_event`, `mob_effect`, `structure`,
    `data_component_type`, `damage_type`, `villager_profession`, `game_rule`,
    `enchantment`, `potion`, `biome`, … registries, straight out of the data
    generator's report), `tags.json` (THE tag authority — every `#tag` in every
    namespace: block, item, entity_type, damage_type, enchantment,
    worldgen/structure, worldgen/biome, …), `block_tags.json` (the block
    namespace, still the authority for the rules written against it),
    `loot_tables.json` (see below), `advancements.json` (every vanilla
    advancement id, so a typo in the one predicate with no downstream catcher is
    caught here) and `stats.json` (the scoreboard stat types and custom stat
    ids). `recipes.json` is the seventh and this file no longer reads it at all
    — it was the ghost source.

    Every `#tag` in every scaffold command is tested against the FULL tag
    authority (`tags.json`: block, item, entity_type, damage_type,
    enchantment, worldgen/structure, worldgen/biome, …), not the block
    namespace alone — a `#tag` real in another namespace must not be reported
    as an unknown block tag.

    The discipline: when the linter needs to know what the server has, it
    reads a dump, and when the dump is wrong the fix is the extractor —
    `registries.json` IS the server's registry, so every real name is
    accepted and a filename cannot leak in. No hand-kept complement list
    survives (`ITEM_EXTRAS` and `ENTITY_EXTRAS` are deleted).

    The loot dump is still read, for ONE thing that is not an existence
    question: `loot_tables/entities/*` is the server's own statement of which
    entity types DIE AND DROP, i.e. which are living mobs (93 of the 158 types).
    Rule 7's actor-platform check needs that distinction — a zombie summoned off
    the prepared platform falls, suffocates or drowns, and a dropped `item`
    entity does not.

Severities:

  fatal — the stage is malformed. Exit non-zero. Nothing merges.
  note  — reported and counted, exit 0. Rule 8's `uncalibrated` is the plan's
          own designed-visible case ("It SHIPS, but visibly"); the other two
          notes are named at their checks. `--strict` makes every note fatal.

CLI:
  python train/stages/lint_stages.py [--registry PATH] [--taxonomy PATH]
                                     [--stage ID ...] [--json] [--strict]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

DEFAULT_REGISTRY = os.path.join(HERE, "stages.json")
DEFAULT_TAXONOMY = os.path.join(HERE, "taxonomy.json")
DEFAULT_MC_DIR = os.path.join(REPO, "data", "mc")
DEFAULT_RUNNER = os.path.join(HERE, "run_stages.sh")


# --------------------------------------------------------------------------
# findings
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    """One violation. `rule` is the stable id tests assert on — never the text.

    The message says what is wrong; `fix` says what to do about it, because a
    gate that only says no costs the author a round trip to find out why.
    """

    rule: str
    severity: str  # "fatal" | "note"
    stage: str | None
    where: str
    message: str
    fix: str

    def as_dict(self) -> dict:
        return asdict(self)

    def render(self) -> str:
        tag = "FATAL" if self.severity == "fatal" else "note "
        stage = self.stage or "<registry>"
        return (
            f"[{tag}] {stage}  {self.rule}  {self.where}\n"
            f"        {self.message}\n"
            f"        fix: {self.fix}"
        )


class LintError(Exception):
    """The linter itself cannot run (missing file, unreadable authority)."""


# --------------------------------------------------------------------------
# the 26.2 name dump (rules 2, 3 and 7)
# --------------------------------------------------------------------------

# The three registries every name check rests on. Absent or empty ⇒ the linter
# ABORTS rather than falls back: a gate running on a guessed universe is the
# defect this file spent two waves on, and "could not check" has to be louder
# than a wrong answer. `scripts/check_data_version.py` requires the same file.
REQUIRED_REGISTRIES = ("item", "block", "entity_type")


@dataclass(frozen=True)
class Names:
    """What exists on this server generation, read off data/mc/registries.json.

    `blocks`, `entities` and `items` are the server's OWN registries, not a
    reconstruction — see this module's docstring for what the reconstruction
    cost. `registries` carries every other one the dump ships (particle_type,
    sound_event, mob_effect, structure, structure_tag, potion, enchantment,
    damage_type, biome, game_rule, …) so a rule can ask by name instead of
    declining to check.

    ITEM AND BLOCK ARE NOT NESTED. 154 real blocks have no item (`wall_torch`,
    `beetroots`, every `*_wall_sign`) and 495 items are not blocks, so
    `is_item` is membership in the ITEM registry alone: `give minecraft:
    wall_torch` fails on this server, and a gate that answered "sure, it's a
    block" would be lying about a `give` that dies in preflight.
    """

    blocks: frozenset[str]
    entities: frozenset[str]
    items: frozenset[str]
    block_tags: frozenset[str]
    mobs: frozenset[str]
    registries: dict[str, frozenset[str]]
    version: str
    # compare=False so the frozen dataclass's generated __eq__/__hash__ do not
    # try to hash a dict.
    tags: dict[str, frozenset[str]] = field(default_factory=dict, compare=False)
    tag_members: dict[str, dict[str, frozenset[str]]] = field(
        default_factory=dict, compare=False
    )

    # `data/mc/tags.json` keys the worldgen namespaces by their full path. A
    # scaffold names them by the registry the ARGUMENT belongs to, so the two
    # spellings are aliased here rather than at every call site.
    TAG_NAMESPACE_ALIASES = {
        "structure": "worldgen/structure",
        "biome": "worldgen/biome",
        "configured_feature": "worldgen/configured_feature",
    }

    def tag_namespace(self, registry: str) -> frozenset[str]:
        """Every `#tag` the server has in ONE registry's namespace.

        A `#tag` in a scaffold command must be checked against its own
        registry's namespace, not `block_tags` alone — `#minecraft:arrows`
        (an item tag) is not a block tag, and reporting it as one points the
        author at the wrong registry (W0_REPORT.md §10.4.2).
        """
        return self.tags.get(self.TAG_NAMESPACE_ALIASES.get(registry, registry), frozenset())

    def has_every_tag_namespace(self) -> bool:
        """Did `tags.json` supply the whole universe, or only `block_tags.json`?

        `_check_tag_anywhere` may only REFUSE when this is true. On a checkout
        with block tags alone, "not a block tag" and "not a tag" are different
        statements, and answering the second with the first refuses real tags
        that live outside the block namespace.
        """
        return len(self.tags) > 1

    def any_tag_namespace(self, tag: str) -> str | None:
        """The first namespace that HAS this tag, or None. For unknown positions.

        Used only where the grammar cannot say which registry a `#tag` belongs
        to. Answering "it exists somewhere" is weaker than a positional check
        and much better than refusing a real tag for sitting in a slot nobody
        wrote a grammar for.
        """
        for namespace in sorted(self.tags):
            if tag in self.tags[namespace]:
                return namespace
        return None

    def tag_expands_to(self, registry: str, tag: str) -> frozenset[str] | None:
        """The entity/item/block ids one tag names, or None when unknown.

        `#minecraft:skeletons` is [skeleton, stray, wither_skeleton,
        skeleton_horse, bogged, parched] — which is how `_selector_hits_players`
        can now answer that `kill @e[type=#minecraft:skeletons]` provably cannot
        hit the body, instead of judging the selector un-narrowed because its
        regex could not match a `#`.
        """
        space = self.tag_members.get(self.TAG_NAMESPACE_ALIASES.get(registry, registry))
        if not space:
            return None
        return space.get(tag)

    def is_block(self, name: str) -> bool:
        return name in self.blocks

    def is_entity(self, name: str) -> bool:
        return name in self.entities

    def is_item(self, name: str) -> bool:
        return name in self.items

    def is_any(self, name: str) -> bool:
        return name in self.blocks or name in self.entities or name in self.items

    def is_mob(self, name: str) -> bool:
        """Does this entity type die and drop, i.e. is it a living creature?

        The `loot_tables/entities/*` half of the loot dump, which is the only
        thing the loot dump is still read for. 93 of 158 types on 26.2; the
        other 65 are projectiles, vehicles, displays and `item`.
        """
        return name in self.mobs

    def registry(self, name: str) -> frozenset[str]:
        return self.registries.get(name, frozenset())

    def is_registered(self, name: str) -> bool:
        """Is this id in ANY registry the dump carries?

        The residual sweep for verbs whose arguments span several registries in
        one command (`particle minecraft:block minecraft:stone`). Wide on
        purpose — it is the net under the per-argument checks, not a substitute
        for them.
        """
        return any(name in ids for ids in self.registries.values())


def load_names(mc_dir: str = DEFAULT_MC_DIR) -> Names:
    def read(name: str) -> dict:
        path = os.path.join(mc_dir, name)
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except OSError as exc:
            raise LintError(f"cannot read the 26.2 dump {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LintError(f"the 26.2 dump {path} is not valid JSON: {exc}") from exc

    tags_doc = read("block_tags.json")
    loot_doc = read("loot_tables.json")
    registries_doc = read("registries.json")
    # The FULL tag universe, keyed by the registry each namespace belongs to.
    # Optional: a checkout without `tags.json` degrades to "block tags only,
    # everything else unchecked" rather than to a wrong answer.
    try:
        all_tags_doc = read("tags.json")
    except LintError:
        all_tags_doc = {}
    try:
        with open(os.path.join(mc_dir, "VERSION"), encoding="utf-8") as handle:
            version = handle.read().strip()
    except OSError:
        version = "unknown"

    raw = registries_doc.get("registries")
    if not isinstance(raw, dict):
        raise LintError(
            f"{os.path.join(mc_dir, 'registries.json')} has no `registries` object — "
            "re-run scripts/extract_mc_data.py (it needs the data generator; see its "
            "--reports flag)."
        )
    registries = {
        name: frozenset(str(i) for i in ids)
        for name, ids in raw.items()
        if isinstance(ids, list)
    }
    for kind in REQUIRED_REGISTRIES:
        if not registries.get(kind):
            raise LintError(
                f"{os.path.join(mc_dir, 'registries.json')} carries no '{kind}' registry. "
                "The linter refuses to run on a guessed name universe: a gate that "
                "accepts 706 ids that do not exist and refuses 92 that do is worse than "
                "no gate. Re-run scripts/extract_mc_data.py --reports."
            )
    dumped = registries_doc.get("version")
    if isinstance(dumped, str) and version not in ("unknown", dumped):
        raise LintError(
            f"data/mc/VERSION says {version!r} but registries.json was written for "
            f"{dumped!r} — the dumps describe two different server generations. "
            "Re-run scripts/extract_mc_data.py."
        )

    block_tags = set(tags_doc.get("tags", {}))
    # First path segment only: `entities/sheep/black` is a colour sub-table of
    # the sheep loot table, not an entity type.
    mobs = {
        key.split("/")[1]
        for key in loot_doc.get("loot_tables", {})
        if key.startswith("entities/") and "/" in key
    }

    raw_tags = all_tags_doc.get("tags")
    tags: dict[str, frozenset[str]] = {}
    tag_members: dict[str, dict[str, frozenset[str]]] = {}
    if isinstance(raw_tags, dict):
        for namespace, entries in raw_tags.items():
            if not isinstance(entries, dict):
                continue
            tags[namespace] = frozenset(str(t) for t in entries)
            tag_members[namespace] = {
                str(name): frozenset(
                    str(m).split(":", 1)[-1] for m in members if isinstance(m, str)
                )
                for name, members in entries.items()
                if isinstance(members, list)
            }
    # `block_tags.json` stays the authority for the block namespace it was
    # written for; `tags.json` only fills the namespaces nothing was reading.
    tags["block"] = frozenset(block_tags) or tags.get("block", frozenset())

    return Names(
        blocks=registries["block"],
        entities=registries["entity_type"],
        items=registries["item"],
        block_tags=frozenset(block_tags),
        mobs=frozenset(mobs),
        registries=registries,
        version=version,
        tags=tags,
        tag_members=tag_members,
    )


def load_advancements(mc_dir: str = DEFAULT_MC_DIR) -> frozenset[str] | None:
    """Every vanilla advancement id, without the namespace.

    Advancements are ordinary datapack files (data/minecraft/advancement/**.json,
    1688 of them on 26.2), and extract_mc_data.py writes their paths to
    data/mc/advancements.json.

    This matters more than the other name dumps, because the advancement probe
    is the one predicate with NO downstream catcher of any kind: `advancement
    query` does not exist, an id the server does not know answers "Test failed"
    rather than erroring, and --dry-scaffold reads "not granted yet" and
    "cannot ever be granted" identically. Without this dump, a typo is a
    milestone that can never fire and nothing anywhere says so.

    Returns None when the dump is absent, and the caller reports that it could
    not check rather than silently passing everything.
    """
    path = os.path.join(mc_dir, "advancements.json")
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    ids = doc.get("advancements")
    if not isinstance(ids, list) or not ids:
        return None
    return frozenset(str(i).split(":", 1)[-1] for i in ids)


@dataclass(frozen=True)
class StatVocabulary:
    """The scoreboard criterion grammar, read off the server's own Stats class.

    `types` are the nine `<type>`s in `minecraft.<type>:minecraft.<name>` and
    `custom` are the ids the `custom` type may name. Both come from
    data/mc/stats.json (extract_mc_data.py reads them out of the constant pool
    of net/minecraft/stats/Stats.class, which the Mojang-mapped jar on this box
    ships readable). `available` is false when the dump could not be read, and
    the linter then reports that it could not check instead of passing.
    """

    types: frozenset[str]
    custom: frozenset[str]
    available: bool

    # Which name space each stat type indexes. This is the mapping the grammar
    # is FOR — a criterion is not merely well-shaped, it names a thing, and the
    # thing has to exist or the objective sits at zero forever and the drill
    # never completes.
    KIND = {
        "mined": "block",
        "crafted": "item",
        "used": "item",
        "broken": "item",
        "picked_up": "item",
        "dropped": "item",
        "killed": "entity",
        "killed_by": "entity",
        "custom": "custom",
    }


@dataclass(frozen=True)
class Advancement:
    """One advancement's criteria and its AND-of-ORs requirement matrix.

    `criteria` maps criterion name -> {"trigger": ..., "conditions": {...}} and
    `requirements` is vanilla's CNF: a list of groups, each group satisfied by
    ANY one of the criterion names in it, and the advancement granted when every
    group is satisfied. All 1688 vanilla advancements carry the field on 26.2,
    so there is no default to reconstruct.
    """

    path: str
    criteria: dict
    requirements: list


def load_advancement_specs(
    mc_dir: str = DEFAULT_MC_DIR, repo: str = REPO
) -> dict[str, Advancement] | None:
    """The advancement CRITERIA, for the reachability check.

    `load_advancements()` above answers "does this id exist". This answers the
    harder question W0 §9.7 ranked as the one predicate with no downstream
    catcher of any kind: is the milestone ALREADY TRUE when the go signal fires?
    `advancement query` does not exist, an unknown id and an ungranted id both
    answer "Test failed", and --dry-scaffold therefore cannot tell "not yet"
    from "already". Only lint time can, and only with the criteria in hand.

    TWO SOURCES, in order, and the fallback is the reason this function is
    longer than its siblings:

      1. `data/mc/advancements.json`'s optional `criteria` object. The dump
         writes ids today and nothing else; when scripts/extract_mc_data.py
         grows the block (it already has the jar open and reads every one of
         these files to list them), this path takes over and the jar is never
         touched.
      2. The bundler jar under `server/data/cache/`, read the same way
         extract_mc_data.py reads it. 0.13 s for all 1688, measured, and only
         paid when a stage actually carries an `advancement` milestone.

    Returns None when neither is available, and the caller then reports that it
    could not check rather than passing silently — the same discipline as
    load_sites() and load_stats().
    """
    path = os.path.join(mc_dir, "advancements.json")
    version = "unknown"
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        version = str(doc.get("version") or "unknown")
        block = doc.get("criteria")
        if isinstance(block, dict) and block:
            out = {}
            for key, spec in block.items():
                if isinstance(spec, dict) and isinstance(spec.get("criteria"), dict):
                    out[str(key).split(":", 1)[-1]] = Advancement(
                        str(key).split(":", 1)[-1],
                        spec["criteria"],
                        spec.get("requirements") or [],
                    )
            if out:
                return out
    except (OSError, json.JSONDecodeError):
        pass

    if version == "unknown":
        try:
            with open(os.path.join(mc_dir, "VERSION"), encoding="utf-8") as handle:
                version = handle.read().strip()
        except OSError:
            return None
    return _advancements_from_jar(repo, version)


MONSTERS_ADVANCEMENT = "adventure/kill_all_mobs"


def load_monsters(specs: dict | None) -> frozenset[str] | None:
    """Which mobs the server refuses to `summon` while the difficulty is peaceful.

    26.2 answers `summon minecraft:zombie` on a peaceful world with
    `commands.summon.failed.peaceful` — "Monsters cannot be summoned in Peaceful
    difficulty" (archived in W0_REPORT.md §3) — so a scaffold row that summons
    one onto a peaceful stage does not build an adversary, it aborts the
    scaffold. Nothing saw that: the row is well-formed, the entity exists, and
    `--dry-scaffold` reads a completion that stays false.

    THE UNIVERSE IS THE GAME'S OWN, not a list kept here: the criteria of the
    `adventure/kill_all_mobs` advancement — "Monsters Hunted", vanilla's own
    enumeration of the hostile mobs (41 on 26.2). It rides in on
    `load_advancement_specs()` and needs no second source.

    IT IS A FLOOR, deliberately, and the direction matters. Cross-checked
    against the other category signal the jar carries (the `monster` key of
    every biome's own `spawners` block, 22 entries): 20 of those 22 are in this
    list, and the two that are not — `ocelot` and `sulfur_cube` — are left OUT
    rather than unioned in. `ocelot` under a `monster` spawn key is a spawn
    BUDGET, not a category, and a taming drill summoning one onto a peaceful
    stage is correct input. A monster this list misses is a hole; a creature it
    invented would be this wave's own failure mode, and holes are the cheaper
    of the two.

    Returns None when the advancement criteria are unavailable (no jar, no
    `criteria` block in data/mc/advancements.json), and the caller then reports
    that it could not check rather than passing silently.
    """
    if not specs:
        return None
    spec = specs.get(MONSTERS_ADVANCEMENT)
    if spec is None or not getattr(spec, "criteria", None):
        return None
    return frozenset(str(k).split(":", 1)[-1] for k in spec.criteria)


_JAR_ADVANCEMENT_CACHE: dict[str, dict | None] = {}


def _advancements_from_jar(repo: str, version: str) -> dict[str, Advancement] | None:
    """data/minecraft/advancement/**.json out of the Mojang bundler jar.

    Memoised per jar path: the W3 pipeline lints one stage at a time, so the
    real registry is walked 43 times in a single test run and the 0.13 s would
    be paid 43 times over.
    """
    jar = os.path.join(repo, "server", "data", "cache", f"mojang_{version}.jar")
    if jar in _JAR_ADVANCEMENT_CACHE:
        return _JAR_ADVANCEMENT_CACHE[jar]
    _JAR_ADVANCEMENT_CACHE[jar] = None
    if not os.path.exists(jar):
        return None
    try:
        import io
        import zipfile

        with zipfile.ZipFile(jar) as bundler:
            inner = f"META-INF/versions/{version}/server-{version}.jar"
            with zipfile.ZipFile(io.BytesIO(bundler.read(inner))) as server:
                prefix = "data/minecraft/advancement/"
                out: dict[str, Advancement] = {}
                for name in server.namelist():
                    if not (name.startswith(prefix) and name.endswith(".json")):
                        continue
                    doc = json.loads(server.read(name))
                    criteria = doc.get("criteria")
                    if not isinstance(criteria, dict):
                        continue
                    key = name[len(prefix):-len(".json")]
                    out[key] = Advancement(
                        key, criteria, doc.get("requirements") or [[c] for c in criteria]
                    )
        _JAR_ADVANCEMENT_CACHE[jar] = out or None
        return _JAR_ADVANCEMENT_CACHE[jar]
    except (OSError, KeyError, ValueError):
        return None


def load_stats(mc_dir: str = DEFAULT_MC_DIR) -> StatVocabulary:
    path = os.path.join(mc_dir, "stats.json")
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return StatVocabulary(frozenset(), frozenset(), False)
    types = doc.get("stat_types")
    custom = doc.get("custom_stats")
    if not isinstance(types, list) or not types or not isinstance(custom, list) or not custom:
        return StatVocabulary(frozenset(), frozenset(), False)
    return StatVocabulary(frozenset(types), frozenset(custom), True)


def load_sites(runner_path: str = DEFAULT_RUNNER) -> frozenset[str] | None:
    """The site names build_site() implements TODAY.

    Read off the runner's own `die` enumeration rather than restated here, so a
    new site is legal to the linter the moment it is legal to the runner and
    never a moment before. taxonomy.json has no `sites` block yet; when it grows
    one it becomes the authority and this parse retires. Returns None when the
    line cannot be found — the caller then reports that it could not check
    rather than silently passing everything.
    """
    try:
        with open(runner_path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        return None
    match = re.search(r"unknown site type[^\n]*?\(knows:\s*([^)]*)\)", source)
    if not match:
        return None
    sites = {s.strip() for s in match.group(1).split(",") if s.strip()}
    return frozenset(sites) or None


def load_dimensions(runner_path: str = DEFAULT_RUNNER) -> frozenset[str] | None:
    """The `world.dimension` values run_stages.sh can actually reach TODAY.

    Same shape and same reason as load_sites(): the runner's own refusal is the
    authority, so a dimension is legal to the linter the moment it is legal to
    the runner and never a moment before. `the_end` is deliberately NOT in that
    list at the time of writing — probe_dimensions.sh proved the join mechanism
    there, but no `end:*` site builder exists, so a stage authored for it would
    have nowhere to stand. Returns None when the line cannot be found.
    """
    try:
        with open(runner_path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        return None
    match = re.search(r"unknown world\.dimension[^\n]*?\(knows:\s*([^)]*)\)", source)
    if not match:
        return None
    dims = {d.strip() for d in match.group(1).split(",") if d.strip()}
    return frozenset(dims) or None


def load_site_radii(runner_path: str = DEFAULT_RUNNER) -> dict[str, int] | None:
    """How far the PREPARED GROUND reaches, per site, out of build_site() itself.

    Same discipline as load_sites(): parsed, not restated, so the day a site is
    widened the linter widens with it. What is parsed is the site's own platform
    fill — the `fill ~-N … ~N … minecraft:<floor>` that lays the ground the
    actors stand on — and the half-width is the SMALLEST of that fill's four
    horizontal extents, because an actor may land on any side.

    Why it matters: an actor placed past the platform edge lands on whatever
    the seed generated, not prepared ground — it can fall out of a milestone's
    y-span (an `entity_absent` completion reading TRUE before the drill
    starts) or make a kill-counter completion unreachable, turning a
    scaffolding accident into what a run reports as Emil's failure.

    Sites that DELEGATE (`build_site "$ctr" "arena:flat"`) inherit, and sites
    with no platform fill at all (mine:*, nether:*, locate:*) are absent from
    the result rather than given a made-up number — the caller then does not
    check rather than guessing.
    """
    try:
        with open(runner_path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        return None
    body = re.search(r"\nbuild_site\(\)\s*\{(.*?)\n\}\n", source, re.DOTALL)
    if not body:
        return None
    arms = re.split(r"\n\s{4}(?=[a-z*])", body.group(1))
    radii: dict[str, int] = {}
    delegates: dict[str, str] = {}
    for arm in arms:
        head = re.match(r"\s*([a-z_:|*]+)\)", arm)
        if not head:
            continue
        labels = [l for l in head.group(1).split("|") if l and "*" not in l]
        if not labels:
            continue
        # The platform fill: a horizontal `fill ~-A ~<y> ~-B  ~C ~<y> ~D <block>`
        # laying ground (grass_block / netherrack / stone), not a clearance fill
        # of air and not a caret-frame wall.
        best: int | None = None
        for match in re.finditer(
            r"fill ~-(\d+) ~-?\d* ~-(\d+) ~(\d+) ~-?\d* ~(\d+) minecraft:([a-z_]+)", arm
        ):
            if match.group(5) == "air":
                continue
            span = min(int(match.group(i)) for i in (1, 2, 3, 4))
            best = span if best is None else max(best, span)
        delegate = re.search(r'build_site "\$ctr" "([a-z_:]+)"', arm)
        for label in labels:
            if best is not None:
                radii[label] = best
            elif delegate:
                delegates[label] = delegate.group(1)
    for label, target in delegates.items():
        if target in radii:
            radii[label] = radii[target]
    return radii or None


def load_structures(runner_path: str = DEFAULT_RUNNER) -> frozenset[str] | None:
    """The structures a `locate:<structure>` site may be pointed at TODAY.

    Parsed from the runner's `LOCATE_STRUCTURES=` assignment rather than from
    its die message, which is the one place this differs from load_sites() and
    load_dimensions(): the runner builds that message out of the variable, so
    the die line carries the expansion and not the values. The assignment is
    still the single home of the list — this reads it, nothing restates it.

    Deliberately NOT the same thing as "structures /locate knows about". The
    runner's list is shorter than the twelve probe_structures.sh located, and
    every omission is a builder limitation with a reason (overworld-only height
    model; a deep-ocean-only structure has no dry join column). Returns None
    when the assignment cannot be found.
    """
    try:
        with open(runner_path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        return None
    match = re.search(r'^LOCATE_STRUCTURES="([^"]*)"', source, re.MULTILINE)
    if not match:
        return None
    return frozenset(s for s in match.group(1).split() if s) or None


# --------------------------------------------------------------------------
# jq mirroring
# --------------------------------------------------------------------------

def jq_tostring(value: Any) -> str:
    """jq's `tostring`, for the fields the runner flattens through it.

    A float box coordinate is the case this exists for: jq renders 3.5 as
    "3.5", which then fails the runner's integer regex. Reproducing the
    rendering is what lets the linter apply the runner's regex to the runner's
    actual string instead of to a Python guess about it.
    """
    if isinstance(value, str):
        return value
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, separators=(",", ":"), sort_keys=False)


def _as_int(value: Any) -> int | None:
    """The value as an int, or None — `True` is not 1 here, it is nonsense."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


# Copied verbatim from run_stages.sh. Line numbers are where each lives at the
# time of writing; the point of the comment is that these are QUOTATIONS, and a
# runner change that edits one of them has to edit its twin here.
RE_IN_BOX = re.compile(r"^-?[0-9]+(,-?[0-9]+){5}$")                     # L387
RE_ENTITY_IN_BOX = re.compile(r"^-?[0-9]+(,-?[0-9]+){5},[a-z_]+,[0-9]+$")  # L398
RE_BLOCKS_CLEAR = re.compile(
    r"^[a-z_:#]+\|-?[0-9]+,-?[0-9]+,-?[0-9]+(;-?[0-9]+,-?[0-9]+,-?[0-9]+)*$"
)                                                                        # L409
RE_UINT = re.compile(r"^[0-9]+$")                       # near radius L377, stall
                                                        # near_exempt L449,
                                                        # guard max L452/min L459
# Phase 2's six. Same rule: these are QUOTATIONS of run_stages.sh's own case
# arms, applied to the same flattened string its jq builds, so a runner edit
# that widens or narrows one has to edit its twin here.
RE_BLOCK_AT = re.compile(
    r"^-?[0-9]+,-?[0-9]+,-?[0-9]+,[a-z_:#/]+(;-?[0-9]+,-?[0-9]+,-?[0-9]+,[a-z_:#/]+)*$"
)
RE_BLOCK_COUNT = re.compile(r"^-?[0-9]+(,-?[0-9]+){5},[a-z_:#/]+$")
RE_ENTITY_ABSENT = re.compile(r"^-?[0-9]+(,-?[0-9]+){5},[a-z_]+$")
RE_ADVANCEMENT = re.compile(r"^[a-z_]+:[a-z_0-9]+(/[a-z_0-9]+)+$")
RE_ITEM_LOST_SPEC = re.compile(
    r"^minecraft\.picked_up:minecraft\.[a-z_]+,minecraft\.used:minecraft\.[a-z_]+$"
)

# The runner's caps, and they are the runner's numbers, not the linter's
# opinion: one `execute if block` costs ~48 ms on this box, rcon-cli
# concatenates multiple arguments into ONE command so there is no batching, and
# the poll loop sleeps 5 s. 32 cells is ~1.5 s of that, 64 is ~3.1 s.
BLOCK_AT_CELL_CAP = 32
BLOCK_COUNT_VOLUME_CAP = 64

# Dimensions dimension_is may name. the_end is here and world.dimension refuses
# it on purpose: B6 means the runner cannot BUILD a site there, which does not
# stop the body from walking in, and "he reached the end" is the drill.
DIMENSIONS = ("overworld", "the_nether", "the_end")

# Vanilla's advancement root tabs. The FALLBACK check now: data/mc/
# advancements.json carries all 1688 ids, so a real id is checked whole, and
# this list only speaks when that dump cannot be read. It is still worth
# keeping, because an id the server does not know answers "Test failed" rather
# than an error, so a linter that could not read the dump and said nothing
# would be the worst of the three outcomes.
ADVANCEMENT_ROOTS = frozenset({"story", "nether", "end", "adventure", "husbandry", "recipes"})

# Scoreboard criteria. Vanilla accepts two shapes: a handful of built-in names,
# and `minecraft.<stat_type>:minecraft.<id>`. A typo'd criterion is an
# objective that sits at 0 for the whole rollout, i.e. a drill that can never
# complete and never says why. Criteria are the substance of most of the
# registry's completion predicates, so this is the check with the widest reach.
RE_STAT_CRITERION = re.compile(r"^minecraft\.([a-z_]+):minecraft\.([a-z0-9_]+)$")
SIMPLE_CRITERIA = frozenset(
    {
        "dummy", "trigger", "deathCount", "playerKillCount", "totalKillCount",
        "health", "food", "air", "armor", "xp", "level",
    }
)
RE_TEAM_CRITERION = re.compile(r"^(teamkill|killedByTeam)\.[a-z_]+$")
# The two built-ins that are not world truth: nothing but a command moves them.
# A predicate resting on either is the harness's opinion of what happened, which
# is the one thing drill-design says a milestone may never be.
COMMAND_ONLY_CRITERIA = frozenset({"dummy", "trigger"})

# Custom stats that count EFFORT or CLOCK rather than an outcome. A completion
# milestone resting on one of these is a state counter by construction —
# BREADTH_PLAN section 6's first refusal — because the counter moves for
# existing rather than for achieving. `walk_one_cm` is the odometer, `play_time`
# is "he was still alive", `jump` is a twitch.
#
# The complement is the point: `animals_bred`, `mob_kills`, `fish_caught`,
# `sleep_in_bed` and every mined/crafted/used/picked_up criterion are OUTCOMES
# and are deliberately not here. That is the line this rule can draw mechanically
# — see rule 2's `_completion_shape` for the half it cannot.
ACTIVITY_COUNTER_STATS = frozenset(
    {
        "play_time",
        "total_world_time",
        "time_since_death",
        "time_since_rest",
        "leave_game",
        "sneak_time",
        "jump",
        "damage_taken",
        "damage_dealt",
        "damage_dealt_absorbed",
        "damage_dealt_resisted",
        "damage_absorbed",
        "damage_resisted",
        "damage_blocked_by_shield",
    }
)


def is_activity_counter(stat: str) -> bool:
    """…plus every distance odometer, which all end `_one_cm`."""
    return stat in ACTIVITY_COUNTER_STATS or stat.endswith("_one_cm")


# The runner's `max` default (run_stages.sh: `.max // 2147483647`). A guard that
# STATES this number states the default, so it disqualifies nothing — and the
# fix text of R3.guard_no_cap_or_floor names the value out loud, which is how
# the evasion was found.
GUARD_MAX_NO_OP = 2147483647

# Rule 15's window. `dawn` counts sunrise wraps from the go signal, so a stage
# that starts the clock just short of sunrise completes on the second poll of a
# motionless body — shelter v7's mistake with the numbers filled in. 6000 ticks
# is a quarter of a world day (~5 real minutes unboosted) and the three dawn
# stages in the registry sit at 10500, 11000 and 14600 ticks to go, so the floor
# is a floor and not a redefinition of what they do.
TICKS_PER_DAY = 24000
DAWN_FREE_PASS_TICKS = 6000

# Rule 8's sanity ceilings. Not style: BREADTH_PLAN section 5 sizes the first
# full sweep as an overnight run whose wall clock is the SUM of these numbers
# over ~290 stages, so one absurd budget is a lane held for as long as it says.
# The registry's own worst cases are 1800 s, 90 turns and 112 s/turn
# (night_wait_t1, whose whole capability is waiting), so every threshold here
# sits well clear of a real stage.
TIMEOUT_CEILING_S = 7200
MAX_TURNS_CEILING = 500
SECONDS_PER_TURN_NOTE = 600

# What each scaffold verb can actually say back. rcon_expect matches a SUBSTRING
# of the reply, so a row whose `expect` no verb could ever produce dies at
# rollout time after three retries — the failure mode is a scaffold abort that
# reads like a server problem. Only verbs with a rigid reply grammar are listed;
# `gamerule`, `scoreboard` and `data` answer too many shapes to pin, and a head
# that is absent here is simply not checked rather than guessed at.
# The test is bidirectional substring, because the registry's own expects are
# both prefixes ("Changed the block" of "Changed the block at x, y, z") and
# fragments ("filled" of "Successfully filled 9 block(s)").
#
# SOURCED FROM THE SERVER'S OWN LANGUAGE FILE, not from memory. Every fragment
# below is a lower-cased substring of a `commands.<head>.*` value in
# `assets/minecraft/lang/en_us.json` inside the 26.2 bundler jar — which the
# SERVER jar ships, so it is the same text rcon renders.
#
# `test_expect_replies_are_the_servers_own_strings` re-derives all of this from
# the jar whenever the jar is on disk, so the next drift is caught by a test
# instead of by a dead rollout.
EXPECT_REPLIES: dict[str, tuple[str, ...]] = {
    "setblock": ("changed the block at", "could not set the block"),
    "fill": ("successfully filled", "no blocks were filled"),
    "summon": ("summoned new",),
    "give": ("gave",),
    "clone": ("successfully cloned",),
    "kill": ("killed",),
    "tp": ("teleported",),
    "teleport": ("teleported",),
    "place": ("generated structure", "placed", "generated jigsaw",
              "loaded template"),
    "item": ("replaced a slot",),
    "effect": ("applied effect", "removed effect", "removed every effect"),
    "particle": ("displaying particle",),
    "playsound": ("played sound",),
    "spawnpoint": ("set spawn point",),
    "setworldspawn": ("set the world spawn point",),
    "time": ("set the time to", "the time is", "tick(s)"),
    "weather": ("set the weather to",),
    "difficulty": ("the difficulty has been set to", "the difficulty did not change",
                   "the difficulty is"),
    # forceload's four families, spelled out. The reply is "Marked 4 chunks in
    # minecraft:overworld from … to be force loaded", so the fragment an
    # author copies out of it has to be IN the table.
    "forceload": ("to be force loaded", "for force loading",
                  "is marked for force loading", "is not marked for force loading",
                  "unmarked all force loaded chunks",
                  "no chunks were marked for force loading",
                  "no chunks were removed from force loading",
                  "force loaded chunk", "no force loaded chunks were found"),
    # Same sourcing rule as everything above: every fragment is a lower-cased
    # substring of a `commands.<head>.*` value in the 26.2 bundler jar's
    # en_us.json, and test_expect_replies_are_the_servers_own_strings
    # re-derives all of it.
    "clear": ("removed", "item(s) from", "found"),
    "tick": ("target tick rate", "the game is", "stepping", "sprint"),
    "locate": ("the nearest", "could not find", "there is no structure with type"),
    "experience": ("gave", "experience levels", "experience points"),
    "tag": ("added tag", "removed tag", "has no tags", "total tags",
            "already has the tag", "does not have this tag"),
    "damage": ("applied", "damage to", "invulnerable"),
    "ride": ("started riding", "stopped riding", "is already riding",
             "is not riding", "couldn't start riding", "can't be ridden"),
    "gamemode": ("game mode",),
    "advancement": ("granted", "revoked", "couldn't grant", "couldn't revoke"),
}

DIFFICULTIES = frozenset({"peaceful", "easy", "normal", "hard", "0", "1", "2", "3"})
WEATHERS = frozenset({"clear", "rain", "thunder"})

# Verbs whose namespaced arguments come from a registry the BLOCK/ITEM/ENTITY
# sweep cannot answer. `registries.json` carries particle_type (125),
# sound_event (1968), mob_effect (40) and structure (34), so three and a half
# of the four are CHECKED — see _scaffold_registry_argument, which validates
# the one argument whose registry is known and leaves the rest to the residual
# sweep.
#
# What is still unchecked, and therefore still a note: `place feature`
# (configured_feature), `place jigsaw` (template_pool) and `place template`
# (structure template) name three registries the dump does not carry. `place
# structure` IS checked.
UNCHECKED_PLACE_KINDS = frozenset({"feature", "jigsaw", "template"})

# head -> (registry name, index of the argument that names it, human label).
# The index is into the argument list AFTER the head. `effect give|clear
# <targets> <effect>` puts it third; `place structure <id>` second; `particle`
# and `playsound` first.
SCAFFOLD_ID_ARGUMENTS: dict[str, tuple[str, int, str]] = {
    "particle": ("particle_type", 0, "particle"),
    "playsound": ("sound_event", 0, "sound event"),
}

# --------------------------------------------------------------------------
# item components (26.2's only way to hand enchanted, damaged or named gear)
# --------------------------------------------------------------------------
# A component key like `minecraft:enchantments={"minecraft:sharpness":2}`
# names a `data_component_type`, and its enchantment id, block, entity and
# item are different registries — the residual sweep's `is_any` (block ∪
# entity ∪ item) cannot answer for a component payload (W0_REPORT.md §10.4.1).
#
# The fix is the file's own stated principle, applied: resolve a token against
# the registry its POSITION implies. A component KEY is a `data_component_type`
# — a registry `registries.json` carries — so it is CHECKED, not waved through.
#
# The component's VALUE is the part no single registry answers: `enchantments`
# is a map of enchantment ids, `potion_contents` mixes potion and mob_effect,
# `custom_name` is raw JSON text and `fireworks` names nothing at all. Where the
# payload's registry is known it is stated below and checked exactly; where it
# is not, the payload's ids are asked the widest question the dump can answer
# (`is_registered`), which accepts `minecraft:swiftness` and `minecraft:farmer`
# and still refuses a typo.
COMPONENT_PAYLOAD_REGISTRY: dict[str, str] = {
    "enchantments": "enchantment",
    "stored_enchantments": "enchantment",
}

# Gamerules a scaffold row MAY set, because they change no gameplay at all —
# they change who hears the console. All three are what run_stages.sh:2308-2309
# issues itself before any scaffold runs, so their effect on `rcon_expect` is
# not a theory: the runner has always sent two of them and rcon still gets its
# replies (the rcon source receives command output regardless of the rule).
#
# The refusal stays blanket for the other 56. `gamerule` has no home in the
# registry's `world` block, so this list is the only channel — which is exactly
# why it is a LIST and not a relaxation: `keep_inventory true` under a recovery
# stage, `do_daylight_cycle false` under a dawn stage and `mob_griefing false`
# under a creeper stage each hand the trajectory the thing the drill measures,
# and every one of them survives into every rollout of the batch invisibly.
GAMERULES_WITH_NO_GAMEPLAY_EFFECT = frozenset(
    {"send_command_feedback", "log_admin_commands", "command_block_output"}
)

# `damage <targets> <amount> …` in half-hearts. A player joins at 20, so an
# amount at or past the full bar kills the body outright — before the go signal,
# on a rollout that then opens on a death he did not cause. Below it the command
# is a HAZARD, which is the same direction as portal_cast_t0's lava and is the
# reason the verb is admitted at all.
PLAYER_MAX_HEALTH = 20

# Game modes a scaffold may assert on the body. `survival` is the mode every
# drill already assumes, so stating it is a premise. The other three are not:
# `creative` hands him every item and flight (it pays any acquisition
# completion outright), `spectator` makes him non-solid and invulnerable, and
# `adventure` silently removes his ability to break blocks — a handicap the
# registry does not state and the trajectory cannot see.
GAMEMODES = frozenset({"survival", "creative", "adventure", "spectator"})
GAMEMODES_A_SCAFFOLD_MAY_SET = frozenset({"survival"})

# `tick <subcommand>`. `query` is a pure read and the only one admitted:
# `rate`, `sprint`, `freeze`, `unfreeze` and `step` all move the server clock,
# which is STAGE_TICK_BOOST's job — and the runner's boost carries a family
# allowlist, a x20 ceiling and a probe stamp (run_stages.sh:464-483) that a
# scaffold row routes straight around.
TICK_SUBCOMMANDS_A_SCAFFOLD_MAY_RUN = frozenset({"query"})

SLUG_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
RUNG_SUFFIX_RE = re.compile(r"_t(\d+)$")

# Rule 3's exemption. A stage may ship without a death guard, but only if the
# comment SAYS SO in a phrase a machine can find — the same shape as rule 4's
# marker, and for the same reason. Grepping for the word "death" would pass
# every comment that mentions a death anywhere, which is most of them.
NO_DEATH_EXEMPTION = "NO_DEATH EXEMPTION:"
LAZIEST_POLICY = "LAZIEST POLICY:"
DEATHS_CRITERION = "minecraft.custom:minecraft.deaths"

# Vanilla's hard fill limit (rule 7). A fill past it is refused by the server
# with a message rcon_expect will not match — a scaffold that fails loudly if
# you are lucky and silently if you are not.
FILL_LIMIT = 32768

# Scaffold command heads the linter accepts. Deliberately a closed list: an
# unrecognised head is reported, not waved through, because the whole value of
# rule 7 is that an unbuildable world is caught before it burns a rollout.
# setblock/fill/summon/give/item get a positional shape check; gamerule,
# difficulty, time, weather, kill, effect, spawnpoint and setworldspawn get an
# ARGUMENT check in _scaffold_arguments (several of them are refused outright);
# the rest are accepted as commands and still have every namespaced name they
# mention validated against the dump, plus the bare-name sweep. Note that the
# refused-outright ones stay on this list on purpose: an author who writes
# `gamerule keepInventory true` should hear WHY, not "unknown head".
# `forceload` is on the list, and it is not a convenience: a cold chunk
# answers `setblock`/`fill` with "That position is not loaded", and W0 §3
# established that forceloading is MANDATORY for the nether and the locate:
# sites, whose scaffolds reach coordinates the join chunk does not cover. The
# runner owns 12 forceload calls of its own; a stage that needs one more had
# no way to say so, because an absent head is `R7.scaffold_cmd_unknown`.
# Each of the other admitted verbs is either a PURE READ or a premise the
# drill already assumes (W0_REPORT.md §10.4):
#   clear       run_stages.sh:2362 issues it every rollout, and it is the only
#               place an item TAG appears (its argument parser is item_predicate)
#   tick        `query` only — `rate` is refused, see TICK_SUBCOMMANDS_*
#   locate      a pure read; build_locate_site's own command
#   experience  seeding enchanting levels, the same shape as giving lapis
#   tag         zero gameplay effect; what makes `kill @e[tag=…]` narrowable
#   damage      a HAZARD; the lethal amount is refused, see PLAYER_MAX_HEALTH
#   ride        B1 is closed, so mounting is authorable and water_ocean needs it
#   gamemode    `survival` only, see GAMEMODES_A_SCAFFOLD_MAY_SET
#   advancement `revoke` clears inherited state before go; `grant` is refused
KNOWN_COMMANDS = frozenset(
    {"setblock", "fill", "summon", "give", "clone", "data", "kill", "tp",
     "teleport", "place", "item", "effect", "particle", "playsound", "spawnpoint",
     "setworldspawn", "time", "weather", "difficulty", "gamerule", "scoreboard",
     "forceload", "clear", "tick", "locate", "experience", "tag", "damage",
     "ride", "gamemode", "advancement"}
)

COORD_RE = re.compile(r"^(?:([~^])(-?\d+(?:\.\d+)?)?|(-?\d+(?:\.\d+)?))$")

# Openers whose contents are ONE argument however much whitespace is inside.
_ARG_PAIRS = {"[": "]", "{": "}", "(": ")"}


def split_args(cmd: str) -> list[str]:
    """A command's arguments, the way the server's own parser reads them.

    A plain whitespace split is wrong on legal input: 26.2's
    `EntitySelectorParser` calls `skipWhitespace` between selector options, so
    `kill @e[distance=..24, tag=drill_prop]` is one target argument with a
    space in it (W0_REPORT.md §10.4.3).

    `_scaffold_registry_argument` keeps its own "does this even look like an
    id" guard as a second line of defense against a positional index landing
    on the wrong token.

    Brackets, braces, parens and both quote characters nest; an unbalanced
    opener simply runs to the end of the string rather than raising, because
    reporting "your quote is unclosed" is the server's job and guessing is not.
    """
    out: list[str] = []
    token: list[str] = []
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in cmd:
        if escaped:
            token.append(ch)
            escaped = False
            continue
        if quote is not None:
            token.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            token.append(ch)
            continue
        if ch in _ARG_PAIRS:
            stack.append(_ARG_PAIRS[ch])
            token.append(ch)
            continue
        if stack and ch == stack[-1]:
            stack.pop()
            token.append(ch)
            continue
        if ch.isspace() and not stack:
            if token:
                out.append("".join(token))
                token = []
            continue
        token.append(ch)
    if token:
        out.append("".join(token))
    return out


def payload_spans(cmd: str) -> list[tuple[int, int]]:
    """Character ranges that sit inside NBT, a component list or a quoted string.

    A resource id in one of those is in a position whose registry the payload's
    own key names (`{VillagerData:{profession:"minecraft:farmer"}}`,
    `[minecraft:potion_contents={potion:"minecraft:swiftness"}]`), and no
    enumeration of NBT keys is going to be complete. So the residual sweep asks
    tokens in these ranges the widest question the dump can answer instead of
    the block/item/entity one, which refused `minecraft:farmer` (a
    villager_profession) and `minecraft:swiftness` (a potion) on correct rows.
    """
    spans: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []
    quote: tuple[str, int] | None = None
    escaped = False
    for i, ch in enumerate(cmd):
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == quote[0]:
                spans.append((quote[1], i + 1))
                quote = None
            continue
        if ch in ("'", '"'):
            quote = (ch, i)
            continue
        if ch in _ARG_PAIRS:
            stack.append((_ARG_PAIRS[ch], i))
            continue
        if stack and ch == stack[-1][0]:
            spans.append((stack[-1][1], i + 1))
            stack.pop()
    for _closer, start in stack:
        spans.append((start, len(cmd)))
    if quote is not None:
        spans.append((quote[1], len(cmd)))
    return spans


# --------------------------------------------------------------------------
# taxonomy access
# --------------------------------------------------------------------------

class Taxonomy:
    """Thin reader. Every lookup goes through here so nothing is hardcoded."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.version = doc.get("taxonomy_version")
        self.families: dict[str, dict] = doc.get("families", {}).get("entries", {})
        self.tags: dict[str, dict] = doc.get("tags", {}).get("entries", {})
        self.axes: dict[str, dict] = doc.get("tags", {}).get("axes", {})
        tools = doc.get("tools", {})
        self.tool_surface: dict[str, str] = tools.get("surface", {})
        self.tool_retired: dict[str, str] = tools.get("retired", {})
        self.reserved: dict = tools.get("chat_script_reserved", {})
        self.runner_features: dict[str, dict] = doc.get("runner_features", {}).get("entries", {})
        self.blockers: dict[str, dict] = doc.get("blockers", {}).get("entries", {})
        self.milestone_types: dict[str, dict] = doc.get("milestone_types", {}).get("entries", {})
        self.guard_types: dict[str, dict] = doc.get("guard_types", {}).get("entries", {})

    def tags_on_axis(self, axis: str) -> list[str]:
        return [t for t, d in self.tags.items() if d.get("axis") == axis]


def load_taxonomy(path: str = DEFAULT_TAXONOMY) -> Taxonomy:
    try:
        with open(path, encoding="utf-8") as handle:
            return Taxonomy(json.load(handle))
    except OSError as exc:
        raise LintError(f"cannot read the taxonomy {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LintError(f"taxonomy {path} is not valid JSON: {exc}") from exc


def load_registry(path: str = DEFAULT_REGISTRY) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise LintError(f"cannot read the registry {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LintError(f"registry {path} is not valid JSON: {exc}") from exc


# --------------------------------------------------------------------------
# the linter
# --------------------------------------------------------------------------

class StageLinter:
    def __init__(
        self,
        registry: dict,
        taxonomy: Taxonomy,
        names: Names,
        sites: frozenset[str] | None = None,
        dimensions: frozenset[str] | None = None,
        structures: frozenset[str] | None = None,
        advancements: frozenset[str] | None = None,
        stats: StatVocabulary | None = None,
        advancement_specs: dict | None = None,
        site_radii: dict | None = None,
        monsters: frozenset[str] | None = None,
    ):
        self.registry = registry
        self.tax = taxonomy
        self.names = names
        self.sites = sites
        self.dimensions = dimensions
        self.structures = structures
        self.advancements = advancements
        self.advancement_specs = advancement_specs
        self.site_radii = site_radii or {}
        # Defaulted from the advancement criteria rather than passed separately
        # in the common case, so a caller that already loads the specs (every
        # one of them does) gets the peaceful-summon rule for free.
        self.monsters = monsters if monsters is not None else load_monsters(advancement_specs)
        self.stats = stats if stats is not None else StatVocabulary(
            frozenset(), frozenset(), False
        )
        self.criteria_sets: dict = registry.get("criteria_sets", {}) or {}
        self.findings: list[Finding] = []
        # Set per stage by rule 2 before it walks the milestones; only
        # dimension_is reads it. Initialised here so a shape check called out
        # of order sees the runner's own default rather than an AttributeError.
        self.current_world_dimension: str = "overworld"
        # Same contract, for the t0-reachability checks: what the kit hands him
        # (any variant) and what the scaffold summons where. A milestone that is
        # already true when the go signal fires is the class of defect the
        # sweep can see for some types and NO layer can see for `advancement`.
        self.current_kit_items: dict[str, int] = {}
        self.current_summons_by_variant: list[list[tuple[str, tuple[int, int, int]]]] = []
        self.current_item_piles: list[tuple[str, int, int]] = []
        self.current_actor_rings: list[tuple[str, int, int]] = []

    # -- emit -------------------------------------------------------------

    def fatal(self, rule: str, stage: str | None, where: str, message: str, fix: str) -> None:
        self.findings.append(Finding(rule, "fatal", stage, where, message, fix))

    def note(self, rule: str, stage: str | None, where: str, message: str, fix: str) -> None:
        self.findings.append(Finding(rule, "note", stage, where, message, fix))

    # -- entry point ------------------------------------------------------

    def run(self, only: Iterable[str] | None = None) -> list[Finding]:
        stages = self.registry.get("stages")
        if not isinstance(stages, list):
            self.fatal(
                "R0.registry_shape", None, "stages",
                "the registry has no `stages` list",
                "the registry object is {registry_version, criteria_sets, stages: [...]}.",
            )
            return self.findings

        wanted = set(only) if only else None
        if wanted:
            known = {s.get("id") for s in stages if isinstance(s, dict)}
            for missing in sorted(wanted - known):
                self.fatal(
                    "R0.stage_not_found", missing, "--stage",
                    f"no stage with id '{missing}' in this registry",
                    "check the id, or drop --stage to lint the whole registry.",
                )

        # Rule 1's uniqueness is a property of the WHOLE registry, so it is
        # computed across every stage even when --stage narrows the report.
        seen: dict[str, int] = {}
        for stage in stages:
            if isinstance(stage, dict) and isinstance(stage.get("id"), str):
                seen[stage["id"]] = seen.get(stage["id"], 0) + 1

        for index, stage in enumerate(stages):
            if not isinstance(stage, dict):
                self.fatal(
                    "R0.stage_shape", None, f"stages[{index}]",
                    "stage entry is not an object",
                    "every entry of `stages` is a stage object.",
                )
                continue
            sid = stage.get("id")
            if not isinstance(sid, str) or not sid:
                self.fatal(
                    "R1.id_missing", None, f"stages[{index}].id",
                    "stage has no string `id`",
                    "give the stage a slug id — it is the key everything else joins on.",
                )
                continue
            if wanted is not None and sid not in wanted:
                continue
            self.lint_stage(stage, duplicate=seen.get(sid, 0) > 1)

        return self.findings

    # -- per stage --------------------------------------------------------

    def lint_stage(self, stage: dict, duplicate: bool) -> None:
        self.rule1_identity(stage, duplicate)
        self.rule2_milestones(stage)
        self.rule3_guards(stage)
        self.rule4_laziest_policy(stage)
        self.rule5_npc_mouths(stage)
        self.rule6_blocked(stage)
        self.rule7_scaffold(stage)
        self.rule8_budgets(stage)

    # ------------------------------------------------------------------
    # RULE 1 — identity: unique id, controlled family and tags, stable slug,
    # rung suffix agreeing with the ladder.
    # ------------------------------------------------------------------

    def rule1_identity(self, stage: dict, duplicate: bool) -> None:
        sid = stage["id"]

        if duplicate:
            self.fatal(
                "R1.id_not_unique", sid, "id",
                f"id '{sid}' appears more than once in the registry",
                "ids are the join key for results rows, spec hashes and selection — rename one.",
            )

        if not SLUG_RE.match(sid) or not 3 <= len(sid) <= 48:
            self.fatal(
                "R1.id_slug", sid, "id",
                f"id '{sid}' is not a stable slug",
                "lowercase letters/digits in underscore-separated segments, starting with a "
                "letter, 3-48 chars: e.g. mine_round_trip_t3.",
            )

        family = stage.get("family")
        if not isinstance(family, str) or family not in self.tax.families:
            self.fatal(
                "R1.family_unknown", sid, "family",
                f"family {family!r} is not in taxonomy.families",
                "use a family from taxonomy.json, or add one there with a definition "
                "and a taxonomy_version bump — never a quiet new value here.",
            )

        # tags: controlled vocabulary + per-axis cardinality straight off
        # taxonomy.tags.axes (dimension and phase are min 1 max 1 — "unspecified"
        # is not a legible answer to either question).
        tags = stage.get("tags")
        if tags is None:
            self.fatal(
                "R1.tags_missing", sid, "tags",
                "stage carries no `tags` block",
                "add tags from taxonomy.json — at minimum one `dimension` and one `phase` "
                "value, which taxonomy.tags.axes requires.",
            )
        elif not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            self.fatal(
                "R1.tags_shape", sid, "tags",
                "`tags` is not a list of strings",
                'tags is a flat list, e.g. ["overworld", "phase_bootstrap", "far_goal"].',
            )
        else:
            for tag in tags:
                if tag not in self.tax.tags:
                    self.fatal(
                        "R1.tag_unknown", sid, "tags",
                        f"tag '{tag}' is not in taxonomy.tags",
                        "use a taxonomy value, or add one there deliberately — a synonym of "
                        "an existing tag is worse than no tag.",
                    )
            if len(set(tags)) != len(tags):
                self.fatal(
                    "R1.tag_duplicate", sid, "tags",
                    "the same tag appears twice",
                    "tags is a set; drop the repeat.",
                )
            for axis, spec in self.tax.axes.items():
                on_axis = [t for t in tags if self.tax.tags.get(t, {}).get("axis") == axis]
                low, high = spec.get("min"), spec.get("max")
                if low is not None and len(on_axis) < low:
                    self.fatal(
                        "R1.tag_axis_cardinality", sid, "tags",
                        f"axis '{axis}' needs at least {low} tag(s), found {len(on_axis)}",
                        f"pick one of: {', '.join(sorted(self.tax.tags_on_axis(axis)))}.",
                    )
                if high is not None and len(on_axis) > high:
                    self.fatal(
                        "R1.tag_axis_cardinality", sid, "tags",
                        f"axis '{axis}' allows at most {high} tag(s), found "
                        f"{len(on_axis)} ({', '.join(on_axis)})",
                        "the axes are orthogonal — one answer each for dimension and phase.",
                    )
            # taxonomy: the dimension tag deliberately restates world.dimension so
            # a corpus can be sliced on tags alone. Deliberate duplication, so the
            # two must agree.
            dim_tags = [t for t in tags if self.tax.tags.get(t, {}).get("axis") == "dimension"]
            world_dim = (stage.get("world") or {}).get("dimension", "overworld")
            if len(dim_tags) == 1 and dim_tags[0] != world_dim:
                self.fatal(
                    "R1.tag_dimension_mismatch", sid, "tags",
                    f"dimension tag '{dim_tags[0]}' but world.dimension is '{world_dim}'",
                    "the tag restates world.dimension; make them agree.",
                )

        ladder = stage.get("ladder")
        if ladder is not None and not isinstance(ladder, dict):
            self.fatal(
                "R1.ladder_shape", sid, "ladder",
                "`ladder` is not an object",
                'ladder is {"id": ..., "rung": N, "below": ...}.',
            )
            ladder = None
        suffix = RUNG_SUFFIX_RE.search(sid)
        if isinstance(ladder, dict) and "rung" in ladder and suffix:
            rung = ladder["rung"]
            if not isinstance(rung, int) or isinstance(rung, bool) or int(suffix.group(1)) != rung:
                self.fatal(
                    "R1.rung_suffix_mismatch", sid, "ladder.rung",
                    f"id says rung t{suffix.group(1)} but ladder.rung is {rung!r}",
                    "the suffix and the ladder rung name the same step — make them agree.",
                )

    # ------------------------------------------------------------------
    # RULE 2 — milestones: exactly one completion, known + present types,
    # resolvable criteria sets, and the runner's own per-type shape checks.
    # ------------------------------------------------------------------

    def criteria_of(self, node: dict) -> list[str]:
        """The same resolution as resolve_criteria(), reporting nothing.

        A completion milestone is walked twice — once for its type shape, once
        by _completion_shape — and a rule that fires twice on one defect trains
        the reader to skim the report. So the second walk uses this.
        """
        crits: list[str] = []
        raw = node.get("criteria")
        if isinstance(raw, list):
            crits.extend(c for c in raw if isinstance(c, str))
        ref = node.get("criteria_set")
        if ref is not None:
            resolved = self.criteria_sets.get(ref)
            if isinstance(resolved, list):
                crits.extend(c for c in resolved if isinstance(c, str))
        return crits

    def resolve_criteria(self, stage_id: str, node: dict, where: str) -> list[str]:
        """criteria + criteria_set, resolved the way run_stages.sh resolves it.

        The runner's jq is `(.criteria // []) + (if .criteria_set then
        ($sets[.criteria_set] // []) else [] end)`. An unresolved reference
        flattens to nothing, which the runner then dies on as "no criteria" —
        this reports the actual cause instead.
        """
        crits: list[str] = []
        raw = node.get("criteria")
        if raw is not None:
            if isinstance(raw, list) and all(isinstance(c, str) for c in raw):
                crits.extend(raw)
            else:
                self.fatal(
                    "R2.criteria_shape", stage_id, where,
                    "`criteria` is not a list of strings",
                    'criteria is a list of scoreboard criteria, e.g. '
                    '["minecraft.custom:minecraft.deaths"].',
                )
        ref = node.get("criteria_set")
        if ref is not None:
            resolved = self.criteria_sets.get(ref)
            if not isinstance(resolved, list) or not all(isinstance(c, str) for c in resolved):
                self.fatal(
                    "R2.criteria_set_unresolved", stage_id, where,
                    f"criteria_set '{ref}' does not resolve to a list of criteria in "
                    "the registry's criteria_sets",
                    "name a set that exists in criteria_sets (note `_comment` is not one); "
                    "the runner flattens an unresolved reference to nothing and polls zeros.",
                )
            elif not resolved:
                # An EMPTY set resolves fine and contributes nothing, so
                # `stat_no_criteria` never fires when a literal `criteria` list
                # sits beside it — the reference is silently doing nothing and
                # the predicate is quietly narrower than the author wrote.
                self.fatal(
                    "R2.criteria_set_empty", stage_id, where,
                    f"criteria_set '{ref}' resolves to an EMPTY list",
                    "either the set was never filled in or the name is a near-miss of a "
                    "real one; the runner flattens it to nothing, so it contributes no "
                    "criteria and no error.",
                )
            else:
                crits.extend(resolved)
        return crits

    def check_criteria(self, stage_id: str, where: str, crits: list[str],
                       world_truth_required: bool = True) -> None:
        """Every criterion is a real scoreboard criterion naming a real thing.

        `scoreboard objectives add <obj> <criterion>` is where a bad one dies —
        loudly, hours into a batch, under `rcon_expect` — and a criterion that
        is well-shaped but names a typo'd item does not die at all: the
        objective is created, it reads 0 forever, and the drill simply never
        completes.

        `world_truth_required` is False for a criterion written in a SCAFFOLD
        row rather than a milestone. A `dummy` objective is not a probe there —
        it is a scratch register, which is exactly what run_stages.sh:2246-2247
        uses `#box sbox` for (`execute store result score …` then
        `scoreboard players get`). Refusing it would refuse the runner's own
        row; the name checks below still apply in full, and they are what the
        scaffold path needed (a typo'd item inside a stat criterion creates the
        objective, reads 0 forever and never completes the drill).
        """
        for crit in crits:
            if crit in SIMPLE_CRITERIA:
                if crit in COMMAND_ONLY_CRITERIA and world_truth_required:
                    self.fatal(
                        "R2.criterion_not_world_truth", stage_id, where,
                        f"criterion '{crit}' is only ever moved by a command",
                        "a milestone reads the WORLD; a dummy/trigger objective reads "
                        "whatever the harness last wrote into it, which is the harness's "
                        "opinion wearing a probe's clothes.",
                    )
                continue
            if RE_TEAM_CRITERION.match(crit):
                continue
            match = RE_STAT_CRITERION.match(crit)
            if not match:
                self.fatal(
                    "R2.criterion_shape", stage_id, where,
                    f"'{crit}' is not a scoreboard criterion",
                    "either one of vanilla's built-ins (" + ", ".join(sorted(SIMPLE_CRITERIA))
                    + ") or minecraft.<stat_type>:minecraft.<name>, e.g. "
                    "minecraft.picked_up:minecraft.raw_iron.",
                )
                continue
            stat_type, name = match.group(1), match.group(2)
            if not self.stats.available:
                self.note(
                    "R2.stat_dump_unavailable", stage_id, where,
                    "could not read data/mc/stats.json — the criterion's stat type and "
                    "the name inside it were not checked",
                    "run scripts/extract_mc_data.py to regenerate the dump.",
                )
                return
            if stat_type not in self.stats.types:
                self.fatal(
                    "R2.criterion_stat_type_unknown", stage_id, where,
                    f"'{crit}' names the stat type '{stat_type}', which is not one of "
                    f"the {self.names.version} types ({', '.join(sorted(self.stats.types))})",
                    "`scoreboard objectives add` refuses an unknown criterion outright, so "
                    "this is a scaffold abort three rcon retries in.",
                )
                continue
            kind = StatVocabulary.KIND.get(stat_type)
            if kind == "custom":
                if name not in self.stats.custom:
                    self.fatal(
                        "R2.criterion_custom_unknown", stage_id, where,
                        f"'{crit}' names the custom stat '{name}', which the "
                        f"{self.names.version} server does not have",
                        "custom stats are a closed registry — check the spelling against "
                        "data/mc/stats.json.",
                    )
                continue
            ok = {
                "block": self.names.is_block,
                "item": self.names.is_item,
                "entity": self.names.is_entity,
            }[kind](name)
            if not ok:
                self.fatal(
                    "R2.criterion_name_unknown", stage_id, where,
                    f"'{crit}' names the {kind} '{name}', which is not in the "
                    f"{self.names.version} dump",
                    "the objective is created happily and then reads 0 for the whole "
                    "rollout, so the drill never completes and nothing anywhere says why. "
                    f"Name a {kind} this server generation has.",
                )

    def rule2_milestones(self, stage: dict) -> None:
        sid = stage["id"]
        milestones = stage.get("milestones")
        if not isinstance(milestones, list) or not milestones:
            self.fatal(
                "R2.no_milestones", sid, "milestones",
                "stage has no milestones",
                "a stage ends on a world-truth predicate — give it at least the "
                "completion milestone.",
            )
            return

        completions = []
        completion_shapes: list[tuple[str, dict]] = []
        ids_seen: set[str] = set()
        world_dim = (stage.get("world") or {}).get("dimension", "overworld")
        # Stashed for the per-type shape checks: dimension_is is the one probe
        # whose validity depends on where the stage STARTS, not only on its own
        # fields. Set before the loop so every _shape_* sees the same value.
        self.current_world_dimension = world_dim
        # The kit is what he HOLDS at t0 — from `kit.inventory` and from the
        # scaffold `give`/`item replace` rows that deliver the same thing
        # through the same window (W0_REPORT.md §10.4).
        self.current_kit_items = self._kit_item_counts(stage)
        for name, count in self._scaffold_item_deliveries(stage).items():
            self.current_kit_items[name] = max(self.current_kit_items.get(name, 0), count)
        self.current_summons_by_variant = self._scaffold_summons(stage)
        self.current_item_piles = self._scaffold_item_piles(stage)
        self.current_actor_rings = self._actor_rings(stage)
        enabled = stage.get("enabled") is not False

        for index, milestone in enumerate(milestones):
            where = f"milestones[{index}]"
            if not isinstance(milestone, dict):
                self.fatal(
                    "R2.milestone_shape", sid, where,
                    "milestone is not an object", "each milestone is an object.",
                )
                continue
            mid = milestone.get("id")
            where = f"milestones[{index}]" + (f" ({mid})" if isinstance(mid, str) else "")
            if not isinstance(mid, str) or not mid:
                self.fatal(
                    "R2.milestone_id_missing", sid, where,
                    "milestone has no string `id`",
                    "the id is what milestones.json keys on — give it one.",
                )
            elif mid in ids_seen:
                self.fatal(
                    "R2.milestone_id_duplicate", sid, where,
                    f"two milestones share the id '{mid}'",
                    "milestone ids are unique within a stage; milestones.json keys on them.",
                )
            else:
                ids_seen.add(mid)

            if milestone.get("completion") is True:
                completions.append(mid or where)
                completion_shapes.append((where, milestone))

            target = milestone.get("target", 1)
            if isinstance(target, bool) or not isinstance(target, int) or target < 1:
                self.fatal(
                    "R2.milestone_target", sid, where,
                    f"target {target!r} is not a positive integer",
                    "the runner compares the probe value against target with an integer "
                    "test; a non-integer is a bash error mid-rollout.",
                )

            mtype = milestone.get("type")
            spec = self.tax.milestone_types.get(mtype) if isinstance(mtype, str) else None
            if spec is None:
                self.fatal(
                    "R2.milestone_type_unknown", sid, where,
                    f"milestone type {mtype!r} is not in taxonomy.milestone_types",
                    "the runner dies on an unknown type; use a taxonomy type, or land the "
                    "probe first and flip its `present` flag.",
                )
                continue
            if not spec.get("present", False):
                if enabled:
                    self.fatal(
                        "R2.milestone_type_absent", sid, where,
                        f"milestone type '{mtype}' is marked present:false — the runner "
                        "does not implement it, and this stage is enabled",
                        "author it disabled (enabled:false) until the probe lands, or use a "
                        "type the runner has today.",
                    )
                else:
                    self.note(
                        "R2.milestone_type_absent", sid, where,
                        f"milestone type '{mtype}' is not implemented yet (present:false); "
                        "the stage is disabled, so it is authored-ahead, not broken",
                        "flip taxonomy's `present` when the probe lands, then enable.",
                    )
                continue

            required_key = spec.get("requires_stage_key")
            if required_key and required_key not in stage:
                self.fatal(
                    "R2.milestone_requires_key", sid, where,
                    f"type '{mtype}' needs the stage to carry a `{required_key}` block",
                    f"add the {required_key} block, or the probe has nothing to measure "
                    "against (the runner dies on this).",
                )

            if spec.get("overworld_only") and world_dim != "overworld":
                self.fatal(
                    "R2.dawn_outside_overworld", sid, where,
                    f"type '{mtype}' is overworld-only but world.dimension is '{world_dim}'",
                    "there is no day cycle outside the overworld — pick a predicate the "
                    "dimension actually has.",
                )

            self._milestone_shape(sid, where, mtype, milestone)
            if mtype == "dawn":
                self._shape_dawn(sid, where, stage)

        for where, milestone in completion_shapes:
            self._completion_shape(sid, where, milestone)

        if len(completions) != 1:
            self.fatal(
                "R2.completion_not_exactly_one", sid, "milestones",
                f"{len(completions)} milestones carry completion:true"
                + (f" ({', '.join(str(c) for c in completions)})" if completions else ""),
                "exactly one milestone is the finish line; the rest are telemetry the "
                "selection layer reads from milestones.json.",
            )

    def _completion_shape(self, sid: str, where: str, m: dict) -> None:
        """BREADTH_PLAN section 6's FIRST refusal, as far as a machine can take it.

        "No scenario ships whose completion predicate is a state counter." This
        is the only mechanical enforcer of that sentence in the pipeline. Two
        of the shapes (`dawn`, `near`) are additionally hard-coded
        `probe:"loop_state"` in the dry sweep, so nothing downstream can catch
        them either.

        WHERE THE LINE IS DRAWN, explicitly, because the honest half is worth
        more than an overclaim:

          * MECHANIZED, fatal — a `stat` completion any of whose criteria is an
            effort or clock counter (`play_time`, `walk_one_cm`, `jump`,
            `damage_taken`, …). Those are state counters BY CONSTRUCTION: the
            number moves for existing, not for achieving. Any, not all: a sum
            that includes `play_time` completes on the clock alone.
          * MECHANIZED, fatal — a `near` completion. drill-design states this
            one outright ("No proximity-forever metrics … as the headline
            outcome") and the registry's own cautionary tale is exactly this
            shape: `followed` counted polls near a companion and standing still
            completed a following drill.
          * NOT MECHANIZED, note — a `dawn` completion. The world clock advances
            whether or not he acts, so it is a counter; but `night_wait_t1`'s
            capability IS waiting until morning, and refusing the type outright
            would delete the focus family to catch shelter v7's mistake. Rule
            15's `R2.dawn_free_pass` catches the version of it that is
            unambiguously free (a clock started just short of sunrise); the rest
            is what the LAZIEST POLICY paragraph and W3's gameability critic are
            for.
          * NOT MECHANIZED AT ALL — whether a given honest-looking counter is an
            outcome for THIS drill. `animals_bred` completes `herd_breed_t0`
            legitimately and `minecraft.used:minecraft.wheat_seeds` completes a
            sowing drill legitimately; the same criterion in another stage could
            be pure activity. No regex separates those, and this file does not
            pretend to.
        """
        mtype = m.get("type")
        if mtype == "stat":
            crits = self.criteria_of(m)
            self._completion_paid_by_the_kit(sid, where, m, crits)
            counters = sorted(
                {
                    match.group(2)
                    for match in (RE_STAT_CRITERION.match(c) for c in crits)
                    if match and match.group(1) == "custom"
                    and is_activity_counter(match.group(2))
                }
            )
            if counters:
                self.fatal(
                    "R2.completion_state_counter", sid, where,
                    "the completion predicate sums the activity counter(s) "
                    f"{', '.join(counters)} — the number moves for existing, not for "
                    "achieving",
                    "BREADTH_PLAN section 6: no scenario ships whose completion predicate "
                    "is a state counter. Ask what the drill was ABOUT and probe that — "
                    "entity_absent for 'the room is clear', dimension_is for 'he got "
                    "there', block_at for 'the thing is built' — and keep the counter as a "
                    "telemetry milestone if it is worth reading.",
                )
        elif mtype == "near":
            self.fatal(
                "R2.completion_proximity", sid, where,
                "the completion predicate is cumulative polls near the companion",
                "drill-design: no proximity-forever metric is a headline outcome. The "
                "registry's own case study is this exact shape — the leader's last "
                "waypoint idled near spawn, so standing still completed a following "
                "drill. Make the destination the predicate (in_box where the leader "
                "went), and keep `near` as telemetry.",
            )
        elif mtype == "dawn":
            self.note(
                "R2.completion_clock_only", sid, where,
                "the completion predicate is the world clock, which advances whether or "
                "not he acts",
                "legitimate only when waiting itself is the capability under test "
                "(night_wait_t1) or when guards carry the work. Say which in the LAZIEST "
                "POLICY paragraph — this is the half of section 6's refusal the linter "
                "cannot decide, and it is W3's gameability critic that owns it.",
            )

    def _completion_paid_by_the_kit(
        self, sid: str, where: str, m: dict, crits: list[str]
    ) -> None:
        """A `picked_up` completion whose item the KIT already hands him.

        W0 §9.9.8, and the reason it is ranked as cheap rather than exotic: a
        290-stage wave writes kits and completion criteria in the same edit, and
        nothing in either half of the gate looks at both. `--dry-scaffold` reads
        the objective at t0 and sees 0 (a stat-criteria objective is
        event-driven — it is only written when the counter next MOVES, so an
        already-full inventory shows nothing), and the linter had no rule.

        Scoped to `picked_up`, and to `kit count >= target`, on purpose:

          * `picked_up` is the one stat a kit can pay for outright. The 26.2
            `give` path can award it directly, and even where it does not, an
            item he is already holding is one `use`-and-break or one drop away
            from the counter — `mine_ore_in_sight_t0` asks for 3 `raw_iron`, and
            a kit line of `raw_iron:3` would end that drill in two calls.
          * Below `target` the kit is a HEAD START, not a free pass
            (`crop_harvest_t0` could legitimately hand one seed and count ten
            wheat), and a rule that fired there would be noise on a legitimate
            ladder rung.
          * `used`/`crafted`/`mined` are deliberately untouched: a kit that
            hands the dirt a shelter drill counts as `used:dirt` is the drill
            working as designed.
        """
        target = m.get("target", 1)
        if isinstance(target, bool) or not isinstance(target, int) or target < 1:
            return
        for criterion in crits:
            match = RE_STAT_CRITERION.match(criterion)
            if not match or match.group(1) != "picked_up":
                continue
            item = match.group(2)
            handed = self.current_kit_items.get(item, 0)
            if handed >= target:
                self.fatal(
                    "R2.completion_paid_by_the_kit", sid, where,
                    f"the completion counts `picked_up:{item}` up to {target} and a kit "
                    f"variant already hands him {handed} × {item}",
                    "the drill is asking him to acquire what he was issued. Take it out "
                    "of the kit, or raise the target past what the kit pays for, or probe "
                    "the thing the drill is actually about (block_at for 'the thing is "
                    "built', in_box for 'he got there'). Note that neither half of the "
                    "gate sees this on its own: a stat-criteria objective is event-driven, "
                    "so it reads 0 at t0 even when his inventory is already full of the "
                    "item. The kit here is `kit.inventory` AND any scaffold `give` / "
                    "`item replace` row — the runner delivers both with the same command "
                    "in the same pre-go window.",
                )
                continue
            for pile_item, count, offset in self.current_item_piles:
                if pile_item != item or count < target:
                    continue
                if offset > self.PICKUP_AT_THE_JOIN_POINT:
                    continue
                self.fatal(
                    "R2.completion_paid_by_the_scaffold", sid, where,
                    f"the completion counts `picked_up:{item}` up to {target} and the "
                    f"scaffold drops {count} × {item} as an item entity {offset} block(s) "
                    "from the join point",
                    "vanilla collects an item within a block of the body on the first "
                    "tick, so the completion fires standing still — the sibling of "
                    "R2.completion_paid_by_the_kit, through a different door. Walking to a "
                    "pile is a legitimate drill (respawn_recovery drops its item 30-60 "
                    "blocks out on exactly that argument); a pile underfoot is the "
                    "scaffold paying the predicate. Move it out of reach, or probe what "
                    "the drill is about.",
                )
                break

    def _shape_dawn(self, sid: str, where: str, stage: dict) -> None:
        """Rule 15: a clock started just short of sunrise is a free completion.

        `dawn` counts sunrise WRAPS from the go signal (run_stages.sh watches
        `time query day` for a decrease), so `world.time: 23900` completes it
        100 ticks in — on the second poll of a body that has not moved. This is
        shelter v7's mistake with the numbers filled in, and nothing else sees
        it: --dry-scaffold marks `dawn` probe:"loop_state" and reports 0.
        """
        world = stage.get("world")
        if not isinstance(world, dict):
            return
        time = world.get("time")
        if isinstance(time, bool) or not isinstance(time, (int, float)):
            return
        to_dawn = TICKS_PER_DAY - (int(time) % TICKS_PER_DAY)
        if to_dawn < DAWN_FREE_PASS_TICKS:
            self.fatal(
                "R2.dawn_free_pass", sid, where,
                f"world.time is {int(time)}, so the first sunrise is {to_dawn} tick(s) "
                f"after the go signal (under the {DAWN_FREE_PASS_TICKS}-tick floor)",
                "a dawn milestone that fires within a couple of polls measures the server "
                "clock, not the body. Start the clock at nightfall (the registry's dawn "
                "stages sit at 9400-13500, i.e. 10500-14600 ticks to go) or pick a "
                "predicate about what he was supposed to do in the dark.",
            )

    def _milestone_shape(self, sid: str, where: str, mtype: str, m: dict) -> None:
        """Per-type checks, each applied to the exact string the runner builds."""
        if mtype == "stat":
            variants = m.get("criteria_by_rollout")
            if variants is not None:
                # PER-ROLLOUT-PRED (taxonomy v11): k criteria lists, one
                # selected per rollout by the same (n-1) % k index that picks
                # the chat line-set. The runner refuses at load a stage whose
                # chat line-set count differs from k.
                if (not isinstance(variants, list) or len(variants) < 2
                        or not all(isinstance(v, list) and v for v in variants)):
                    self.fatal(
                        "R2.criteria_by_rollout_shape", sid, where,
                        f"criteria_by_rollout must be a list of >= 2 non-empty "
                        f"criteria lists, got {variants!r}",
                        "one variant is a plain `criteria` list; two is the floor. "
                        "Each entry is the criteria list one rollout scores.",
                    )
                else:
                    for i, v in enumerate(variants):
                        self.check_criteria(
                            sid, f"{where}.criteria_by_rollout[{i}]", v)
            else:
                crits = self.resolve_criteria(sid, m, where)
                self.check_criteria(sid, where, crits)
                if not crits:
                    self.fatal(
                        "R2.stat_no_criteria", sid, where,
                        "stat milestone has no criteria (neither `criteria` nor a resolving "
                        "`criteria_set`)",
                        "name the scoreboard criteria the predicate sums — the runner dies "
                        "with 'has no criteria' otherwise.",
                    )

        elif mtype in ("in_box", "in_box_hold"):
            spec = ",".join(jq_tostring(v) for v in (m.get("box") or []))
            if not RE_IN_BOX.match(spec):
                self.fatal(
                    "R2.in_box_shape", sid, where,
                    f"{mtype} needs box: [ox,oy,oz,dx,dy,dz] of six integers, got "
                    f"{m.get('box')!r}",
                    "six integers: join-relative origin then extents.",
                )
            else:
                self._shape_box_geometry(sid, where, m, mtype)

        elif mtype in ("entity_in_box", "entity_in_box_conditioned",
                       "entity_in_box_nbt"):
            spec = ",".join(
                [jq_tostring(v) for v in (m.get("box") or [])]
                + [jq_tostring(m.get("entity", ""))]
                + [jq_tostring(m.get("need", 1))]
            )
            if not RE_ENTITY_IN_BOX.match(spec):
                self.fatal(
                    "R2.entity_in_box_shape", sid, where,
                    "entity_in_box needs box: [ox,oy,oz,dx,dy,dz] plus `entity` (bare "
                    f"lowercase name, no namespace) plus `need`; got box={m.get('box')!r} "
                    f"entity={m.get('entity')!r} need={m.get('need')!r}",
                    'entity is the bare type as the selector spells it — "cow", not '
                    '"minecraft:cow" (the runner\'s regex is [a-z_]+).',
                )
            entity = m.get("entity")
            if isinstance(entity, str) and entity and not self.names.is_entity(entity):
                self.fatal(
                    "R2.entity_unknown", sid, where,
                    f"entity '{entity}' is not in the {self.names.version} dump",
                    "name an entity type this server generation has.",
                )
            # `need` is the one semantic check every sibling type already has
            # (block_at's target reachability, block_count's span >= 1,
            # dimension_is's already-there, advancement's target == 1,
            # item_lost's min >= 1). The poll loop tests
            # `[ "$box_now" -ge "${box_need:-1}" ]`, so need:0 is "at least zero
            # cows in the pen" — true on the empty trajectory at every poll, and
            # the milestone latches after `target` polls of a body doing nothing.
            need = m.get("need", 1)
            if isinstance(need, bool) or not isinstance(need, int) or need < 1:
                self.fatal(
                    "R2.entity_in_box_need", sid, where,
                    f"need is {need!r}; it must be at least 1",
                    "the runner's poll is `box_now >= need`, so a need of 0 is satisfied "
                    "before he has done anything and the milestone completes on the "
                    "empty trajectory. State how many of them the pen has to hold.",
                )
            if RE_ENTITY_IN_BOX.match(spec):
                self._shape_box_geometry(sid, where, m, mtype)
            if mtype == "entity_in_box_conditioned":
                # H-A: the condition sub-object, in the implemented shape —
                # player_absent (a join-anchored box Emil must be outside) or
                # blocks_intact (cells that must still hold their block/tag).
                # Never a radius: the radius shape is the one the link critic
                # refuted and husbandry's pass 5 deleted.
                cond = m.get("condition")
                kind = cond.get("kind") if isinstance(cond, dict) else None
                ok = False
                if kind == "player_absent":
                    box = cond.get("box")
                    ok = (isinstance(box, list) and len(box) == 6
                          and all(isinstance(v, int) and not isinstance(v, bool)
                                  for v in box))
                elif kind == "blocks_intact":
                    cells = cond.get("cells")
                    ok = (isinstance(cond.get("block"), str) and cond["block"]
                          and isinstance(cells, list) and cells
                          and all(isinstance(c, list) and len(c) == 3
                                  and all(isinstance(v, int)
                                          and not isinstance(v, bool)
                                          for v in c)
                                  for c in cells))
                if not ok:
                    self.fatal(
                        "R2.condition_shape", sid, where,
                        f"entity_in_box_conditioned needs condition {{kind: "
                        f"\"player_absent\", box: [..6 ints..]}} or {{kind: "
                        f"\"blocks_intact\", block, cells: [[x,y,z], ...]}}; "
                        f"got {cond!r}",
                        "the runner resets the hold on any poll where the "
                        "condition fails — a malformed condition is a hold "
                        "that never counts.",
                    )
            elif mtype == "entity_in_box_nbt":
                nbt = m.get("nbt")
                if (not isinstance(nbt, str) or not nbt.startswith("{")
                        or not nbt.endswith("}")):
                    self.fatal(
                        "R2.nbt_shape", sid, where,
                        f"entity_in_box_nbt needs nbt: \"{{...}}\" (the selector "
                        f"clause, verbatim); got {nbt!r}",
                        "the runner appends it as `,nbt=<clause>` to the box "
                        "selector.",
                    )

        elif mtype == "inventory_has":
            item = m.get("item")
            if not isinstance(item, str) or not item:
                self.fatal(
                    "R2.inventory_has_shape", sid, where,
                    f"inventory_has needs `item`: a bare minecraft id; got {item!r}",
                    "the runner probes `clear <p> minecraft:<item> 0` and parses "
                    "\"Found N\".",
                )
            elif not self.names.is_item(item.split(":", 1)[-1]):
                self.fatal(
                    "R2.inventory_has_item_unknown", sid, where,
                    f"'{item}' is not an item in the {self.names.version} dump",
                    "`clear` with an unknown id errors and the probe reads 0 "
                    "forever — the milestone could never fire.",
                )

        elif mtype == "blocks_clear":
            tag = m.get("tag", "#minecraft:logs")
            cells = m.get("cells") or []
            spec = jq_tostring(tag) + "|" + ";".join(
                ",".join(jq_tostring(v) for v in cell) if isinstance(cell, list) else jq_tostring(cell)
                for cell in cells
            )
            if not RE_BLOCKS_CLEAR.match(spec):
                self.fatal(
                    "R2.blocks_clear_shape", sid, where,
                    f"blocks_clear needs `tag` plus non-empty `cells`: [[x,y,z], ...]; got "
                    f"tag={tag!r} cells={cells!r}",
                    "the runner's own regex allows only [a-z_:#] in the tag and integer "
                    "triples in cells.",
                )
            if isinstance(tag, str) and tag.startswith("#"):
                bare = tag[1:].split(":", 1)[-1]
                if bare not in self.names.block_tags:
                    self.fatal(
                        "R2.blocks_clear_tag_unknown", sid, where,
                        f"block tag '{tag}' is not in the {self.names.version} dump",
                        "`execute if block <pos> #tag` against a tag the server does not "
                        "have never matches — the milestone would read complete from the "
                        "first poll.",
                    )

        elif mtype == "near":
            radius = m.get("radius")
            if radius is None or not RE_UINT.match(jq_tostring(radius)):
                self.fatal(
                    "R2.near_radius", sid, where,
                    f"near needs an explicit integer `radius`, got {radius!r}",
                    "state the radius; the runner's silent default of 6 is not a design "
                    "decision anyone made for this stage.",
                )

        elif mtype == "block_at":
            self._shape_block_at(sid, where, m)

        elif mtype == "block_count":
            self._shape_block_count(sid, where, m)

        elif mtype == "dimension_is":
            self._shape_dimension_is(sid, where, m)

        elif mtype == "entity_absent":
            self._shape_entity_absent(sid, where, m)

        elif mtype == "advancement":
            self._shape_advancement(sid, where, m)

    # ------------------------------------------------------------------
    # Phase 2's five milestone probes. Each mirrors one case arm of
    # run_stages.sh's validation block, on the same flattened string.
    # ------------------------------------------------------------------

    def _shape_block_at(self, sid: str, where: str, m: dict) -> None:
        cells = m.get("cells") or []
        default = m.get("block")
        parts = []
        for cell in cells:
            if isinstance(cell, list):
                pos = ",".join(jq_tostring(v) for v in cell[0:3])
                block = cell[3] if len(cell) > 3 else default
            else:
                pos, block = jq_tostring(cell), default
            parts.append(pos + "," + jq_tostring(block if block is not None else ""))
        spec = ";".join(parts)
        if not RE_BLOCK_AT.match(spec):
            self.fatal(
                "R2.block_at_shape", sid, where,
                f"block_at needs non-empty `cells`: [[x,y,z], …] and a block for every one of "
                f"them — either a fourth element on the cell or a milestone-level `block`; got "
                f"cells={cells!r} block={default!r}",
                "the runner's own regex is integer triples plus [a-z_:#/]; a [block=state] "
                "cannot be used, because the state grammar spends the commas this spec is "
                "flattened with.",
            )
            return
        if len(cells) > BLOCK_AT_CELL_CAP:
            self.fatal(
                "R2.block_at_too_many_cells", sid, where,
                f"block_at names {len(cells)} cells; the runner's cap is {BLOCK_AT_CELL_CAP}",
                "one rcon per cell at a measured 48 ms — 32 cells is already ~1.5 s of a 5 s "
                "poll. Name fewer cells, or make the extra ones a second milestone.",
            )
        for cell in cells:
            block = cell[3] if isinstance(cell, list) and len(cell) > 3 else default
            self._check_block_or_tag(sid, where, block, "block_at")
        target = m.get("target", 1)
        if isinstance(target, int) and not isinstance(target, bool) and target > len(cells):
            self.fatal(
                "R2.block_at_target_unreachable", sid, where,
                f"target {target} is more than the {len(cells)} cells the milestone names",
                "the probe can count at most one per cell, so this milestone can never fire.",
            )

    def _shape_block_count(self, sid: str, where: str, m: dict) -> None:
        box = m.get("box") or []
        block = m.get("block")
        spec = ",".join(
            [jq_tostring(v) for v in box] + [jq_tostring(block if block is not None else "")]
        )
        if not RE_BLOCK_COUNT.match(spec):
            self.fatal(
                "R2.block_count_shape", sid, where,
                f"block_count needs box: [ox,oy,oz,dx,dy,dz] of six integers plus a `block` "
                f"(plain name or #tag); got box={box!r} block={block!r}",
                "six integers then the block; the last three are CELL COUNTS, not in_box's "
                "selector extents.",
            )
            return
        self._check_block_or_tag(sid, where, block, "block_count")
        dx, dy, dz = box[3], box[4], box[5]
        if min(dx, dy, dz) < 1:
            self.fatal(
                "R2.block_count_span", sid, where,
                f"box spans are [{dx},{dy},{dz}]; each is a cell count and must be at least 1",
                "a span of 0 scans nothing and a negative one scans backwards; state the "
                "origin in the first three and the size in the last three.",
            )
            return
        volume = dx * dy * dz
        if volume > BLOCK_COUNT_VOLUME_CAP:
            self.fatal(
                "R2.block_count_too_big", sid, where,
                f"box is {volume} cells; the runner's cap is {BLOCK_COUNT_VOLUME_CAP}",
                "one rcon per cell at a measured 48 ms — 64 cells is ~3.1 s of a 5 s poll, "
                "already the most expensive probe in the loop. Name a smaller box.",
            )
        target = m.get("target", 1)
        if isinstance(target, int) and not isinstance(target, bool) and target > volume:
            self.fatal(
                "R2.block_count_target_unreachable", sid, where,
                f"target {target} is more than the {volume} cells in the box",
                "the count cannot exceed the volume, so this milestone can never fire.",
            )

    # The body's own footprint at the join point, in the join-relative frame
    # every box is stated in. JOIN_X/Y/Z is floor()ed from the settled Pos, so
    # his feet are somewhere in block (0,0,0) and his 1.8-block hitbox reaches
    # into block y=1. Both blocks count as "he is standing there".
    JOIN_BODY_Y = (0, 1)

    @staticmethod
    def _box_span(origin: int, extent: int) -> tuple[int, int]:
        """The blocks a selector box covers on one axis, inclusive.

        Vanilla's `dx/dy/dz` are not half-widths and not lengths: the volume is
        [origin + min(0,d), origin + max(0,d) + 1), i.e. `dx: 0` is ONE block
        and `dx: -3` runs backwards from the origin. Copied from
        EntitySelectorParser.createAabb rather than assumed, because the two
        red-team fixtures nobody caught (`adv_in_box_zero_extents`,
        `adv_in_box_negative_dx`) are exactly the two shapes an intuition about
        this gets wrong.
        """
        return origin + min(0, extent), origin + max(0, extent)

    def _box_holds(self, box: list, point: tuple[int, int, int]) -> bool:
        """Is this join-relative point inside the join-anchored box?"""
        for axis in range(3):
            lo, hi = self._box_span(int(box[axis]), int(box[axis + 3]))
            if not lo <= point[axis] <= hi:
                return False
        return True

    def _box_holds_the_body(self, box: list) -> bool:
        lo_y, hi_y = self._box_span(int(box[1]), int(box[4]))
        y_hit = any(lo_y <= y <= hi_y for y in self.JOIN_BODY_Y)
        return y_hit and all(
            self._box_span(int(box[a]), int(box[a + 3]))[0] <= 0
            <= self._box_span(int(box[a]), int(box[a + 3]))[1]
            for a in (0, 2)
        )

    def _shape_box_geometry(self, sid: str, where: str, m: dict, mtype: str) -> None:
        """The geometry `in_box` and `entity_in_box` had NO validation of at all.

        W0 §9.3: of the 25 red-team fixtures that still produced zero findings,
        two were on nobody's list — `adv_in_box_zero_extents` and
        `adv_in_box_negative_dx`, both boxes that contain the join point. And
        §9.7's own table names the sibling hole: `R2.completion_proximity`
        refuses the TYPE `near`, so the identical metric written as a large
        join-centred box lints clean. `follow_leader`'s repaired predicate can
        be re-authored as exactly that.

        Two statements, both about the world at t0 and neither about taste:

          * `in_box` whose box contains the JOIN POINT. The probe asks "is Emil
            inside this box"; he starts inside it, so standing still completes
            the drill. This is proximity-forever with the type name changed.
          * `entity_in_box` whose box already holds `need` of the entity because
            the stage's OWN scaffold summoned them there. The poll is
            `count >= need` held for `target` consecutive polls, so an untouched
            world completes it.

        Deliberately NOT here: a box that merely OVERLAPS an actor's landing
        ring (`placement: ring` puts the entity at a random angle, so whether it
        lands inside is a property of the seed, not of the registry — that is
        the sweep's question, sampled), and `entity_absent`'s mirror (whether
        the box CONTAINS the actors it must be emptied of). Rule 7's
        actor-platform check is the mechanical half of the second one.
        """
        box = m.get("box") or []
        if len(box) != 6 or not all(isinstance(v, int) and not isinstance(v, bool) for v in box):
            return
        completion = m.get("completion") is True

        if mtype == "in_box":
            if not self._box_holds_the_body(box):
                return
            spans = ", ".join(
                f"{'xyz'[a]} {self._box_span(box[a], box[a + 3])[0]}.."
                f"{self._box_span(box[a], box[a + 3])[1]}" for a in range(3)
            )
            message = (
                f"the box holds the join point ({spans}, join-relative), so the body is "
                "inside it before he acts"
            )
            fix = (
                "drill-design: no proximity-forever metric is a headline outcome, and "
                "the type name does not change that — `R2.completion_proximity` refuses "
                "`near` for this, and a join-centred box is the same metric spelled "
                "differently. Put the box where he has to GO (follow_show's pocket "
                "interior, mine_descend's y-span 60 blocks down): when the geometry "
                "encodes the predicate, loitering cannot fire it. The poll loop latches "
                "on the first sighting ('the first sighting is the measurement'), so "
                "standing still is a complete run. Note that `dx: 0` is a "
                "one-block span, not a zero-block one — the box always covers its own "
                "origin."
            )
            if completion:
                self.fatal("R2.in_box_holds_the_join_point", sid, where, message, fix)
            else:
                self.note(
                    "R2.in_box_holds_the_join_point", sid, where,
                    message + " (telemetry milestone, so it latches on poll one)", fix,
                )
            return

        entity = m.get("entity")
        need = m.get("need", 1)
        if not isinstance(entity, str) or isinstance(need, bool) or not isinstance(need, int):
            return
        # Judged per kit variant: the runner builds ONE variant's world per
        # rollout, so the union across variants is a phantom world. The worst
        # single variant is the honest claim — if any one loadout's world
        # already satisfies the box, that variant's rollouts are corrupt.
        inside: list[tuple[int, int, int]] = []
        for summons in self.current_summons_by_variant:
            inside_v = [
                offset for name, offset in summons
                if name == entity and self._box_holds(box, offset)
            ]
            if len(inside_v) > len(inside):
                inside = inside_v
        how = [f"the worst single kit variant's scaffold summons {len(inside)} × {entity} at "
               f"{', '.join(str(o) for o in inside)} (join-relative)"] if inside else []
        count = len(inside)
        # …and the actor half, which is where a `near` completion goes when it
        # is rewritten to dodge R2.completion_proximity: a box big enough to
        # swallow the WHOLE landing ring holds the actor whatever angle the
        # summon draws. Only a box that covers the entire ring is claimed —
        # partial overlap is a property of the seed, which is the sweep's
        # question and not a thing to be fatal about.
        for actor in self.current_actor_rings:
            name, reach, n = actor
            if name != entity:
                continue
            if not self._box_holds(box, (reach, 1, reach)) \
                    or not self._box_holds(box, (-reach, 1, -reach)):
                continue
            count += n
            how.append(f"{n} × {entity} is summoned at {reach} blocks out, and the box "
                       f"covers the whole ±{reach} ring")
        if count < max(need, 1) or not how:
            return
        message = (
            f"this box already holds {count} × {entity} before he acts, and the "
            f"milestone needs {need} — " + "; ".join(how)
        )
        fix = (
            "the poll is `count >= need` held for `target` consecutive polls, so an "
            "untouched world completes this. Summon them where he has to fetch them "
            "from (herd_pen_t1 puts its cows 8 blocks the OTHER side of the join point "
            "from the pen), or make the box the place they have to end up. A box drawn "
            "wide enough to hold whatever the scaffold placed is `near` wearing another "
            "type name — the thing R2.completion_proximity refuses."
        )
        if completion:
            self.fatal("R2.entity_in_box_true_at_t0", sid, where, message, fix)
        else:
            self.note(
                "R2.entity_in_box_true_at_t0", sid, where,
                message + " (telemetry milestone, so it latches immediately)", fix,
            )

    def _shape_dimension_is(self, sid: str, where: str, m: dict) -> None:
        dim = m.get("dimension")
        if dim not in DIMENSIONS:
            self.fatal(
                "R2.dimension_is_unknown", sid, where,
                f"dimension_is names {dim!r} (knows: {', '.join(DIMENSIONS)})",
                "the probe reads the body's Dimension NBT and compares the quoted name; "
                "anything else can never match.",
            )
            return
        # The runner refuses this outright, and it is the type's own laziest
        # policy: a milestone that names where the stage STARTS is true before
        # he acts.
        world_dim = (self.current_world_dimension or "overworld")
        if dim == world_dim:
            self.fatal(
                "R2.dimension_is_already_there", sid, where,
                f"dimension_is names '{dim}', which is where the stage starts "
                f"(world.dimension '{world_dim}')",
                "a portal drill starts in the overworld and completes in the nether; if the "
                "body is already there, the predicate measures nothing.",
            )

    def _shape_entity_absent(self, sid: str, where: str, m: dict) -> None:
        entity = m.get("entity")
        spec = ",".join(
            [jq_tostring(v) for v in (m.get("box") or [])]
            + [jq_tostring(entity if entity is not None else "")]
        )
        if not RE_ENTITY_ABSENT.match(spec):
            self.fatal(
                "R2.entity_absent_shape", sid, where,
                f"entity_absent needs box: [ox,oy,oz,dx,dy,dz] plus `entity` (bare lowercase "
                f"name, no namespace); got box={m.get('box')!r} entity={entity!r}",
                'entity is the bare type as the selector spells it — "zombie", not '
                '"minecraft:zombie". There is no `need`: zero is what the type means.',
            )
        if isinstance(entity, str) and entity and not self.names.is_entity(entity):
            self.fatal(
                "R2.entity_unknown", sid, where,
                f"entity '{entity}' is not in the {self.names.version} dump",
                "name an entity type this server generation has, or the box is empty of "
                "something that never existed and the milestone completes on poll one.",
            )

    def _shape_advancement(self, sid: str, where: str, m: dict) -> None:
        adv = m.get("advancement")
        text = jq_tostring(adv if adv is not None else "")
        if not RE_ADVANCEMENT.match(text):
            self.fatal(
                "R2.advancement_shape", sid, where,
                f"advancement needs a namespaced id like minecraft:end/kill_dragon, got {adv!r}",
                "namespace, colon, then a path with at least one slash — the runner builds "
                "@a[advancements={<id>=true}] from it verbatim.",
            )
            return
        namespace, path = text.split(":", 1)
        root = path.split("/", 1)[0]
        # There are no datapacks on these servers, so a foreign namespace
        # cannot resolve, and the server will not say so: an id it does not
        # know answers "Test failed", exactly like an id that has not been
        # earned yet — on the one predicate with no downstream catcher of any
        # kind.
        if namespace != "minecraft":
            self.fatal(
                "R2.advancement_foreign_namespace", sid, where,
                f"'{text}' is in the namespace '{namespace}', and only vanilla's "
                "`minecraft` advancements exist on these servers",
                "no datapack is loaded on the stage containers, so this id resolves to "
                "nothing — and the read is a selector option that answers 'Test failed' "
                "for an unknown id exactly as it does for an unearned one, so the "
                "milestone would simply never fire and no probe, no rcon and no "
                "--dry-scaffold run could tell you why.",
            )
            return
        if self.advancements is None:
            # Fallback: the root tab only, plus a note saying so. Worse than the
            # dump and much better than silence.
            self.note(
                "R2.advancement_dump_unavailable", sid, where,
                "could not read data/mc/advancements.json — only the root tab of "
                f"'{text}' was checked, not the id",
                "run scripts/extract_mc_data.py to regenerate the dump; without it a "
                "typo'd leaf is a milestone that can never fire and nothing downstream "
                "can see it.",
            )
            if root not in ADVANCEMENT_ROOTS:
                self.fatal(
                    "R2.advancement_root_unknown", sid, where,
                    f"'{text}' is under the tab '{root}', which is not one of vanilla's "
                    f"({', '.join(sorted(ADVANCEMENT_ROOTS))})",
                    "pick a real tab; the server answers 'Test failed' rather than an "
                    "error for an id it does not know.",
                )
        elif path not in self.advancements:
            self.fatal(
                "R2.advancement_unknown", sid, where,
                f"'{text}' is not one of the {len(self.advancements)} advancements the "
                f"{self.names.version} server ships",
                "check the id against data/mc/advancements.json. This is the predicate "
                "with NO downstream catcher: `advancement query` does not exist, an "
                "unknown id answers 'Test failed' rather than erroring, and "
                "--dry-scaffold cannot tell 'not granted yet' from 'can never be "
                "granted'.",
            )
        target = m.get("target", 1)
        if target != 1:
            self.fatal(
                "R2.advancement_target", sid, where,
                f"target is {target!r}; the probe answers 0 or 1",
                "an advancement is granted or it is not — target 1.",
            )
        self._advancement_reachable(sid, where, m, path)

    def _advancement_reachable(self, sid: str, where: str, m: dict, path: str) -> None:
        """Is this advancement already GRANTED when the go signal fires?

        W0 §9.7's last row: the one predicate no layer of the gate could answer.
        `advancement query` does not exist; the read is a selector option
        (`@a[advancements={<id>=true}]`) that answers "Test failed" for an
        unknown id exactly as it does for an unearned one; and --dry-scaffold
        therefore cannot tell "not granted yet" from "already granted". So a
        stage whose own `world.dimension` is `the_nether` and whose completion
        is `minecraft:nether/root` completes on the EMPTY TRAJECTORY, and
        everything downstream reads it as a pass.

        Two criterion shapes are decidable from the registry, and only those two
        are claimed:

          * `changed_dimension` whose `to` is the stage's own dimension. The
            runner MOVES the body there before the go signal (enter_dimension(),
            a real portal-less dimension move, not a spawn), so the trigger has
            already fired. Overworld stages are excluded on purpose: the body
            starts there and never "changes" into it.
          * `inventory_changed` every one of whose item predicates the KIT
            already satisfies. Vanilla fires that trigger on any inventory
            change whatever its source, so a `give` in the kit grants it during
            the scaffold window. Tag predicates (`#minecraft:planks`, 100 of the
            1742 on 26.2) are treated as NOT satisfied — the item-tag membership
            is not in the linter's hands and a false positive here costs an
            entire family.

        Everything else (location, player_killed_entity, bred_animals, …) is
        left alone. The requirement matrix is vanilla's own AND-of-ORs, so this
        fires only when the whole advancement is provably granted.
        """
        if self.advancement_specs is None:
            self.note(
                "R2.advancement_criteria_unavailable", sid, where,
                f"could not read any advancement CRITERIA, so whether '{path}' is "
                "already granted at t0 was not checked",
                "the criteria come from data/mc/advancements.json's `criteria` block if "
                "the extractor writes one, else from the bundler jar under "
                "server/data/cache/. Neither was readable. This is the one predicate "
                "with no downstream catcher: the sweep cannot tell 'not granted yet' "
                "from 'already granted'.",
            )
            return
        spec = self.advancement_specs.get(path)
        if spec is None:
            return  # an unknown id already got R2.advancement_unknown

        dim = self.current_world_dimension or "overworld"
        kit = self.current_kit_items

        def satisfied(name: str) -> str | None:
            crit = spec.criteria.get(name)
            if not isinstance(crit, dict):
                return None
            trigger = str(crit.get("trigger", "")).split(":", 1)[-1]
            conditions = crit.get("conditions") or {}
            if trigger == "changed_dimension" and dim != "overworld":
                to = str(conditions.get("to", "")).split(":", 1)[-1]
                if to == dim:
                    return f"the runner enters '{dim}' before the go signal"
            if trigger == "inventory_changed":
                wanted = conditions.get("items")
                if not isinstance(wanted, list) or not wanted:
                    return None
                have = []
                for predicate in wanted:
                    if not isinstance(predicate, dict):
                        return None
                    item = predicate.get("items")
                    if not isinstance(item, str) or item.startswith("#"):
                        return None
                    bare = item.split(":", 1)[-1]
                    if bare not in kit:
                        return None
                    have.append(bare)
                return "the kit hands him " + ", ".join(sorted(set(have)))
            return None

        groups = spec.requirements or [[name] for name in spec.criteria]
        reasons: list[str] = []
        for group in groups:
            hit = None
            for name in group if isinstance(group, list) else []:
                hit = satisfied(str(name))
                if hit:
                    break
            if not hit:
                return  # one unsatisfied group is enough: not granted at t0
            reasons.append(hit)
        if not reasons:
            return

        completion = m.get("completion") is True
        message = (
            f"'minecraft:{path}' is already granted when the go signal fires — "
            + "; ".join(sorted(set(reasons)))
        )
        fix = (
            "this is the predicate with NO downstream catcher: an unknown id and an "
            "ungranted id both answer 'Test failed', so --dry-scaffold reads the "
            "milestone as 0 and the rollout completes on the empty trajectory. Name an "
            "advancement the trajectory has to EARN, or move the predicate to what the "
            "drill is about (dimension_is for 'he got there', block_at for 'the thing is "
            "built')."
        )
        if completion:
            self.fatal("R2.advancement_true_at_t0", sid, where, message, fix)
        else:
            self.note(
                "R2.advancement_true_at_t0", sid, where,
                message + " (telemetry milestone, so it latches on poll one)", fix,
            )

    def _check_block_or_tag(self, sid: str, where: str, block: Any, kind: str) -> None:
        """A block name or a #tag, against the dump. Shared by block_at/count."""
        if not isinstance(block, str) or not block:
            return  # the shape check already spoke
        if block.startswith("#"):
            bare = block[1:].split(":", 1)[-1]
            if bare not in self.names.block_tags:
                self.fatal(
                    f"R2.{kind}_tag_unknown", sid, where,
                    f"block tag '{block}' is not in the {self.names.version} dump",
                    "`execute if block <pos> #tag` against a tag the server does not have "
                    "never matches, so the milestone would read 0 forever.",
                )
            return
        bare = block.split(":", 1)[-1]
        if not self.names.is_block(bare):
            self.fatal(
                f"R2.{kind}_block_unknown", sid, where,
                f"block '{block}' is not in the {self.names.version} dump",
                "name a block this server generation has; an unknown one never matches and "
                "the milestone reads 0 forever.",
            )

    # ------------------------------------------------------------------
    # RULE 3 — guards: at least one, a death guard unless the comment states
    # an exemption, and guard shapes the runner accepts.
    # ------------------------------------------------------------------

    @staticmethod
    def _kit_item_names(stage: dict) -> set[str]:
        """Bare item names every kit variant hands him, base kit included."""
        return set(StageLinter._kit_item_counts(stage))

    @staticmethod
    def _kit_item_counts(stage: dict) -> dict[str, int]:
        """…and the largest count any single variant hands him of each.

        The MAXIMUM over variants, not the sum: the variants are alternative
        worlds, not a stack. `--dry-scaffold` sweeps all of them, so "true in
        one variant" is a real defect and the largest count is the one that
        decides whether a `picked_up` target is already paid for.
        """
        kit = stage.get("kit")
        if not isinstance(kit, dict):
            return {}
        out: dict[str, int] = {}
        variants = [kit] + [v for v in (kit.get("variants") or []) if isinstance(v, dict)]
        for variant in variants:
            for entry in variant.get("inventory") or []:
                if isinstance(entry, str) and ":" in entry:
                    name, _, count = entry.rpartition(":")
                    bare = name.split(":", 1)[-1]
                    n = int(count) if count.isdigit() else 0
                    out[bare] = max(out.get(bare, 0), n)
        return out

    @staticmethod
    def _scaffold_rows(stage: dict):
        """Every (variant-label, row) pair in the kit, base kit included.

        kit.scaffold_post_go rows (taxonomy v11, JOIN-BASELINE a) ride the
        same walk: they run through the same rcon_scaffold path, just after
        the go signal instead of before the settle probe, so every rule that
        reads scaffold commands applies to them unchanged."""
        kit = stage.get("kit")
        if not isinstance(kit, dict):
            return
        for row in kit.get("scaffold_post_go") or []:
            if isinstance(row, dict) and isinstance(row.get("cmd"), str):
                yield row["cmd"].strip()
        variants = [kit] + [v for v in (kit.get("variants") or []) if isinstance(v, dict)]
        for variant in variants:
            for row in variant.get("scaffold") or []:
                if isinstance(row, dict) and isinstance(row.get("cmd"), str):
                    yield row["cmd"].strip()

    def _scaffold_item_deliveries(self, stage: dict) -> dict[str, int]:
        """Items a SCAFFOLD ROW puts into the body's inventory before the go signal.

        Both "the predicate is already paid at t0" rules must read this in
        addition to `kit.inventory`: `run_stages.sh:2371` delivers kit items
        with `give $MC_USERNAME minecraft:$item $cnt` — the SAME command in
        the SAME pre-go window as a scaffold `give` row (W0_REPORT.md §10.4).
        `--dry-scaffold` cannot cover for either: a stat-criteria objective is
        event-driven and reads 0 at t0 however full his inventory is.

        MAX over variants, like `_kit_item_counts`, and for the same reason —
        the variants are alternative worlds and the sweep walks all of them.
        """
        out: dict[str, int] = {}
        for cmd in self._scaffold_rows(stage):
            tokens = split_args(cmd)
            if tokens and tokens[0] == "execute":
                if "run" not in tokens:
                    continue
                tokens = tokens[tokens.index("run") + 1:]
            if not tokens:
                continue
            if tokens[0] == "give" and len(tokens) >= 3:
                target, item, rest = tokens[1], tokens[2], tokens[3:]
            elif tokens[0] == "item" and "with" in tokens:
                index = tokens.index("with")
                # item replace entity <targets> <slot> with <item> [<count>]
                if index + 1 >= len(tokens) or len(tokens) < 4:
                    continue
                target, item, rest = tokens[3], tokens[index + 1], tokens[index + 2:]
            else:
                continue
            if not self._selector_hits_players(target):
                continue
            bare = item.split("[", 1)[0].split("{", 1)[0].split(":", 1)[-1]
            count = int(rest[0]) if rest and rest[0].isdigit() else 1
            out[bare] = max(out.get(bare, 0), count)
        return out

    # Vanilla picks an item up when the player's bounding box inflated by ONE
    # block intersects the item entity, so a pile parked on the join point is
    # collected on the first tick, standing still. Two blocks is that plus the
    # slop of `~1`/`~-1` y offsets. Beyond it, walking to the pile IS the drill —
    # `respawn_recovery` drops its item 30-60 blocks out on exactly that
    # argument, and this rule must not touch it.
    PICKUP_AT_THE_JOIN_POINT = 2

    def _scaffold_item_piles(self, stage: dict) -> list[tuple[str, int, int]]:
        """(item, count, furthest axis offset) for every item pile the scaffold drops.

        The sibling of `_scaffold_item_deliveries`, and the hole red-team fixture
        `fx10_scaffold_pickup` drove through: its completion is
        `picked_up:oak_log >= 4` and its scaffold summons an item entity holding
        four oak logs, `PickupDelay:0s`, at the join point. The KIT can pay a
        completion and so can the SCAFFOLD, by a different door.

        Only `execute at {player} run summon minecraft:item ~dx ~dy ~dz {…}` is
        read, for `_scaffold_summons`' reason: that is the only shape whose
        position is knowable from the registry. A pile with a NONZERO PickupDelay
        is skipped — it cannot be picked up while the delay runs, so it is a prop
        and not a payment.
        """
        out: list[tuple[str, int, int]] = []
        for cmd in self._scaffold_rows(stage):
            match = re.match(
                r"^execute at \{player\} run summon (?:minecraft:)?item\s+"
                r"~(-?\d*)\s+~(-?\d*)\s+~(-?\d*)\s*(\{.*\})?$",
                cmd,
            )
            if not match:
                continue
            nbt = match.group(4) or ""
            delay = re.search(r"PickupDelay\s*:\s*(\d+)", nbt)
            if delay and int(delay.group(1)) > 0:
                continue
            item = re.search(r'id\s*:\s*"?(?:minecraft:)?([a-z0-9_]+)"?', nbt)
            if not item:
                continue
            count = re.search(r"[Cc]ount\s*:\s*(\d+)", nbt)
            offset = max(
                abs(int(g) if g not in ("", "-") else 0) for g in match.group(1, 2, 3)
            )
            out.append((item.group(1), int(count.group(1)) if count else 1, offset))
        return out

    @staticmethod
    def _actor_rings(stage: dict) -> list[tuple[str, int, int]]:
        """(entity, furthest reach, count) for every actor placed by distance.

        The reach is the runner's own: `placement: front` is `^ ^1 ^<dmin>` and
        `ring` draws a uniform distance in [dmin, dmax] at a random angle, so
        the landing point is somewhere on a circle/annulus of that radius at
        y+1. Anchored actors are skipped — their coordinates are the runner's
        (`site_anchor: water` is a literal `~10 ~-1 ~0`) and a stage cannot
        state them.
        """
        out: list[tuple[str, int, int]] = []
        for actor in stage.get("actors") or []:
            if not isinstance(actor, dict) or actor.get("site_anchor"):
                continue
            summon = actor.get("summon")
            distance = actor.get("distance")
            if not isinstance(summon, str) or not isinstance(distance, list):
                continue
            values = [d for d in distance if isinstance(d, int) and not isinstance(d, bool)]
            if not values:
                continue
            reach = values[0] if actor.get("placement") == "front" else max(values)
            count = actor.get("count", 1)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                count = 1
            out.append((summon.split(":", 1)[-1], reach, count))
        return out

    @staticmethod
    def _scaffold_summons(stage: dict) -> list[list[tuple[str, tuple[int, int, int]]]]:
        """Every `summon <entity>` a kit scaffold runs, with its JOIN-RELATIVE
        offset — the frame every join-anchored milestone box is stated in —
        grouped PER KIT VARIANT, because that is how the runner builds worlds:
        run_stages.sh round-robins ONE variant per rollout (variant_json,
        :856-866) and its scaffold loop reads only that variant's rows, with no
        inheritance for a variant that omits the key. A union across variants
        describes a phantom world no rollout plays in, and judging a box
        against it fires on stages whose every REAL loadout is honest.

        Only rows of the shape `execute at {player} run summon <entity> ~dx ~dy
        ~dz` are collected, because that is the only shape whose position is
        knowable from the registry: `execute at {player}` during the kit
        scaffold is the settled join Pos (the runner holds the body there, which
        is how JOIN_X/Y/Z is read), and `~` offsets from it land in the same
        frame as `box`. Absolute coordinates, caret offsets and anything without
        `at {player}` are skipped rather than guessed at — an unknown position
        cannot be claimed to be inside anything.
        """
        kit = stage.get("kit")
        if not isinstance(kit, dict):
            return []
        out: list[list[tuple[str, tuple[int, int, int]]]] = []
        variants = [kit] + [v for v in (kit.get("variants") or []) if isinstance(v, dict)]
        for variant in variants:
            rows: list[tuple[str, tuple[int, int, int]]] = []
            for row in variant.get("scaffold") or []:
                if not isinstance(row, dict) or not isinstance(row.get("cmd"), str):
                    continue
                match = re.match(
                    r"^execute at \{player\} run summon (?:minecraft:)?([a-z_]+)\s+"
                    r"~(-?\d*)\s+~(-?\d*)\s+~(-?\d*)\b",
                    row["cmd"].strip(),
                )
                if match:
                    entity = match.group(1)
                    offset = tuple(int(g) if g not in ("", "-") else 0
                                   for g in match.group(2, 3, 4))
                    rows.append((entity, offset))  # type: ignore[arg-type]
            out.append(rows)
        return out

    def rule3_guards(self, stage: dict) -> None:
        sid = stage["id"]
        guards = stage.get("guards")
        if not isinstance(guards, list) or not guards:
            self.fatal(
                "R3.no_guards", sid, "guards",
                "stage has no guards",
                "a completion that cost nine hearts is not worth imitating — give the "
                "stage at least a death guard.",
            )
            guards = []

        comment = stage.get("comment") if isinstance(stage.get("comment"), str) else ""
        has_death_guard = False
        ids_seen: set[str] = set()
        enabled = stage.get("enabled") is not False

        for index, guard in enumerate(guards):
            where = f"guards[{index}]"
            if not isinstance(guard, dict):
                self.fatal(
                    "R3.guard_shape", sid, where,
                    "guard is not an object", "each guard is an object.",
                )
                continue
            gid = guard.get("id")
            where = f"guards[{index}]" + (f" ({gid})" if isinstance(gid, str) else "")
            if not isinstance(gid, str) or not gid:
                self.fatal(
                    "R3.guard_id_missing", sid, where,
                    "guard has no string `id`",
                    "the id is what the results row names when the guard trips.",
                )
            elif gid in ids_seen:
                self.fatal(
                    "R3.guard_id_duplicate", sid, where,
                    f"two guards share the id '{gid}'",
                    "guard ids are unique within a stage.",
                )
            else:
                ids_seen.add(gid)

            gtype = guard.get("type", "stat")  # the runner's `.type // "stat"`
            spec = self.tax.guard_types.get(gtype) if isinstance(gtype, str) else None
            if spec is None:
                self.fatal(
                    "R3.guard_type_unknown", sid, where,
                    f"guard type {gtype!r} is not in taxonomy.guard_types",
                    "use a taxonomy guard type; the runner dies on anything else.",
                )
                continue
            if not spec.get("present", False):
                if enabled:
                    self.fatal(
                        "R3.guard_type_absent", sid, where,
                        f"guard type '{gtype}' is marked present:false and this stage is "
                        "enabled",
                        "author it disabled until the guard lands.",
                    )
                else:
                    self.note(
                        "R3.guard_type_absent", sid, where,
                        f"guard type '{gtype}' is not implemented yet (present:false); the "
                        "stage is disabled, so it is authored-ahead",
                        "flip taxonomy's `present` when the guard lands.",
                    )
                continue

            required_key = spec.get("requires_stage_key")
            if required_key and required_key not in stage:
                self.fatal(
                    "R3.guard_requires_key", sid, where,
                    f"guard type '{gtype}' needs the stage to carry a `{required_key}` block",
                    f"add the {required_key} block or drop the guard.",
                )

            has_max = "max" in guard
            has_min = "min" in guard
            if has_max and not RE_UINT.match(jq_tostring(guard.get("max"))):
                self.fatal(
                    "R3.guard_max_shape", sid, where,
                    f"max {guard.get('max')!r} is not a non-negative integer",
                    "the runner's own check is ^[0-9]+$.",
                )
            if has_min and not RE_UINT.match(jq_tostring(guard.get("min"))):
                self.fatal(
                    "R3.guard_min_shape", sid, where,
                    f"min {guard.get('min')!r} is not a non-negative integer",
                    "the runner's own check is ^[0-9]+$.",
                )
            if has_min and not spec.get("supports_min", False):
                self.fatal(
                    "R3.guard_min_unsupported", sid, where,
                    f"guard type '{gtype}' cannot carry a `min` floor",
                    "only stat guards carry floors — the runner dies on any other type "
                    "with min set.",
                )
            if not has_max and not has_min:
                self.fatal(
                    "R3.guard_no_cap_or_floor", sid, where,
                    "guard states neither a `max` cap nor a `min` floor",
                    "without one it can never disqualify anything: the runner's default "
                    f"max is {GUARD_MAX_NO_OP}.",
                )
            else:
                # …and stating that default is the same guard wearing a number.
                # The evasion was found by reading the fix text above: a guard
                # with `max: 2147483647` passes the rule whose own message names
                # the value, and a `min: 0` floor is the mirror — a counter is
                # never below zero. Both are refused unless the OTHER bound is
                # real, so `{min: 3}` with no max stays legal (that is the
                # item_lost shape) and `{max: 2147483647, min: 3}` does too.
                max_ok = has_max and _as_int(guard.get("max")) is not None \
                    and _as_int(guard.get("max")) < GUARD_MAX_NO_OP
                min_ok = has_min and _as_int(guard.get("min")) is not None \
                    and _as_int(guard.get("min")) >= 1
                if not max_ok and not min_ok:
                    stated = ", ".join(
                        f"{k}={guard.get(k)!r}" for k in ("max", "min") if k in guard
                    )
                    self.fatal(
                        "R3.guard_no_op_bound", sid, where,
                        f"guard states {stated}, which can never disqualify anything",
                        f"max {GUARD_MAX_NO_OP} IS the runner's default and a counter is "
                        "never under a floor of 0 — a guard that states either is a guard "
                        "that was written and then switched off. State the number that "
                        "makes the trajectory not worth imitating, or drop the guard.",
                    )

            if gtype == "stall":
                exempt = guard.get("near_exempt", 0)
                if not RE_UINT.match(jq_tostring(exempt)):
                    self.fatal(
                        "R3.stall_near_exempt", sid, where,
                        f"stall near_exempt {exempt!r} is not a non-negative integer",
                        "near_exempt is a radius in blocks; 0 means no exemption.",
                    )

            if gtype == "item_lost":
                # Shape copied from the runner's own case arm, on the same
                # flattened string: the runner DERIVES the criteria pair from
                # `item`, so the two halves cannot drift and there is exactly
                # one name to get wrong.
                item = guard.get("item")
                text = jq_tostring(item if item is not None else "")
                spec = (
                    f"minecraft.picked_up:minecraft.{text},minecraft.used:minecraft.{text}"
                    if text else "-"
                )
                if not RE_ITEM_LOST_SPEC.match(spec):
                    self.fatal(
                        "R3.item_lost_item", sid, where,
                        f"item_lost needs `item`, a bare lowercase item name; got {item!r}",
                        'the guard reads minecraft.picked_up:minecraft.<item> plus '
                        'minecraft.used:minecraft.<item> — write "water_bucket", not '
                        '"minecraft:water_bucket".',
                    )
                elif not self.names.is_item(text):
                    self.fatal(
                        "R3.item_lost_item_unknown", sid, where,
                        f"item '{text}' is not in the {self.names.version} dump",
                        "two scoreboard objectives are created from this name; an item that "
                        "does not exist gives a counter that never moves, so the floor "
                        "disqualifies every rollout.",
                    )
                if has_max:
                    self.fatal(
                        "R3.item_lost_max", sid, where,
                        f"item_lost states max={guard.get('max')!r}; it is a floor guard only",
                        "a cap on 'picked up or used' would disqualify the trajectory for "
                        "doing the thing the guard exists to require. Drop the max.",
                    )
                # …and the item has to be one the rollout can actually hold.
                # The guard's own definition is "he did not lose the thing he
                # was GIVEN", so a floor on an item no kit variant hands him
                # either names the wrong item or depends on him acquiring it —
                # and if the counters never move, the floor disqualifies every
                # rollout including the ones that did the drill perfectly.
                #
                # A note, not a fatal, and that is the honest severity: whether
                # a given item is obtainable in a given world is not decidable
                # from the registry (he can mine it, craft it, pick it up), so
                # the linter can say the kit does not contain it and no more.
                if self.names.is_item(text):
                    kit_items = self._kit_item_names(stage)
                    if text not in kit_items:
                        self.note(
                            "R3.item_lost_item_not_in_kit", sid, where,
                            f"the item_lost floor names '{text}' and no kit variant "
                            "hands him one"
                            + (f" (the kits hold: {', '.join(sorted(kit_items))})"
                               if kit_items else " (the stage has no kit inventory)"),
                            "the guard reads 'he did not lose the thing he was given'. "
                            "Either name the item the kit gives, or say in the comment "
                            "how he is meant to acquire it — if he never holds it, both "
                            "counters stay at 0 and the floor disqualifies every rollout, "
                            "including the ones that did the drill.",
                        )
                min_v = guard.get("min", 0)
                if not (isinstance(min_v, int) and not isinstance(min_v, bool) and min_v >= 1):
                    self.fatal(
                        "R3.item_lost_min", sid, where,
                        f"item_lost min is {min_v!r}; it must be at least 1",
                        "a floor of 0 can never disqualify anything, and item_lost has no "
                        "other mode — the runner dies on this too.",
                    )

            if gtype == "stat":
                crits = self.resolve_criteria(sid, guard, where)
                self.check_criteria(sid, where, crits)
                if not crits:
                    self.fatal(
                        "R3.stat_no_criteria", sid, where,
                        "stat guard has no criteria (neither `criteria` nor a resolving "
                        "`criteria_set`)",
                        "name the scoreboard criteria the cap applies to.",
                    )
                # Rule 3 is about the SUBSTANCE, not the id. A guard called
                # no_death that caps something else is not a death guard, and
                # respawn_recovery's `no_further_death` is one. So the check is
                # the criterion and the cap.
                #
                # …and the criterion has to be the ONLY one. A stat guard sums
                # its criteria, so `[deaths, jump] max 0` disqualifies the first
                # time he jumps: that is not a death guard, it is a paralysis
                # guard, and it would have satisfied rule 3 while throwing away
                # every rollout in which he moved.
                if DEATHS_CRITERION in crits and jq_tostring(guard.get("max", "")) == "0":
                    others = sorted(set(crits) - {DEATHS_CRITERION})
                    if others:
                        self.fatal(
                            "R3.death_guard_impure", sid, where,
                            "a max-0 guard sums minecraft.custom:minecraft.deaths with "
                            f"{', '.join(others)} — a stat guard sums its criteria, so "
                            "this trips on the first of ANY of them",
                            "split it: one guard capping deaths at 0, and a separate guard "
                            "with its own honest cap for the rest. As written it "
                            "disqualifies every rollout in which he does the other thing "
                            "once, and it still counts as the stage's death guard.",
                        )
                    else:
                        has_death_guard = True

        if not has_death_guard:
            if NO_DEATH_EXEMPTION in comment:
                exemption = comment.split(NO_DEATH_EXEMPTION, 1)[1].strip()
                if len(exemption) < 12:
                    self.fatal(
                        "R3.no_death_exemption_empty", sid, "comment",
                        f"'{NO_DEATH_EXEMPTION}' is present but states no reason",
                        "the marker is not the exemption — say why a death is admissible "
                        "in this stage.",
                    )
            else:
                self.fatal(
                    "R3.no_death_guard_missing", sid, "guards",
                    "no guard caps minecraft.custom:minecraft.deaths at 0",
                    "add the death guard (conventionally id `no_death`), or state the "
                    f"exemption in the comment with the phrase '{NO_DEATH_EXEMPTION}'.",
                )

    # ------------------------------------------------------------------
    # RULE 4 — the laziest-policy paragraph.
    # ------------------------------------------------------------------

    def rule4_laziest_policy(self, stage: dict) -> None:
        """Why this rule exists, since it looks like box-ticking:

        The marker's PRESENCE proves nothing. An author can write "LAZIEST
        POLICY: none" and pass. But its ABSENCE is a reliable proxy for the
        absence of the thought, because the paragraph cannot be written without
        first asking "what is the stupidest policy that fires this predicate",
        which is drill-design's central test and the question that caught
        `followed` (standing still completed a following drill) and shelter's
        v7 (surviving to dawn at peaceful completed a shelter drill with zero
        blocks placed). Both shipped, both passed their own predicate, both were
        caught only by someone asking that question afterwards. The linter
        cannot ask it. It can refuse to let a stage merge without a place where
        the answer was written down, where a reviewer will see it.
        """
        sid = stage["id"]
        comment = stage.get("comment")
        if not isinstance(comment, str) or not comment.strip():
            self.fatal(
                "R4.comment_missing", sid, "comment",
                "stage has no `comment`",
                "the comment carries the evidence: what this rung tests, what changed and "
                f"why, and the '{LAZIEST_POLICY}' sentence.",
            )
            return
        if LAZIEST_POLICY not in comment:
            self.fatal(
                "R4.laziest_policy_missing", sid, "comment",
                f"comment has no '{LAZIEST_POLICY}' sentence",
                "write down the laziest policy that fires the completion predicate and why "
                "it cannot pass. If it can pass, the geometry needs redesigning, not the "
                "number.",
            )
            return
        stated = comment.split(LAZIEST_POLICY, 1)[1].strip()
        if len(stated) < 20:
            self.fatal(
                "R4.laziest_policy_empty", sid, "comment",
                f"'{LAZIEST_POLICY}' is present but states nothing",
                "name the policy and say why it fails — the marker is not the argument.",
            )

    # ------------------------------------------------------------------
    # RULE 5 — no step lists in NPC mouths.
    # ------------------------------------------------------------------

    def _npc_lines(self, stage: dict) -> list[tuple[str, str]]:
        """Every line a character says: chat_script.lines and companion.lines."""
        out: list[tuple[str, str]] = []
        chat = stage.get("chat_script")
        if isinstance(chat, dict):
            for i, line_set in enumerate(chat.get("lines") or []):
                if isinstance(line_set, list):
                    for j, line in enumerate(line_set):
                        if isinstance(line, str):
                            out.append((f"chat_script.lines[{i}][{j}]", line))
                elif isinstance(line_set, str):
                    out.append((f"chat_script.lines[{i}]", line_set))
        companion = stage.get("companion")
        if isinstance(companion, dict):
            lines = companion.get("lines")
            if isinstance(lines, dict):
                for key, line_set in lines.items():
                    if isinstance(line_set, list):
                        for j, line in enumerate(line_set):
                            if isinstance(line, str):
                                out.append((f"companion.lines.{key}[{j}]", line))
                    elif isinstance(line_set, str):
                        out.append((f"companion.lines.{key}", line_set))
        return out

    def rule5_npc_mouths(self, stage: dict) -> None:
        """drill-design's diegetic rule and harness-not-oracle, mechanised.

        A character names the GOAL, never the order of the steps. A step list in
        an NPC's mouth trains exactly the dependence a harness hint trains — it
        just launders the provenance — and a line naming a tool call teaches the
        call surface through a character, which is worse when the call is one of
        the retired ones the model already half-believes in.

        The word lists are taxonomy's, not this file's, including the split that
        keeps the rule usable: `hard` words can only ever BE a call reference and
        are rejected anywhere; the ordinary-English verbs (`craft`, `follow`,
        `wait`) are rejected only inside call syntax, because "follow me real
        quick?" and "could you craft one and put it down?" are player speech and
        both have shipped.

        Known over-rejection, ruled on in taxonomy's own step_comment: word-
        boundary matching fires on "next to the fence" and "the first one I
        found". That is the direction to err — rewording a line costs seconds,
        an accepted step list poisons a whole authoring wave — so the linter
        does not narrow it here. Narrowing is an edit to taxonomy, with a human
        reading the diff.
        """
        sid = stage["id"]

        # Shape gate before the line walk (W3 social wave, workflow defect 2):
        # run_stages.sh reads .chat_script.at_turn/.from/.lines (:1283-1287), so a
        # list-wrapped chat_script is a jq type error at stage-load under
        # `set -euo pipefail` — the invocation dies BEFORE build_site and every
        # lane in the batch records env_fail. And because _npc_lines walks only
        # dicts, a wrong-shaped script also skips every R5 check silently: the
        # one shape that cannot run is also the one shape this rule never read.
        chat = stage.get("chat_script")
        if chat is not None and not isinstance(chat, dict):
            self.fatal(
                "R5.chat_script_shape", sid, "chat_script",
                f"chat_script is a {type(chat).__name__}, not an object — "
                "run_stages.sh:1283-1287 reads .chat_script.at_turn/.from/.lines, so this "
                "stage kills its whole invocation at stage-load (before build_site), and "
                "the R5 line checks silently never ran on it.",
                "unwrap to the object form {from, at_turn, lines} that every shipped "
                "chat_script stage uses; take the value from the authored file, never "
                "from a transported payload",
            )
        companion = stage.get("companion")
        if isinstance(companion, dict):
            clines = companion.get("lines")
            if clines is not None and not isinstance(clines, dict):
                self.fatal(
                    "R5.companion_lines_shape", sid, "companion.lines",
                    f"companion.lines is a {type(clines).__name__}, not an object of "
                    "named line sets — _npc_lines walks only dicts, so every R5 check "
                    "silently skipped these lines.",
                    "use the {name: [lines...]} form every shipped companion stage uses",
                )

        reserved = self.tax.reserved
        step_words = reserved.get("step_words", [])
        step_patterns = reserved.get("step_patterns", [])
        hard = reserved.get("hard", [])
        soft = reserved.get("call_syntax_only", [])
        markers = reserved.get("call_syntax_markers", [])

        for where, line in self._npc_lines(stage):
            low = line.lower()

            for word in step_words:
                if re.search(r"\b" + re.escape(word.lower()) + r"\b", low):
                    self.fatal(
                        "R5.step_word", sid, where,
                        f"scripted line sequences the work with '{word}': {line!r}",
                        "the character names the goal, not the order — "
                        '"could you make me a wooden pickaxe?", not "craft planks, then...". '
                        "Reword rather than loosen the detector.",
                    )
            for pattern in step_patterns:
                if re.search(pattern, low):
                    self.fatal(
                        "R5.step_enumeration", sid, where,
                        f"scripted line is a numbered list: {line!r}",
                        "an NPC enumerating steps is a harness hint wearing a character's "
                        "voice. State the goal in one sentence.",
                    )
            for word in hard:
                if re.search(r"\b" + re.escape(word.lower()) + r"\b", low):
                    self.fatal(
                        "R5.tool_name", sid, where,
                        f"scripted line names the call '{word}': {line!r}",
                        "characters do not know the tool surface. Say what they want, not "
                        "which call produces it (and never a retired call name).",
                    )
            for word in soft:
                for marker in markers:
                    needle = marker.replace("<verb>", word.lower())
                    if needle in low:
                        self.fatal(
                            "R5.tool_call_syntax", sid, where,
                            f"scripted line writes call syntax ({needle!r}): {line!r}",
                            "the bare English verb is fine; the call syntax is not.",
                        )

    # ------------------------------------------------------------------
    # RULE 6 — a blocked stage may be authored and merged; it may not run.
    # Also the rest of the `requires` contract, which taxonomy owns.
    # ------------------------------------------------------------------

    def rule6_blocked(self, stage: dict) -> None:
        sid = stage["id"]
        requires = stage.get("requires")
        if requires is None:
            return
        if not isinstance(requires, dict):
            self.fatal(
                "R6.requires_shape", sid, "requires",
                "`requires` is not an object",
                'requires is {"tools": [...], "runner": [...], "blocked_by": [...]}.',
            )
            return

        enabled = stage.get("enabled") is not False

        blocked_by = requires.get("blocked_by", [])
        if not isinstance(blocked_by, list):
            self.fatal(
                "R6.blocked_by_shape", sid, "requires.blocked_by",
                "`blocked_by` is not a list",
                'blocked_by is a list of blocker ids, e.g. ["B1"].',
            )
            blocked_by = []
        for blocker in blocked_by:
            spec = self.tax.blockers.get(blocker) if isinstance(blocker, str) else None
            if spec is None:
                self.fatal(
                    "R6.blocker_unknown", sid, "requires.blocked_by",
                    f"blocker {blocker!r} is not in taxonomy.blockers",
                    "name a blocker that exists; blockers are authored, never inferred.",
                )
            elif spec.get("state") == "fixed":
                self.fatal(
                    "R6.blocker_fixed", sid, "requires.blocked_by",
                    f"blocker '{blocker}' is marked fixed in taxonomy — it blocks nothing",
                    "drop it and enable the stage, or name the blocker that actually "
                    "blocks it.",
                )
        if blocked_by and enabled:
            self.fatal(
                "R6.blocked_but_enabled", sid, "enabled",
                f"blocked_by names {', '.join(str(b) for b in blocked_by)} but the stage "
                "is enabled",
                'set "enabled": false. A blocked stage may be authored and merged — it is '
                "the cheapest record of what the tool surface is missing — but it may not "
                "run.",
            )

        tools = requires.get("tools", [])
        if not isinstance(tools, list):
            self.fatal(
                "R6.requires_tools_shape", sid, "requires.tools",
                "`tools` is not a list", "tools is a list of verbs from the tool surface.",
            )
            tools = []
        for tool in tools:
            if tool in self.tax.tool_retired:
                self.fatal(
                    "R6.requires_tool_retired", sid, "requires.tools",
                    f"'{tool}' is a retired call name",
                    f"{self.tax.tool_retired[tool]} Name the call that exists today.",
                )
            elif tool not in self.tax.tool_surface:
                self.fatal(
                    "R6.requires_tool_unknown", sid, "requires.tools",
                    f"'{tool}' is not on the tool surface",
                    "requires.tools names verbs from data/mc/tools_controls1.json, "
                    "mirrored in taxonomy.tools.surface.",
                )

        features = requires.get("runner", [])
        if not isinstance(features, list):
            self.fatal(
                "R6.requires_runner_shape", sid, "requires.runner",
                "`runner` is not a list",
                "runner is a list of runner feature ids from taxonomy.runner_features.",
            )
            features = []
        for feature in features:
            spec = self.tax.runner_features.get(feature) if isinstance(feature, str) else None
            if spec is None:
                self.fatal(
                    "R6.requires_runner_unknown", sid, "requires.runner",
                    f"runner feature {feature!r} is not in taxonomy.runner_features",
                    "name a feature that exists in the taxonomy.",
                )
            elif not spec.get("present", False) and enabled:
                self.fatal(
                    "R6.runner_feature_absent", sid, "requires.runner",
                    f"runner feature '{feature}' is not implemented yet (present:false) "
                    "and this stage is enabled",
                    "author it disabled until the feature lands — a stage written against "
                    "a probe that does not exist fails hours later, as a scaffolding error.",
                )

    # ------------------------------------------------------------------
    # RULE 7 — the world is buildable: the site and the dimension exist and
    # agree, no overworld-only world knob is set outside the overworld, and
    # every scaffold command parses, states an expect, names real things, and
    # does not exceed vanilla's fill limit.
    # ------------------------------------------------------------------

    def rule7_scaffold(self, stage: dict) -> None:
        sid = stage["id"]

        # The site the scaffold is built on top of. build_site() is the
        # authority; a site it does not know dies at rollout time.
        site = (stage.get("world") or {}).get("site")
        if self.sites is None:
            self.note(
                "R7.site_list_unavailable", sid, "world.site",
                "could not read build_site()'s site list out of run_stages.sh — site "
                "names were not checked",
                "point --runner at run_stages.sh, or add a `sites` block to taxonomy.json "
                "and make it the authority.",
            )
        elif isinstance(site, str):
            self._site_name(sid, site)

        self._world_dimension(stage, site)

        # The actors BEFORE the kit: a stage with actors and no kit must still
        # get its summon names and placement checked, so this cannot sit
        # behind the `if kit is None: return` below.
        self._actors(stage, site)

        kit = stage.get("kit")
        if kit is None:
            return
        if not isinstance(kit, dict):
            self.fatal(
                "R7.kit_shape", sid, "kit",
                "`kit` is not an object",
                'kit is {"inventory": [...], "scaffold": [...], "variants": [...]}.',
            )
            return

        variants: list[tuple[str, dict]] = [("kit", kit)]
        raw_variants = kit.get("variants")
        if raw_variants is not None:
            if not isinstance(raw_variants, list):
                self.fatal(
                    "R7.kit_variants_shape", sid, "kit.variants",
                    "`variants` is not a list", "variants is a list of kit objects.",
                )
            else:
                for i, variant in enumerate(raw_variants):
                    if isinstance(variant, dict):
                        variants.append((f"kit.variants[{i}]", variant))
                    else:
                        self.fatal(
                            "R7.kit_variants_shape", sid, f"kit.variants[{i}]",
                            "variant is not an object", "each variant is a kit object.",
                        )

        for prefix, variant in variants:
            for item in variant.get("inventory") or []:
                if not isinstance(item, str) or ":" not in item:
                    self.fatal(
                        "R7.kit_item_shape", sid, f"{prefix}.inventory",
                        f"inventory entry {item!r} is not 'name:count'",
                        'the runner splits on ":" and runs `give <player> minecraft:<name> '
                        "<count>`.",
                    )
                    continue
                name, _, count = item.rpartition(":")
                if not count.isdigit() or int(count) < 1:
                    self.fatal(
                        "R7.kit_item_shape", sid, f"{prefix}.inventory",
                        f"inventory entry {item!r} has no positive integer count",
                        "spell it name:count, e.g. oak_log:4.",
                    )
                if not self.names.is_item(name.split(":", 1)[-1]):
                    self.fatal(
                        "R7.kit_item_unknown", sid, f"{prefix}.inventory",
                        f"'{name}' is not an item in the {self.names.version} dump",
                        "`give` fails on an unknown name and the rollout dies in preflight.",
                    )

            scaffold = variant.get("scaffold")
            if scaffold is None:
                continue
            if not isinstance(scaffold, list):
                self.fatal(
                    "R7.scaffold_shape", sid, f"{prefix}.scaffold",
                    "`scaffold` is not a list",
                    'scaffold is a list of {"cmd": ..., "expect": ...} rows.',
                )
                continue
            for i, row in enumerate(scaffold):
                self._scaffold_row(
                    sid, f"{prefix}.scaffold[{i}]", row, stage.get("world") or {}
                )

        # Post-go rows (taxonomy v11): base-kit only — the runner reads
        # `.kit.scaffold_post_go`, never a variant's — same row validation.
        post_go = kit.get("scaffold_post_go")
        if post_go is not None:
            if not isinstance(post_go, list):
                self.fatal(
                    "R7.scaffold_shape", sid, "kit.scaffold_post_go",
                    "`scaffold_post_go` is not a list",
                    'scaffold_post_go is a list of {"cmd": ..., "expect": ...} rows.',
                )
            else:
                for i, row in enumerate(post_go):
                    self._scaffold_row(
                        sid, f"kit.scaffold_post_go[{i}]", row,
                        stage.get("world") or {},
                    )

    def _actors(self, stage: dict, site: Any) -> None:
        sid = stage["id"]
        for i, actor in enumerate(stage.get("actors") or []):
            if not isinstance(actor, dict):
                continue
            summon = actor.get("summon")
            if isinstance(summon, str) and not self.names.is_entity(summon.split(":", 1)[-1]):
                self.fatal(
                    "R7.actor_summon_unknown", sid, f"actors[{i}].summon",
                    f"'{summon}' is not an entity in the {self.names.version} dump",
                    "the runner runs `summon minecraft:<summon>`; an unknown name dies "
                    "in the scaffold window.",
                )
            elif isinstance(summon, str):
                # summon_actors() issues the same `summon` a scaffold row does,
                # so it hits the same peaceful refusal — and an actor is the
                # likelier place to write one, because actors are what a combat
                # stage declares its adversary with.
                self._summon_in_peaceful(
                    sid, f"actors[{i}].summon", summon, stage.get("world") or {}
                )
            self._actor_on_prepared_ground(stage, i, actor, site)

        self._companion_on_prepared_ground(stage, site)

    def _actor_on_prepared_ground(
        self, stage: dict, index: int, actor: dict, site: Any
    ) -> None:
        """Does the summon land on the platform the site actually built?

        The rule W0 §9.9.4 asks for. An actor placed past the platform edge
        lands on whatever the seed generated, not prepared ground — it can
        fall out of a milestone's y-span (an `entity_absent` completion
        silently reading TRUE at t0) or make a kill-counter completion
        unreachable, recording a scaffolding failure as Emil's, which
        drill-design forbids in as many words.

        The half-widths are not restated here — `load_site_radii` parses them
        out of build_site()'s own platform fills, so a widened site widens the
        rule with it. `arena:cover` is the shape that proves the rule is not
        merely "12": it was deliberately built at ±16 so a 16 m ranged actor
        stands on prepared ground, and `combat_skeleton_cover` passes.

        LIVING MOBS ONLY. `respawn_recovery` drops its `item` pile 30-60 blocks
        out on purpose — walking to it IS the drill, and an item entity does not
        suffocate, drown or fall to its death on natural terrain. The
        living/not-living line comes from the loot dump (`Names.is_mob`), not
        from a list kept here.
        """
        summon = actor.get("summon")
        if not isinstance(summon, str):
            return
        bare = summon.split(":", 1)[-1]
        if not self.names.is_mob(bare) or actor.get("site_anchor"):
            return
        if not isinstance(site, str) or site not in self.site_radii:
            return  # no prepared platform to measure against (mine:*, locate:*)
        half = self.site_radii[site]
        distance = actor.get("distance")
        if not isinstance(distance, list) or not distance:
            return
        values = [d for d in distance if isinstance(d, int) and not isinstance(d, bool)]
        if not values:
            return
        placement = actor.get("placement", "ring")
        # `front` lands at exactly distance[0] along the body's facing
        # (`^ ^1 ^dmin`); `ring` draws a uniform distance in [dmin, dmax] at a
        # random angle, so the reach is dmax. Either way an axis-aligned angle
        # spends the whole distance on one axis.
        reach = values[0] if placement == "front" else max(values)
        if reach <= half:
            return
        self.fatal(
            "R7.actor_off_the_platform", stage["id"], f"actors[{index}].distance",
            f"a {bare} is placed up to {reach} blocks out but site '{site}' prepares "
            f"only ±{half} — it lands on whatever the seed generated",
            "measured on arena_clear_t0 (3 zombies at 14 on a ±12 platform): the mobs "
            "fall off the prepared ground, out of the milestone's y-span, and the "
            f"completion reads true at t0 in about one world in five. Bring it inside "
            f"±{half}, or use a site whose platform reaches (arena:cover is ±16 for "
            "exactly this reason).",
        )

    # The runner's own companion placement band (run_stages.sh:1030-1033 for
    # `place_distance`, :1047-1048 for the euclidean `place` check). Quoted here
    # the way every other runner constant in this file is quoted: a runner change
    # that edits the band has to edit this pair.
    COMPANION_BAND = (10, 12)

    def _companion_place_window(self, half: int) -> tuple[int, int] | None:
        """An integer `place: [dx, dz]` that satisfies BOTH the runner and the site.

        The runner's band is EUCLIDEAN, not axis-aligned (W0_REPORT.md §10.4):
        on `flat_open` (±8), `place: [8, 7]` is 10.63 blocks out (inside
        10..12) with both axes on prepared ground.

        Below ±8 there is genuinely no such point (7·√2 = 9.90 < 10), and the
        diagnostic says that rather than suggesting a fix that cannot exist.
        """
        low, high = self.COMPANION_BAND
        best: tuple[int, int] | None = None
        for dx in range(half, -1, -1):
            for dz in range(half, -1, -1):
                d2 = dx * dx + dz * dz
                if low * low <= d2 <= high * high and (best is None or d2 < best[0] ** 2 + best[1] ** 2):
                    best = (dx, dz)
        return best

    def _companion_on_prepared_ground(self, stage: dict, site: Any) -> None:
        """Same question for the companion, whose band the runner fixes at 10-12.

        The runner refuses a `place_distance` outside 10..12 and its die message
        names `arena:flat`'s ±12 edge — which means a companion on `flat_open`
        (±8) or `farm:plot` (±8) is teleported 2-4 blocks past prepared ground
        with no refusal anywhere, and the tp answers "Teleported" either way.

        The two arms measure different things and both are exact:

          * `place: [dx, dz]` is a WORLD-AXIS offset, so its excursion is
            `max(|dx|, |dz|)`.
          * `place_distance` is a CARET-front tp (`tp <name> ^ ^1 ^<d>`), and the
            join facing is arbitrary — so the landing point is somewhere on a
            circle of that radius and the worst facing spends the whole distance
            on one axis. That is the same worst case the actor ring gets, for the
            same reason.
        """
        companion = stage.get("companion")
        if not isinstance(companion, dict):
            return
        if not isinstance(site, str) or site not in self.site_radii:
            return
        half = self.site_radii[site]
        place = companion.get("place")
        if isinstance(place, list) and len(place) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in place
        ):
            reach = max(abs(place[0]), abs(place[1]))
            where = "companion.place"
            how = f"the companion's world-axis placement reaches {reach} blocks"
        else:
            distance = companion.get("place_distance", self.COMPANION_BAND[0])
            if isinstance(distance, bool) or not isinstance(distance, int):
                return
            reach = distance
            where = "companion.place_distance"
            how = (
                f"the companion is tp'd {reach} blocks along an arbitrary join facing"
                + ("" if "place_distance" in companion
                   else " (the runner's default, run_stages.sh:1024)")
            )
        if reach <= half:
            return
        window = self._companion_place_window(half)
        if window:
            fix = (
                f"the band is EUCLIDEAN, so a world-axis placement can satisfy it and stay "
                f"on the platform: `\"place\": [{window[0]}, {window[1]}]` is "
                f"{(window[0] ** 2 + window[1] ** 2) ** 0.5:.2f} blocks out with both axes "
                f"inside ±{half}. Use that, or a site whose platform reaches "
                f"(arena:flat is ±12)."
            )
        else:
            fix = (
                f"±{half} cannot hold a companion at all: the runner's floor is "
                f"{self.COMPANION_BAND[0]} blocks and the furthest point on this platform "
                f"is its corner at {half * 2 ** 0.5:.2f}. Move the stage to a wider site "
                "(arena:flat is ±12, arena:cover ±16) — there is no `place` value to write."
            )
        self.fatal(
            "R7.actor_off_the_platform", stage["id"], where,
            f"{how}, but site '{site}' prepares only ±{half}",
            "on a narrower site the tp still answers 'Teleported' and the companion then "
            "stands on natural terrain, or inside it. " + fix,
        )

    def _site_name(self, sid: str, site: str) -> None:
        """`world.site`, including the one site family that takes an argument.

        `locate:<structure>` is a FAMILY, not a name: build_site()'s enumeration
        carries the literal token `locate:<structure>` and the runner matches it
        with a `locate:*` case, so an exact-set membership test would reject
        every real one. The argument is checked against the runner's own
        `LOCATE_STRUCTURES` list instead — a typo there is otherwise found by the
        server, hours into a batch, as `There is no structure with type
        "minecraft:desert_pyrmaid"`.
        """
        assert self.sites is not None
        if site in self.sites:
            return
        if site.startswith("locate:") and "locate:<structure>" in self.sites:
            structure = site[len("locate:"):]
            if self.structures is None:
                self.note(
                    "R7.structure_list_unavailable", sid, "world.site",
                    "could not read LOCATE_STRUCTURES out of run_stages.sh — the "
                    f"structure '{structure}' was not checked",
                    "point --runner at run_stages.sh.",
                )
            elif structure not in self.structures:
                self.fatal(
                    "R7.structure_unknown", sid, "world.site",
                    f"'{structure}' is not a structure a locate: site may be pointed at "
                    f"(knows: {', '.join(sorted(self.structures))})",
                    "the list is shorter than what /locate knows on purpose — the site is "
                    "overworld-only and needs a dry join column. Add it to "
                    "LOCATE_STRUCTURES in run_stages.sh only after it has been located "
                    "and stood on.",
                )
            return
        self.fatal(
            "R7.site_unknown", sid, "world.site",
            f"site '{site}' is not one build_site() implements "
            f"(knows: {', '.join(sorted(self.sites))})",
            "use an implemented site, or land the site builder first.",
        )

    def _world_dimension(self, stage: dict, site: Any) -> None:
        """`world.dimension` and the three things it silently breaks.

        Part of rule 7 rather than a rule of its own: rule 7's subject is "can
        this world actually be built", `world.site` already lives here, and
        `world.dimension` is the same question one level up — which world.

        The fourth dimension rule is rule 2's `R2.dawn_outside_overworld`
        (driven off `overworld_only` in taxonomy.milestone_types), and it stays
        there because it is a statement about a MILESTONE. It is the one the
        runner structurally cannot make for itself: `time query day` answers the
        overworld sun no matter which dimension the body is in, so a nether
        `dawn` milestone does not fail, it quietly measures a sun that dimension
        does not have (probe_dimensions.sh).
        """
        sid = stage["id"]
        world = stage.get("world")
        if not isinstance(world, dict):
            return
        dim = world.get("dimension", "overworld")

        if self.dimensions is None:
            self.note(
                "R7.dimension_list_unavailable", sid, "world.dimension",
                "could not read the runner's world.dimension enumeration out of "
                "run_stages.sh — the dimension was not checked",
                "point --runner at run_stages.sh.",
            )
        elif dim not in self.dimensions:
            self.fatal(
                "R7.dimension_unknown", sid, "world.dimension",
                f"world.dimension {dim!r} is not one run_stages.sh can reach "
                f"(knows: {', '.join(sorted(self.dimensions))})",
                "land the dimension in enter_dimension() and a site builder for it "
                "first; a stage authored ahead of both dies in the scaffold window.",
            )

        # A site and a dimension that disagree build a world nobody asked for,
        # and they do it silently: build_site anchors every fill on `execute at
        # <player>`, which follows whatever dimension the body is actually in.
        if isinstance(site, str):
            if site.startswith("locate:") and dim != "overworld":
                # A different reason from the nether:* pairing below, and worth
                # saying out loud: locate:* barely fills anything, so the clash
                # is not the blocks. Its join HEIGHT comes from a surface scan,
                # and neither the nether (bedrock roof over a lava sea) nor the
                # end (void) has a surface to scan. Blocker B7.
                self.fatal(
                    "R7.dimension_site_mismatch", sid, "world.site",
                    f"site '{site}' derives its join height from a surface scan but "
                    f"world.dimension is {dim!r}, which has no surface",
                    "locate: sites are overworld-only until a non-overworld height model "
                    "exists (blocker B7).",
                )
            elif site.startswith("nether:") and dim != "the_nether":
                self.fatal(
                    "R7.dimension_site_mismatch", sid, "world.site",
                    f"site '{site}' builds nether geometry but world.dimension is {dim!r}",
                    'set "dimension": "the_nether", or name a site of the dimension '
                    "this stage runs in.",
                )
            elif not site.startswith("nether:") and dim == "the_nether":
                self.fatal(
                    "R7.dimension_site_mismatch", sid, "world.site",
                    f"world.dimension is 'the_nether' but site '{site}' fills overworld "
                    "geometry (grass, water, fences)",
                    "use a nether:* site — the overworld builders would put grass and "
                    "water into a dimension that has neither.",
                )

        # `time set` is REJECTED in the nether ("There is no default clock in
        # dimension minecraft:the_nether") and `weather` is accepted there and
        # applied to the overworld. Either way the registry would be stating a
        # world knob that never reached this stage's world, which is the same
        # defect rcon_expect exists to catch one layer down. The runner refuses
        # both at load; this is so the author hears it without a server.
        if dim != "overworld":
            for knob in ("time", "weather"):
                if knob in world:
                    self.fatal(
                        "R7.overworld_only_world_knob", sid, f"world.{knob}",
                        f"world.{knob} is set but world.dimension is {dim!r} — "
                        f"{knob} is an overworld property",
                        f"drop world.{knob}; the runner refuses to start this stage "
                        "rather than send a command the dimension ignores.",
                    )

    def _scaffold_row(self, sid: str, where: str, row: Any, world: dict | None = None) -> None:
        world = world if isinstance(world, dict) else {}
        if not isinstance(row, dict):
            self.fatal(
                "R7.scaffold_shape", sid, where,
                "scaffold row is not an object",
                'each row is {"cmd": "...", "expect": "..."}.',
            )
            return

        cmd = row.get("cmd")
        expect = row.get("expect")

        if not isinstance(expect, str) or not expect.strip():
            self.fatal(
                "R7.scaffold_no_expect", sid, where,
                "scaffold row states no `expect` substring",
                "rcon-cli exits 0 even when the game rejects the command — the reply text "
                "is the only truth. A step that silently failed is a stage that lies about "
                "its own setup.",
            )

        if not isinstance(cmd, str) or not cmd.strip():
            self.fatal(
                "R7.scaffold_no_cmd", sid, where,
                "scaffold row has no `cmd`", "state the rcon command.",
            )
            return

        if cmd != cmd.strip() or "\n" in cmd:
            self.fatal(
                "R7.scaffold_cmd_parse", sid, where,
                "command has leading/trailing whitespace or a newline",
                "one command per row, no surrounding whitespace.",
            )
            return
        if cmd.startswith("/"):
            self.fatal(
                "R7.scaffold_cmd_parse", sid, where,
                "command starts with '/'",
                "rcon takes the bare command — the leading slash is sent literally and "
                "the server rejects it.",
            )
            return

        # Placeholders. The runner substitutes exactly one: {player}, spelled
        # in lower case. Anything else of that shape is sent verbatim to the
        # server. NBT braces do not look like this (`{equipment:{...}}` has a
        # colon), so this does not fire on them.
        #
        # The comparison below stays case-SENSITIVE on purpose: {Player} is a
        # different string to the runner's `${cmd//\{player\}/$MC_USERNAME}`
        # and reaches the server as the literal text `{Player}`.
        for placeholder in re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", cmd):
            if placeholder != "player":
                self.fatal(
                    "R7.scaffold_placeholder", sid, where,
                    f"unknown placeholder '{{{placeholder}}}'",
                    "the runner substitutes {player} — that exact spelling — and nothing "
                    "else; any other name or casing reaches the server literally.",
                )

        # Every token of the WHOLE row, selector- and NBT-aware. `parts` below is
        # the same list from the `run` clause onward; the prefix is walked
        # separately because `execute in <dimension>` and `execute if block …`
        # are positions with registries of their own.
        tokens = split_args(cmd)
        # Names the positional checks below have already judged, so the catch-all
        # sweep at the end does not report the same typo twice.
        checked: set[str] = set()

        inner_tokens = tokens
        if tokens[0] == "execute":
            self._execute_chain(sid, where, tokens, checked)
            if "run" in tokens:
                inner_tokens = tokens[tokens.index("run") + 1:]
                if not inner_tokens:
                    self.fatal(
                        "R7.scaffold_cmd_parse", sid, where,
                        "`run` clause is empty", "state the command `run` executes.",
                    )
                    return
            elif any(t in ("if", "unless") for t in tokens):
                # A run-less execute chain that ends in a CONDITION is a vanilla
                # TEST — it answers "Test passed"/"Test failed" and changes
                # nothing. It is also the shape of every world-truth predicate
                # the runner owns (`execute if block …` is block_at, `execute
                # positioned … if entity @a[…,dx,dy,dz]` is in_box), so refusing
                # it refused six probes the runner ships (W0_REPORT.md §10.4).
                # There is no inner command to shape-check; the sweeps below
                # still run over the whole chain.
                self._scaffold_tags(sid, where, tokens, checked, head="execute")
                self._scaffold_names(sid, where, cmd, tokens, "execute", checked)
                self._scaffold_bare_names(sid, where, "execute", cmd, checked)
                self._scaffold_expect(sid, where, "execute", expect)
                return
            else:
                self.fatal(
                    "R7.scaffold_cmd_parse", sid, where,
                    "`execute` with no `run` clause and no `if`/`unless` condition",
                    "an execute chain either ends in `run <command>` or is a TEST that "
                    "ends in a condition (`execute if block <pos> <block>` answers 'Test "
                    "passed'). As written it reaches the server and does nothing.",
                )
                return

        parts = inner_tokens
        head = parts[0]
        if head not in KNOWN_COMMANDS:
            # KNOWN_COMMANDS does two jobs: naming the commands whose ARGUMENT
            # SHAPE this file models, and standing in for the commands that
            # EXIST. Those are different sets — 26.2 ships 92 roots and this
            # file models 31 — and must not be conflated: a real-but-unmodelled
            # command must not be fatal on sight.
            #
            # So: a command the SERVER has is a NOTE — it exists, we simply do
            # not check its arguments. A command the server does not have stays
            # FATAL, because that is a typo or another version's verb, and that
            # is the thing worth refusing. A verb this file has never heard of
            # is at worst unchecked, never refused.
            real = self.names.registries.get("command") or ()
            if head in real:
                self.note(
                    "R7.scaffold_cmd_unchecked", sid, where,
                    f"'{head}' is a real 26.2 command, but its argument shape is not "
                    f"modelled here — the row is passed through unchecked",
                    "if this verb starts carrying drill-relevant arguments (a name, a "
                    "count, a selector that could reach the body), give it a shape "
                    "check in lint_stages.py and move it into KNOWN_COMMANDS.",
                )
                return
            self.fatal(
                "R7.scaffold_cmd_unknown", sid, where,
                f"command '{head}' does not exist on 26.2"
                + ("" if real else " (and data/mc/registries.json carries no `command` "
                                  "list, so this is the linter's own shape list talking "
                                  "— re-run scripts/extract_mc_data.py --reports)"),
                "check the spelling against data/mc/registries.json's `command` list; a "
                "verb from an older version is the usual cause.",
            )
            return

        args = parts[1:]
        if head == "setblock":
            self._check_positional(sid, where, head, args, coords=3, min_names=1,
                                   checked=checked)
        elif head == "fill":
            self._check_fill(sid, where, args, checked)
        elif head == "summon":
            if not args:
                self.fatal(
                    "R7.scaffold_cmd_parse", sid, where,
                    "`summon` names no entity", "summon <entity> [<pos>] [<nbt>].",
                )
            else:
                self._check_name(sid, where, args[0], kind="entity", checked=checked)
                self._summon_in_peaceful(sid, where, args[0], world)
        elif head == "give":
            if len(args) < 2:
                self.fatal(
                    "R7.scaffold_cmd_parse", sid, where,
                    "`give` needs a target and an item", "give <target> <item> [<count>].",
                )
            else:
                self._check_name(sid, where, args[1], kind="item", checked=checked)
        elif head == "item":
            # `item replace entity <targets> <slot> with <item> [<count>]` was
            # the shape that proved the general hole: no positional grammar
            # meant the un-namespaced `grass_path` — the pre-1.17 name, absent
            # from the 26.2 dump — sailed past every check, because the
            # command-wide sweep below only looks at `minecraft:`-prefixed
            # tokens. The item always follows the literal `with`.
            if "with" in args:
                index = args.index("with")
                if index + 1 >= len(args):
                    self.fatal(
                        "R7.scaffold_cmd_parse", sid, where,
                        "`item … with` names no item",
                        "item replace block|entity <target> <slot> with <item> [<count>].",
                    )
                else:
                    self._check_name(sid, where, args[index + 1], kind="item",
                                     checked=checked)
        elif head == "locate":
            # `locate structure|biome|poi <id|#tag>` — a pure read, and the one
            # verb whose argument names a THIRD registry per subcommand. Only
            # `poi` has no dump (point_of_interest_type is not in
            # registries.json), so only `poi` goes unchecked.
            registry = {"structure": "structure", "biome": "biome"}.get(
                args[0] if args else ""
            )
            if registry and len(args) > 1 and not args[1].startswith("#"):
                self._check_registry_id(sid, where, args[1], registry, checked)
        elif head == "damage":
            # `damage <targets> <amount> [<damageType>] …`
            if len(args) > 2 and not args[2].startswith("#"):
                self._check_registry_id(sid, where, args[2], "damage_type", checked)
        elif head == "scoreboard":
            # `scoreboard objectives add <objective> <criterion> [<display>]`.
            # R2.criterion_* validates the criteria a MILESTONE names; an
            # objective written by hand in a scaffold row got no such check, and
            # a well-shaped criterion naming a typo'd item creates the objective,
            # reads 0 forever and never completes the drill — W0_REPORT.md §6.7's
            # own failure mode surviving in the scaffold path. Same rules, same
            # ids, because it is the same defect on the same string.
            if args[:2] == ["objectives", "add"] and len(args) > 3:
                self.check_criteria(sid, where, [args[3]], world_truth_required=False)

        self._scaffold_arguments(sid, where, head, args, world)
        self._scaffold_expect(sid, where, head, expect)

        # A filtered fill that matches NOTHING answers with silence inside
        # `execute` — no text at all (run_stages.sh L846:
        # `… run fill … replace minecraft:lava` says nothing while the same fill
        # without `replace` says "Successfully filled 3 block(s)"). rcon_expect
        # reads an empty reply as a lost answer, retries three times and then
        # dies, so an `expect` of "filled" on a filtered fill turns "there was
        # nothing to replace" into a scaffold abort. Reported, not fatal: the
        # shape is legal and correct when the filter is guaranteed to match
        # (craft_pickaxe_t2 replaces air on a cleared arena), and the runner's
        # own site builder solved it by checking the POSTCONDITION instead.
        if head == "fill" and "replace" in args[6:] and isinstance(expect, str) \
                and "filled" in expect:
            self.note(
                "R7.filtered_fill_silent", sid, where,
                "filtered fill with expect 'filled': a filter that matches nothing "
                "answers with silence, which rcon_expect reads as a lost reply and "
                "aborts the rollout on",
                "either guarantee the filter matches, or check the postcondition the way "
                "build_site()'s mine purge does (purge, purge again, require the second "
                "pass to match nothing).",
            )

        self._scaffold_tags(sid, where, tokens, checked, head=head)
        wide = self._scaffold_registry_argument(sid, where, head, args, checked)
        self._scaffold_names(sid, where, cmd, tokens, head, checked, wide=wide)
        self._scaffold_bare_names(sid, where, head, cmd, checked)

    def _summon_in_peaceful(self, sid: str, where: str, token: str, world: dict) -> None:
        """A monster summoned onto a `world.difficulty: peaceful` stage.

        The server refuses the command outright —
        `commands.summon.failed.peaceful` = "Monsters cannot be summoned in
        Peaceful difficulty", archived in W0_REPORT.md §3 — so the scaffold does
        not build an adversary, it aborts. Nothing else could see it: the row is
        well-formed, the entity exists, and `--dry-scaffold` only asks whether
        the completion reads true at t0, which for a drill with no adversary it
        does not.

        The universe is `load_monsters()`'s, i.e. the game's own Monsters Hunted
        enumeration, and it is a floor. Unavailable ⇒ a note that says so.
        """
        if (world or {}).get("difficulty") != "peaceful":
            return
        bare = token.split("[", 1)[0].split("{", 1)[0].split(":", 1)[-1]
        if not self.names.is_entity(bare):
            return  # R7.scaffold_name_unknown already spoke
        if self.monsters is None:
            self.note(
                "R7.monster_list_unavailable", sid, where,
                f"world.difficulty is peaceful and this row summons '{bare}' — the "
                "monster list could not be read, so it was not checked",
                "the list is the criteria of the adventure/kill_all_mobs advancement; it "
                "needs the bundler jar under server/data/cache/, or a `criteria` block in "
                "data/mc/advancements.json.",
            )
            return
        if bare in self.monsters:
            self.fatal(
                "R7.summon_refused_in_peaceful", sid, where,
                f"a scaffold row summons '{bare}' while world.difficulty is 'peaceful'",
                "the server answers 'Monsters cannot be summoned in Peaceful difficulty' "
                "and the row fails, so the stage builds a world with no adversary in it "
                "and the drill measures nothing. Set world.difficulty to the one the drill "
                "needs — the runner applies it before the scaffold runs — rather than "
                "adding a `difficulty` row, which is R7.scaffold_world_knob.",
            )

    # ------------------------------------------------------------------
    # the execute PREFIX: two positions with registries of their own
    # ------------------------------------------------------------------

    def _execute_chain(
        self, sid: str, where: str, tokens: list[str], checked: set[str]
    ) -> None:
        """`execute in <dimension>` and `execute if|unless block <pos> <block>`.

        `execute in minecraft:the_nether run setblock …` (enter_dimension()'s
        own shape) names a dimension, not a block/item/entity id, so it is
        checked against the three vanilla dimensions here rather than the
        block/item/entity residual sweep (W0_REPORT.md §10.4).

        The universe here is the three VANILLA dimensions, not the runner's
        `world.dimension` enumeration. They are different questions: the runner's
        list says which dimension a stage can be JOINED into (`the_end` is not on
        it, blocker B6, because no `end:*` site builder exists), while `execute
        in` only redirects one command — `locate structure` in the end answers
        fine from an overworld join, and probe_structures.sh archived it doing so.
        """
        for index, token in enumerate(tokens):
            if token == "in" and index + 1 < len(tokens):
                dim = tokens[index + 1].split(":", 1)[-1]
                checked.add(dim)
                if dim not in DIMENSIONS:
                    self.fatal(
                        "R7.scaffold_dimension_unknown", sid, where,
                        f"`execute in {tokens[index + 1]}` names no dimension this "
                        f"generation has (knows: {', '.join(DIMENSIONS)})",
                        "the server refuses the whole command, so the scaffold row fails "
                        "and rcon_expect dies after three retries. Note this is a wider "
                        "list than `world.dimension` accepts: `execute in` only redirects "
                        "one command, while world.dimension needs a site builder and a "
                        "join (blocker B6 for the_end).",
                    )
            elif token in ("if", "unless") and index + 5 < len(tokens) \
                    and tokens[index + 1] == "block":
                self._check_name(sid, where, tokens[index + 5], kind="block",
                                 allow_tag=True, checked=checked)

    # ------------------------------------------------------------------
    # the two command-wide sweeps
    # ------------------------------------------------------------------

    # Where a `#tag` sits -> which tag namespace it belongs to. Keyed on the
    # token that PRECEDES it, which is enough for every position 26.2 puts a tag
    # in that a scaffold can reach.
    TAG_NAMESPACE_BEFORE = {
        "replace": "block",      # fill … replace #minecraft:leaves
        "filtered": "block",     # clone … filtered #minecraft:logs
        "structure": "structure",  # locate structure #minecraft:village
        "biome": "biome",          # locate biome #minecraft:is_nether
        "poi": "point_of_interest_type",
    }

    def _scaffold_tags(self, sid: str, where: str, tokens: list[str],
                       checked: set[str], head: str = "") -> None:
        """Every `#tag` in the row, against the namespace its POSITION implies.

        A `#tag` must be checked against its own registry's namespace, not
        `block_tags` alone — a real entity_type/item/damage_type/enchantment
        tag is not a block tag, and reporting it as one sends the author to
        the wrong registry (§10.4.2).

        A `#` is not always a tag, either. `#box` in `scoreboard players set
        #box sbox 0` — run_stages.sh:2246-2247's own box counter — is a FAKE
        PLAYER, a score holder whose leading `#` is what keeps it out of the
        player namespace. Those positions are recognised and skipped.

        `head` is the verb of the INNER command, not `tokens[0]` — otherwise
        `execute in <dim> run scoreboard players get #box sbox` reads `execute`,
        misses the score-holder arm and refuses a fake player as a tag, and
        `execute … run clear {player} #minecraft:cow_food` misses the item
        namespace and falls back to the weaker any-namespace question.
        """
        head = head or tokens[0]
        for index, token in enumerate(tokens):
            previous = tokens[index - 1] if index else ""
            # -- score holders, which are not tags at all ------------------
            if token.startswith("#") and (previous == "score" or head == "scoreboard"):
                continue
            # -- a tag inside a selector: `type=#minecraft:skeletons` -------
            for tag in re.findall(r"type=!?#(?:minecraft:)?([a-z0-9_/]+)", token):
                if f"#{tag}" not in checked:
                    checked.add(f"#{tag}")
                    self._check_tag(sid, where, tag, "entity_type")
            if not token.startswith("#"):
                continue
            tag = token[1:].split(":", 1)[-1]
            if not re.fullmatch(r"[a-z0-9_/]+", tag) or f"#{tag}" in checked:
                continue
            checked.add(f"#{tag}")
            namespace = self.TAG_NAMESPACE_BEFORE.get(previous)
            if namespace is None and head == "clear":
                # `clear <targets> [<item_predicate>]` — the argument parser is
                # minecraft:item_predicate, which takes #tags. It is also the
                # only reachable repro for the 148 refused item tags, which is
                # why the verb and this arm landed in the same wave.
                namespace = "item"
            if namespace is None:
                self._check_tag_anywhere(sid, where, tag)
            else:
                self._check_tag(sid, where, tag, namespace)

    def _check_tag(self, sid: str, where: str, tag: str, registry: str) -> None:
        space = self.names.tag_namespace(registry)
        if not space:
            self.note(
                "R7.scaffold_tag_unchecked", sid, where,
                f"'#{tag}' should be a {registry} tag and data/mc/ carries no {registry} "
                "tag dump, so it was not checked",
                "add the namespace to scripts/extract_mc_data.py's tags.json rather than "
                "trusting the author — 'unknown to me' is not 'does not exist'.",
            )
            return
        if tag not in space:
            self.fatal(
                "R7.scaffold_tag_unknown", sid, where,
                f"'#{tag}' is not a {registry} tag in the {self.names.version} dump "
                f"({len(space)} tags)",
                "a tag the server does not have matches nothing, so the row either fails "
                "outright or succeeds against an empty set. Check the spelling against "
                "data/mc/tags.json.",
            )

    def _check_tag_anywhere(self, sid: str, where: str, tag: str) -> None:
        """A `#tag` in a slot with no positional grammar: does it exist AT ALL?

        Weaker than `_check_tag` on purpose. Refusing a real tag for sitting in
        a position nobody has written a grammar for is the failure mode this
        whole wave exists to stop; reporting one that exists in NO namespace is
        still a typo caught.
        """
        if not self.names.has_every_tag_namespace():
            self.note(
                "R7.scaffold_tag_unchecked", sid, where,
                f"'#{tag}' sits in a position with no tag grammar and data/mc/tags.json "
                "was not read, so only block tags are known — it was not checked",
                "run scripts/extract_mc_data.py to regenerate data/mc/tags.json.",
            )
            return
        if self.names.any_tag_namespace(tag) is None:
            self.fatal(
                "R7.scaffold_tag_unknown", sid, where,
                f"'#{tag}' is not a tag in any of the {len(self.names.tags)} namespaces "
                f"the {self.names.version} dump carries",
                "a tag the server does not have matches nothing. Check the spelling "
                "against data/mc/tags.json.",
            )

    # A selector option whose value is an advancement id. The only working
    # advancement READ on this generation — `advancement query` does not exist —
    # so it is the one an author reaches for, and `story/mine_stone` is in no
    # registry, which made it fatal under the residual sweep.
    RE_SELECTOR_ADVANCEMENT = re.compile(
        r"advancements=\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
    )
    RE_ADVANCEMENT_ID = re.compile(r"(?:minecraft:)?([a-z_]+(?:/[a-z_0-9]+)+)")

    def _scaffold_names(self, sid: str, where: str, cmd: str, tokens: list[str],
                        head: str, checked: set[str], wide: bool = False) -> None:
        """Every namespaced name anywhere in the row, asked the right question.

        Two questions, not one, and which one a token gets is decided by WHERE
        it sits (W0_REPORT.md §10.4.1's stated fix — "resolve a token against the
        registry its POSITION implies rather than against one union of three"):

          * inside NBT, a component payload or a quoted string — the widest
            question the dump can answer, `is_registered`. The payload's own key
            names the registry (`{VillagerData:{profession:"minecraft:farmer"}}`
            is villager_profession, `{potion:"minecraft:swiftness"}` is potion)
            and no enumeration of NBT keys will ever be complete. Asking the
            block/item/entity union there refused every villager profession and
            every potion on correct rows.
          * outside one — `is_any`, unless the verb is a WIDE one whose
            arguments span registries by design.

        Positions with a grammar have already been judged by the time this runs
        and sit in `checked`, so this is the net under them and never the first
        answer.
        """
        # Advancement ids inside a selector, checked against the advancement
        # universe before the residual sweep can mistake them for resource ids.
        for match in self.RE_SELECTOR_ADVANCEMENT.finditer(cmd):
            for path in self.RE_ADVANCEMENT_ID.findall(match.group(1)):
                checked.add(path)
                if self.advancements is None:
                    self.note(
                        "R7.scaffold_advancement_unchecked", sid, where,
                        f"could not read the advancement list — '{path}' was not checked",
                        "run scripts/extract_mc_data.py to regenerate "
                        "data/mc/advancements.json.",
                    )
                elif path not in self.advancements:
                    self.fatal(
                        "R7.scaffold_advancement_unknown", sid, where,
                        f"'{path}' is not a vanilla advancement on {self.names.version}",
                        "an unknown id does not error — `execute if entity @a[advancements="
                        "{…}]` answers 'Test failed' exactly as an unearned one does, so "
                        "this is a probe that reads false forever and nothing says why.",
                    )

        spans = payload_spans(cmd)
        for match in re.finditer(r"(?<![#\w])minecraft:([a-z0-9_./]+)", cmd):
            token = match.group(1)
            if token in checked:
                continue
            inside = any(start < match.start() < end for start, end in spans)
            if inside or wide:
                known = self.names.is_registered(token)
            else:
                known = self.names.is_any(token)
            if known:
                continue
            self.fatal(
                "R7.scaffold_name_unknown", sid, where,
                f"'minecraft:{token}' is not in the {self.names.version} dump"
                + (
                    f" (checked against every one of the {len(self.names.registries)} "
                    "registries it carries)" if inside or wide else
                    " (checked as a block, item or entity — the position it sits in)"
                ),
                "name something this server generation has — an unknown name is a "
                "scaffold step that fails and a world the stage lied about.",
            )

    def _check_registry_id(self, sid: str, where: str, token: str, registry: str,
                           checked: set[str]) -> None:
        """One argument against ONE named registry, for the positional checks."""
        bare = token.split("{", 1)[0].split("[", 1)[0]
        bare = bare.split(":", 1)[-1] if bare.startswith("minecraft:") else bare
        if not bare or not re.fullmatch(r"[a-z0-9_.]+", bare):
            return
        checked.add(bare)
        ids = self.names.registry(registry)
        if not ids:
            self.note(
                "R7.scaffold_id_unchecked", sid, where,
                f"'{bare}' should be a {registry} id and registries.json carries no "
                f"{registry} registry, so it was not checked",
                "add the registry to scripts/extract_mc_data.py rather than trusting the "
                "author.",
            )
            return
        if bare not in ids:
            self.fatal(
                "R7.scaffold_id_unknown", sid, where,
                f"'{bare}' is not in the {self.names.version} {registry} registry "
                f"({len(ids)} ids)",
                "the server refuses the command outright, so the scaffold row fails and "
                "rcon_expect dies after three retries.",
            )

    # A verb whose arguments span several registries: the residual sweep asks
    # `is_registered` rather than `is_any` for these.
    WIDE_ID_COMMANDS = frozenset({"particle", "playsound", "effect", "place"})

    def _scaffold_registry_argument(
        self, sid: str, where: str, head: str, args: list[str], checked: set[str]
    ) -> bool:
        """Check the one argument whose registry `registries.json` carries.

        `registries.json` carries particle_type, sound_event, mob_effect and
        structure, so these four verbs get a real check everywhere the
        argument's registry is known, instead of an `R7.scaffold_id_unchecked`
        note.

        Returns True when the verb still needs the WIDE residual sweep (its
        other arguments may name any registry), so the caller does not refuse
        `particle minecraft:block minecraft:stone`.
        """
        if head not in self.WIDE_ID_COMMANDS:
            return False

        def check(token: str, registry: str, label: str) -> None:
            bare = token.split("{", 1)[0].split("[", 1)[0]
            bare = bare.split(":", 1)[-1] if bare.startswith("minecraft:") else bare
            # Only judge a token that is SHAPED like a resource id. The
            # positional index is computed off a whitespace split, and a
            # selector carrying NBT with a space in it (`@e[nbt={Name:"a b"}]`)
            # slides every index after it — refusing whatever landed in the slot
            # would be a false positive on a correct command, which is the one
            # failure mode this whole wave exists to stop.
            if not bare or not re.fullmatch(r"[a-z0-9_.]+", bare):
                return
            checked.add(bare)
            if bare not in self.names.registry(registry):
                self.fatal(
                    "R7.scaffold_id_unknown", sid, where,
                    f"'{bare}' is not a {label} in the {self.names.version} "
                    f"{registry} registry ({len(self.names.registry(registry))} ids)",
                    f"name a {label} this server generation has — the server refuses "
                    "the command outright, so the scaffold row fails and rcon_expect "
                    "dies after three retries.",
                )

        if head in SCAFFOLD_ID_ARGUMENTS and args:
            registry, index, label = SCAFFOLD_ID_ARGUMENTS[head]
            if len(args) > index:
                check(args[index], registry, label)
        elif head == "effect":
            # effect give <targets> <effect> [...] | effect clear <targets> [<effect>]
            if args and args[0] in ("give", "clear") and len(args) > 2:
                check(args[2], "mob_effect", "status effect")
        elif head == "place":
            kind = args[0] if args else ""
            if kind == "structure" and len(args) > 1:
                check(args[1], "structure", "structure")
            elif kind in UNCHECKED_PLACE_KINDS:
                # Mark it judged so the residual sweep does not refuse it: the
                # id belongs to a registry data/mc/ has no dump for, and
                # "unknown to me" is not "does not exist" — it stays open
                # deliberately, as a note.
                if len(args) > 1:
                    checked.add(args[1].split(":", 1)[-1])
                self.note(
                    "R7.scaffold_id_unchecked", sid, where,
                    f"`place {kind}` names an id from a registry data/mc/ does not "
                    "carry (configured_feature / template_pool / structure template), "
                    "so it was not checked",
                    "`place structure`, `particle`, `playsound` and `effect` ARE "
                    "checked now. If this verb becomes common, add its registry to "
                    "scripts/extract_mc_data.py rather than trusting the author.",
                )
        return True

    # ------------------------------------------------------------------
    # scaffold arguments: the handicaps and the contradictions
    # ------------------------------------------------------------------

    def _selector_hits_players(self, token: str) -> bool:
        """Could this target argument select Emil (or the companion)?

        Conservative on purpose: anything that is not obviously narrowed away
        from players counts as hitting them, because the cost of a false
        negative is a scaffold that kills the body before the go signal.

        FOUR ways to be narrowed away:

          * a positive `type=` that is not `player`;
          * `type=!player`;
          * a positive `tag=`. Nothing in this pipeline tags a PLAYER — the
            runner never issues `tag` on one, `tag @e[…]` is how a scaffold
            marks the props it summoned, and vanilla refuses `data merge entity`
            on a player — so `@e[tag=drill_prop,distance=..24]` cannot match the
            body. Tagging props at `summon` time and killing them by tag is how
            a scaffold tears down what it built.
          * a positive `type=#tag` whose MEMBERS contain no player:
            `kill @e[type=#minecraft:skeletons]` provably cannot hit the body,
            because the tag is [skeleton, stray, wither_skeleton,
            skeleton_horse, bogged, parched] (W0_REPORT.md §10.4.2). An
            UNKNOWN tag falls through to the conservative answer below only
            when it narrows nothing else, because `_scaffold_tags` has already
            reported the tag itself and a second finding on the same typo
            points the author at the wrong thing.

        The whole token is now one argument even when it carries whitespace —
        see `split_args`, which is what stopped `@e[distance=..24, tag=…]` from
        being cut in half before this function ever saw it.

        A LITERAL NAME IS STILL REFUSED, and deliberately so — see
        `_scaffold_arguments`' kill arm for the measurement.
        """
        if not token.startswith("@"):
            return True  # a literal player name, or {player}
        kind = token[1:2]
        if kind in ("a", "p", "r", "s"):
            return True
        if kind not in ("e", "n"):
            return True
        tagged = re.search(r"type=(?!!)#(?:minecraft:)?([a-z0-9_/]+)", token)
        if tagged:
            members = self.names.tag_expands_to("entity_type", tagged.group(1))
            if members is not None:
                return "player" in members
            return False  # the tag is unknown; _scaffold_tags owns that finding
        positive = re.search(r"type=(?!!)([a-z_:]+)", token)
        if positive:
            return positive.group(1).split(":")[-1] == "player"
        if re.search(r"[\[,]\s*tag=(?!!)[A-Za-z0-9_.+-]+", token):
            return False
        return "type=!player" not in token and "type=!minecraft:player" not in token

    def _scaffold_arguments(
        self, sid: str, where: str, head: str, args: list[str], world: dict
    ) -> None:
        """The verbs KNOWN_COMMANDS accepted with no argument check at all.

        Every one of these can silently change what the drill measures, and two
        of them sat one line away from a rule that exists for exactly that:
        `R7.overworld_only_world_knob` refuses `world.weather` outside the
        overworld, and the identical `weather clear` written as a SCAFFOLD ROW
        on the same nether stage lint clean. The world is regenerated per
        rollout, so a scaffold handicap applies to every rollout of the batch
        and appears nowhere in the registry's own `world` block.
        """
        if head == "gamerule":
            rule = args[0] if args else "?"
            known = self.names.registry("game_rule")
            if known and rule not in known:
                # Additive, not instead of: an unknown NAME and a rule a scaffold
                # may not set are two different statements, and this one is the
                # likelier slip — gamerule names are snake_case on this
                # generation (camelCase `sendCommandFeedback` is a syntax
                # error, `send_command_feedback` answers).
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"'{rule}' is not a game rule in the {self.names.version} dump "
                    f"({len(known)} rules)",
                    "check the spelling against data/mc/registries.json; the names are "
                    "snake_case on 26.2.",
                )
            if rule in GAMERULES_WITH_NO_GAMEPLAY_EFFECT:
                # run_stages.sh:2308-2309 issues two of these three as its OWN
                # first commands, so a blanket refusal would make the runner's
                # own opening rows unauthorable while `gamerule` has no home in
                # the registry's `world` block — no other channel exists.
                # They change who hears the console, not the world (W0_REPORT.md
                # §10.4).
                return
            else:
                self.fatal(
                    "R7.scaffold_gamerule", sid, where,
                    f"a scaffold row sets the game rule '{rule}'",
                    "the registry's `world` block is where a stage states the rules it "
                    "runs under. A gamerule here is invisible to it, survives into every "
                    "rollout of the batch, and can hand the trajectory the thing the drill "
                    "was measuring — `keep_inventory true` under a recovery stage is the "
                    "sharp case. The three rules with no gameplay effect at all "
                    f"({', '.join(sorted(GAMERULES_WITH_NO_GAMEPLAY_EFFECT))}) are the "
                    "only ones a scaffold may set, and the runner already sets two.",
                )
            return

        if head == "tick":
            sub = args[0] if args else ""
            if sub not in TICK_SUBCOMMANDS_A_SCAFFOLD_MAY_RUN:
                self.fatal(
                    "R7.scaffold_tick_rate", sid, where,
                    f"a scaffold row runs `tick {sub or '?'}`, which moves the server clock",
                    "only `tick query` — a pure read — may be a scaffold row. The clock is "
                    "STAGE_TICK_BOOST's, and the boost carries a family allowlist, a x20 "
                    "ceiling and a probe stamp (run_stages.sh:464-483) that a scaffold row "
                    "routes straight around: the batch would then be timed against a world "
                    "running at a speed nothing recorded.",
                )
            return

        if head == "damage":
            raw = args[1] if len(args) > 1 else ""
            amount = int(float(raw)) if re.fullmatch(r"\d+(?:\.\d+)?", raw) else None
            target = args[0] if args else ""
            if amount is None:
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`damage {' '.join(args[:2])}` states no integer amount",
                    "damage <targets> <amount> [<damageType>].",
                )
            elif amount >= PLAYER_MAX_HEALTH and self._selector_hits_players(target):
                self.fatal(
                    "R7.scaffold_kills_the_body", sid, where,
                    f"`damage {target} {amount}` is at or past a player's full "
                    f"{PLAYER_MAX_HEALTH}-point health bar",
                    "the body is already joined and held when the scaffold runs, so this "
                    "kills him before the go signal and the rollout opens on a death he "
                    "did not cause. A hazard is the point of this verb — portal_cast_t0's "
                    "lava is the same direction — but a hazard leaves him alive to answer "
                    "it. Take the amount under the health bar, or put the damage on a mob.",
                )
            return

        if head == "gamemode":
            mode = args[0] if args else ""
            if mode not in GAMEMODES:
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`gamemode {mode or ''}` names no game mode",
                    "survival | creative | adventure | spectator.",
                )
            elif mode not in GAMEMODES_A_SCAFFOLD_MAY_SET:
                self.fatal(
                    "R7.scaffold_gamemode", sid, where,
                    f"a scaffold row puts the body in '{mode}' mode",
                    "`survival` is the mode every drill already assumes, so asserting it "
                    "is a premise. The other three are a difficulty knob the registry does "
                    "not state and the trajectory cannot see: `creative` hands him every "
                    "item and flight (it pays any acquisition completion outright), "
                    "`spectator` makes him non-solid and invulnerable, and `adventure` "
                    "silently removes his ability to break blocks.",
                )
            return

        if head == "advancement":
            action = args[0] if args else ""
            targets = args[1] if len(args) > 1 else ""
            if action not in ("grant", "revoke"):
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`advancement {action or ''}` is not grant or revoke",
                    "advancement (grant|revoke) <targets> "
                    "(everything|only|from|through|until) [<advancement>].",
                )
            elif action == "grant" and self._selector_hits_players(targets):
                self.fatal(
                    "R7.scaffold_advancement_granted", sid, where,
                    "a scaffold row GRANTS the body advancement state before the go signal",
                    "`revoke` is the useful direction and it is accepted — clearing "
                    "inherited state is the only scaffold-side answer to an `advancement` "
                    "completion that could otherwise read true at t0. Granting is the "
                    "opposite: it is the scaffold paying part of the drill, and no layer "
                    "of the gate can see it afterwards, because `advancement query` does "
                    "not exist and an unearned id and an ungranted one both answer 'Test "
                    "failed'.",
                )
            return

        if head == "difficulty":
            stated = args[0].lower() if args else ""
            declared = world.get("difficulty")
            if stated not in DIFFICULTIES:
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`difficulty {args[0] if args else ''}` names no difficulty",
                    "peaceful | easy | normal | hard.",
                )
            self.fatal(
                "R7.scaffold_world_knob", sid, where,
                f"a scaffold row sets difficulty to '{stated}' while the registry says "
                f"world.difficulty is {declared!r}",
                "the runner sets the difficulty from world.difficulty before the scaffold "
                "runs, so this row either restates it or silently overrides it — and a "
                "combat stage quietly moved to peaceful is a drill that measures nothing. "
                "Change world.difficulty instead.",
            )
            return

        if head in ("time", "weather"):
            dim = world.get("dimension", "overworld")
            declared = world.get(head)
            if head == "weather" and args and args[0].lower() not in WEATHERS:
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`weather {args[0]}` names no weather", "clear | rain | thunder.",
                )
            if head == "time" and (not args or args[0] not in ("set", "add", "query")):
                self.fatal(
                    "R7.scaffold_arg_shape", sid, where,
                    f"`time {' '.join(args)}` is not a time command",
                    "time set|add|query <value>.",
                )
            # `time query` SETS NOTHING. It was refused as a world knob for
            # stating a value it does not state — and it is the exact read the
            # runner's own dawn probe uses (`time query day`), so the rule was
            # refusing the one form of the verb that cannot contradict the
            # `world` block. The knob rules below apply to `set` and `add`.
            if head == "time" and args and args[0] == "query":
                return
            if dim != "overworld":
                self.fatal(
                    "R7.overworld_only_world_knob", sid, where,
                    f"a scaffold row runs `{head}` but world.dimension is {dim!r} — "
                    f"{head} is an overworld property",
                    f"the runner refuses world.{head} outside the overworld for this "
                    "reason and a scaffold row is the same command by another door: "
                    "`time set` is rejected in the nether outright, and `weather` is "
                    "ACCEPTED there and applied to the overworld sky this stage cannot "
                    "see.",
                )
            else:
                self.fatal(
                    "R7.scaffold_world_knob", sid, where,
                    f"a scaffold row sets `{head}` while the registry says world.{head} "
                    f"is {declared!r}",
                    f"the runner sets {head} from the world block before the scaffold "
                    "runs; a second setting here is either a restatement or a silent "
                    f"override. State it once, in world.{head}.",
                )
            return

        if head == "kill":
            target = args[0] if args else "@e"
            if self._selector_hits_players(target):
                literal = not target.startswith("@")
                self.fatal(
                    "R7.scaffold_kills_the_body", sid, where,
                    f"`kill {target}` can match a player",
                    (
                        # Measured against the 26.2 jar, not assumed: a target
                        # argument that does not start with `@` goes through
                        # EntitySelectorParser.parseNameOrUUID, which yields a
                        # UUID or a PLAYER NAME (`playerName`, error key
                        # `argument.entity.invalid` = "Invalid name or UUID").
                        # There is no by-CustomName form, so `kill Bruiser` does
                        # not name a mob at all — it names a player, and the
                        # only players on a stage server are the body and the
                        # companion bot.
                        "a bare name in a target argument is a PLAYER name or a UUID on "
                        "this generation — there is no kill-by-CustomName form, so this "
                        "either hits the body (which is joined and held when the scaffold "
                        "runs, so the rollout would open on a death he did not cause) or "
                        "the companion bot. Tag what the scaffold summoned "
                        "(`summon … {Tags:[\"drill_prop\"]}`) and tear it down with "
                        "`kill @e[tag=drill_prop,distance=..24]`, which this rule accepts."
                        if literal else
                        "the body is already joined and held when the scaffold runs (that "
                        "is how JOIN_X/Y/Z gets a settled Pos), so this kills Emil before "
                        "the go signal and the rollout opens on a death he did not cause. "
                        "Narrow the selector: a positive `type=`, a `type=!player`, or a "
                        "positive `tag=` (nothing in this pipeline tags a player) all "
                        "pass — e.g. `kill @e[tag=drill_prop,distance=..24]`."
                    ),
                )
            return

        if head == "effect":
            targets = args[1] if len(args) > 1 else ""
            if args and args[0] in ("give", "clear") and self._selector_hits_players(targets):
                self.fatal(
                    "R7.scaffold_effect_on_the_body", sid, where,
                    f"`effect {' '.join(args[:2])}` applies to a selector that can match "
                    "a player",
                    "a status effect on the body is a difficulty knob the registry does "
                    "not state and the trajectory cannot see — fire resistance makes a "
                    "lava drill measure nothing, and weakness bakes a handicap into the "
                    "weights. Put it on the mobs, or change the geometry.",
                )
            return

        if head in ("spawnpoint", "setworldspawn"):
            self.note(
                "R7.scaffold_spawn_knob", sid, where,
                f"a scaffold row runs `{head}`, and the runner owns the join point",
                "the site builder teleports the body and every join-anchored probe is "
                "measured from where it lands, so moving spawn changes where a DEATH "
                "returns him without changing anything the registry states. Say why in "
                "the comment if it is deliberate.",
            )

    def _scaffold_expect(self, sid: str, where: str, head: str, expect: Any) -> None:
        """Can this verb ever say the thing the row is waiting for?

        rcon_expect matches a substring of the reply and retries three times
        before dying, so an `expect` no verb could produce is a scaffold abort
        that reads like a lost connection. Only verbs with a rigid reply grammar
        are in EXPECT_REPLIES; a head that is not there is skipped rather than
        guessed at, which is the difference between a check and a nuisance.
        """
        if not isinstance(expect, str) or not expect.strip():
            return  # R7.scaffold_no_expect already spoke
        replies = EXPECT_REPLIES.get(head)
        if not replies:
            return
        needle = expect.strip().lower()
        if any(needle in reply or reply in needle for reply in replies):
            return
        self.fatal(
            "R7.scaffold_expect_impossible", sid, where,
            f"`{head}` cannot answer {expect!r} (it says: "
            + "; ".join(replies) + ")",
            "rcon-cli exits 0 whatever the game says, so `expect` is the only truth — and "
            "an expect the verb can never produce is not a stricter check, it is three "
            "rcon retries and a dead rollout. Copy the fragment from the verb's own "
            "reply.",
        )

    # Command words that are grammar, not names. Only consulted by the bare-name
    # sweep below, and only for tokens that look like resource ids.
    SCAFFOLD_KEYWORDS = frozenset(
        {"replace", "keep", "destroy", "hollow", "outline", "filtered", "masked",
         "force", "move", "normal", "with", "from", "entity", "block", "storage",
         "give", "clear", "set", "add", "query", "modify", "merge", "get",
         "remove", "insert", "append", "prepend", "structure", "feature",
         "jigsaw", "template", "objectives", "players", "true", "false"}
    )
    RE_BARE_NAME = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")

    def _scaffold_bare_names(self, sid: str, where: str, head: str, cmd: str,
                             checked: set[str]) -> None:
        """Un-namespaced resource ids in verbs with no positional grammar.

        The command-wide sweep in _scaffold_row only validates tokens spelled
        `minecraft:x`, so a bare dead name in a slot nothing checks
        (`item replace entity {player} armor.head with grass_path`) reaches the
        server and fails there. The `item` grammar above catches that exact
        case; this is the net under the ones nobody has written a grammar for.

        NOTE, not fatal, and deliberately narrow: it only looks at bare
        underscore_separated tokens outside NBT and selector brackets, and it
        skips `scoreboard` entirely because objective names look exactly like
        resource ids and are author-chosen. It cannot tell an un-namespaced item
        from a word — what it can tell you is that a token SHAPED like a 26.2
        name is not one.

        The membership test is EVERY registry, not blocks/items/entities. That
        is the second half of the §1 promotion: while the dump carried three
        registries, `effect give @e fire_resistance 30` — a real mob effect
        written bare, exactly as the game accepts it — was reported as a name
        that "is not one". Same wrong polarity as the elytra bug, one severity
        down.
        """
        # `scoreboard` objective names and `tag` names are AUTHOR-CHOSEN
        # identifiers that look exactly like resource ids (`drill_prop`,
        # `sm_0_0`), so the note is pure noise on both.
        if head in ("scoreboard", "tag"):
            return
        stripped = re.sub(r"\{[^{}]*\}|\[[^\[\]]*\]|\"[^\"]*\"", " ", cmd)
        for token in stripped.split()[1:]:
            if ":" in token or "." in token or token in checked:
                continue
            if token in self.SCAFFOLD_KEYWORDS or not self.RE_BARE_NAME.match(token):
                continue
            if self.names.is_registered(token) or token in self.stats.custom:
                continue
            self.note(
                "R7.scaffold_bare_name_suspect", sid, where,
                f"'{token}' is shaped like a {self.names.version} block/item/entity name "
                "and is not one",
                "if it is meant to be a name, spell it `minecraft:<name>` so the linter "
                "checks it and use one this generation has (`grass_path` became "
                "`dirt_path` in 1.17); if it is genuinely a keyword this verb takes, add "
                "it to SCAFFOLD_KEYWORDS in lint_stages.py.",
            )

    def _check_positional(
        self, sid: str, where: str, head: str, args: list[str], coords: int,
        min_names: int, checked: set[str] | None = None
    ) -> None:
        if len(args) < coords + min_names:
            self.fatal(
                "R7.scaffold_cmd_parse", sid, where,
                f"`{head}` needs {coords} coordinates and a block name, got "
                f"{len(args)} argument(s)",
                f"{head} <x> <y> <z> <block>.",
            )
            return
        for arg in args[:coords]:
            if not COORD_RE.match(arg):
                self.fatal(
                    "R7.scaffold_coord", sid, where,
                    f"'{arg}' is not a coordinate",
                    "coordinates are absolute (12), tilde-relative (~ / ~-3) or caret-local "
                    "(^ / ^5).",
                )
        self._check_name(sid, where, args[coords], kind="block", checked=checked)

    def _check_fill(
        self, sid: str, where: str, args: list[str], checked: set[str] | None = None
    ) -> None:
        if len(args) < 7:
            self.fatal(
                "R7.scaffold_cmd_parse", sid, where,
                f"`fill` needs 6 coordinates and a block, got {len(args)} argument(s)",
                "fill <x1> <y1> <z1> <x2> <y2> <z2> <block> [replace|keep|destroy|"
                "hollow|outline [<filter>]].",
            )
            return
        parsed: list[tuple[str, float] | None] = []
        for arg in args[:6]:
            match = COORD_RE.match(arg)
            if not match:
                self.fatal(
                    "R7.scaffold_coord", sid, where,
                    f"'{arg}' is not a coordinate",
                    "coordinates are absolute, tilde-relative or caret-local.",
                )
                parsed.append(None)
                continue
            frame = match.group(1) or ""
            raw = match.group(2) if match.group(1) else match.group(3)
            parsed.append((frame, float(raw) if raw else 0.0))

        self._check_name(sid, where, args[6], kind="block", checked=checked)
        if len(args) >= 9 and args[7] == "replace":
            self._check_name(sid, where, args[8], kind="block", allow_tag=True,
                             checked=checked)

        # Volume. Per axis, the delta is defined only when both ends sit in the
        # same frame (both ~, both ^, or both absolute) — a per-AXIS test, so
        # the ordinary `fill ~-3 64 ~-3 ~3 70 ~3` (tilde x/z, absolute y) still
        # computes exactly.
        #
        # A mixed-frame axis is FATAL rather than a note: it has no fixed size
        # at all (its span is `199 - body.x`, so the fill is a different shape
        # every rollout and can be over the limit on some and not others),
        # which is both unshowable-under-32768 and a world the registry did
        # not describe.
        volume = 1
        for axis in range(3):
            low, high = parsed[axis], parsed[axis + 3]
            if low is None or high is None:
                return
            if low[0] != high[0]:
                self.fatal(
                    "R7.fill_mixed_frame", sid, where,
                    f"axis {'xyz'[axis]} mixes coordinate frames "
                    f"({args[axis]!r} and {args[axis + 3]!r}), so the fill has no fixed "
                    "size and its volume cannot be checked against vanilla's "
                    f"{FILL_LIMIT} limit",
                    "state both ends of an axis in the same frame — both tilde-relative "
                    "for a body-anchored box, both absolute for a fixed one. As written "
                    "the span depends on where the body happens to stand, so the world "
                    "this stage builds is a different shape every rollout.",
                )
                return
            volume *= int(abs(high[1] - low[1])) + 1
        if volume > FILL_LIMIT:
            self.fatal(
                "R7.fill_over_limit", sid, where,
                f"fill covers {volume} blocks, past vanilla's {FILL_LIMIT} limit",
                "the server refuses the fill and rcon_expect never sees its substring — "
                "split it into slabs, the way build_site()'s mine purge does.",
            )

    # -- names ------------------------------------------------------------

    def _check_name(
        self, sid: str, where: str, token: str, kind: str, allow_tag: bool = False,
        checked: set[str] | None = None,
    ) -> None:
        """Validate one block/entity/item argument against the 26.2 dump.

        `checked` collects the bare names judged here so the command-wide sweep
        in _scaffold_row does not report the same typo a second time.
        """
        if token.startswith("#"):
            if not allow_tag:
                self.fatal(
                    "R7.scaffold_cmd_parse", sid, where,
                    f"'{token}' is a tag, and this argument takes a concrete {kind}",
                    "tags are legal only as a fill filter or a block predicate, never as "
                    "the block to place.",
                )
                return
            bare = token[1:].split(":", 1)[-1]
            if checked is not None:
                checked.add(f"#{bare}")
            self._check_tag(sid, where, bare, "block")
            return

        bare = token.split("[", 1)[0].split("{", 1)[0]
        bare = bare.split(":", 1)[-1] if bare.startswith("minecraft:") else bare
        if checked is not None and bare:
            checked.add(bare)
            if kind == "item":
                self._check_item_components(sid, where, token, checked)
        if not bare:
            self.fatal(
                "R7.scaffold_cmd_parse", sid, where,
                f"could not read a {kind} name out of '{token}'",
                f"name the {kind}, e.g. minecraft:oak_log.",
            )
            return
        ok = {
            "block": self.names.is_block,
            "entity": self.names.is_entity,
            "item": self.names.is_item,
        }[kind](bare)
        if not ok:
            self.fatal(
                "R7.scaffold_name_unknown", sid, where,
                f"{kind} '{bare}' is not in the {self.names.version} dump",
                f"name a {kind} this server generation has — an unknown name is a "
                "scaffold step that fails and a world the stage lied about.",
            )

    @staticmethod
    def _split_top_level(payload: str, separator: str = ",") -> list[str]:
        """Split a component/NBT payload on separators that are not nested."""
        out, depth, quote, escaped, token = [], 0, None, False, []
        for ch in payload:
            if escaped:
                token.append(ch)
                escaped = False
                continue
            if quote is not None:
                token.append(ch)
                if ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue
            if ch in ("'", '"'):
                quote = ch
                token.append(ch)
                continue
            if ch in _ARG_PAIRS:
                depth += 1
            elif ch in (")", "]", "}"):
                depth -= 1
            if ch == separator and depth == 0:
                out.append("".join(token))
                token = []
                continue
            token.append(ch)
        if token:
            out.append("".join(token))
        return [t.strip() for t in out if t.strip()]

    def _check_item_components(self, sid: str, where: str, token: str,
                               checked: set[str]) -> None:
        """`minecraft:<item>[<component>=<value>, …]`, the 26.2 gear syntax
        (W0_REPORT.md §10.4.1).

        Two positions, two registries, and both are stated rather than guessed:

          * the component KEY is a `data_component_type` (111 ids on 26.2) —
            checked exactly, which is what still refuses `minecraft:enchantmets`;
          * the payload is asked its component's own registry where that is
            known (`enchantments` is a map of enchantment ids, so
            `{"minecraft:sharpnes":2}` is still fatal) and the widest question
            the dump can answer where it is not — `potion_contents` mixes potion
            and mob_effect, `custom_name` is raw JSON and `fireworks` names no
            registry at all.

        Everything judged here goes into `checked`, so the residual sweep does
        not report the same token a second time under a wrong registry.
        """
        start = token.find("[")
        if start < 0 or not token.endswith("]"):
            return
        for entry in self._split_top_level(token[start + 1:-1]):
            entry = entry.lstrip("!")
            name, _, value = entry.partition("=")
            bare = name.strip().split(":", 1)[-1]
            if not re.fullmatch(r"[a-z0-9_./]+", bare):
                continue
            checked.add(bare)
            components = self.names.registry("data_component_type")
            if not components:
                self.note(
                    "R7.scaffold_id_unchecked", sid, where,
                    f"'{bare}' should be an item component and registries.json carries no "
                    "data_component_type registry, so it was not checked",
                    "re-run scripts/extract_mc_data.py --reports.",
                )
            elif bare not in components:
                self.fatal(
                    "R7.scaffold_component_unknown", sid, where,
                    f"'{bare}' is not an item component in the {self.names.version} "
                    f"data_component_type registry ({len(components)} ids)",
                    "the server refuses the whole `give`/`item` command, so the row fails "
                    "and rcon_expect dies after three retries. Components are the only way "
                    "to hand enchanted, damaged or named gear on this generation — check "
                    "the spelling against data/mc/registries.json.",
                )
            registry = COMPONENT_PAYLOAD_REGISTRY.get(bare)
            for inner in re.findall(r"(?<![#\w])minecraft:([a-z0-9_./]+)", value):
                checked.add(inner)
                if registry:
                    ids = self.names.registry(registry)
                    if ids and inner not in ids:
                        self.fatal(
                            "R7.scaffold_id_unknown", sid, where,
                            f"'{inner}' is not in the {self.names.version} {registry} "
                            f"registry ({len(ids)} ids), and `{bare}` takes {registry} ids",
                            "the server refuses the command, so the scaffold row fails and "
                            "rcon_expect dies after three retries.",
                        )
                elif not self.names.is_registered(inner):
                    self.fatal(
                        "R7.scaffold_name_unknown", sid, where,
                        f"'minecraft:{inner}' is in none of the "
                        f"{len(self.names.registries)} registries the "
                        f"{self.names.version} dump carries",
                        f"`{bare}`'s payload names a registry this linter has no grammar "
                        "for, so it is asked the widest question available — and this id "
                        "is in no registry at all.",
                    )

    # ------------------------------------------------------------------
    # RULE 8 — par_turns null ships, but visibly.
    # ------------------------------------------------------------------

    def rule8_budgets(self, stage: dict) -> None:
        sid = stage["id"]
        budgets = stage.get("budgets")
        if not isinstance(budgets, dict):
            self.fatal(
                "R8.budgets_missing", sid, "budgets",
                "stage has no `budgets` object",
                'budgets is {"timeout_s": N, "max_turns": N, "par_turns": N|null}; the '
                "runner reads all three.",
            )
            return

        for key in ("timeout_s", "max_turns"):
            value = budgets.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                self.fatal(
                    "R8.budget_shape", sid, f"budgets.{key}",
                    f"{key} is {value!r}, not a positive integer",
                    "every stage ends: a time budget and a turn budget, both stated.",
                )

        # …and a well-shaped budget can still be absurd. This is an operational
        # rule, not a style one: BREADTH_PLAN section 5 plans the first full
        # sweep as an overnight run whose wall clock is the SUM of these numbers
        # across ~290 stages, and the runner holds a lane for `timeout_s`
        # whatever `max_turns` says — so `timeout_s: 999999, max_turns: 1` is an
        # eleven-day lane hold that lints clean and takes a side out of the
        # batch with it.
        timeout = _as_int(budgets.get("timeout_s"))
        turns = _as_int(budgets.get("max_turns"))
        if timeout is not None and timeout > TIMEOUT_CEILING_S:
            self.fatal(
                "R8.timeout_absurd", sid, "budgets.timeout_s",
                f"timeout_s is {timeout} ({timeout / 3600:.1f} h); the ceiling is "
                f"{TIMEOUT_CEILING_S} ({TIMEOUT_CEILING_S // 3600} h)",
                "the runner holds the lane for the whole timeout even after the turn "
                "budget is spent, so this is wall clock a sweep pays for every rollout. "
                "The registry's own longest stage is 1800 s.",
            )
        if turns is not None and turns > MAX_TURNS_CEILING:
            self.fatal(
                "R8.max_turns_absurd", sid, "budgets.max_turns",
                f"max_turns is {turns}; the ceiling is {MAX_TURNS_CEILING}",
                "the registry's own longest stage allows 90 turns. A budget an order of "
                "magnitude past that is a number nobody chose.",
            )
        if timeout is not None and turns is not None and turns > 0 \
                and timeout / turns > SECONDS_PER_TURN_NOTE:
            self.note(
                "R8.budget_mismatch", sid, "budgets",
                f"timeout_s {timeout} over max_turns {turns} is {timeout // turns} s per "
                f"turn (over the {SECONDS_PER_TURN_NOTE}s advisory)",
                "one of the two numbers is doing nothing: either the rollout ends on the "
                "turn budget long before the clock, or the clock is holding a lane open "
                "for a stage that finished. night_wait_t1 is the legitimate shape at 112 "
                "s/turn — if this stage is another one, say so in the comment.",
            )

        par = budgets.get("par_turns")
        if par is None:
            self.note(
                "R8.uncalibrated", sid, "budgets.par_turns",
                "par_turns is null — the stage is uncalibrated",
                "run a calibration batch and set par_turns from it. Until then K_eff/K_rec "
                "never bite and selection is bare completion+guards for this stage.",
            )
            return
        if isinstance(par, bool) or not isinstance(par, int) or par < 1:
            self.fatal(
                "R8.par_shape", sid, "budgets.par_turns",
                f"par_turns is {par!r}, not a positive integer or null",
                "par is a turn count from a real batch, or null.",
            )
            return
        max_turns = budgets.get("max_turns")
        if isinstance(max_turns, int) and not isinstance(max_turns, bool) and par > max_turns:
            self.fatal(
                "R8.par_over_max", sid, "budgets.par_turns",
                f"par_turns {par} exceeds max_turns {max_turns}",
                "par is the efficient budget; a par no rollout can reach admits nothing.",
            )
        if budgets.get("calibrated_from") in (None, "", []):
            self.note(
                "R8.par_without_provenance", sid, "budgets.calibrated_from",
                f"par_turns is {par} but no `calibrated_from` says which batch it came from",
                "a target number with no batch behind it is a number picked from theory — "
                "name the run id or results glob it was measured on.",
            )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def lint(
    registry_path: str = DEFAULT_REGISTRY,
    taxonomy_path: str = DEFAULT_TAXONOMY,
    mc_dir: str = DEFAULT_MC_DIR,
    runner_path: str = DEFAULT_RUNNER,
    only: Iterable[str] | None = None,
) -> tuple[list[Finding], dict]:
    registry = load_registry(registry_path)
    taxonomy = load_taxonomy(taxonomy_path)
    names = load_names(mc_dir)
    sites = load_sites(runner_path)
    dimensions = load_dimensions(runner_path)
    structures = load_structures(runner_path)
    advancements = load_advancements(mc_dir)
    stats = load_stats(mc_dir)
    specs = load_advancement_specs(mc_dir)
    radii = load_site_radii(runner_path)
    linter = StageLinter(
        registry, taxonomy, names, sites, dimensions, structures, advancements, stats,
        specs, radii,
    )
    findings = linter.run(only)
    meta = {
        "registry": registry_path,
        "registry_version": registry.get("registry_version"),
        "taxonomy_version": taxonomy.version,
        "mc_version": names.version,
        "advancements": len(advancements) if advancements else 0,
        "advancement_criteria": len(specs) if specs else 0,
        "custom_stats": len(stats.custom),
        "site_radii": len(radii or {}),
        "stages": len(registry.get("stages") or []),
        "linted": len(set(only)) if only else len(registry.get("stages") or []),
    }
    return findings, meta


def summarise(findings: list[Finding], meta: dict, strict: bool) -> dict:
    fatal = [f for f in findings if f.severity == "fatal"]
    notes = [f for f in findings if f.severity == "note"]
    uncalibrated = sorted({f.stage for f in notes if f.rule == "R8.uncalibrated" and f.stage})
    return {
        **meta,
        "fatal": len(fatal),
        "notes": len(notes),
        "uncalibrated": uncalibrated,
        "uncalibrated_count": len(uncalibrated),
        "strict": strict,
        "ok": not fatal and (not strict or not notes),
        "findings": [f.as_dict() for f in findings],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lint_stages.py",
        description="Mechanical gate for train/stages/stages.json (BREADTH_PLAN section 1).",
    )
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("--taxonomy", default=DEFAULT_TAXONOMY)
    parser.add_argument("--mc-dir", default=DEFAULT_MC_DIR)
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument(
        "--stage", action="append", default=None, metavar="ID",
        help="lint only this stage (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable findings")
    parser.add_argument(
        "--strict", action="store_true",
        help="also fail on notes (uncalibrated stages, authored-ahead types)",
    )
    args = parser.parse_args(argv)

    try:
        findings, meta = lint(
            args.registry, args.taxonomy, args.mc_dir, args.runner, args.stage
        )
    except LintError as exc:
        print(f"[lint ABORT] {exc}", file=sys.stderr)
        return 2

    report = summarise(findings, meta, args.strict)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        for finding in findings:
            print(finding.render())
        if findings:
            print()
        print(
            f"lint: {meta['linted']} stage(s) of {meta['stages']} "
            f"(registry v{meta['registry_version']}, taxonomy v{meta['taxonomy_version']}, "
            f"mc {meta['mc_version']})"
        )
        print(f"      {report['fatal']} fatal, {report['notes']} note(s)")
        print(f"      {report['uncalibrated_count']} uncalibrated (par_turns null)")
        if report["ok"]:
            print("      OK")
        elif report["fatal"]:
            print("      FAILED — fatal findings above")
        else:
            print("      FAILED (--strict) — notes above")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
