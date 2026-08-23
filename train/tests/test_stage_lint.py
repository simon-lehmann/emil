#!/usr/bin/env python3
"""train/stages/lint_stages.py — the gate's own gate.

The linter is what stands between generated scenarios and the weights, so
it gets the same treatment the runner's results contract gets: every rule is
pinned by a fixture that PASSES and a fixture that FAILS, and every assertion is
on the RULE ID rather than on the message text — messages are written for the
author reading them at 2am and will be reworded; a rule id is an interface.

The last test lints the real registry. That one is the regression net for every
future authoring wave: it does not demand a clean registry (the existing 37 are
mid-retro-fit), it demands that whatever is wrong with the registry is wrong in
a way somebody wrote down here on purpose.
"""
from __future__ import annotations

import copy
import io
import json
import os
import pathlib
import sys
import tempfile
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "stages"))

import lint_stages as L

REGISTRY = REPO / "train" / "stages" / "stages.json"
TAXONOMY = REPO / "train" / "stages" / "taxonomy.json"


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

CRITERIA_SETS = {
    "_comment": "a sibling comment, not a set — referencing it must not resolve",
    "placed_shelter_blocks": ["minecraft.used:minecraft.dirt"],
}

# A stage that must lint completely clean. Every failing fixture below is this
# object with ONE thing broken, so a finding can only come from that break.
CLEAN_STAGE = {
    "id": "lintfix_probe_t1",
    "family": "shelter",
    "title": "a fixture, not a drill",
    "comment": (
        "Fixture for the linter's own tests. LAZIEST POLICY: stand still and place "
        "nothing — cannot pass, because the completion stat only moves when a block "
        "leaves his hand into the world."
    ),
    "capability": "enclose a space before dark",
    "tags": ["overworld", "phase_bootstrap", "far_goal"],
    "requires": {"tools": ["use", "goto"], "runner": ["scaffold"], "blocked_by": []},
    "world": {
        "seed": "random",
        "difficulty": "peaceful",
        "time": 11200,
        "weather": "clear",
        "site": "flat_open",
    },
    "kit": {
        "inventory": ["dirt:64"],
        "scaffold": [
            {
                "cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table",
                "expect": "Changed the block",
            }
        ],
    },
    "actors": [],
    "budgets": {
        "timeout_s": 900,
        "max_turns": 80,
        "par_turns": 4,
        "calibrated_from": "stages-20260801-141657-lintfix_probe_t1",
    },
    "milestones": [
        {
            "id": "placed_blocks",
            "desc": "walls went up",
            "type": "stat",
            "criteria_set": "placed_shelter_blocks",
            "target": 8,
            "completion": True,
        }
    ],
    "guards": [
        {
            "id": "no_death",
            "type": "stat",
            "criteria": ["minecraft.custom:minecraft.deaths"],
            "max": 0,
        }
    ],
    "reset": "world",
    "lanes_max": 8,
}

# The world block a nether stage must have: the dimension named, a nether:*
# site to stand on, and NEITHER time NOR weather — the nether has no clock and
# its weather is the overworld's (probe_dimensions.sh).
NETHER_WORLD = {
    "seed": "random",
    "difficulty": "peaceful",
    "dimension": "the_nether",
    "site": "nether:waste",
}

COMPANION = {
    "names": ["Mara", "Bramm"],
    "place_distance": 10,
    "near_r": 7,
    "walk": {"waypoints": 4, "step": [8, 12], "bound": 10},
    "lines": {"greet": ["hey Emil!"], "ask": ["come look at this?"],
              "nudge": ["over here"], "done": ["this is it!"]},
}

# The world a companion stage must have. The runner fixes the placement band at
# 10..12 blocks and its own die message measures that against `arena:flat`'s ±12
# platform — so `flat_open` (±8), CLEAN_STAGE's site, would stand the companion
# on natural terrain, which is `R7.actor_off_the_platform`. Both shipped
# companion stages (follow_leader, follow_show) use arena:flat / arena:pocket
# for this reason; the fixture follows them rather than the rule following the
# fixture.
COMPANION_WORLD = {**CLEAN_STAGE["world"], "site": "arena:flat"}


def with_companion(companion: dict | None = None, **overrides) -> dict:
    """CLEAN_STAGE + a companion + a site whose platform can hold it."""
    overrides.setdefault("world", copy.deepcopy(COMPANION_WORLD))
    overrides["companion"] = copy.deepcopy(companion if companion is not None else COMPANION)
    return stage(**overrides)

CHAT_SCRIPT = {
    "from": ["Mara"],
    "at_turn": 1,
    "lines": [["hey Emil, could you make me a crafting table?"]],
}

_TAXONOMY = L.load_taxonomy(str(TAXONOMY))
_NAMES = L.load_names()
_SITES = L.load_sites()
_DIMENSIONS = L.load_dimensions()
_STRUCTURES = L.load_structures()
# These two authorities are loaded here rather than left to default so the
# fixtures below are linted
# against the same server facts the real registry is: a linter running with no
# advancement list and no stat vocabulary reports that it could not check, which
# is honest at runtime and would silently hollow out every assertion here.
_ADVANCEMENTS = L.load_advancements()
_STATS = L.load_stats()
# These two authorities: same reason as the pair above — a linter with no
# advancement CRITERIA and no site radii
# reports that it could not check, which is honest at runtime and would silently
# hollow out `test_redteam_advancement_already_granted_at_t0` and every
# actor-platform assertion here.
_ADVANCEMENT_SPECS = L.load_advancement_specs()
_SITE_RADII = L.load_site_radii()


def stage(**overrides) -> dict:
    """CLEAN_STAGE with `overrides` merged one level deep."""
    out = copy.deepcopy(CLEAN_STAGE)
    for key, value in overrides.items():
        out[key] = value
    return out


def merge(base: dict, **overrides) -> dict:
    out = copy.deepcopy(base)
    out.update(overrides)
    return out


def lint(*stages: dict, only=None, taxonomy=None) -> list[L.Finding]:
    registry = {
        "registry_version": 999,
        "criteria_sets": copy.deepcopy(CRITERIA_SETS),
        "stages": [copy.deepcopy(s) for s in stages],
    }
    linter = L.StageLinter(
        registry, taxonomy or _TAXONOMY, _NAMES, _SITES, _DIMENSIONS, _STRUCTURES,
        _ADVANCEMENTS, _STATS, _ADVANCEMENT_SPECS, _SITE_RADII,
    )
    return linter.run(only)


def taxonomy_with_absent(kind: str, name: str) -> L.Taxonomy:
    """A COPY of the real taxonomy with one type forced present:false.

    Every milestone and guard type in the real vocabulary may be present:true,
    leaving the authored-ahead rules (R2/R3.*_type_absent) with no live
    example to point at. That is the rules working, not the rules expiring:
    they exist for the NEXT probe somebody authors against, and other
    authored-but-blocked scenarios still depend on them. So the fixture
    supplies the vocabulary instead of borrowing one, and the assertions
    below are unchanged.
    """
    doc = copy.deepcopy(_TAXONOMY.doc)
    entry = doc[kind]["entries"][name]
    assert entry["present"] is True, (
        f"{kind}.{name} is already present:false in the real taxonomy — point this "
        "fixture at an implemented type so it is testing the rule and not the flag"
    )
    entry["present"] = False
    return L.Taxonomy(doc)


def rules(findings) -> set[str]:
    return {f.rule for f in findings}


def fatal_rules(findings) -> set[str]:
    return {f.rule for f in findings if f.severity == "fatal"}


def note_rules(findings) -> set[str]:
    return {f.rule for f in findings if f.severity == "note"}


def assert_clean(findings, what: str) -> None:
    assert not findings, f"{what}: expected no findings, got {[f.rule for f in findings]}"


def assert_has(findings, rule: str, what: str) -> None:
    assert rule in rules(findings), \
        f"{what}: expected rule {rule}, got {sorted(rules(findings))}"


def assert_lacks(findings, rule: str, what: str) -> None:
    assert rule not in rules(findings), \
        f"{what}: did not expect rule {rule}, got {sorted(rules(findings))}"


# --------------------------------------------------------------------------
# the fixture itself
# --------------------------------------------------------------------------

def test_the_clean_fixture_lints_clean():
    """If this ever fails, every other test below is measuring the wrong thing."""
    assert_clean(lint(CLEAN_STAGE), "the clean fixture")


# --------------------------------------------------------------------------
# RULE 1 — identity
# --------------------------------------------------------------------------

def test_rule1_pass_identity():
    findings = lint(stage(ladder={"id": "lintfix", "rung": 1, "below": "lintfix_probe_t0"}))
    assert_clean(findings, "rule 1 pass (slug + family + tags + agreeing rung)")


def test_rule1_fail_duplicate_id():
    findings = lint(CLEAN_STAGE, stage(title="a second stage wearing the same id"))
    assert_has(findings, "R1.id_not_unique", "two stages with one id")


def test_rule1_fail_unknown_family():
    findings = lint(stage(family="mining"))
    assert_has(findings, "R1.family_unknown", "a family invented at the point of use")


def test_rule1_fail_unknown_tag():
    findings = lint(stage(tags=["overworld", "phase_bootstrap", "underground"]))
    assert_has(findings, "R1.tag_unknown", "a tag invented at the point of use")


def test_rule1_fail_id_is_not_a_slug():
    findings = lint(stage(id="Lintfix Probe T1"))
    assert_has(findings, "R1.id_slug", "spaces and capitals in an id")


def test_rule1_fail_tags_missing_entirely():
    stage_without_tags = stage()
    del stage_without_tags["tags"]
    assert_has(lint(stage_without_tags), "R1.tags_missing", "no tags block at all")


def test_rule1_fail_two_tags_on_a_single_value_axis():
    # taxonomy.tags.axes: dimension is min 1 max 1. A stage cannot run in two
    # dimensions, and "either" is not a legible answer.
    findings = lint(stage(tags=["overworld", "the_nether", "phase_bootstrap"]))
    assert_has(findings, "R1.tag_axis_cardinality", "two dimension tags")


def test_rule1_fail_rung_suffix_disagrees_with_ladder():
    findings = lint(stage(ladder={"id": "lintfix", "rung": 2, "below": "lintfix_probe_t0"}))
    assert_has(findings, "R1.rung_suffix_mismatch", "id says t1, ladder says rung 2")


# --------------------------------------------------------------------------
# RULE 2 — milestones
# --------------------------------------------------------------------------

def test_rule2_pass_one_completion_and_resolving_criteria():
    assert_clean(lint(CLEAN_STAGE), "rule 2 pass")


def test_rule2_fail_two_completions():
    findings = lint(stage(milestones=[
        {"id": "a", "type": "stat", "criteria": ["minecraft.custom:minecraft.deaths"],
         "target": 1, "completion": True},
        {"id": "b", "type": "stat", "criteria": ["minecraft.custom:minecraft.jump"],
         "target": 1, "completion": True},
    ]))
    assert_has(findings, "R2.completion_not_exactly_one", "two finish lines")


def test_rule2_fail_no_completion():
    findings = lint(stage(milestones=[
        {"id": "a", "type": "stat", "criteria": ["minecraft.custom:minecraft.jump"],
         "target": 1},
    ]))
    assert_has(findings, "R2.completion_not_exactly_one", "no finish line")


def test_rule2_fail_unknown_milestone_type():
    findings = lint(stage(milestones=[
        {"id": "a", "type": "teleported_home", "target": 1, "completion": True},
    ]))
    assert_has(findings, "R2.milestone_type_unknown", "a type nobody implements")


def test_rule2_fail_type_not_present_in_an_enabled_stage():
    # A stage on a probe the runner does not implement would die at rollout
    # time, hours later. The type is forced absent in a taxonomy copy because
    # the real taxonomy has no live example — see taxonomy_with_absent.
    tax = taxonomy_with_absent("milestone_types", "block_at")
    findings = lint(stage(milestones=[
        {"id": "a", "type": "block_at", "target": 1, "completion": True},
    ]), taxonomy=tax)
    assert "R2.milestone_type_absent" in fatal_rules(findings), \
        "an enabled stage on an unimplemented probe must be fatal"


def test_rule2_pass_type_not_present_when_the_stage_is_disabled():
    # The deliberate ~60 authored-but-disabled scenarios: legal, and only a note.
    tax = taxonomy_with_absent("milestone_types", "block_at")
    findings = lint(stage(
        enabled=False,
        milestones=[{"id": "a", "type": "block_at", "target": 1, "completion": True}],
    ), taxonomy=tax)
    assert "R2.milestone_type_absent" not in fatal_rules(findings), \
        "authored-ahead on a disabled stage is not a build failure"
    assert "R2.milestone_type_absent" in note_rules(findings), \
        "authored-ahead must still be visible"


def test_rule2_fail_criteria_set_does_not_resolve():
    findings = lint(stage(milestones=[
        {"id": "a", "type": "stat", "criteria_set": "no_such_set", "target": 1,
         "completion": True},
    ]))
    assert_has(findings, "R2.criteria_set_unresolved", "a dangling criteria_set")


def test_rule2_fail_criteria_set_pointing_at_the_comment_key():
    # criteria_sets carries `_comment` as a sibling of the real sets; the runner's
    # jq would try to join a string and die.
    findings = lint(stage(milestones=[
        {"id": "a", "type": "stat", "criteria_set": "_comment", "target": 1,
         "completion": True},
    ]))
    assert_has(findings, "R2.criteria_set_unresolved", "criteria_set: _comment")


def test_rule2_fail_stat_milestone_with_no_criteria():
    findings = lint(stage(milestones=[
        {"id": "a", "type": "stat", "target": 1, "completion": True},
    ]))
    assert_has(findings, "R2.stat_no_criteria", "a stat milestone measuring nothing")


def test_rule2_pass_in_box_with_six_integers():
    findings = lint(stage(milestones=[
        {"id": "arrived", "type": "in_box", "box": [7, -1, -1, 3, 3, 5], "target": 1,
         "completion": True},
    ]))
    assert_clean(findings, "in_box with a well-formed box")


def test_rule2_fail_in_box_with_five_numbers():
    findings = lint(stage(milestones=[
        {"id": "arrived", "type": "in_box", "box": [7, -1, -1, 3, 3], "target": 1,
         "completion": True},
    ]))
    assert_has(findings, "R2.in_box_shape", "a five-number box")


def test_rule2_fail_in_box_with_a_float():
    # The runner's regex is integers only; jq renders 3.5 as "3.5" and the match
    # fails at rollout time. Mirrored here so it fails at authoring time.
    findings = lint(stage(milestones=[
        {"id": "arrived", "type": "in_box", "box": [7, -1, -1, 3, 3.5, 5], "target": 1,
         "completion": True},
    ]))
    assert_has(findings, "R2.in_box_shape", "a fractional box extent")


def test_rule2_pass_entity_in_box():
    findings = lint(stage(milestones=[
        {"id": "penned", "type": "entity_in_box", "box": [7, 0, -2, 5, 3, 5],
         "entity": "cow", "need": 2, "target": 3, "completion": True},
    ]))
    assert_clean(findings, "entity_in_box with a bare entity name")


def test_rule2_fail_entity_in_box_with_a_namespaced_entity():
    # run_stages.sh L398 is ^-?[0-9]+(,-?[0-9]+){5},[a-z_]+,[0-9]+$ — a colon
    # does not match, so "minecraft:cow" kills the rollout in preflight.
    findings = lint(stage(milestones=[
        {"id": "penned", "type": "entity_in_box", "box": [7, 0, -2, 5, 3, 5],
         "entity": "minecraft:cow", "need": 2, "target": 3, "completion": True},
    ]))
    assert_has(findings, "R2.entity_in_box_shape", "namespaced entity in entity_in_box")


def test_rule2_fail_entity_in_box_naming_a_mob_that_does_not_exist():
    findings = lint(stage(milestones=[
        {"id": "penned", "type": "entity_in_box", "box": [7, 0, -2, 5, 3, 5],
         "entity": "cowe", "need": 2, "target": 3, "completion": True},
    ]))
    assert_has(findings, "R2.entity_unknown", "a misspelled mob")


def test_rule2_pass_blocks_clear():
    findings = lint(stage(milestones=[
        {"id": "felled", "type": "blocks_clear", "tag": "#minecraft:logs",
         "cells": [[5, 0, 0], [5, 1, 0]], "target": 2, "completion": True},
    ]))
    assert_clean(findings, "blocks_clear with a tag and cells")


def test_rule2_fail_blocks_clear_with_no_cells():
    findings = lint(stage(milestones=[
        {"id": "felled", "type": "blocks_clear", "tag": "#minecraft:logs",
         "cells": [], "target": 1, "completion": True},
    ]))
    assert_has(findings, "R2.blocks_clear_shape", "blocks_clear naming no cells")


def test_rule2_fail_blocks_clear_with_a_tag_the_server_lacks():
    findings = lint(stage(milestones=[
        {"id": "felled", "type": "blocks_clear", "tag": "#minecraft:tree_trunks",
         "cells": [[5, 0, 0]], "target": 1, "completion": True},
    ]))
    assert_has(findings, "R2.blocks_clear_tag_unknown", "a tag 26.2 does not have")


def test_rule2_pass_near_with_radius_and_companion():
    """`near` is legal as TELEMETRY. It is the completion that is refused —
    see test_rule2_fail_near_as_the_completion_predicate."""
    findings = lint(with_companion(
        milestones=[
            {"id": "followed", "type": "near", "radius": 7, "target": 14},
            copy.deepcopy(CLEAN_STAGE["milestones"][0]),
        ],
    ))
    assert_clean(findings, "near with an explicit radius and a companion")


def test_rule2_fail_near_without_a_radius():
    findings = lint(with_companion(
        milestones=[{"id": "followed", "type": "near", "target": 14, "completion": True}],
    ))
    assert_has(findings, "R2.near_radius", "near leaning on the runner's silent default")


def test_rule2_fail_near_without_a_companion():
    findings = lint(stage(
        milestones=[{"id": "followed", "type": "near", "radius": 7, "target": 14,
                     "completion": True}],
    ))
    assert_has(findings, "R2.milestone_requires_key", "near with nobody to be near")


def test_rule2_fail_chat_reply_without_a_chat_script():
    findings = lint(stage(
        milestones=[{"id": "answered", "type": "chat_reply", "target": 1,
                     "completion": True}],
    ))
    assert_has(findings, "R2.milestone_requires_key", "chat_reply with no message to answer")


def test_rule2_pass_chat_reply_with_a_chat_script():
    findings = lint(stage(
        chat_script=CHAT_SCRIPT,
        milestones=[{"id": "answered", "type": "chat_reply", "target": 1,
                     "completion": True}],
    ))
    assert_clean(findings, "chat_reply with a chat_script")


def test_rule2_fail_dawn_outside_the_overworld():
    # MEASURED (probe_dimensions.sh): `time set` inside the nether answers
    # "There is no default clock in dimension minecraft:the_nether", while the
    # bare `time query day` the runner polls keeps answering the OVERWORLD
    # sun. So a nether dawn milestone does not error — it silently measures a
    # sun that dimension does not have, which is exactly the class of defect
    # the runner cannot catch for itself.
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world=NETHER_WORLD,
        milestones=[{"id": "survived", "type": "dawn", "target": 1, "completion": True}],
    ))
    assert_has(findings, "R2.dawn_outside_overworld", "dawn in the nether")


# --------------------------------------------------------------------------
# RULE 2 — five probes against the shape run_stages.sh's own regex expects.
# Every shape assertion here is against run_stages.sh's own regex, on the same
# flattened string its jq builds; the caps are the runner's measured numbers
# (48 ms per rcon, one rcon per cell), not the linter's opinion.
# --------------------------------------------------------------------------

def test_rule2_pass_block_at_with_a_default_block_and_a_per_cell_override():
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "block": "minecraft:obsidian",
        "cells": [[0, 0, 3], [0, 1, 3], [1, 2, 3, "#minecraft:doors"]],
        "target": 3, "completion": True,
    }]))
    assert_clean(findings, "block_at pass")


def test_rule2_fail_block_at_cell_with_no_block_anywhere():
    # No milestone-level `block` and no fourth element: the runner flattens
    # "0,0,3," and its own regex refuses it.
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "cells": [[0, 0, 3]],
        "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_shape", "block_at with no block named")


def test_rule2_fail_block_at_with_no_cells():
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "block": "minecraft:obsidian",
        "cells": [], "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_shape", "block_at with an empty cell list")


def test_rule2_fail_block_at_with_a_block_state():
    # `minecraft:oak_door[half=lower]` spends the commas the spec is flattened
    # with, so the runner cannot carry it and the linter says so up front.
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at",
        "cells": [[0, 0, 3, "minecraft:oak_door[half=lower]"]],
        "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_shape", "block_at with a block state")


def test_rule2_fail_block_at_naming_a_block_the_server_lacks():
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "block": "minecraft:unobtainium",
        "cells": [[0, 0, 3]], "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_block_unknown", "block_at on a made-up block")


def test_rule2_fail_block_at_past_the_cell_cap():
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "block": "minecraft:obsidian",
        "cells": [[i, 0, 0] for i in range(L.BLOCK_AT_CELL_CAP + 1)],
        "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_too_many_cells", "block_at over the cap")


def test_rule2_fail_block_at_target_higher_than_the_cell_count():
    findings = lint(stage(milestones=[{
        "id": "frame", "type": "block_at", "block": "minecraft:obsidian",
        "cells": [[0, 0, 3], [0, 1, 3]], "target": 3, "completion": True,
    }]))
    assert_has(findings, "R2.block_at_target_unreachable", "unreachable block_at target")


def test_rule2_pass_block_count():
    findings = lint(stage(milestones=[{
        "id": "cast", "type": "block_count", "box": [4, -1, -2, 4, 1, 5],
        "block": "minecraft:obsidian", "target": 8, "completion": True,
    }]))
    assert_clean(findings, "block_count pass")


def test_rule2_fail_block_count_with_a_zero_span():
    # The last three are CELL COUNTS, not in_box's selector extents; a span of
    # 0 scans nothing at all.
    findings = lint(stage(milestones=[{
        "id": "cast", "type": "block_count", "box": [4, -1, -2, 4, 0, 5],
        "block": "minecraft:obsidian", "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_count_span", "block_count with a zero span")


def test_rule2_fail_block_count_past_the_volume_cap():
    findings = lint(stage(milestones=[{
        "id": "cast", "type": "block_count", "box": [0, 0, 0, 5, 5, 5],
        "block": "minecraft:obsidian", "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_count_too_big", "125 cells is over the 64 cap")


def test_rule2_fail_block_count_target_higher_than_the_volume():
    findings = lint(stage(milestones=[{
        "id": "cast", "type": "block_count", "box": [0, 0, 0, 2, 2, 2],
        "block": "minecraft:obsidian", "target": 9, "completion": True,
    }]))
    assert_has(findings, "R2.block_count_target_unreachable", "target past the volume")


def test_rule2_fail_block_count_with_a_tag_the_server_lacks():
    findings = lint(stage(milestones=[{
        "id": "cast", "type": "block_count", "box": [0, 0, 0, 2, 2, 2],
        "block": "#minecraft:not_a_tag", "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.block_count_tag_unknown", "block_count on a made-up tag")


def test_rule2_pass_dimension_is():
    findings = lint(stage(milestones=[{
        "id": "through", "type": "dimension_is", "dimension": "the_nether",
        "target": 1, "completion": True,
    }]))
    assert_clean(findings, "dimension_is pass")


def test_rule2_pass_dimension_is_may_name_the_end():
    # world.dimension refuses the_end (B6, no end:* site builder), but the
    # probe reads where the BODY is, and walking into a dimension the runner
    # cannot build a site in is exactly the drill.
    findings = lint(stage(milestones=[{
        "id": "through", "type": "dimension_is", "dimension": "the_end",
        "target": 1, "completion": True,
    }]))
    assert_clean(findings, "dimension_is may target the end")


def test_rule2_fail_dimension_is_naming_where_the_stage_starts():
    findings = lint(stage(milestones=[{
        "id": "through", "type": "dimension_is", "dimension": "overworld",
        "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.dimension_is_already_there",
               "a predicate true before he acts")


def test_rule2_fail_dimension_is_with_an_unknown_dimension():
    findings = lint(stage(milestones=[{
        "id": "through", "type": "dimension_is", "dimension": "the_aether",
        "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.dimension_is_unknown", "a dimension that does not exist")


def test_rule2_pass_entity_absent():
    findings = lint(stage(milestones=[{
        "id": "cleared", "type": "entity_absent", "box": [-16, -4, -16, 32, 16, 32],
        "entity": "zombie", "target": 3, "completion": True,
    }]))
    assert_clean(findings, "entity_absent pass")


def test_rule2_fail_entity_absent_with_a_namespaced_entity():
    findings = lint(stage(milestones=[{
        "id": "cleared", "type": "entity_absent", "box": [-16, -4, -16, 32, 16, 32],
        "entity": "minecraft:zombie", "target": 3, "completion": True,
    }]))
    assert_has(findings, "R2.entity_absent_shape", "entity_absent with a namespace")


def test_rule2_fail_entity_absent_naming_a_mob_that_does_not_exist():
    # The dangerous direction for THIS type: a box is empty of something that
    # never existed from the very first poll.
    findings = lint(stage(milestones=[{
        "id": "cleared", "type": "entity_absent", "box": [-16, -4, -16, 32, 16, 32],
        "entity": "zomble", "target": 3, "completion": True,
    }]))
    assert_has(findings, "R2.entity_unknown", "entity_absent on a made-up mob")


def test_rule2_pass_advancement():
    findings = lint(stage(milestones=[{
        "id": "deeper", "type": "advancement",
        "advancement": "minecraft:nether/root", "target": 1, "completion": True,
    }]))
    assert_clean(findings, "advancement pass")


def test_rule2_fail_advancement_without_a_namespace():
    findings = lint(stage(milestones=[{
        "id": "deeper", "type": "advancement",
        "advancement": "nether/root", "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.advancement_shape", "a bare advancement path")


def test_rule2_fail_advancement_under_a_tab_vanilla_does_not_have():
    # scripts/extract_mc_data.py reads the datapack files out of the jar, so a
    # misspelled advancement tab is caught by the id check.
    findings = lint(stage(milestones=[{
        "id": "deeper", "type": "advancement",
        "advancement": "minecraft:stroy/mine_stone", "target": 1, "completion": True,
    }]))
    assert_has(findings, "R2.advancement_unknown", "a misspelled advancement tab")


def test_rule2_fail_advancement_with_a_target_other_than_one():
    findings = lint(stage(milestones=[{
        "id": "deeper", "type": "advancement",
        "advancement": "minecraft:nether/root", "target": 2, "completion": True,
    }]))
    assert_has(findings, "R2.advancement_target", "advancement answers 0 or 1")


# --------------------------------------------------------------------------
# RULE 3 — guards
# --------------------------------------------------------------------------

def test_rule3_pass_death_guard_present():
    assert_clean(lint(CLEAN_STAGE), "rule 3 pass")


def test_rule3_fail_no_guards_at_all():
    findings = lint(stage(guards=[]))
    assert_has(findings, "R3.no_guards", "a stage nothing can disqualify")


def test_rule3_fail_no_death_guard():
    findings = lint(stage(guards=[
        {"id": "barely_scratched", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 20},
    ]))
    assert_has(findings, "R3.no_death_guard_missing", "guards that let a death through")


def test_rule3_pass_death_guard_under_another_id():
    """The rule is about the criterion, not the name.

    respawn_recovery calls its guard `no_further_death` — the stage begins after
    a death, so "no death" would be the wrong word for it — and it caps exactly
    the same criterion at exactly the same 0. A linter that grepped for the id
    would fail a stage that does the right thing under a better name.
    """
    findings = lint(stage(guards=[
        {"id": "no_further_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
    ]))
    assert_clean(findings, "a death guard named for its stage")


def test_rule3_pass_stated_exemption_in_the_comment():
    findings = lint(stage(
        comment=(
            "LAZIEST POLICY: stand still — cannot pass. NO_DEATH EXEMPTION: the drill "
            "IS the death — it measures what he does in the sixty seconds after "
            "respawning, so a death is the precondition, not a disqualifier."
        ),
        guards=[{"id": "barely_scratched", "type": "stat",
                 "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 20}],
    ))
    assert_clean(findings, "a stated no-death exemption")


def test_rule3_fail_word_death_in_the_comment_is_not_an_exemption():
    """The rule says a STATED exemption phrase, not the word 'death' somewhere.

    Almost every stage comment in the registry mentions a death — shelter's
    ambush batch, the death spiral, the drowning. Grepping for the word would
    exempt nearly the whole registry by accident.
    """
    findings = lint(stage(
        comment=(
            "LAZIEST POLICY: stand still — cannot pass. The first batch went 0/8 and "
            "every rollout ended in a death from a single ambush burst."
        ),
        guards=[{"id": "barely_scratched", "type": "stat",
                 "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 20}],
    ))
    assert_has(findings, "R3.no_death_guard_missing", "the bare word 'death' in a comment")


def test_rule3_fail_exemption_marker_with_no_reason():
    findings = lint(stage(
        comment="LAZIEST POLICY: stand still — cannot pass. NO_DEATH EXEMPTION: n/a",
        guards=[{"id": "barely_scratched", "type": "stat",
                 "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 20}],
    ))
    assert_has(findings, "R3.no_death_exemption_empty", "a marker standing in for an argument")


def test_rule3_fail_floor_on_a_guard_type_that_cannot_carry_one():
    findings = lint(with_companion(
        guards=[
            {"id": "no_death", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
            {"id": "stalled", "type": "stall", "near_exempt": 7, "max": 5, "min": 1},
        ],
    ))
    assert_has(findings, "R3.guard_min_unsupported", "a min on a stall guard")


def test_rule3_fail_guard_with_neither_cap_nor_floor():
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "watching", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.jump"]},
    ]))
    assert_has(findings, "R3.guard_no_cap_or_floor", "a guard that can never trip")


def test_rule3_pass_floor_only_guard():
    # mine_round_trip_t3's `came_back_empty` is min-only by design: the floor is
    # judged at the end and there is nothing to cap.
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "came_back_empty", "type": "stat",
         "criteria": ["minecraft.picked_up:minecraft.raw_iron"], "min": 2},
    ]))
    assert_clean(findings, "a floor-only stat guard")


# -- item_lost, the guard type ------------------------
# The runner DERIVES its criteria pair from one item name
# (minecraft.picked_up:minecraft.<item> + minecraft.used:minecraft.<item>), so
# the two halves cannot drift apart and there is exactly one name to get wrong.

def test_rule3_pass_item_lost():
    # The kit now has to hand him the thing the floor is about — see
    # test_redteam_item_lost_on_an_item_no_kit_hands_him for why.
    findings = lint(stage(
        kit={"inventory": ["water_bucket:1"], "scaffold": []},
        guards=[
            {"id": "no_death", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
            {"id": "kept_the_bucket", "type": "item_lost", "item": "water_bucket",
             "min": 1},
        ],
    ))
    assert_clean(findings, "item_lost pass")


def test_rule3_fail_item_lost_without_an_item():
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost", "min": 1},
    ]))
    assert_has(findings, "R3.item_lost_item", "item_lost with no item")


def test_rule3_fail_item_lost_with_a_namespaced_item():
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost",
         "item": "minecraft:bucket", "min": 1},
    ]))
    assert_has(findings, "R3.item_lost_item", "item_lost with a namespace")


def test_rule3_fail_item_lost_naming_an_item_the_server_lacks():
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost", "item": "buckit", "min": 1},
    ]))
    assert_has(findings, "R3.item_lost_item_unknown", "item_lost on a made-up item")


def test_rule3_fail_item_lost_with_a_max():
    # A cap on "picked up or used" would disqualify the trajectory for doing
    # the thing the guard exists to require.
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost", "item": "bucket",
         "min": 1, "max": 3},
    ]))
    assert_has(findings, "R3.item_lost_max", "item_lost is floor-only")


def test_rule3_fail_item_lost_with_a_zero_floor():
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost", "item": "bucket", "min": 0},
    ]))
    assert_has(findings, "R3.item_lost_min", "a floor of 0 disqualifies nothing")


def test_rule3_fail_guard_type_not_present_in_an_enabled_stage():
    # The guard-side mirror of R2.milestone_type_absent, with the same
    # synthetic-vocabulary fixture: the real taxonomy has every guard type live.
    tax = taxonomy_with_absent("guard_types", "item_lost")
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_bucket", "type": "item_lost", "item": "bucket", "min": 1},
    ]), taxonomy=tax)
    assert "R3.guard_type_absent" in fatal_rules(findings), \
        "an enabled stage on an unimplemented guard must be fatal"


# --------------------------------------------------------------------------
# RULE 4 — the laziest-policy paragraph
# --------------------------------------------------------------------------

def test_rule4_pass_laziest_policy_stated():
    assert_clean(lint(CLEAN_STAGE), "rule 4 pass")


def test_rule4_fail_no_laziest_policy():
    findings = lint(stage(
        comment="A perfectly reasonable paragraph about what this rung tests and why.",
    ))
    assert_has(findings, "R4.laziest_policy_missing", "a comment with no laziest policy")


def test_rule4_fail_marker_with_nothing_after_it():
    findings = lint(stage(comment="Rung notes. LAZIEST POLICY: none"))
    assert_has(findings, "R4.laziest_policy_empty", "the marker as a checkbox")


# --------------------------------------------------------------------------
# RULE 5 — no step lists in NPC mouths
# --------------------------------------------------------------------------

def npc(*lines: str) -> dict:
    return stage(chat_script={"from": ["Mara"], "at_turn": 1, "lines": [list(lines)]})


def companion_saying(*lines: str) -> dict:
    # The `near` milestone here is TELEMETRY, not the completion — completion:true
    # would trip R2.completion_proximity, and a rule-5 fixture that trips a
    # rule-2 finding is a fixture measuring the wrong thing.
    return with_companion(
        merge(COMPANION, lines={"greet": ["hey Emil!"], "ask": list(lines),
                                "nudge": ["over here"], "done": ["this is it!"]}),
        milestones=[
            {"id": "followed", "type": "near", "radius": 7, "target": 14},
            copy.deepcopy(CLEAN_STAGE["milestones"][0]),
        ],
    )


def test_rule5_pass_the_lines_that_already_shipped():
    """These are verbatim from the registry. If the detector rejects them it has
    deleted follow_leader, instruction_craft and craft_pickaxe."""
    findings = lint(npc(
        "hey Emil, could you make me a crafting table?",
        "just set it down somewhere around here when it's done",
        "Emil! i need a crafting table and my hands are full — can you craft one "
        "and put it down?",
        "hey Emil! could you make me a wooden pickaxe?",
        "i found something amazing, come look!",
    ))
    assert_clean(findings, "shipped chat lines")


def test_rule5_pass_bare_verbs_are_ordinary_speech():
    findings = lint(companion_saying(
        "follow me real quick?",
        "walk with me — it's just over here",
        "wait here a sec",
        "could you craft one and put it down?",
    ))
    assert_clean(findings, "bare tool verbs in ordinary player speech")


def test_rule5_fail_step_word_then():
    findings = lint(npc("craft some planks, then a crafting table, and put it down"))
    assert_has(findings, "R5.step_word", "a two-step instruction")


def test_rule5_fail_step_word_first():
    findings = lint(npc("first go and get some wood, i'll wait"))
    assert_has(findings, "R5.step_word", "'first' as a sequencing marker")


def test_rule5_fail_step_word_after_that():
    findings = lint(npc("grab the logs, and after that meet me by the water"))
    assert_has(findings, "R5.step_word", "'after that'")


def test_rule5_fail_numbered_enumeration():
    findings = lint(npc("1. chop a log  2. make planks  3. put a table down"))
    assert_has(findings, "R5.step_enumeration", "a numbered list in an NPC's mouth")


def test_rule5_fail_hard_tool_name():
    findings = lint(npc("just goto the coordinates i gave you"))
    assert_has(findings, "R5.tool_name", "a live call name that can only be a call")


def test_rule5_fail_retired_tool_name():
    """A retired call is worse than a live one: it teaches a syntax the harness
    will refuse, into a model whose priors already half-believe in it."""
    findings = lint(npc("just place_block it down over here"))
    assert_has(findings, "R5.tool_name", "a retired call name")


def test_rule5_fail_call_syntax_around_an_ordinary_verb():
    findings = lint(npc("use `craft` when you're ready"))
    assert_has(findings, "R5.tool_call_syntax", "backticked call syntax")


def test_rule5_fail_call_syntax_with_a_brace():
    findings = lint(npc("try craft{item:\"crafting_table\"} and see"))
    assert_has(findings, "R5.tool_call_syntax", "brace call syntax")


def test_rule5_checks_companion_lines_not_only_chat_script():
    findings = lint(companion_saying("come with me, then i'll show you the thing"))
    assert_has(findings, "R5.step_word", "a step word in a companion's mouth")


def test_rule5_fail_list_wrapped_chat_script():
    """A list-wrapped chat_script is a jq type error at stage-load (run_stages.sh
    reads .chat_script.at_turn), so it kills the invocation before build_site —
    and _npc_lines walks only dicts, so R5 must catch it or a stage in exactly
    this shape lints green and fails at runtime."""
    findings = lint(stage(chat_script=[{"from": ["Mara"], "at_turn": 1,
                                        "lines": [["hey Emil"]]}]))
    assert_has(findings, "R5.chat_script_shape", "a list-wrapped chat_script")


def test_rule5_fail_list_wrapped_companion_lines():
    findings = lint(with_companion(merge(COMPANION, lines=["hey Emil!"])))
    assert_has(findings, "R5.companion_lines_shape",
               "companion.lines as a bare list")


def test_rule5_pass_object_chat_script_shape():
    findings = lint(npc("could you make me a pickaxe sometime?"))
    assert_lacks(findings, "R5.chat_script_shape", "the ordinary object form")


def test_rule5_false_positive_then_inside_a_word():
    """'strengthen' contains 'then'. Word-boundary matching must not fire on it —
    the substring check would reject a large slice of ordinary English."""
    findings = lint(npc(
        "we should strengthen the wall before dark",
        "the lengthening shadows mean it's nearly night",
    ))
    assert_lacks(findings, "R5.step_word", "'then' inside strengthen/lengthening")


def test_rule5_false_positive_decimal_is_not_an_enumeration():
    """'1.5 blocks' is a measurement, not step one. taxonomy's step_patterns
    requires whitespace after the dot precisely so this passes."""
    findings = lint(npc("the fence is 1.5 blocks tall to a cow"))
    assert_lacks(findings, "R5.step_enumeration", "a decimal number")


def test_rule5_known_over_rejection_next_to():
    """'next to the tree' IS rejected, deliberately.

    taxonomy.json's own step_comment rules on this exact case: word-boundary
    matching on step_words has known false positives ('next to the fence', 'the
    first one I found'), "and that is the correct direction to err — a rejected
    line is rewritten in seconds, an accepted step list trains dependence for a
    whole wave."

    This test pins the behaviour rather than endorsing it. The fix for a line
    that trips it is to reword the line ("beside the tree"); if the trade is
    ever judged wrong, the narrowing belongs in taxonomy.json where a human
    reads the diff, not in a quiet regex tweak in the linter.
    """
    findings = lint(npc("it's the chest next to the tree"))
    assert_has(findings, "R5.step_word", "'next to' — the documented over-rejection")


# --------------------------------------------------------------------------
# RULE 6 — blocked implies disabled
# --------------------------------------------------------------------------

def test_rule6_pass_blocked_and_disabled():
    # B4, not B1: the fixture needs a blocker that is still OPEN in the real
    # taxonomy — a fixed blocker here would trip R6.blocker_fixed, which is
    # that rule's own test below, not this one's.
    findings = lint(stage(
        enabled=False,
        requires={"tools": ["use"], "runner": ["scaffold"], "blocked_by": ["B4"]},
    ))
    assert_clean(findings, "a blocked stage authored disabled")


def test_rule6_fail_blocked_but_enabled():
    findings = lint(stage(
        requires={"tools": ["use"], "runner": ["scaffold"], "blocked_by": ["B1"]},
    ))
    assert_has(findings, "R6.blocked_but_enabled", "a blocked stage left runnable")


def test_rule6_fail_blocked_but_enabled_explicitly():
    findings = lint(stage(
        enabled=True,
        requires={"tools": ["use"], "runner": ["scaffold"], "blocked_by": ["B1"]},
    ))
    assert_has(findings, "R6.blocked_but_enabled", "enabled:true with a blocker")


def test_rule6_fail_unknown_blocker():
    findings = lint(stage(
        enabled=False,
        requires={"tools": ["use"], "runner": ["scaffold"], "blocked_by": ["B9"]},
    ))
    assert_has(findings, "R6.blocker_unknown", "a blocker nobody wrote down")


def test_rule6_fail_blocker_already_fixed():
    # B5 is fixed in the real taxonomy. A stage still hiding behind it is a
    # stage nobody re-read — exactly the "disabled for a forgotten reason"
    # failure.
    findings = lint(stage(
        enabled=False,
        requires={"tools": ["use"], "runner": ["scaffold"], "blocked_by": ["B5"]},
    ))
    assert_has(findings, "R6.blocker_fixed", "hiding behind a fixed blocker")


def test_rule6_fail_requires_a_retired_tool():
    findings = lint(stage(
        requires={"tools": ["mine_block"], "runner": ["scaffold"], "blocked_by": []},
    ))
    assert_has(findings, "R6.requires_tool_retired", "a stage written against a cut call")


def test_rule6_fail_requires_a_tool_that_does_not_exist():
    findings = lint(stage(
        requires={"tools": ["dig"], "runner": ["scaffold"], "blocked_by": []},
    ))
    assert_has(findings, "R6.requires_tool_unknown", "a verb outside the 18-tool surface")


def test_rule6_fail_requires_a_runner_feature_that_is_not_built():
    # This test names a feature that is genuinely absent, so it gets re-pinned
    # to a new feature every time the current one lands. Each move is the rule
    # working, not the test rotting. B6 (site_end) is picked deliberately over
    # the remaining probes (block_at, block_count, dimension_is, entity_absent,
    # advancement, item_lost): those are the next chain links' work, while an
    # end:* site is blocked on geometry a human has to choose, so this pin
    # should hold.
    findings = lint(stage(
        requires={"tools": ["use"], "runner": ["site_end"], "blocked_by": []},
    ))
    assert_has(findings, "R6.runner_feature_absent", "an enabled stage needing B6's feature")


# --------------------------------------------------------------------------
# RULE 7 — scaffold
# --------------------------------------------------------------------------

def scaffolded(*rows: dict, variants=None, difficulty: str | None = None) -> dict:
    """CLEAN_STAGE carrying these scaffold rows.

    `difficulty` exists for the rows that summon a MONSTER: CLEAN_STAGE is a
    shelter fixture and therefore peaceful, and 26.2 refuses `summon
    minecraft:zombie` there outright ("Monsters cannot be summoned in Peaceful
    difficulty"). A fixture describing a world the server would not build is a
    fixture testing the wrong thing, however narrow the assertion on it.
    """
    kit = {"inventory": ["dirt:64"], "scaffold": list(rows)}
    if variants is not None:
        kit["variants"] = variants
    if difficulty is None:
        return stage(kit=kit)
    return stage(kit=kit, world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                 "difficulty": difficulty})


def test_rule7_pass_a_well_formed_scaffold():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table",
         "expect": "Changed the block"},
        {"cmd": "execute at {player} run fill ~4 ~ ~-1 ~6 ~1 ~1 minecraft:air",
         "expect": "filled"},
        {"cmd": "execute at {player} run summon minecraft:cow ~-10 ~ ~-2",
         "expect": "Summoned"},
    ))
    assert_clean(findings, "a scaffold that parses and names real things")


def test_rule7_fail_no_expect_string():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table"},
    ))
    assert_has(findings, "R7.scaffold_no_expect", "a scaffold step with no verdict to check")


def test_rule7_fail_empty_expect_string():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table",
         "expect": "  "},
    ))
    assert_has(findings, "R7.scaffold_no_expect", "a whitespace expect")


def test_rule7_fail_block_that_does_not_exist():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:oak_lug",
         "expect": "Changed the block"},
    ))
    assert_has(findings, "R7.scaffold_name_unknown", "a misspelled block")


def test_rule7_fail_entity_that_does_not_exist():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run summon minecraft:cowe ~-10 ~ ~-2",
         "expect": "Summoned"},
    ))
    assert_has(findings, "R7.scaffold_name_unknown", "a misspelled mob")


def test_rule7_fail_fill_over_the_vanilla_limit():
    # 41 x 41 x 41 = 68921. Vanilla refuses past 32768 and the reply never
    # contains "filled", so the scaffold aborts the rollout.
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run fill ~0 ~0 ~0 ~40 ~40 ~40 minecraft:stone",
         "expect": "filled"},
    ))
    assert_has(findings, "R7.fill_over_limit", "a fill past 32768 blocks")


def test_rule7_pass_fill_exactly_at_the_limit():
    # 32 x 32 x 32 = 32768 exactly — legal, and the boundary must not be off by one.
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run fill ~0 ~0 ~0 ~31 ~31 ~31 minecraft:stone",
         "expect": "filled"},
    ))
    assert_lacks(findings, "R7.fill_over_limit", "a fill of exactly 32768 blocks")


def test_rule7_fail_inside_a_kit_variant():
    """A stage with variants repeats its geometry in each one, so a variant is a
    scaffold like any other — and the one nobody re-reads."""
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table",
         "expect": "Changed the block"},
        variants=[{
            "inventory": ["oak_log:4"],
            "scaffold": [{"cmd": "execute at {player} run setblock ~2 ~ ~1 minecraft:oak_lug",
                          "expect": "Changed the block"}],
        }],
    ))
    assert_has(findings, "R7.scaffold_name_unknown", "a bad name inside a variant")


def test_rule7_fail_unknown_placeholder():
    findings = lint(scaffolded(
        {"cmd": "execute at {bot} run setblock ~2 ~ ~1 minecraft:crafting_table",
         "expect": "Changed the block"},
    ))
    assert_has(findings, "R7.scaffold_placeholder", "a placeholder the runner never substitutes")


def test_rule7_pass_nbt_braces_are_not_placeholders():
    findings = lint(scaffolded(
        {"cmd": ("execute at {player} run summon minecraft:zombie ~ ~ ~5 "
                 '{equipment:{head:{id:"minecraft:leather_helmet",count:1}}}'),
         "expect": "Summoned"},
        difficulty="normal",
    ))
    assert_lacks(findings, "R7.scaffold_placeholder", "NBT braces")


def test_rule7_fail_bad_name_inside_an_nbt_payload():
    """The name check is not positional: a typo in a summon's equipment NBT is
    still a scaffold that builds a different world than the stage claims."""
    findings = lint(scaffolded(
        {"cmd": ("execute at {player} run summon minecraft:zombie ~ ~ ~5 "
                 '{equipment:{head:{id:"minecraft:leather_helmut",count:1}}}'),
         "expect": "Summoned"},
        difficulty="normal",
    ))
    assert_has(findings, "R7.scaffold_name_unknown", "a typo inside NBT")


def test_rule7_fail_execute_with_no_run():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} setblock ~2 ~ ~1 minecraft:crafting_table",
         "expect": "Changed the block"},
    ))
    assert_has(findings, "R7.scaffold_cmd_parse", "an execute chain that never runs anything")


def test_rule7_fail_leading_slash():
    findings = lint(scaffolded(
        {"cmd": "/setblock ~2 ~ ~1 minecraft:crafting_table", "expect": "Changed the block"},
    ))
    assert_has(findings, "R7.scaffold_cmd_parse", "a leading slash rcon sends literally")


def test_rule7_fail_setblock_missing_a_coordinate():
    findings = lint(scaffolded(
        {"cmd": "execute at {player} run setblock ~2 ~1 minecraft:crafting_table",
         "expect": "Changed the block"},
    ))
    assert_has(findings, "R7.scaffold_cmd_parse", "setblock with two coordinates")


def test_rule7_fail_site_the_runner_cannot_build():
    findings = lint(stage(world=merge(CLEAN_STAGE["world"], site="caves:natural")))
    assert_has(findings, "R7.site_unknown", "a site build_site() does not implement")


# -- rule 7, the dimension half (B2) ---------------------
# The runner's own refusals, mirrored so an author hears them without burning a
# world. All four are silent-in-the-wrong-direction failures: a dimension the
# runner cannot reach dies hours later in the scaffold window, a site that
# disagrees with the dimension BUILDS — `execute at <player>` follows the body,
# so it builds the wrong world successfully — and an overworld-only knob is
# either rejected in place (time) or applied to a sky the stage cannot see
# (weather).

def test_rule7_pass_a_nether_stage():
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world=NETHER_WORLD,
        requires={"tools": ["hit"], "runner": ["dimension", "site_nether"],
                  "blocked_by": []},
        kit={"inventory": ["stone_pickaxe:1"], "scaffold": [
            {"cmd": "execute at {player} run setblock ~3 ~ ~0 minecraft:nether_quartz_ore",
             "expect": "Changed the block"},
        ]},
    ))
    assert_clean(findings, "a well-formed nether stage")


def test_rule7_fail_dimension_the_runner_cannot_reach():
    # the_end is the live case: probe_dimensions.sh proved the JOIN there, but
    # no end:* site builder exists, so run_stages.sh refuses the dimension and
    # its `knows:` list says so.
    findings = lint(stage(
        tags=["the_end", "phase_endgame"],
        world=merge(NETHER_WORLD, dimension="the_end"),
    ))
    assert_has(findings, "R7.dimension_unknown", "a dimension enter_dimension() cannot reach")


def test_rule7_fail_nether_site_in_the_overworld():
    findings = lint(stage(world=merge(CLEAN_STAGE["world"], site="nether:waste")))
    assert_has(findings, "R7.dimension_site_mismatch", "nether geometry in the overworld")


def test_rule7_fail_overworld_site_in_the_nether():
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world=merge(NETHER_WORLD, site="flat_open"),
    ))
    assert_has(findings, "R7.dimension_site_mismatch", "grass and water in the nether")


def test_rule7_fail_time_set_outside_the_overworld():
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world=merge(NETHER_WORLD, time=1000),
    ))
    assert_has(findings, "R7.overworld_only_world_knob", "world.time in the nether")


def test_rule7_fail_weather_set_outside_the_overworld():
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world=merge(NETHER_WORLD, weather="clear"),
    ))
    assert_has(findings, "R7.overworld_only_world_knob", "world.weather in the nether")


def test_rule7_the_dimension_list_comes_from_the_runner():
    # Same contract as load_sites(): the runner's refusal is the authority, so
    # a dimension is legal here the moment it is legal there. If this ever has
    # to be updated by hand, the parse has broken and the linter is gating
    # against a runner that no longer exists.
    dims = L.load_dimensions()
    assert dims is not None, \
        "could not read run_stages.sh's world.dimension enumeration"
    assert "overworld" in dims
    assert "the_nether" in dims, \
        "B2 landed: run_stages.sh should reach the_nether"


# -- rule 7, the locate:<structure> site family (B3) -----
# `locate:` is the only site that takes an ARGUMENT, so it is the only one an
# exact-set membership test would get wrong in both directions: it would reject
# every real locate site, and (if the family token were simply added to the set)
# it would accept any argument at all. Both halves are pinned.

LOCATE_WORLD = {
    "seed": "random",
    "difficulty": "peaceful",
    "time": 1000,
    "weather": "clear",
    "site": "locate:desert_pyramid",
}


def test_rule7_pass_a_locate_site():
    findings = lint(stage(
        world=LOCATE_WORLD,
        requires={"tools": ["goto"], "runner": ["locate_structure"], "blocked_by": []},
        kit={"inventory": [], "scaffold": []},
    ))
    assert_clean(findings, "a well-formed locate: stage")


def test_rule7_fail_locate_a_structure_the_builder_will_not_site_on():
    # `monument` is the live case and the reason the list is shorter than what
    # /locate knows: it only generates in deep ocean, so its join column can
    # never be the dry land the builder requires. Caught here, not per seed.
    findings = lint(stage(
        world=merge(LOCATE_WORLD, site="locate:monument"),
        requires={"tools": ["goto"], "runner": ["locate_structure"], "blocked_by": []},
    ))
    assert_has(findings, "R7.structure_unknown", "a structure the site builder refuses")


def test_rule7_fail_locate_a_misspelled_structure():
    # The failure this rule actually exists for: without it the typo is found by
    # the server, hours into a batch, as `There is no structure with type
    # "minecraft:desert_pyrmaid"`.
    findings = lint(stage(
        world=merge(LOCATE_WORLD, site="locate:desert_pyrmaid"),
        requires={"tools": ["goto"], "runner": ["locate_structure"], "blocked_by": []},
    ))
    assert_has(findings, "R7.structure_unknown", "a misspelled structure name")


def test_rule7_fail_locate_site_outside_the_overworld():
    # Honest about what this pins: the REFUSAL, not which branch produced it.
    # The generic overworld-site-in-the-nether branch would also fire here, and
    # deleting the locate branch leaves this green — what that branch buys is a
    # true reason in the message (locate:* fills almost nothing; its join HEIGHT
    # comes from a surface scan, and the nether's scan finds the bedrock roof
    # over a lava sea — blocker B7) and a rule that generalises to any dimension
    # without a surface rather than to the_nether alone.
    findings = lint(stage(
        tags=["the_nether", "phase_endgame"],
        world={"seed": "random", "difficulty": "peaceful",
               "dimension": "the_nether", "site": "locate:desert_pyramid"},
        requires={"tools": ["goto"], "runner": ["locate_structure"], "blocked_by": []},
    ))
    assert_has(findings, "R7.dimension_site_mismatch", "a locate: site in a dimension with no surface")


def test_rule7_the_structure_list_comes_from_the_runner():
    # Same contract as load_sites()/load_dimensions(): the runner is the
    # authority and nothing here restates it. The one difference is WHERE it is
    # read — the assignment rather than the die message, because the runner
    # builds that message out of the variable.
    structures = L.load_structures()
    assert structures is not None, \
        "could not read run_stages.sh's LOCATE_STRUCTURES assignment"
    assert "desert_pyramid" in structures, "B3 landed: the site should reach a desert pyramid"
    assert "fortress" not in structures, \
        "locate: is overworld-only (B7) — a nether structure must not be sitable"
    assert "monument" not in structures, \
        "a deep-ocean-only structure has no dry join column and must not be sitable"
    assert "shipwreck" not in structures, \
        "shipwreck was cut on measurement — 18 of 18 candidates across 3 seeds put the pocket in water"


def test_rule7_fail_actor_summoning_a_mob_that_does_not_exist():
    findings = lint(stage(actors=[
        {"summon": "zombiee", "count": 1, "distance": [12, 16], "placement": "front"},
    ]))
    assert_has(findings, "R7.actor_summon_unknown", "a misspelled actor")


def test_rule7_pass_actor_summoning_an_item_pile():
    # `item` has no loot table (it drops nothing) but is a real entity type and
    # is how combat_zombie_1v1 stages its drop pile — ENTITY_EXTRAS covers it.
    findings = lint(stage(actors=[
        {"summon": "item", "count": 1, "distance": [12, 16]},
    ]))
    assert_lacks(findings, "R7.actor_summon_unknown", "summon minecraft:item")


def test_rule7_note_filtered_fill_with_a_filled_expect():
    """Advisory, not fatal: a filtered fill that matches nothing answers with
    silence, which rcon_expect reads as a lost reply and dies on after three
    tries. Legal when the filter is guaranteed to match, which is why it is a
    note — craft_pickaxe_t2 ships this shape against air on a cleared arena."""
    findings = lint(scaffolded(
        {"cmd": ("execute at {player} run fill ~4 ~3 ~3 ~6 ~5 ~5 "
                 "minecraft:oak_leaves[persistent=true] replace minecraft:air"),
         "expect": "filled"},
    ))
    assert "R7.filtered_fill_silent" in note_rules(findings), "filtered fill advisory"
    assert "R7.filtered_fill_silent" not in fatal_rules(findings), "advisory must not be fatal"


# --------------------------------------------------------------------------
# RULE 8 — uncalibrated ships, but visibly
# --------------------------------------------------------------------------

def test_rule8_pass_calibrated():
    assert_clean(lint(CLEAN_STAGE), "rule 8 pass")


def test_rule8_null_par_is_a_note_not_a_failure():
    findings = lint(stage(budgets={"timeout_s": 900, "max_turns": 80, "par_turns": None}))
    assert "R8.uncalibrated" in note_rules(findings), "null par must be reported"
    assert not fatal_rules(findings), \
        f"null par must not be fatal, got {sorted(fatal_rules(findings))}"


def test_rule8_par_without_provenance_is_a_note():
    findings = lint(stage(budgets={"timeout_s": 900, "max_turns": 80, "par_turns": 4}))
    assert "R8.par_without_provenance" in note_rules(findings), \
        "a par with no batch behind it must be visible"
    assert not fatal_rules(findings), "…but it is not a build failure"


def test_rule8_fail_par_above_max_turns():
    findings = lint(stage(budgets={
        "timeout_s": 900, "max_turns": 80, "par_turns": 200, "calibrated_from": "x",
    }))
    assert_has(findings, "R8.par_over_max", "a par no rollout can reach")


def test_rule8_fail_missing_budgets():
    without = stage()
    del without["budgets"]
    assert_has(lint(without), "R8.budgets_missing", "a stage with no time or turn budget")


# --------------------------------------------------------------------------
# Every test below is a fixture that once produced ZERO fatal findings despite
# being one mutation off a clean, correct stage — so these are not
# hypotheticals, they are measured holes, and each one is paired with the
# correct input the rule must NOT fire on. That pairing is the whole
# discipline here: a gate that refuses `elytra` costs an eight-stage family,
# and a rule with no passing twin is a rule nobody has checked for
# over-rejection.
# --------------------------------------------------------------------------

# -- 1. entity_in_box need:0 (fixture adv_entity_in_box_need_zero) ----------

def _pen(**overrides) -> dict:
    milestone = {"id": "pen_stocked", "type": "entity_in_box",
                 "box": [0, 0, 0, 8, 4, 8], "entity": "cow", "need": 6,
                 "target": 3, "completion": True}
    milestone.update(overrides)
    return stage(milestones=[milestone])


def test_redteam_entity_in_box_need_zero_is_true_on_the_empty_trajectory():
    """`box_now -ge ${box_need:-1}` — 0 is true at every poll from t0, so the
    milestone latches after `target` polls of a body doing nothing."""
    assert_has(lint(_pen(need=0)), "R2.entity_in_box_need", "entity_in_box need:0")


def test_redteam_entity_in_box_negative_need_is_the_same_hole():
    assert_has(lint(_pen(need=-2)), "R2.entity_in_box_need", "entity_in_box need:-2")


def test_redteam_entity_in_box_need_one_is_legal():
    assert_clean(lint(_pen(need=1)), "entity_in_box asking for one animal")


def test_redteam_entity_in_box_default_need_is_legal():
    without = _pen()
    del without["milestones"][0]["need"]
    assert_clean(lint(without), "entity_in_box with the runner's default need of 1")


# -- 2. mixed-frame fill (fixture adv_fill_40000_mixed_frame) ---------------

def _fill(cmd: str) -> dict:
    return stage(kit={"inventory": ["dirt:64"],
                      "scaffold": [{"cmd": cmd, "expect": "Successfully filled"}]})


def test_redteam_mixed_frame_fill_evaded_the_volume_limit():
    """40000 blocks, written with one end of x and z tilde and the other
    absolute."""
    findings = lint(_fill(
        "execute at {player} run fill ~ 64 ~ 199 64 199 minecraft:stone"))
    assert_has(findings, "R7.fill_mixed_frame", "a fill whose volume cannot be computed")


def test_redteam_the_same_fill_in_one_frame_is_still_caught_by_the_limit():
    assert_has(lint(_fill("fill 0 64 0 199 64 199 minecraft:stone")),
               "R7.fill_over_limit", "the absolute-frame twin of the same 40000 blocks")


def test_redteam_frames_may_differ_between_axes():
    """The check is per AXIS. A body-anchored box at a fixed height is the
    ordinary shape and must stay clean."""
    assert_clean(lint(_fill(
        "execute at {player} run fill ~-3 64 ~-3 ~3 70 ~3 minecraft:stone")),
        "tilde x/z with an absolute y")


# -- 3. advancement ids (adv_advancement_foreign_namespace, _fake_leaf) -----

def _advancement(adv: str) -> dict:
    return stage(milestones=[{"id": "got_it", "type": "advancement",
                              "advancement": adv, "target": 1, "completion": True}])


def test_redteam_advancement_in_a_foreign_namespace():
    """The root-tab check must not skip validation for non-minecraft
    namespaces — this is the one predicate with no downstream catcher at
    all."""
    assert_has(lint(_advancement("custompack:story/mine_stone")),
               "R2.advancement_foreign_namespace", "an advancement from a datapack")


def test_redteam_advancement_with_a_real_tab_and_an_invented_leaf():
    assert_has(lint(_advancement("minecraft:story/definitely_not_an_advancement")),
               "R2.advancement_unknown", "a real tab and a fake leaf")


def test_redteam_real_advancements_pass():
    for real in ("minecraft:nether/root", "minecraft:story/mine_stone",
                 "minecraft:end/elytra", "minecraft:husbandry/breed_an_animal"):
        assert_clean(lint(_advancement(real)), f"the real advancement {real}")


def test_redteam_advancement_falls_back_to_the_root_tab_without_the_dump():
    """A linter that cannot read data/mc/advancements.json must say so and keep
    the weaker check, not pass everything."""
    registry = {"registry_version": 999, "criteria_sets": copy.deepcopy(CRITERIA_SETS),
                "stages": [_advancement("minecraft:stroy/mine_stone")]}
    linter = L.StageLinter(registry, _TAXONOMY, _NAMES, _SITES, _DIMENSIONS,
                           _STRUCTURES, None, _STATS)
    findings = linter.run()
    assert_has(findings, "R2.advancement_dump_unavailable", "no advancement dump")
    assert_has(findings, "R2.advancement_root_unknown", "the fallback root check")


# -- 4. bracket call syntax (fixture adv_call_syntax_bracket) ---------------

def test_redteam_call_syntax_in_square_brackets():
    """`hit{...}` was fatal and `hit[...]` was not, while chat is the one
    channel that reaches the weights verbatim."""
    assert_has(lint(npc("spam hit[target:Stone] until it breaks")),
               "R5.tool_call_syntax", "call syntax in square brackets")


def test_redteam_every_bracket_form_of_call_syntax_is_refused():
    for line in ("just use{intent:hand} it", "try craft(wooden_pickaxe)",
                 "the `wait` call does it", "hunt[target:Cow] and it dies"):
        assert_has(lint(npc(line)), "R5.tool_call_syntax",
                   f"bracketed call syntax: {line!r}")
    # `goto` is a `hard` word — a bracket is not what condemns it.
    assert_has(lint(npc("goto[x:10,y:64,z:10] gets you there")), "R5.tool_name",
               "a hard call name, brackets or not")


def test_redteam_a_square_bracket_that_is_not_call_syntax_still_passes():
    """The marker is the verb WELDED to the bracket. Ordinary punctuation near
    a verb is not a call reference."""
    assert_clean(lint(npc("could you craft [something] for me?")),
                 "a bracket separated from the verb by a space")


# -- 5. placeholder case variants (fixture adv_placeholder_uppercase) -------

def _scaffold(cmd: str, expect: str = "Changed the block") -> dict:
    return stage(kit={"inventory": ["dirt:64"],
                      "scaffold": [{"cmd": cmd, "expect": expect}]})


def test_redteam_capitalised_player_placeholder():
    """run_stages.sh substitutes `{player}` and nothing else, so `{Player}`
    reaches the server as literal text."""
    assert_has(lint(_scaffold(
        "execute at {Player} run setblock ~2 ~ ~1 minecraft:crafting_table")),
        "R7.scaffold_placeholder", "{Player}")


def test_redteam_shouted_player_placeholder():
    assert_has(lint(_scaffold(
        "execute at {PLAYER} run setblock ~2 ~ ~1 minecraft:crafting_table")),
        "R7.scaffold_placeholder", "{PLAYER}")


def test_redteam_the_one_real_placeholder_still_passes():
    assert_clean(lint(_scaffold(
        "execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table")),
        "{player}, the spelling the runner substitutes")


# -- 6. no-op guard bounds (fixture adv2_guard_max_int_max) -----------------

def _guards(*extra: dict) -> dict:
    return stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        *extra,
    ])


def test_redteam_guard_stating_the_runners_own_default_max():
    """The evasion was written from the fix text of R3.guard_no_cap_or_floor,
    which names 2147483647 out loud."""
    findings = lint(_guards({"id": "no_flail", "type": "stat",
                             "criteria": ["minecraft.custom:minecraft.jump"],
                             "max": 2147483647}))
    assert_has(findings, "R3.guard_no_op_bound", "max = the runner's default")


def test_redteam_guard_with_a_zero_floor_is_the_mirror():
    findings = lint(_guards({"id": "brought_something", "type": "stat",
                             "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                             "min": 0}))
    assert_has(findings, "R3.guard_no_op_bound", "min = 0, which no counter is under")


def test_redteam_a_real_cap_and_a_real_floor_both_pass():
    assert_clean(lint(_guards({"id": "no_flail", "type": "stat",
                               "criteria": ["minecraft.custom:minecraft.jump"],
                               "max": 40})), "a cap that can trip")
    assert_clean(lint(_guards({"id": "brought_something", "type": "stat",
                               "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                               "min": 3})), "a floor that can disqualify")


def test_redteam_a_no_op_max_beside_a_real_floor_is_not_a_finding():
    """`{max: 2147483647, min: 3}` is the runner's default written out beside a
    floor that does bite. Over-rejecting that would refuse a correct guard."""
    assert_clean(lint(_guards({"id": "brought_something", "type": "stat",
                               "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                               "max": 2147483647, "min": 3})),
                 "a no-op cap beside a real floor")


# -- 7. the item source / elytra (B4's side finding) -----------

def test_redteam_elytra_is_a_real_item_the_linter_used_to_refuse():
    """WRONG POLARITY, not a hole: an item set of recipes union loot union
    ITEM_EXTRAS would reject elytra, which is placed by end-ship structure NBT
    rather than any recipe or loot table. The linter must use the server's own
    item tags instead."""
    assert _NAMES.is_item("elytra"), "elytra is a real 26.2 item"
    assert_clean(lint(stage(kit={"inventory": ["elytra:1"], "scaffold": []})),
                 "a kit holding an elytra")


def test_redteam_the_other_items_the_dump_was_missing():
    """Elytra was not alone. These are the rest of the delta the item tags
    added, and every one is a real 26.2 item."""
    for item in ("enchanted_book", "knowledge_book", "globe_banner_pattern",
                 "flow_pottery_sherd", "guster_pottery_sherd", "scrape_pottery_sherd",
                 "music_disc_11", "music_disc_ward", "music_disc_mellohi"):
        assert _NAMES.is_item(item), f"{item} is a real 26.2 item"


def test_redteam_a_typo_is_still_a_typo():
    """The widening must not have turned the item check off."""
    assert_has(lint(stage(kit={"inventory": ["elytraa:1"], "scaffold": []})),
               "R7.kit_item_unknown", "a misspelled elytra")


def test_redteam_item_lost_may_now_floor_on_an_elytra():
    findings = lint(stage(
        kit={"inventory": ["elytra:1"], "scaffold": []},
        guards=[
            {"id": "no_death", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
            {"id": "kept_the_wings", "type": "item_lost", "item": "elytra", "min": 1},
        ],
    ))
    assert_clean(findings, "an item_lost guard on an elytra the kit hands him")


def test_redteam_item_lost_on_an_item_no_kit_hands_him():
    """The coverage the item-tag widening would otherwise have taken away.
    `item_lost{item: elytra}` on a stage that cannot produce one gets a note,
    not a fatal finding, because whether an item is obtainable in a world is
    not decidable from the registry."""
    findings = lint(stage(guards=[
        {"id": "no_death", "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "kept_the_wings", "type": "item_lost", "item": "elytra", "min": 1},
    ]))
    assert "R3.item_lost_item_not_in_kit" in note_rules(findings), \
        f"expected the not-in-kit note, got {sorted(rules(findings))}"
    assert not fatal_rules(findings), "it is a question, not a refusal"


# -- 8. scoreboard criteria (adv_criterion_item_typo, adv_criterion_garbage) -

def _criteria(*crits: str) -> dict:
    return stage(milestones=[{"id": "got_it", "type": "stat", "criteria": list(crits),
                              "target": 3, "completion": True}])


def test_redteam_criterion_naming_an_item_that_does_not_exist():
    """`raw_irom`. The objective is created happily and reads 0 forever, so the
    drill never completes and nothing anywhere says why."""
    assert_has(lint(_criteria("minecraft.picked_up:minecraft.raw_irom")),
               "R2.criterion_name_unknown", "a typo'd item inside a criterion")


def test_redteam_criterion_that_is_free_text():
    assert_has(lint(_criteria("not a scoreboard criterion at all")),
               "R2.criterion_shape", "free text as a criterion")


def test_redteam_criterion_with_an_invented_stat_type():
    assert_has(lint(_criteria("minecraft.harvested:minecraft.wheat")),
               "R2.criterion_stat_type_unknown", "a stat type vanilla does not have")


def test_redteam_criterion_with_an_invented_custom_stat():
    assert_has(lint(_criteria("minecraft.custom:minecraft.blocks_placed")),
               "R2.criterion_custom_unknown", "a custom stat vanilla does not have")


def test_redteam_criterion_naming_a_mob_that_does_not_exist():
    assert_has(lint(_criteria("minecraft.killed:minecraft.zombiee")),
               "R2.criterion_name_unknown", "a typo'd entity inside a criterion")


def test_redteam_criterion_naming_a_block_that_is_not_one():
    assert_has(lint(_criteria("minecraft.mined:minecraft.raw_iron")),
               "R2.criterion_name_unknown", "an ITEM under the mined stat type")


def test_redteam_a_dummy_criterion_is_not_world_truth():
    assert_has(lint(_criteria("dummy")), "R2.criterion_not_world_truth",
               "an objective only a command can move")


def test_redteam_every_criterion_the_real_registry_uses_still_passes():
    """The strongest over-rejection guard available: the registry's own 40-odd
    distinct criteria, including every criteria_set, through the new grammar."""
    registry = L.load_registry(str(REGISTRY))
    seen = set()
    for stage_obj in registry["stages"]:
        for node in list(stage_obj.get("milestones") or []) + list(stage_obj.get("guards") or []):
            seen.update(node.get("criteria") or [])
            if node.get("criteria_set"):
                seen.update(registry["criteria_sets"].get(node["criteria_set"], []))
    assert len(seen) > 30, "expected the registry to use a lot of criteria"
    findings = lint(_criteria(*sorted(seen)))
    for bad in ("R2.criterion_shape", "R2.criterion_name_unknown",
                "R2.criterion_stat_type_unknown", "R2.criterion_custom_unknown"):
        assert_lacks(findings, bad, "the registry's own criteria")


def test_redteam_guard_criteria_are_checked_too():
    findings = lint(_guards({"id": "no_flail", "type": "stat",
                             "criteria": ["minecraft.picked_up:minecraft.raw_irom"],
                             "max": 4}))
    assert_has(findings, "R2.criterion_name_unknown", "a typo in a GUARD's criteria")


# -- 9. an empty criteria_set (adv_criteria_set_empty_plus_criteria) --------

def test_redteam_empty_criteria_set_hidden_behind_a_literal_list():
    """resolve_criteria() accepted [] as well-formed and extended nothing, so
    R2.stat_no_criteria never fired when a literal list sat beside it — the
    reference was silently doing nothing."""
    registry = {
        "registry_version": 999,
        "criteria_sets": {"empty_set": [], **copy.deepcopy(CRITERIA_SETS)},
        "stages": [stage(milestones=[{
            "id": "got_it", "type": "stat",
            "criteria": ["minecraft.crafted:minecraft.wooden_pickaxe"],
            "criteria_set": "empty_set", "target": 1, "completion": True,
        }])],
    }
    linter = L.StageLinter(registry, _TAXONOMY, _NAMES, _SITES, _DIMENSIONS,
                           _STRUCTURES, _ADVANCEMENTS, _STATS)
    assert_has(linter.run(), "R2.criteria_set_empty", "a criteria_set resolving to []")


# -- 10. scaffold handicaps and contradictions ------------------------------

def test_redteam_scaffold_gamerule_is_a_handicap_the_registry_cannot_see():
    """`gamerule keepInventory true` — the world is regenerated per rollout, so
    it applies to every rollout of the batch and appears in no `world` block."""
    assert_has(lint(_scaffold("gamerule keepInventory true", "Game rule keepInventory")),
               "R7.scaffold_gamerule", "a gamerule in a scaffold")


def test_redteam_scaffold_difficulty_overrides_the_world_block():
    assert_has(lint(_scaffold("difficulty peaceful", "difficulty")),
               "R7.scaffold_world_knob", "difficulty set behind the registry's back")


def test_redteam_scaffold_time_in_the_nether():
    """`R7.overworld_only_world_knob` refused world.time outside the overworld
    and the identical command as a scaffold row passed, one line away."""
    nether = stage(tags=["the_nether", "phase_deep"], world=copy.deepcopy(NETHER_WORLD),
                   requires={"tools": ["craft"],
                             "runner": ["dimension", "site_nether", "scaffold"],
                             "blocked_by": []},
                   kit={"inventory": ["dirt:64"],
                        "scaffold": [{"cmd": "time set day", "expect": "Set the time to"}]})
    assert_has(lint(nether), "R7.overworld_only_world_knob", "time set in the nether")


def test_redteam_scaffold_weather_in_the_nether():
    """Accepted there and applied to the OVERWORLD sky this stage cannot see —
    the silent half of the pair."""
    nether = stage(tags=["the_nether", "phase_deep"], world=copy.deepcopy(NETHER_WORLD),
                   requires={"tools": ["craft"],
                             "runner": ["dimension", "site_nether", "scaffold"],
                             "blocked_by": []},
                   kit={"inventory": ["dirt:64"],
                        "scaffold": [{"cmd": "weather clear",
                                      "expect": "Set the weather to clear"}]})
    assert_has(lint(nether), "R7.overworld_only_world_knob", "weather set in the nether")


def test_redteam_scaffold_arguments_are_shape_checked_too():
    """KNOWN_COMMANDS accepted these verbs with NO argument check at all."""
    assert_has(lint(_scaffold("difficulty tuesday", "difficulty")),
               "R7.scaffold_arg_shape", "a difficulty that is not one")
    assert_has(lint(_scaffold("weather sideways", "Set the weather to")),
               "R7.scaffold_arg_shape", "a weather that is not one")
    assert_has(lint(_scaffold("time forward 400", "Set the time to")),
               "R7.scaffold_arg_shape", "a time subcommand that does not exist")


def test_redteam_scaffold_kill_at_everyone():
    """The body is joined and held when the scaffold runs, so `kill @a` kills
    Emil before the go signal."""
    assert_has(lint(_scaffold("kill @a", "Killed")),
               "R7.scaffold_kills_the_body", "kill @a")


def test_redteam_scaffold_kill_narrowed_to_items_is_fine():
    assert_clean(lint(_scaffold("kill @e[type=item,distance=..20]", "Killed")),
                 "a kill narrowed away from players")


def test_redteam_scaffold_effect_on_the_body_is_a_hidden_difficulty_knob():
    assert_has(lint(_scaffold("effect give @a minecraft:fire_resistance 600",
                              "Applied effect")),
               "R7.scaffold_effect_on_the_body", "fire resistance handed to the body")


def test_redteam_verbs_naming_ids_from_other_registries_pass():
    """WRONG POLARITY, found by running correct input through the rule — the
    same shape as the elytra bug. The command-wide `minecraft:<name>` sweep
    validates against blocks/items/entities, so it refused three correct
    commands. They were waved through with a note; since registries.json landed
    they are CHECKED, and the passing half of that promotion is this test."""
    for cmd, expect in (
        ("execute at {player} run particle minecraft:flame ~ ~1 ~", "Displaying particle"),
        ("execute at {player} run particle minecraft:block minecraft:stone ~ ~1 ~",
         "Displaying particle"),
        ("execute at {player} run playsound minecraft:block.note_block.bell master "
         "{player}", "Played sound"),
        ("place structure minecraft:village_plains ~ ~ ~", "Generated structure"),
        ("effect give @e[type=zombie,distance=..24] minecraft:slowness 30 1",
         "Applied effect"),
    ):
        findings = lint(_scaffold(cmd, expect))
        assert not fatal_rules(findings), \
            f"a correct command was refused: {cmd!r} -> {sorted(fatal_rules(findings))}"
        assert "R7.scaffold_id_unchecked" not in note_rules(findings), \
            f"{cmd!r} names a registry the dump now carries — it must be CHECKED, not skipped"


def test_redteam_ids_from_the_new_registries_are_checked_not_waved_through():
    """The other half: a typo in each of those four positions is now fatal.

    Before registries.json these were `R7.scaffold_id_unchecked` notes — the
    linter said out loud that it could not check, which was honest and let a
    typo reach the server. particle_type (125), sound_event (1968), mob_effect
    (40) and structure (34) are all in the dump now."""
    for cmd, expect in (
        ("execute at {player} run particle minecraft:flaem ~ ~1 ~", "Displaying particle"),
        ("execute at {player} run playsound minecraft:block.note_block.bel master "
         "{player}", "Played sound"),
        ("place structure minecraft:village_plans ~ ~ ~", "Generated structure"),
        ("effect give @e[type=zombie,distance=..24] minecraft:slowneess 30 1",
         "Applied effect"),
    ):
        assert_has(lint(_scaffold(cmd, expect)), "R7.scaffold_id_unknown",
                   f"a typo'd registry id in {cmd!r}")


def test_a_selector_with_a_space_in_it_does_not_slide_the_id_check():
    """The positional index comes off a whitespace split, so NBT with a space
    inside a selector moves every argument after it. Judging whatever lands in
    the slot would be a false positive on a correct command — the exact failure
    mode this wave exists to stop — so a token that is not SHAPED like a
    resource id is skipped instead."""
    findings = lint(_scaffold(
        'effect give @e[type=zombie,nbt={CustomName:\'"big one"\'}] minecraft:speed 30',
        "Applied effect"))
    assert "R7.scaffold_id_unknown" not in fatal_rules(findings), \
        f"a shifted argument was judged as an id: {sorted(fatal_rules(findings))}"


def test_redteam_the_three_place_kinds_with_no_dump_are_still_skipped_with_a_note():
    """`place feature|jigsaw|template` name configured_feature, template_pool
    and structure templates — three registries data/mc/ does NOT carry. "Not
    checked" and "checked and fine" are still different answers."""
    findings = lint(_scaffold("place feature minecraft:ore_iron_upper ~ ~ ~", "Placed"))
    assert "R7.scaffold_id_unchecked" in note_rules(findings), \
        f"expected the unchecked note for `place feature`, got {sorted(rules(findings))}"
    assert not fatal_rules(findings), \
        f"`place feature` must not be refused: {sorted(fatal_rules(findings))}"


def test_redteam_scaffold_moving_the_spawn_point_is_at_least_a_note():
    """The runner owns the join point and every join-anchored probe is measured
    from where it lands, so this changes where a DEATH returns him without
    changing anything the registry states."""
    findings = lint(_scaffold("setworldspawn 0 64 0", "Set the world spawn point"))
    assert "R7.scaffold_spawn_knob" in note_rules(findings), \
        f"expected the spawn note, got {sorted(rules(findings))}"


# -- 11. the death guard that is really a paralysis guard -------------------

def test_redteam_death_guard_summing_jumps():
    """A stat guard SUMS its criteria, so [deaths, jump] max 0 disqualifies on
    the first jump — and it still counted as the stage's death guard."""
    findings = lint(stage(guards=[{
        "id": "no_death", "type": "stat",
        "criteria": ["minecraft.custom:minecraft.deaths",
                     "minecraft.custom:minecraft.jump"],
        "max": 0,
    }]))
    assert_has(findings, "R3.death_guard_impure", "deaths summed with jumps at max 0")
    assert_has(findings, "R3.no_death_guard_missing",
               "and it no longer counts as the death guard")


def test_redteam_a_pure_death_guard_still_satisfies_rule_three():
    assert_clean(lint(_guards()), "deaths alone at max 0")


def test_redteam_a_separate_jump_cap_beside_the_death_guard_is_fine():
    assert_clean(lint(_guards({"id": "no_flail", "type": "stat",
                               "criteria": ["minecraft.custom:minecraft.jump"],
                               "max": 40})),
                 "the split form the fix text asks for")


# -- 12. an expect string the verb can never produce ------------------------

def test_redteam_expect_a_verb_can_never_say():
    """Dies at rollout after three rcon retries, and reads like a lost
    connection rather than a scenario bug."""
    assert_has(lint(_scaffold("summon minecraft:cow ~ ~ ~", "Successfully filled")),
               "R7.scaffold_expect_impossible", "a fill reply expected from a summon")


def test_redteam_the_registrys_own_expects_all_pass():
    for cmd, expect in (
        ("execute at {player} run setblock ~2 ~ ~1 minecraft:crafting_table",
         "Changed the block"),
        ("execute at {player} run fill ~-3 64 ~-3 ~3 64 ~3 minecraft:stone", "filled"),
        ("execute at {player} run summon minecraft:cow ~-10 ~ ~-2", "Summoned"),
    ):
        assert_clean(lint(_scaffold(cmd, expect)), f"the registry's own expect {expect!r}")


def test_redteam_an_unlisted_verb_is_skipped_not_guessed_at():
    """`scoreboard` answers too many shapes to pin, so it is not in the table
    and must not be judged."""
    assert_clean(lint(_scaffold("scoreboard objectives add drill_probe dummy",
                                "Created new objective")),
                 "a verb with no reply table")


# -- 13. un-namespaced dead names in unchecked verbs ------------------------

def test_redteam_bare_dead_name_in_a_verb_with_no_positional_check():
    """`grass_path` is the pre-1.17 name of `dirt_path`, absent from the 26.2
    dump, and `item replace … with <item>` had no grammar."""
    assert_has(lint(_scaffold(
        "execute at {player} run item replace entity {player} armor.head with grass_path",
        "Replaced a slot")),
        "R7.scaffold_name_unknown", "a dead block name after `with`")


def test_redteam_the_live_name_in_the_same_slot_passes():
    assert_clean(lint(_scaffold(
        "execute at {player} run item replace entity {player} armor.head "
        "with minecraft:leather_helmet", "Replaced a slot")),
        "the current name in the same slot")


def test_redteam_a_name_shaped_token_in_an_ungrammared_verb_is_at_least_a_note():
    """The net under the verbs nobody has written a grammar for. A note, not a
    fatal: it can tell you a token is SHAPED like a 26.2 name and is not one,
    which is not the same as knowing it was meant to be a name."""
    findings = lint(_scaffold(
        "execute at {player} run data merge block ~ ~ ~ grass_path", "Modified"))
    assert "R7.scaffold_bare_name_suspect" in note_rules(findings), \
        f"expected the bare-name note, got {sorted(rules(findings))}"


def test_redteam_the_bare_name_note_does_not_fire_on_the_registry():
    findings, _ = L.lint(str(REGISTRY), str(TAXONOMY))
    assert not [f for f in findings if f.rule == "R7.scaffold_bare_name_suspect"], \
        "the bare-name sweep fires on a shipped scaffold"


def test_the_bare_name_note_asks_every_registry_not_just_three():
    """The second half of the id promotion. `fire_resistance` is a real mob
    effect written the way the game accepts it bare; while the dump carried
    blocks/items/entities only, the note called it a name that "is not one" —
    the elytra polarity, one severity down."""
    for cmd in ("effect give @e[type=zombie,distance=..24] fire_resistance 60 0",
                "effect give @e[type=zombie,distance=..24] slow_falling 60 0"):
        findings = lint(_scaffold(cmd, "Applied effect"))
        assert "R7.scaffold_bare_name_suspect" not in note_rules(findings), \
            f"a real mob effect was called name-shaped-but-not-a-name: {cmd!r}"
        assert not fatal_rules(findings), sorted(fatal_rules(findings))


# -- 14. budgets that are shape-legal and absurd (adv_budget_absurd) --------

def test_redteam_an_eleven_day_timeout():
    """An overnight sweep pays this wall clock, and the runner holds the lane
    for the whole timeout even after the turns are gone."""
    assert_has(lint(stage(budgets={"timeout_s": 999999, "max_turns": 1,
                                   "par_turns": None, "calibrated_from": None})),
               "R8.timeout_absurd", "timeout_s 999999")


def test_redteam_an_absurd_turn_budget():
    assert_has(lint(stage(budgets={"timeout_s": 900, "max_turns": 100000,
                                   "par_turns": None, "calibrated_from": None})),
               "R8.max_turns_absurd", "max_turns 100000")


def test_redteam_the_registrys_longest_budget_still_passes():
    assert_clean(lint(stage(budgets={"timeout_s": 1800, "max_turns": 90,
                                     "par_turns": 12,
                                     "calibrated_from": "stages-20260801-141657"})),
                 "the registry's own longest stage")


def test_redteam_night_wait_shaped_budgets_are_a_note_at_worst():
    """night_wait_t1 runs 900 s over 8 turns because waiting IS the drill. A
    ratio rule that refused it would delete the focus family."""
    findings = lint(stage(budgets={"timeout_s": 900, "max_turns": 8,
                                   "par_turns": 2,
                                   "calibrated_from": "stages-20260801-141657"}))
    assert not fatal_rules(findings), \
        f"a deliberate waiting budget went fatal: {sorted(fatal_rules(findings))}"


# -- 15. world.time versus a dawn milestone (fixture fx11_dawn_at_23900) ----

def _dawn(time: int) -> dict:
    world = copy.deepcopy(CLEAN_STAGE["world"])
    world["time"] = time
    return stage(world=world, milestones=[{"id": "survived_to_dawn", "type": "dawn",
                                           "target": 1, "completion": True}])


def test_redteam_a_clock_started_just_short_of_sunrise():
    """`dawn` counts sunrise wraps from the go signal, so world.time 23900
    completes it 100 ticks in — on the second poll of a motionless body."""
    assert_has(lint(_dawn(23900)), "R2.dawn_free_pass", "world.time 23900")


def test_redteam_the_registrys_own_dawn_stages_clear_the_floor():
    """respawn_recovery 13500, night_wait_t1 13000, build_hut_t1 9400."""
    for time in (13500, 13000, 9400):
        assert_lacks(lint(_dawn(time)), "R2.dawn_free_pass",
                     f"a real nightfall start at {time}")


# -- the blocker: completion predicates that are state counters -------------

def test_redteam_completion_on_play_time():
    """"He was still alive two minutes later" — combat_retreat and
    combat_drowned's shape."""
    assert_has(lint(_criteria("minecraft.custom:minecraft.play_time")),
               "R2.completion_state_counter", "play_time as the completion")


def test_redteam_completion_on_the_odometer():
    assert_has(lint(_criteria("minecraft.custom:minecraft.walk_one_cm")),
               "R2.completion_state_counter", "walk_one_cm as the completion")


def test_redteam_a_counter_hidden_inside_a_sum_is_still_the_completion():
    """ANY, not all: a sum containing play_time completes on the clock alone."""
    assert_has(lint(_criteria("minecraft.crafted:minecraft.wooden_pickaxe",
                              "minecraft.custom:minecraft.play_time")),
               "R2.completion_state_counter", "a counter summed with an outcome")


def test_redteam_completion_on_proximity_polls():
    assert_has(lint(with_companion(
                          milestones=[{"id": "followed", "type": "near", "radius": 6,
                                       "target": 14, "completion": True}])),
               "R2.completion_proximity", "the v9 `followed` shape")


def test_redteam_completion_on_the_world_clock_is_a_note_not_a_fatal():
    """The line the linter deliberately does not cross. night_wait_t1's
    capability IS waiting until morning; refusing the type would delete the
    focus family to catch shelter v7's mistake."""
    findings = lint(_dawn(13000))
    assert "R2.completion_clock_only" in note_rules(findings), \
        f"expected the clock note, got {sorted(rules(findings))}"
    assert not fatal_rules(findings), "a dawn completion must not be fatal by type"


def test_redteam_activity_counters_are_still_legal_as_telemetry_and_guards():
    """The rule is about the COMPLETION. `damage_taken` is a perfectly good
    guard and `play_time` is perfectly good telemetry."""
    findings = lint(stage(
        milestones=[
            {"id": "elapsed", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.play_time"], "target": 2400},
            copy.deepcopy(CLEAN_STAGE["milestones"][0]),
        ],
        guards=[
            {"id": "no_death", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
            {"id": "unhurt", "type": "stat",
             "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 12},
        ],
    ))
    assert_clean(findings, "counters as telemetry and as a guard cap")


def test_redteam_honest_outcome_counters_are_not_state_counters():
    """The complement is the point. These complete real stages today, and a
    rule that swept up every `minecraft.custom:` criterion would refuse
    herd_breed_t0."""
    for crit in ("minecraft.custom:minecraft.animals_bred",
                 "minecraft.custom:minecraft.sleep_in_bed",
                 "minecraft.custom:minecraft.mob_kills",
                 "minecraft.custom:minecraft.fish_caught"):
        assert_lacks(lint(_criteria(crit)), "R2.completion_state_counter",
                     f"{crit} is an outcome")


# --------------------------------------------------------------------------
# THE NAME UNIVERSE
#
# The rule that must be right in BOTH directions at once, so every test here
# comes in a pair: a real name must be ACCEPTED and a name-shaped non-name must
# be REFUSED. The first test is the measurement itself, because a comment
# claiming the numbers would rot.
# --------------------------------------------------------------------------

_REGISTRIES = json.loads(
    (REPO / "data" / "mc" / "registries.json").read_text(encoding="utf-8")
)["registries"]


def test_names_every_real_id_is_accepted_and_no_ghost_is():
    """Both directions, measured against every id in registries.json."""
    for kind, predicate, attribute in (
        ("item", _NAMES.is_item, "items"),
        ("block", _NAMES.is_block, "blocks"),
        ("entity_type", _NAMES.is_entity, "entities"),
    ):
        real = set(_REGISTRIES[kind])
        refused = sorted(name for name in real if not predicate(name))
        ghosts = sorted(set(getattr(_NAMES, attribute)) - real)
        assert not refused, (
            f"{len(refused)} real {kind} ids are refused by the linter "
            f"(e.g. {refused[:8]}) — a gate that rejects correct input is worse "
            "than the hole it closed"
        )
        assert not ghosts, (
            f"{len(ghosts)} ids the linter accepts are not in the {kind} registry "
            f"(e.g. {ghosts[:8]}) — a typo'd name would lint clean"
        )


def test_names_the_boats_that_blocked_the_water_family():
    """§9.4's blocker: every boat, raft, chest-boat and 6 minecarts were refused
    because `Names.entities` was the loot dump and boats drop their item in
    code. `water_ocean` is an 8-stage family and B1 (entity right-click) closed
    the day before."""
    for entity in ("oak_boat", "bamboo_raft", "spruce_chest_boat", "minecart",
                   "chest_minecart", "splash_potion", "lingering_potion"):
        assert _NAMES.is_entity(entity), f"{entity} is a real 26.2 entity type"
        assert_clean(lint(stage(actors=[{"summon": entity, "count": 1,
                                         "distance": [12, 12]}])),
                     f"an actor summoning a {entity}")


def test_names_the_items_and_blocks_that_were_refused():
    """88 spawn eggs, `dragon_breath`, `debug_stick`; the `wall_torch` family."""
    for item in ("zombie_spawn_egg", "cow_spawn_egg", "dragon_breath", "debug_stick"):
        assert _NAMES.is_item(item), f"{item} is a real 26.2 item"
    for block in ("wall_torch", "redstone_wall_torch", "skeleton_wall_skull",
                  "beetroots", "attached_pumpkin_stem"):
        assert _NAMES.is_block(block), f"{block} is a real 26.2 block"
    assert_clean(lint(_scaffold("setblock ~ ~ ~1 minecraft:wall_torch[facing=north]")),
                 "a scaffold placing a wall torch")
    assert_clean(lint(stage(kit={"inventory": ["zombie_spawn_egg:2"], "scaffold": []})),
                 "a kit handing a spawn egg")


def test_names_the_706_ghosts_are_refused():
    """The mirror error, and the worse one: recipe FILENAMES were swept into the
    item set, so a kit or a criterion could name one, lint clean, and read 0 for
    the whole rollout with nothing anywhere saying why."""
    for ghost in ("black_dye_from_wither_rose", "baked_potato_from_smoking",
                  "deepslate_brick_wall_from_deepslate_bricks_stonecutting",
                  "red_dye_from_tulip"):
        assert not _NAMES.is_item(ghost), f"{ghost} is a recipe filename, not an item"
        assert_has(lint(stage(kit={"inventory": [f"{ghost}:1"], "scaffold": []})),
                   "R7.kit_item_unknown", f"a kit handing the phantom {ghost}")
        assert_has(lint(_criteria(f"minecraft.crafted:minecraft.{ghost}")),
                   "R2.criterion_name_unknown", f"a criterion counting {ghost}")


def test_names_the_sheep_colour_loot_subtables_are_not_entity_types():
    """16 of the 17 phantom entity names: `entities/sheep/black` is a colour
    sub-table of the sheep loot table."""
    assert not _NAMES.is_entity("sheep/black")
    assert _NAMES.is_entity("sheep")


def test_names_item_and_block_are_not_nested():
    """154 real blocks have no item. `is_item` must be the ITEM registry alone,
    or the linter blesses a `give` that dies in preflight."""
    assert _NAMES.is_block("wall_torch") and not _NAMES.is_item("wall_torch")
    assert _NAMES.is_item("stick") and not _NAMES.is_block("stick")
    assert_has(lint(stage(kit={"inventory": ["wall_torch:1"], "scaffold": []})),
               "R7.kit_item_unknown", "a kit trying to give a block with no item")


def test_names_mobs_are_the_loot_dumps_entity_tables():
    """The one thing the loot dump is still read for. It is not an existence
    test — it is the living/not-living line rule 7's actor-platform check needs."""
    assert _NAMES.is_mob("zombie") and _NAMES.is_mob("cow")
    for not_a_mob in ("item", "experience_orb", "oak_boat", "arrow", "armor_stand"[:0] or "tnt"):
        assert not _NAMES.is_mob(not_a_mob), f"{not_a_mob} is not a living mob"


def test_names_the_linter_refuses_to_run_on_a_guessed_universe():
    """No fallback, on purpose: a gate quietly running on a reconstructed name
    set is the defect this wave exists to close."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("block_tags.json", "loot_tables.json", "recipes.json"):
            (pathlib.Path(tmp) / name).write_text(
                json.dumps({"version": "26.2", "tags": {}, "loot_tables": {},
                            "recipes": {}}))
        (pathlib.Path(tmp) / "VERSION").write_text("26.2\n")
        (pathlib.Path(tmp) / "registries.json").write_text(
            json.dumps({"version": "26.2", "sources": {}, "registries": {"block": []}}))
        try:
            L.load_names(tmp)
        except L.LintError as exc:
            assert "item" in str(exc)
        else:
            raise AssertionError("load_names accepted a registries.json with no items")


# --------------------------------------------------------------------------
# THE FOUR SCAFFOLD FALSE POSITIVES
# --------------------------------------------------------------------------

def test_effect_clear_may_state_its_own_reply():
    """`EXPECT_REPLIES["effect"]` must cover
    `commands.effect.clear.everything.success.*`, or an ordinary cleanup row
    is fatal for quoting the server correctly."""
    assert_clean(
        lint(_scaffold("effect clear @e[type=zombie,distance=..24]",
                       "Removed every effect")),
        "effect clear stating its own reply",
    )
    assert_clean(
        lint(_scaffold("effect clear @e[type=zombie,distance=..24] minecraft:speed",
                       "Removed effect")),
        "effect clear of one specific effect",
    )


def test_effect_expect_the_verb_still_cannot_say_is_still_fatal():
    """The passing twin above must not have widened the rule into a no-op.
    `took away` is pre-1.13 wording that matches no 26.2 translation key."""
    assert_has(lint(_scaffold("effect clear @e[type=zombie,distance=..24]",
                              "Took away every effect")),
               "R7.scaffold_expect_impossible", "an expect no 26.2 effect reply carries")


def test_time_query_sets_nothing():
    """`_scaffold_arguments` must not fall through to a fatal saying the row
    SETS the time when the argument is `query` — `time query daytime` is the
    read the runner's own dawn probe uses."""
    assert_clean(lint(_scaffold("time query daytime", "The time is")),
                 "time query")
    assert_has(lint(_scaffold("time set 13000", "Set the time to")),
               "R7.scaffold_world_knob", "time set is still a world knob")


def test_kill_by_tag_is_the_ordinary_teardown():
    """Nothing in this pipeline tags a PLAYER — the runner never issues
    `tag` and `tag` is not in KNOWN_COMMANDS — so a positive `tag=` cannot match
    the body."""
    for target in ("@e[tag=drill_prop,distance=..24]",
                   "@e[tag=drill_prop,type=!player]",
                   "@e[type=item,distance=..20]"):
        assert_clean(lint(_scaffold(f"kill {target}", "Killed")),
                     f"kill {target}")


def test_kill_that_can_reach_the_body_is_still_fatal():
    """The passing twin's other half. The literal-name case is deliberate and
    measured: EntitySelectorParser.parseNameOrUUID turns a bare token into a
    PLAYER name or a UUID (error key `argument.entity.invalid`, "Invalid name or
    UUID"), so `kill Companion` cannot mean a mob's CustomName — it means the
    companion bot."""
    for target in ("@e[distance=..24]", "@a", "@e[tag=!drill_prop]",
                   "{player}", "Companion"):
        assert_has(lint(_scaffold(f"kill {target}", "Killed")),
                   "R7.scaffold_kills_the_body", f"kill {target}")


def test_forceload_is_a_command_a_scaffold_may_run():
    """A cold chunk answers setblock/fill with "That position is not
    loaded", and forceload is mandatory for the nether and locate: sites, so
    the head must be in KNOWN_COMMANDS."""
    assert_clean(lint(_scaffold("forceload add ~-64 ~-64 ~64 ~64", "Marked")),
                 "forceload add")
    assert_clean(lint(_scaffold("forceload remove all", "Unmarked")),
                 "forceload remove all")
    assert_has(lint(_scaffold("forceload add ~-64 ~-64 ~64 ~64", "Chunks are ready")),
               "R7.scaffold_expect_impossible", "an expect forceload cannot say")


def test_expect_replies_are_the_servers_own_strings():
    """Every fragment in EXPECT_REPLIES must appear in a `commands.<head>.*`
    value of the server's own en_us.json. The table was written from memory once
    and was wrong in four places; this is what stops the fifth.

    Skipped (not failed) when the bundler jar is absent — it is gitignored, so a
    fresh checkout has no jar and the linter's own fallback is the hand table.
    """
    jar = REPO / "server" / "data" / "cache" / f"mojang_{_NAMES.version}.jar"
    if not jar.exists():
        print("      (skipped: no bundler jar on this box)")
        return
    import io as _io
    import zipfile
    with zipfile.ZipFile(jar) as bundler:
        inner = f"META-INF/versions/{_NAMES.version}/server-{_NAMES.version}.jar"
        with zipfile.ZipFile(_io.BytesIO(bundler.read(inner))) as server:
            lang = json.loads(server.read("assets/minecraft/lang/en_us.json"))
    # `tp` is an alias of `teleport` and has no keys of its own.
    aliases = {"tp": "teleport"}
    for head, fragments in L.EXPECT_REPLIES.items():
        prefix = f"commands.{aliases.get(head, head)}."
        values = [v.lower() for k, v in lang.items()
                  if k.startswith(prefix) and isinstance(v, str)]
        assert values, f"no {prefix}* keys in en_us.json"
        for fragment in fragments:
            assert any(fragment in value for value in values), (
                f"EXPECT_REPLIES[{head!r}] carries {fragment!r}, which no "
                f"commands.{head}.* string on this generation contains"
            )


# --------------------------------------------------------------------------
# THE SEMANTIC HOLES
# --------------------------------------------------------------------------

def _nether_stage(**overrides) -> dict:
    return stage(world=copy.deepcopy(NETHER_WORLD),
                 tags=["the_nether", "phase_bootstrap", "far_goal"], **overrides)


def test_advancement_already_granted_by_the_stages_own_dimension():
    """The runner ENTERS the dimension before
    the go signal, so `nether/root` — whose only criterion is a
    changed_dimension to the_nether — is granted on the empty trajectory. No
    layer of the gate could see it: `advancement query` does not exist and an
    unknown id answers `Test failed` exactly like an unearned one."""
    for adv in ("minecraft:nether/root", "minecraft:story/enter_the_nether"):
        assert_has(lint(_nether_stage(milestones=[
            {"id": "got_there", "type": "advancement", "advancement": adv,
             "target": 1, "completion": True}])),
            "R2.advancement_true_at_t0", f"{adv} on a stage that starts in the nether")


def test_advancement_already_granted_by_the_kit():
    """The sibling shape: any advancement whose criteria the stage's starting
    state already satisfies. `story/iron_tools` is one inventory_changed
    criterion on an iron pickaxe."""
    assert_has(
        lint(stage(kit={"inventory": ["iron_pickaxe:1"], "scaffold": []},
                   milestones=[{"id": "tooled", "type": "advancement",
                                "advancement": "minecraft:story/iron_tools",
                                "target": 1, "completion": True}])),
        "R2.advancement_true_at_t0", "a kit that hands the advancement's own item")


def test_advancement_the_same_ids_pass_when_the_stage_must_earn_them():
    """The passing twins, and they are the point: the rule must not refuse the
    portal family it exists to protect."""
    # nether/root on an OVERWORLD stage is the drill working: he has to get there.
    assert_clean(lint(_advancement("minecraft:nether/root")),
                 "nether/root on an overworld stage")
    # story/iron_tools with a kit that hands him a STONE pickaxe.
    assert_clean(
        lint(stage(kit={"inventory": ["stone_pickaxe:1"], "scaffold": []},
                   milestones=[{"id": "tooled", "type": "advancement",
                                "advancement": "minecraft:story/iron_tools",
                                "target": 1, "completion": True}])),
        "story/iron_tools with no iron pickaxe in the kit")
    # A tag-shaped item predicate is never claimed: story/mine_stone's criterion
    # is `#minecraft:stone_tool_materials`, and item-tag membership is not the
    # linter's to decide.
    assert_clean(
        lint(stage(kit={"inventory": ["cobblestone:8"], "scaffold": []},
                   milestones=[{"id": "stone", "type": "advancement",
                                "advancement": "minecraft:story/mine_stone",
                                "target": 1, "completion": True}])),
        "an item-tag criterion is not claimed either way")
    # And an advancement whose criteria are about ACTING is left alone entirely.
    assert_clean(lint(_advancement("minecraft:husbandry/breed_an_animal")),
                 "a criterion the linter cannot decide")


def test_advancement_reachability_says_so_when_it_cannot_check():
    """No criteria on disk ⇒ a note, never silence. Same discipline as the site
    and structure lists."""
    registry = {"registry_version": 999, "criteria_sets": copy.deepcopy(CRITERIA_SETS),
                "stages": [_advancement("minecraft:nether/root")]}
    linter = L.StageLinter(registry, _TAXONOMY, _NAMES, _SITES, _DIMENSIONS,
                           _STRUCTURES, _ADVANCEMENTS, _STATS, None, _SITE_RADII)
    assert_has(linter.run(), "R2.advancement_criteria_unavailable", "no criteria dump")


def _in_box(box: list, completion: bool = True) -> dict:
    milestones = [{"id": "arrived", "type": "in_box", "box": box, "target": 1,
                   "completion": completion}]
    if not completion:
        milestones.append(copy.deepcopy(CLEAN_STAGE["milestones"][0]))
    return stage(milestones=milestones)


def test_in_box_that_holds_the_join_point_is_proximity_forever_renamed():
    """`R2.completion_proximity` refuses the TYPE `near`; the identical metric
    written as a join-centred box must not slip past with no rule at all."""
    for box, what in (
        ([0, 0, 0, 0, 0, 0], "zero extents at the origin — a one-block box he stands in"),
        ([0, 0, 0, -8, 3, -8], "negative extents running back over the join point"),
        ([-20, -1, -20, 40, 8, 40], "the large join-centred box `near` becomes"),
        ([0, 1, 0, 2, 2, 2], "a box that only covers his head"),
    ):
        assert_has(lint(_in_box(box)), "R2.in_box_holds_the_join_point", what)


def test_in_box_where_he_has_to_go_still_passes():
    """The shipped shapes, verbatim: follow_show's pocket interior,
    follow_leader's arrival footprint, mine_descend's y-span 60 blocks down,
    desert_temple_reach's box out at the structure."""
    for box, what in (
        ([7, -1, -1, 3, 3, 5], "follow_show's pocket"),
        ([8, -1, 1, 4, 3, 4], "follow_leader's arrival footprint"),
        ([-20, -60, -20, 40, 40, 40], "mine_descend's underground box"),
        ([24, -32, 24, 15, 64, 15], "desert_temple_reach's box"),
        ([5, -1, -2, 5, 4, 5], "mine_round_trip's home box"),
    ):
        assert_clean(lint(_in_box(box)), what)


def test_in_box_telemetry_that_holds_the_join_point_is_a_note():
    findings = lint(_in_box([0, 0, 0, 4, 4, 4], completion=False))
    assert "R2.in_box_holds_the_join_point" in note_rules(findings), \
        f"expected a note on a telemetry milestone, got {sorted(rules(findings))}"
    assert not fatal_rules(findings), sorted(fatal_rules(findings))


def _pen_with_summons(summon_offsets: list[str], box: list, need: int = 2) -> dict:
    return stage(
        world={**copy.deepcopy(CLEAN_STAGE["world"]), "site": "farm:pen"},
        kit={"inventory": ["wheat:8"],
             "scaffold": [{"cmd": f"execute at {{player}} run summon minecraft:cow {o}",
                           "expect": "Summoned new"} for o in summon_offsets]},
        milestones=[{"id": "penned", "type": "entity_in_box", "box": box,
                     "entity": "cow", "need": need, "target": 6, "completion": True}],
    )


def test_entity_in_box_the_scaffold_already_filled():
    """The `need >= 1` rule closed the empty-box hole; this is the other one —
    the box is not empty, because the stage summoned the animals into it."""
    assert_has(lint(_pen_with_summons(["~8 ~ ~0", "~9 ~ ~1"], [7, 0, -2, 5, 3, 5])),
               "R2.entity_in_box_true_at_t0", "cows summoned inside the pen")


def test_entity_in_box_wide_enough_to_swallow_the_actor_ring():
    """Where a `near` completion goes when it is rewritten to dodge
    R2.completion_proximity: a box drawn wide enough to hold whatever the
    scaffold placed holds it at every angle the summon can draw, so the poll is
    true from t0 and standing still completes the drill."""
    assert_has(
        lint(stage(
            world={**copy.deepcopy(CLEAN_STAGE["world"]), "site": "arena:cover"},
            actors=[{"summon": "zombie", "count": 3, "distance": [16, 16],
                     "placement": "front"}],
            milestones=[{"id": "surrounded", "type": "entity_in_box",
                         "box": [-30, -4, -30, 60, 16, 60], "entity": "zombie",
                         "need": 1, "target": 12, "completion": True}])),
        "R2.entity_in_box_true_at_t0", "a box that swallows the whole actor ring")


def test_entity_in_box_that_only_overlaps_the_ring_is_left_to_the_sweep():
    """The other side of the same rule, and the reason it is not wider: whether
    a `ring` actor lands inside a partially-overlapping box is a property of the
    seed, not of the registry. Claiming it would be a fatal on a stage that is
    right in four worlds out of five."""
    assert_clean(
        lint(stage(
            world={**copy.deepcopy(CLEAN_STAGE["world"]), "site": "arena:flat",
                   "difficulty": "normal"},
            actors=[{"summon": "zombie", "count": 3, "distance": [12, 12],
                     "placement": "front"}],
            milestones=[{"id": "corralled", "type": "entity_in_box",
                         "box": [4, 0, 4, 10, 4, 10], "entity": "zombie",
                         "need": 1, "target": 12, "completion": True}])),
        "a box the ring only partly overlaps")


def test_entity_in_box_with_the_animals_on_the_far_side_passes():
    """herd_pen_t1's shipping geometry: the cows are summoned 8 blocks WEST and
    the pen is 7-12 blocks EAST, so leading them across is the drill."""
    assert_clean(lint(_pen_with_summons(["~-8 ~ ~-2", "~-8 ~ ~2"], [7, 0, -2, 5, 3, 5])),
                 "herd_pen_t1's geometry")
    # One cow inside a two-cow pen is a head start, not a free pass.
    assert_clean(lint(_pen_with_summons(["~8 ~ ~0", "~-8 ~ ~2"], [7, 0, -2, 5, 3, 5])),
                 "one of the two already in the pen")


def _combat(site: str, distance: list, placement: str = "front",
            summon: str = "zombie") -> dict:
    """A combat-shaped fixture. `difficulty: normal` is load-bearing, not taste.

    CLEAN_STAGE is peaceful (it is a shelter fixture), and 26.2 refuses
    `summon minecraft:zombie` outright on a peaceful world — "Monsters cannot be
    summoned in Peaceful difficulty" (caught by `R7.summon_refused_in_peaceful`).
    Every combat stage in the real registry carries `normal`, so the fixture
    follows them.
    """
    return stage(
        world={**copy.deepcopy(CLEAN_STAGE["world"]), "site": site,
               "difficulty": "normal"},
        actors=[{"summon": summon, "count": 3, "distance": distance,
                 "placement": placement}],
    )


def test_actor_summoned_past_the_prepared_platform():
    """An actor summoned past the prepared platform falls off prepared ground
    and out of the completion box's y-span — a drill that can read PASS on an
    empty trajectory."""
    assert_has(lint(_combat("arena:flat", [14, 14])), "R7.actor_off_the_platform",
               "arena_clear_t0's geometry before Reconcile repaired it")
    assert_has(lint(_combat("arena:flat", [12, 18], placement="ring")),
               "R7.actor_off_the_platform", "combat_retreat's ring, whose dmax is 18")
    assert_has(lint(_combat("flat_open", [12, 12])), "R7.actor_off_the_platform",
               "the 12-block honest-perception minimum on an ±8 platform")


def test_actors_inside_the_platform_pass():
    """Including the case the rule must not refuse: arena:cover was WIDENED to
    ±16 precisely so a 16 m ranged actor stands on prepared ground."""
    assert_clean(lint(_combat("arena:flat", [12, 12])), "combat_zombie_pack's repair")
    assert_clean(lint(_combat("arena:cover", [16, 16], summon="skeleton")),
                 "combat_skeleton_cover at arena:cover's own edge")
    # respawn_recovery's drop pile: 30-60 blocks out, and walking to it IS the
    # drill. An item entity does not suffocate, drown or fall to its death.
    assert_clean(lint(stage(actors=[{"summon": "item", "count": 1,
                                     "distance": [30, 60]}])),
                 "an item pile far off the platform")
    # No platform to measure against ⇒ no claim.
    assert_clean(lint(stage(world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                   "site": "locate:desert_pyramid",
                                   "difficulty": "normal"},
                            actors=[{"summon": "zombie", "count": 1,
                                     "distance": [12, 30]}])),
                 "a locate: site has no prepared platform")


def test_actors_are_checked_on_a_stage_with_no_kit():
    """Actor checks (summon names, placement) must run even on a stage with
    no kit — they must not sit behind an `if kit is None: return`."""
    kitless = _combat("arena:flat", [14, 14])
    del kitless["kit"]
    assert_has(lint(kitless), "R7.actor_off_the_platform", "actors on a kitless stage")
    kitless = stage(actors=[{"summon": "zomble", "count": 1, "distance": [12, 12]}])
    del kitless["kit"]
    assert_has(lint(kitless), "R7.actor_summon_unknown", "a typo'd summon, no kit")


def test_the_companion_needs_a_platform_too():
    """The runner enforces the 10..12 band against arena:flat's ±12 edge and
    nothing checks it against the site the stage actually names."""
    assert_has(lint(stage(companion=COMPANION)), "R7.actor_off_the_platform",
               "a companion at 10 on flat_open's ±8 platform")
    assert_clean(lint(with_companion()), "the same companion on arena:flat")
    assert_clean(lint(with_companion(merge(COMPANION, place=[-10, 0]))),
                 "follow_leader's world-axis placement")


def test_site_radii_come_from_the_runner():
    """Parsed out of build_site()'s own platform fills, never restated — the
    same contract as the site, dimension and structure lists."""
    radii = L.load_site_radii()
    assert radii, "could not parse build_site()'s platform fills"
    assert radii["flat_open"] == 8 and radii["arena:flat"] == 12 \
        and radii["arena:cover"] == 16, radii
    # Delegating arms inherit: arena:shore and farm:pen build arena:flat first.
    assert radii["arena:shore"] == 12 and radii["farm:pen"] == 12, radii
    # Sites with no platform fill are ABSENT rather than guessed at.
    assert "locate:desert_pyramid" not in radii and "locate:<structure>" not in radii


def test_a_kit_that_hands_him_what_the_completion_counts():
    """Invisible to both halves of the gate: a stat-criteria objective is
    event-driven, so it reads 0 at t0 even when his inventory is already full of
    the item, and --dry-scaffold therefore sees nothing."""
    assert_has(
        lint(stage(kit={"inventory": ["raw_iron:3"], "scaffold": []},
                   milestones=[{"id": "ore", "type": "stat",
                                "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                                "target": 3, "completion": True}])),
        "R2.completion_paid_by_the_kit", "mine_ore_in_sight_t0 with the ore in the kit")


def test_a_kit_head_start_below_the_target_is_not_a_free_pass():
    """The passing twin, and the reason the rule compares COUNTS: a rung that
    hands one seed and counts ten wheat is an ordinary ladder step."""
    assert_clean(
        lint(stage(kit={"inventory": ["raw_iron:2"], "scaffold": []},
                   milestones=[{"id": "ore", "type": "stat",
                                "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                                "target": 3, "completion": True}])),
        "two in the kit against a target of three")
    # …and the shipped shape: a stone pickaxe and torches, counting raw_iron.
    assert_clean(
        lint(stage(kit={"inventory": ["stone_pickaxe:1", "torch:8"], "scaffold": []},
                   milestones=[{"id": "ore", "type": "stat",
                                "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
                                "target": 3, "completion": True}])),
        "mine_ore_in_sight_t0's real kit")
    # `used:` is deliberately untouched — a shelter drill hands him the dirt it
    # counts, and that is the drill working.
    assert_clean(
        lint(stage(kit={"inventory": ["dirt:64"], "scaffold": []},
                   milestones=[{"id": "walls", "type": "stat",
                                "criteria": ["minecraft.used:minecraft.dirt"],
                                "target": 8, "completion": True}])),
        "a shelter kit handing the dirt it counts as placed")


# --------------------------------------------------------------------------
# THE SCAFFOLD CHECKER
#
# Closing a name hole here has repeatedly opened a refusal on CORRECT input,
# and the cause is structural: fixtures in the red-team suites test
# MILESTONES and GUARDS, not a scaffold COMMAND ROW. So the scaffold checker
# is the one part of the gate that is easiest to harden blind.
#
# `train/tests/fixtures/scaffold_corpus.json` (150 correct rows / 30 that must
# be refused, driven by test_scaffold_corpus.py) is the measuring instrument.
# This section is the per-RULE half of the same net: every rule below has BOTH
# twins, because a gate that rejects correct input is worse than the hole it
# closed.
# --------------------------------------------------------------------------

def _hostile(cmd: str, expect: str = "Summoned") -> dict:
    """`_scaffold` on a world a monster can actually be summoned into."""
    return stage(kit={"inventory": ["dirt:64"],
                      "scaffold": [{"cmd": cmd, "expect": expect}]},
                 world={**copy.deepcopy(CLEAN_STAGE["world"]),
                        "difficulty": "normal"})


# -- 1. item component ids: the BLOCKER ---------------------------

def test_components_the_whole_enchanted_gear_family_lints_clean():
    """`give … minecraft:diamond_sword[minecraft:enchantments={…}]` was fatal
    TWICE — on the component and again on the enchantment, which is in the
    linter's own dump. 110 of 111 real data_component_type ids were refused, so
    brew_enchant was unauthorable and no kit could hand damaged or named gear."""
    for cmd in (
        'give {player} minecraft:diamond_sword[minecraft:enchantments='
        '{"minecraft:sharpness":2}] 1',
        "give {player} minecraft:iron_pickaxe[minecraft:damage=5] 1",
        "give {player} minecraft:diamond_pickaxe[minecraft:max_damage=64] 1",
        'give {player} minecraft:potion[minecraft:potion_contents='
        '{potion:"minecraft:swiftness"}] 1',
        'give {player} minecraft:bow[minecraft:custom_name=\'{"text":"Old Bow"}\'] 1',
        'give {player} minecraft:iron_helmet[minecraft:lore=[\'{"text":"dented"}\']] 1',
        'give {player} minecraft:enchanted_book[minecraft:stored_enchantments='
        '{"minecraft:efficiency":3}] 1',
        "give {player} minecraft:firework_rocket[minecraft:fireworks="
        "{flight_duration:3}] 32",
    ):
        assert not fatal_rules(lint(_scaffold(cmd, "Gave"))), \
            f"correct component row refused: {cmd} -> {sorted(fatal_rules(lint(_scaffold(cmd, 'Gave'))))}"


def test_components_are_checked_on_every_verb_not_only_give():
    """A per-verb fix would have covered `give` and silently missed the slot
    form, which is how the elytra family hands a WORN item."""
    for cmd in (
        "item replace entity {player} weapon.mainhand with minecraft:golden_axe"
        '[minecraft:enchantments={"minecraft:unbreaking":1}]',
        "item replace entity {player} armor.chest with minecraft:elytra"
        "[minecraft:damage=100]",
    ):
        assert not fatal_rules(lint(_scaffold(cmd, "Replaced a slot"))), \
            f"correct component row refused on `item`: {cmd}"


def test_components_a_typo_in_the_component_id_is_still_fatal():
    assert_has(
        lint(_scaffold('give {player} minecraft:iron_pickaxe[minecraft:enchantmets='
                       '{"minecraft:sharpness":2}] 1', "Gave")),
        "R7.scaffold_component_unknown", "a misspelled data_component_type")


def test_components_a_typo_inside_the_payload_is_still_fatal():
    """The payload of `enchantments` is a map of ENCHANTMENT ids, and the rule
    says so — which is why widening the component check did not cost this."""
    assert_has(
        lint(_scaffold('give {player} minecraft:diamond_sword[minecraft:enchantments='
                       '{"minecraft:sharpnes":2}] 1', "Gave")),
        "R7.scaffold_id_unknown", "a misspelled enchantment inside a component")


def test_components_an_id_in_no_registry_at_all_is_still_fatal():
    """The payloads with no stated registry are asked the widest question the
    dump can answer, not waved through."""
    assert_has(
        lint(_scaffold('give {player} minecraft:potion[minecraft:potion_contents='
                       '{potion:"minecraft:swiftnes"}] 1', "Gave")),
        "R7.scaffold_name_unknown", "a misspelled potion inside potion_contents")


# -- 2. NBT payloads are asked the widest question ---------------------------

def test_nbt_payload_ids_come_from_the_registry_their_key_implies():
    """villager_profession is 15 ids and is reachable ONLY through NBT, so the
    block/item/entity union refused `minecraft:farmer` on a correct summon."""
    assert not fatal_rules(lint(_hostile(
        "execute at {player} run summon minecraft:villager ~-6 ~ ~2 "
        '{VillagerData:{profession:"minecraft:farmer",level:2}}'))), \
        "a real villager profession was refused"
    assert not fatal_rules(lint(_hostile(
        "execute at {player} run summon minecraft:villager ~-6 ~ ~-2 "
        '{VillagerData:{profession:"minecraft:librarian",level:1},'
        "PersistenceRequired:1b}"))), "a real villager profession was refused"


def test_nbt_payload_a_typo_is_still_fatal():
    assert_has(lint(_hostile(
        "execute at {player} run summon minecraft:villager ~-6 ~ ~2 "
        '{VillagerData:{profession:"minecraft:farmr",level:2}}')),
        "R7.scaffold_name_unknown", "a misspelled profession inside NBT")


# -- 3. tags outside the block namespace --------------------------

def test_tags_every_namespace_is_read_not_only_block():
    """Real 26.2 tags outside the block namespace — entity_type, item,
    damage_type, enchantment — must not be refused for not being block tags.
    They are on disk in data/mc/tags.json."""
    for cmd, expect in (
        ("kill @e[type=#minecraft:skeletons,distance=..24]", "Killed"),
        ("clear {player} #minecraft:cow_food", "Removed"),
        ("locate structure #minecraft:village", "The nearest"),
        ("execute at {player} run fill ~-1 ~ ~-1 ~1 ~2 ~1 minecraft:air replace "
         "#minecraft:leaves", "filled"),
    ):
        assert not fatal_rules(lint(_hostile(cmd, expect))), \
            f"a real tag was refused: {cmd} -> {sorted(fatal_rules(lint(_hostile(cmd, expect))))}"


def test_tags_a_typo_is_still_fatal_and_names_the_right_registry():
    """A tag-typo message must name the registry it actually consulted, not
    a generic "block tag" that sends the reader to the wrong one."""
    findings = lint(_hostile("kill @e[type=#minecraft:skeltons,distance=..24]", "Killed"))
    assert_has(findings, "R7.scaffold_tag_unknown", "a misspelled entity tag")
    message = [f.message for f in findings if f.rule == "R7.scaffold_tag_unknown"][0]
    assert "entity_type tag" in message, message
    assert_has(lint(_hostile("clear {player} #minecraft:cow_fud", "Removed")),
               "R7.scaffold_tag_unknown", "a misspelled item tag")
    assert_has(lint(_scaffold("execute at {player} run fill ~-1 ~ ~-1 ~1 ~2 ~1 "
                              "minecraft:air replace #minecraft:leafs", "filled")),
               "R7.scaffold_tag_unknown", "a misspelled block tag")


def test_without_tags_json_the_linter_says_it_could_not_check():
    """The degradation, and it is the whole point of the rule: on a checkout
    with `block_tags.json` alone, "not a block tag" and "not a tag" are
    different statements, and answering the second with the first is how real
    tags get refused. So a poorer dump costs NOTES, never fatals."""
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as poor_dir:
        for name in ("block_tags.json", "loot_tables.json", "registries.json",
                     "stats.json", "VERSION"):
            src = REPO / "data" / "mc" / name
            (pathlib.Path(poor_dir) / name).write_bytes(src.read_bytes())
        poor = L.load_names(poor_dir)
        assert not poor.has_every_tag_namespace(), "the poor dump is not poor"

        def lint_poor(st):
            registry = {"registry_version": 999,
                        "criteria_sets": copy.deepcopy(CRITERIA_SETS),
                        "stages": [copy.deepcopy(st)]}
            return L.StageLinter(registry, _TAXONOMY, poor, _SITES, _DIMENSIONS,
                                 _STRUCTURES, None, _STATS, None, _SITE_RADII).run()

        for cmd, expect in (
            ("kill @e[type=#minecraft:skeletons,distance=..24]", "Killed"),
            ("clear {player} #minecraft:cow_food", "Removed"),
            ("locate structure #minecraft:village", "The nearest"),
        ):
            findings = lint_poor(_scaffold(cmd, expect))
            assert not fatal_rules(findings), \
                f"a poorer dump refused a real tag: {cmd} -> {sorted(fatal_rules(findings))}"
            assert "R7.scaffold_tag_unchecked" in note_rules(findings), \
                f"a poorer dump passed silently: {cmd}"
        # …and the same discipline for the monster list, which comes off the jar.
        findings = lint_poor(_scaffold(
            "execute at {player} run summon minecraft:zombie ~10 ~ ~0", "Summoned"))
        assert not fatal_rules(findings), sorted(fatal_rules(findings))
        assert "R7.monster_list_unavailable" in note_rules(findings), \
            sorted(note_rules(findings))


def test_tags_the_dump_carries_every_namespace():
    """The measurement behind the rule, so a shrunken dump is a test failure
    rather than a silently weaker gate."""
    assert _NAMES.tag_namespace("entity_type"), "no entity_type tags"
    assert _NAMES.tag_namespace("item"), "no item tags"
    assert _NAMES.tag_namespace("structure"), "no worldgen/structure tags"
    assert "skeletons" in _NAMES.tag_namespace("entity_type")
    assert "cow_food" in _NAMES.tag_namespace("item")
    assert "village" in _NAMES.tag_namespace("structure")
    assert _NAMES.tag_expands_to("entity_type", "skeletons") == frozenset(
        {"skeleton", "stray", "wither_skeleton", "skeleton_horse", "bogged", "parched"})


def test_a_hash_in_a_score_holder_position_is_not_a_tag():
    """`#box` is a FAKE PLAYER — run_stages.sh:2246-2247's own box counter. The
    leading `#` is what keeps it out of the player namespace, and reading it as
    a tag refused two rows the runner issues on every probe."""
    for cmd, expect in (
        ("scoreboard players set #box sbox 0", "Set"),
        ("scoreboard players get #box sbox", "has"),
        ("execute store result score #box sbox positioned 10 64 -20 if entity "
         "@e[type=minecraft:cow,dx=6,dy=4,dz=6]", "Test"),
        # …and behind an `execute` prefix, where the sweep must read the INNER
        # verb: `tokens[0]` is `execute`, which misses the score-holder arm.
        ("execute in minecraft:overworld run scoreboard players get #box sbox", "has"),
    ):
        assert not fatal_rules(lint(_scaffold(cmd, expect))), \
            f"a score holder was read as a tag: {cmd}"
    # The same fix on the other side: `clear`'s item namespace survives a prefix.
    assert_clean(lint(_scaffold("execute at {player} run clear {player} "
                                "#minecraft:cow_food", "Removed")),
                 "an item tag behind an execute prefix")
    assert_has(lint(_scaffold("execute at {player} run clear {player} "
                              "#minecraft:cow_fud", "Removed")),
               "R7.scaffold_tag_unknown", "…and a typo in it is still fatal")


# -- 4. a space inside a selector ---------------------------------

def test_split_args_keeps_a_bracketed_argument_whole():
    """26.2's EntitySelectorParser calls skipWhitespace, so the space is legal
    and the argument is ONE token. The whitespace split cut it in half."""
    assert L.split_args("kill @e[distance=..24, tag=drill_prop]") == \
        ["kill", "@e[distance=..24, tag=drill_prop]"]
    assert L.split_args('summon minecraft:zombie ~ ~ ~ {CustomName:\'"big one"\'}') == \
        ["summon", "minecraft:zombie", "~", "~", "~", '{CustomName:\'"big one"\'}']
    assert L.split_args("fill 0 64 0 1 64 1 minecraft:stone") == \
        ["fill", "0", "64", "0", "1", "64", "1", "minecraft:stone"]


def test_kill_with_a_space_before_the_narrowing_term_is_the_ordinary_teardown():
    """Delete the space and the identical row linted clean — that was the tell.
    The message also quoted a TRUNCATED selector back at the author."""
    assert_clean(lint(_scaffold("kill @e[distance=..24, tag=drill_prop]", "Killed")),
                 "a tag-narrowed teardown with a space in it")
    assert_clean(lint(_scaffold("kill @e[distance=..24, type=!player]", "Killed")),
                 "a type-negated teardown with a space in it")


def test_kill_narrowed_by_an_entity_tag_cannot_reach_the_body():
    """`type=(?!!)([a-z_:]+)` could not match a `#`, so the selector was judged
    un-narrowed as well as tag-refused: TWO wrong findings on one correct row.
    `#minecraft:skeletons` provably holds no player."""
    assert_clean(lint(_hostile("kill @e[type=#minecraft:skeletons,distance=..24]",
                               "Killed")),
                 "a kill narrowed to an entity tag")


def test_kill_that_can_still_reach_the_body_is_still_fatal_with_a_space():
    """The passing twins above must not have bought a hole: a selector whose
    only extra term is a LIMIT narrows nothing."""
    assert_has(lint(_scaffold("kill @e[distance=..24, limit=3]", "Killed")),
               "R7.scaffold_kills_the_body", "a space with no narrowing behind it")
    assert_has(lint(_scaffold("kill @a[distance=..24, tag=drill_prop]", "Killed")),
               "R7.scaffold_kills_the_body", "@a is players by definition")


# -- 5. a run-less `execute` is a vanilla TEST ------------------------------

def test_execute_with_a_condition_and_no_run_is_a_legal_test():
    """`execute if block <pos> <block>` answers 'Test passed'/'Test failed' and
    is the shape of six probes the runner owns — block_at, blocks_clear,
    in_box, entity_in_box and the only working advancement read. All six were
    fatal `R7.scaffold_cmd_parse`."""
    for cmd in (
        "execute if block 800 80 800 minecraft:obsidian",
        "execute if block 12 64 -30 #minecraft:logs",
        "execute unless block 12 63 -30 minecraft:air",
        "execute positioned 10 64 -20 if entity @a[name={player},dx=4,dy=3,dz=4]",
        "execute if entity @a[name={player},advancements="
        "{minecraft:story/mine_stone=true}]",
    ):
        assert not fatal_rules(lint(_scaffold(cmd, "Test"))), \
            f"a legal execute test was refused: {cmd} -> {sorted(fatal_rules(lint(_scaffold(cmd, 'Test'))))}"


def test_execute_with_neither_run_nor_a_condition_is_still_fatal():
    """The failing twin, unchanged: a chain that only positions itself reaches
    the server and does nothing."""
    assert_has(lint(_scaffold("execute at {player} setblock ~2 ~ ~1 "
                              "minecraft:crafting_table")),
               "R7.scaffold_cmd_parse", "an execute chain that never runs anything")
    assert_has(lint(_scaffold("execute at {player} positioned ~ ~ ~", "Test")),
               "R7.scaffold_cmd_parse", "an execute chain with no verb at all")


def test_the_block_predicate_still_names_a_real_block():
    """Admitting the shape must not admit the name: `if block` is a positional
    check like `setblock`'s."""
    assert_has(lint(_scaffold("execute if block 12 64 -30 minecraft:obsidain", "Test")),
               "R7.scaffold_name_unknown", "a misspelled block in a predicate")
    assert_has(lint(_scaffold("execute if block 12 64 -30 #minecraft:logz", "Test")),
               "R7.scaffold_tag_unknown", "a misspelled tag in a predicate")


def test_a_selector_advancement_is_checked_against_the_advancement_list():
    """The one predicate with no downstream catcher of ANY kind: an unknown id
    and an unearned one both answer 'Test failed'."""
    assert_clean(lint(_scaffold("execute if entity @a[name={player},advancements="
                                "{minecraft:story/mine_stone=true}]", "Test")),
                 "a real advancement in a selector")
    assert_has(lint(_scaffold("execute if entity @a[name={player},advancements="
                              "{minecraft:story/mine_ston=true}]", "Test")),
               "R7.scaffold_advancement_unknown", "a misspelled advancement in a selector")


# -- 6. `execute in <dimension>`: the universe that was never consulted ------

def test_execute_in_names_a_dimension_and_the_three_of_them_pass():
    """load_dimensions() has been in this file since B2 landed and nothing asked
    it about a scaffold row, so enter_dimension()'s own join move was fatal
    `R7.scaffold_name_unknown` — a dimension is in no block/item/entity registry."""
    for cmd, expect in (
        ("execute in minecraft:the_nether run setblock -12 73 -24 minecraft:netherrack",
         "Changed the block"),
        ("execute in minecraft:the_nether run tp {player} -12 74 -24", "Teleported"),
        ("execute in minecraft:the_end run setblock 100 50 0 minecraft:end_stone",
         "Changed the block"),
        ("execute in minecraft:overworld run forceload add -40 -40 -8 -8", "loaded"),
    ):
        assert not fatal_rules(lint(_scaffold(cmd, expect))), \
            f"a real dimension was refused: {cmd}"


def test_execute_in_a_dimension_that_does_not_exist_is_fatal():
    assert_has(lint(_scaffold("execute in minecraft:the_aether run setblock 0 64 0 "
                              "minecraft:stone")),
               "R7.scaffold_dimension_unknown", "a dimension the server does not have")


def test_execute_in_the_end_is_wider_than_world_dimension_deliberately():
    """Two different questions. `world.dimension` needs a site builder and a
    join (the_end is blocker B6 and the runner refuses it); `execute in` only
    redirects one command, and probe_structures.sh archived `locate` answering
    in all three."""
    assert "the_end" not in (_DIMENSIONS or set()), \
        "the runner now reaches the_end — re-read this test's premise"
    assert_clean(lint(_scaffold("execute in minecraft:the_end run locate structure "
                                "minecraft:end_city", "The nearest")),
                 "a scaffold row naming a dimension no stage may declare")


# -- 7. verbs admitted as scaffold commands ---------------------------------

def test_the_nine_new_verbs_are_scaffold_commands():
    """Each one is either a pure READ or a premise the drill already assumes,
    and each was `R7.scaffold_cmd_unknown` before being admitted — the same
    shape `forceload` was in."""
    for cmd, expect in (
        ("clear {player}", "Removed"),
        ("tick query", "Target tick rate"),
        ("execute positioned -51 64 -24 run locate structure minecraft:mineshaft",
         "The nearest"),
        ("locate biome minecraft:soul_sand_valley", "The nearest"),
        ("experience add {player} 30 levels", "Gave"),
        ("tag @e[type=minecraft:cow,distance=..24] add drill_prop", "Added tag"),
        ("damage {player} 4 minecraft:fall", "Applied"),
        ("ride {player} mount @e[type=minecraft:oak_boat,limit=1,sort=nearest]",
         "started riding"),
        ("ride {player} dismount", "stopped riding"),
        ("gamemode survival {player}", "game mode"),
        ("advancement revoke {player} everything", "Revoked"),
    ):
        assert not fatal_rules(lint(_scaffold(cmd, expect))), \
            f"{cmd!r} -> {sorted(fatal_rules(lint(_scaffold(cmd, expect))))}"


def test_a_command_the_server_does_not_have_is_still_fatal():
    """The failing twin of the severity split.

    KNOWN_COMMANDS must not be treated as a closed list: 26.2 ships far more
    root commands than lint_stages.py models by shape, so a real command the
    linter simply doesn't model must not be fatal on sight. The guarantee
    that actually matters, and the one this pins, is narrower: a verb THE
    SERVER DOES NOT HAVE stays fatal.
    """
    for cmd in ("setblok ~ ~ ~ minecraft:stone",   # typo of a modelled verb
                "mine_block ~ ~ ~",                # a retired emil tool name
                "worldbordr set 40",               # typo of a real verb
                "grant_advancement {player} all"):  # invented
        assert_has(lint(_scaffold(cmd, "Set")), "R7.scaffold_cmd_unknown",
                   f"{cmd!r} does not exist on 26.2")


def test_a_real_command_the_linter_does_not_model_is_a_note_not_a_fatal():
    """The passing twin, and the whole point of the split.

    These are all real 26.2 roots that no shape check covers. Before the split
    every one was fatal, which is what blocked brew_enchant (`enchant`),
    biome-conditioned drills (`fillbiome`) and loot-table kits (`loot`). They may
    be unchecked; they may not be refused.
    """
    for cmd, expect in (
        ("enchant {player} minecraft:sharpness 1", "Applied enchantment"),
        ("attribute {player} minecraft:movement_speed base set 0.1", "base value"),
        ("loot give {player} loot minecraft:blocks/oak_log", "Gave"),
        ("fillbiome 10 60 -25 20 70 -15 minecraft:plains", "Biomes set"),
        ("worldborder set 40", "Set the world border"),
        ("spreadplayers ~ ~ 5 10 false @e[type=minecraft:cow]", "Spread"),
    ):
        findings = lint(_scaffold(cmd, expect))
        assert not fatal_rules(findings), \
            f"{cmd!r} is a real 26.2 command -> {sorted(fatal_rules(findings))}"
        assert_has(findings, "R7.scaffold_cmd_unchecked",
                   f"{cmd!r} should be passed through with a note")


def test_locate_and_damage_arguments_name_their_own_registries():
    """Admitting the verb must not admit the name."""
    assert_has(lint(_scaffold("locate structure minecraft:mineshoft", "The nearest")),
               "R7.scaffold_id_unknown", "a misspelled structure")
    assert_has(lint(_scaffold("locate biome minecraft:soul_sand_vally", "The nearest")),
               "R7.scaffold_id_unknown", "a misspelled biome")
    assert_has(lint(_scaffold("damage {player} 4 minecraft:fal", "Applied")),
               "R7.scaffold_id_unknown", "a misspelled damage type")


def test_tick_query_reads_and_tick_rate_is_refused():
    """CAUTION written into a rule: `tick rate` routes around STAGE_TICK_BOOST's
    family allowlist, x20 ceiling and probe stamp (run_stages.sh:464-483), so
    the batch would be timed against a world speed nothing recorded."""
    assert_clean(lint(_scaffold("tick query", "Target tick rate")), "a pure clock read")
    for cmd in ("tick rate 200", "tick freeze", "tick sprint 1000", "tick step 40"):
        assert_has(lint(_scaffold(cmd, "tick")), "R7.scaffold_tick_rate",
                   f"{cmd!r} moves the server clock")


def test_damage_is_a_hazard_and_not_an_execution():
    """Same direction as portal_cast_t0's lava — but a hazard leaves him alive
    to answer it. The body is joined and held when the scaffold runs."""
    assert_clean(lint(_hostile("damage {player} 4 minecraft:fall", "Applied")),
                 "a survivable hazard")
    assert_has(lint(_hostile("damage {player} 1000 minecraft:generic", "Applied")),
               "R7.scaffold_kills_the_body", "a lethal amount aimed at the body")
    assert_has(lint(_hostile("damage {player} 20 minecraft:generic", "Applied")),
               "R7.scaffold_kills_the_body", "exactly a full health bar")
    assert_clean(lint(_hostile("damage @e[type=minecraft:cow,limit=1] 1000 "
                               "minecraft:generic", "Applied")),
                 "the same amount aimed at a mob")


def test_gamemode_may_assert_survival_and_nothing_else():
    """`survival` is the mode every drill already assumes. The other three are a
    difficulty knob the registry does not state: creative pays any acquisition
    completion outright, spectator makes him invulnerable, adventure silently
    removes his ability to break blocks."""
    assert_clean(lint(_scaffold("gamemode survival {player}", "game mode")),
                 "asserting the mode the drill assumes")
    for mode in ("creative", "spectator", "adventure"):
        assert_has(lint(_scaffold(f"gamemode {mode} {{player}}", "game mode")),
                   "R7.scaffold_gamemode", f"gamemode {mode}")
    assert_has(lint(_scaffold("gamemode sandbox {player}", "game mode")),
               "R7.scaffold_arg_shape", "a mode that is not one")


def test_advancement_may_revoke_and_may_not_grant():
    """`revoke` is the ONLY scaffold-side answer to clearing inherited state so
    an advancement completion cannot read true at t0. Granting is the
    scaffold paying part of the drill, and nothing downstream can see it:
    `advancement query` does not exist."""
    assert_clean(lint(_scaffold("advancement revoke {player} everything", "Revoked")),
                 "clearing inherited advancement state")
    assert_has(lint(_scaffold("advancement grant {player} everything", "Granted")),
               "R7.scaffold_advancement_granted", "granting the body advancements")
    assert_clean(lint(_scaffold("advancement grant @e[type=minecraft:cow] everything",
                                "Granted")),
                 "a grant that cannot reach a player")


# -- 8. the gamerule allowlist (the contested pair, decided explicitly) -----

def test_the_three_gamerules_with_no_gameplay_effect_are_allowed():
    """DECIDED, not widened by reflex. run_stages.sh:2308-2309 issues two of
    these three as its OWN first commands, `gamerule` has no home in the
    registry's `world` block, and all three change who hears the console rather
    than the world. rcon still gets its replies — the runner has always sent
    them."""
    for rule in sorted(L.GAMERULES_WITH_NO_GAMEPLAY_EFFECT):
        assert_clean(lint(_scaffold(f"gamerule {rule} false", "is now set to")),
                     f"gamerule {rule}")


def test_every_other_gamerule_is_still_refused():
    """The failing twin, and the reason the allowlist is a LIST: each of these
    hands the trajectory the thing its drill measures, invisibly, for every
    rollout of the batch."""
    for rule in ("keep_inventory", "do_daylight_cycle", "mob_griefing",
                 "natural_regeneration", "do_mob_spawning"):
        assert_has(lint(_scaffold(f"gamerule {rule} true", "is now set to")),
                   "R7.scaffold_gamerule", f"gamerule {rule}")
    assert L.GAMERULES_WITH_NO_GAMEPLAY_EFFECT < _NAMES.registry("game_rule"), \
        "the allowlist must be a subset of the server's own 59 rules"


def test_a_gamerule_name_the_server_does_not_have_is_reported_as_such():
    """Additive: an unknown NAME and a rule a scaffold may not set are two
    different statements. Names are snake_case on this generation."""
    findings = lint(_scaffold("gamerule keepInventory true", "is now set to"))
    assert_has(findings, "R7.scaffold_arg_shape", "camelCase is a syntax error on 26.2")
    assert_has(findings, "R7.scaffold_gamerule", "…and it is still a gamerule row")


# -- 9. forceload's truncated reply table -----------------------------------

def test_forceload_can_answer_loaded():
    """The reply is "Marked 4 chunks … to be force loaded" and the table stored
    the token "marked", so `expect: "loaded"` — the row run_stages.sh:1998 ships
    — matched nothing in either direction."""
    assert_clean(lint(_scaffold("forceload add -170 293 -150 313", "loaded")),
                 "forceload's own reply fragment")
    assert_clean(lint(_scaffold("forceload remove -170 293 -150 313", "Unmarked")),
                 "the removal reply")
    assert_clean(lint(_scaffold("forceload query -170 293", "force loading")),
                 "the query reply")


def test_forceload_still_cannot_answer_teleported():
    assert_has(lint(_scaffold("forceload add -170 293 -150 313", "Teleported")),
               "R7.scaffold_expect_impossible", "an expect forceload can never produce")


# -- 10. a monster summoned onto a peaceful stage ---------------------------

def test_a_monster_cannot_be_summoned_into_a_peaceful_world():
    """The server refuses it outright — "Monsters cannot be summoned in Peaceful
    difficulty" — so the scaffold silently builds a world with
    no adversary in it, and --dry-scaffold cannot see that (it asks whether the
    completion is true at t0, and for a drill with no adversary it is not)."""
    if L.load_monsters(_ADVANCEMENT_SPECS) is None:
        print("      (skipped: no monster list — needs the bundler jar)")
        return
    assert_has(lint(_scaffold("execute at {player} run summon minecraft:zombie ~10 ~ ~0",
                              "Summoned")),
               "R7.summon_refused_in_peaceful", "a zombie on CLEAN_STAGE's peaceful world")
    assert_has(lint(stage(world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                 "site": "arena:flat"},
                          actors=[{"summon": "creeper", "count": 1,
                                   "distance": [12, 12]}])),
               "R7.summon_refused_in_peaceful", "an ACTOR is the same summon")


def test_the_same_summon_on_a_stage_that_declares_its_difficulty_passes():
    """The passing twin, twice over: the identical row on a normal-difficulty
    stage, and a CREATURE on a peaceful one — herd_breed_t0 summons cows onto a
    peaceful world and that is the drill working."""
    assert_clean(lint(_hostile("execute at {player} run summon minecraft:zombie ~10 ~ ~0")),
                 "a zombie on a normal-difficulty stage")
    assert_clean(lint(_scaffold("execute at {player} run summon minecraft:cow ~-8 ~ ~2",
                                "Summoned")),
                 "herd_breed_t0's own shape")
    assert_clean(lint(stage(world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                   "site": "arena:flat"},
                            actors=[{"summon": "sheep", "count": 2,
                                     "distance": [12, 12]}])),
                 "herd_shear_t0's own actors")


def test_the_monster_list_is_the_games_own_and_holds_no_creature():
    """A monster it misses is a hole; a creature it invented would be this
    wave's own failure mode. `ocelot` and `sulfur_cube` are under a `monster`
    SPAWN key in some biome and are deliberately not here."""
    monsters = L.load_monsters(_ADVANCEMENT_SPECS)
    if monsters is None:
        print("      (skipped: no monster list — needs the bundler jar)")
        return
    for hostile in ("zombie", "skeleton", "creeper", "blaze", "enderman", "witch"):
        assert hostile in monsters, hostile
    for friendly in ("cow", "sheep", "pig", "chicken", "villager", "ocelot", "wolf",
                     "horse", "item", "armor_stand", "boat"):
        assert friendly not in monsters, friendly
    assert monsters <= _NAMES.entities, "the list names something that is not an entity"


# -- 11. a scaffold objective is checked like a milestone's ------------------

def test_a_scoreboard_objective_written_by_hand_gets_the_criterion_check():
    """R2.criterion_* validates the criteria a MILESTONE names; an objective
    written by hand in a scaffold row needs the same check, or a well-shaped
    criterion naming a typo'd item creates the objective, reads 0 forever and
    never completes the drill."""
    assert_has(lint(_scaffold("scoreboard objectives add sm_0_0 "
                              "minecraft.mined:minecraft.raw_irom",
                              "Created new objective")),
               "R2.criterion_name_unknown", "a typo'd item inside a scaffold criterion")


def test_a_scaffold_scratch_objective_is_not_asked_to_be_world_truth():
    """The passing twin, and the narrowing that makes it honest: a `dummy`
    objective in a scaffold is a scratch REGISTER, which is exactly what
    run_stages.sh:2246-2247 uses `#box sbox` for. It is only a probe when a
    milestone names it."""
    assert_clean(lint(_scaffold("scoreboard objectives add sbox dummy",
                                "Created new objective")),
                 "the runner's own scratch objective")
    assert_clean(lint(_scaffold("scoreboard objectives add sm_0_0 "
                                "minecraft.mined:minecraft.iron_ore",
                                "Created new objective")),
                 "a real criterion in a scaffold row")
    # …and the KIND half is checked too: `mined` counts BLOCKS, so an item name
    # there creates an objective that reads 0 forever.
    assert_has(lint(_scaffold("scoreboard objectives add sm_0_0 "
                              "minecraft.mined:minecraft.raw_iron",
                              "Created new objective")),
               "R2.criterion_name_unknown", "an item under a block-counting stat type")
    assert_has(lint(stage(milestones=[{"id": "x", "type": "stat",
                                       "criteria": ["dummy"], "target": 1,
                                       "completion": True}])),
               "R2.criterion_not_world_truth", "a dummy criterion in a MILESTONE")


# -- 12. the t0-payment rules are one field name wider ----------------------

def test_a_scaffold_give_pays_the_completion_exactly_as_a_kit_line_does():
    """One field name wide: both rules must not read `kit.inventory` only,
    since run_stages.sh:2371 delivers that same inventory with
    `give $MC_USERNAME minecraft:$item $cnt` — the SAME command in the SAME
    pre-go window as a scaffold `give` row."""
    ore = [{"id": "ore", "type": "stat",
            "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
            "target": 3, "completion": True}]
    assert_has(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "give {player} minecraft:raw_iron 3", "expect": "Gave"}]},
            milestones=ore)),
        "R2.completion_paid_by_the_kit", "a scaffold give paying the completion")
    assert_has(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "item replace entity {player} weapon.mainhand with "
                    "minecraft:raw_iron 4", "expect": "Replaced a slot"}]},
            milestones=ore)),
        "R2.completion_paid_by_the_kit", "the slot form of the same delivery")


def test_a_scaffold_give_below_the_target_is_still_a_head_start():
    """The passing twin, and the same shape the kit rule already had: below
    target the delivery is a rung, not a free pass."""
    ore = [{"id": "ore", "type": "stat",
            "criteria": ["minecraft.picked_up:minecraft.raw_iron"],
            "target": 3, "completion": True}]
    assert_clean(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "give {player} minecraft:raw_iron 2", "expect": "Gave"}]},
            milestones=ore)),
        "two given against a target of three")
    assert_clean(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "give {player} minecraft:stone_pickaxe 1", "expect": "Gave"}]},
            milestones=ore)),
        "a tool the completion does not count")


def test_an_item_pile_at_the_join_point_pays_a_pickup_completion():
    """fx10_scaffold_pickup, the last red-team fixture that still exited 0: the
    completion is `picked_up:oak_log >= 4` and the scaffold drops four oak logs
    with PickupDelay:0s where the runner parks him. Vanilla collects an item
    within a block of the body on the first tick."""
    logs = [{"id": "wood", "type": "stat",
             "criteria": ["minecraft.picked_up:minecraft.oak_log"],
             "target": 4, "completion": True}]
    assert_has(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "execute at {player} run summon minecraft:item ~ ~1 ~ "
                    '{Item:{id:"minecraft:oak_log",count:4},PickupDelay:0s}',
             "expect": "Summoned"}]}, milestones=logs)),
        "R2.completion_paid_by_the_scaffold", "a pile underfoot")


def test_a_pile_he_has_to_walk_to_is_the_drill_working():
    """The passing twin, and the reason the rule measures DISTANCE:
    respawn_recovery drops its item 30-60 blocks out on exactly this argument,
    and a pile he cannot pick up yet is a prop, not a payment."""
    logs = [{"id": "wood", "type": "stat",
             "criteria": ["minecraft.picked_up:minecraft.oak_log"],
             "target": 4, "completion": True}]
    assert_clean(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "execute at {player} run summon minecraft:item ~30 ~1 ~-20 "
                    '{Item:{id:"minecraft:oak_log",count:4},PickupDelay:0s}',
             "expect": "Summoned"}]}, milestones=logs)),
        "a pile 30 blocks away")
    assert_clean(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "execute at {player} run summon minecraft:item ~ ~1 ~ "
                    '{Item:{id:"minecraft:oak_log",count:4},PickupDelay:32767s}',
             "expect": "Summoned"}]}, milestones=logs)),
        "a pile he cannot pick up")
    assert_clean(
        lint(stage(kit={"inventory": [], "scaffold": [
            {"cmd": "execute at {player} run summon minecraft:item ~ ~1 ~ "
                    '{Item:{id:"minecraft:oak_log",count:2},PickupDelay:0s}',
             "expect": "Summoned"}]}, milestones=logs)),
        "a pile of two against a target of four")


# -- 13. the companion band on a narrow platform ----------------------------

def test_the_companion_window_is_derived_not_gestured_at():
    """The rule must not make a companion unplaceable on any ±8 site: the
    runner's band is EUCLIDEAN, so `place: [8, 7]` is 10.63 blocks out with
    both axes on prepared ground. The diagnostic derives the answer rather
    than gesturing at it."""
    assert_clean(lint(with_companion(merge(COMPANION, place=[8, 7]),
                                     world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                            "site": "flat_open"})),
                 "a companion inside flat_open's ±8 platform")
    findings = lint(stage(companion=COMPANION))   # flat_open, default place_distance
    assert_has(findings, "R7.actor_off_the_platform", "the caret-front default on ±8")
    fix = [f.fix for f in findings if f.rule == "R7.actor_off_the_platform"][0]
    assert '"place": [' in fix, fix


def test_a_platform_too_narrow_for_any_companion_says_so():
    """The other arm: below ±8 there is genuinely no such point (7·√2 = 9.90 <
    the runner's floor of 10), and the message says that instead of suggesting a
    fix that cannot exist."""
    findings = lint(stage(world={**copy.deepcopy(CLEAN_STAGE["world"]),
                                 "site": "mine:shallow"},
                          companion=copy.deepcopy(COMPANION)))
    assert_has(findings, "R7.actor_off_the_platform", "a companion on a ±1 platform")
    fix = [f.fix for f in findings if f.rule == "R7.actor_off_the_platform"][0]
    assert "no `place` value to write" in fix, fix


def test_the_companion_place_window_matches_the_runners_own_band():
    """Both halves of the runner's load-time check, mirrored: euclidean 10..12
    (run_stages.sh:1047-1048) AND inside the platform."""
    linter = L.StageLinter({}, _TAXONOMY, _NAMES, site_radii=_SITE_RADII)
    for half in (8, 12, 16):
        dx, dz = linter._companion_place_window(half)
        assert max(abs(dx), abs(dz)) <= half, (half, dx, dz)
        assert 10 <= (dx * dx + dz * dz) ** 0.5 <= 12, (half, dx, dz)
    assert linter._companion_place_window(7) is None, "7·√2 is under the runner's floor"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _write_registry(path: str, *stages: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "registry_version": 999,
            "criteria_sets": CRITERIA_SETS,
            "stages": list(stages),
        }, handle)


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = L.main(argv)
    return code, buf.getvalue()


def test_cli_exit_codes_and_json_shape():
    with tempfile.TemporaryDirectory() as tmp:
        clean = os.path.join(tmp, "clean.json")
        dirty = os.path.join(tmp, "dirty.json")
        _write_registry(clean, CLEAN_STAGE)
        _write_registry(dirty, stage(family="mining"))

        code, out = _run_cli(["--registry", clean, "--taxonomy", str(TAXONOMY)])
        assert code == 0, f"a clean registry must exit 0, got {code}\n{out}"

        code, out = _run_cli(["--registry", dirty, "--taxonomy", str(TAXONOMY)])
        assert code != 0, "a fatal finding must exit non-zero"

        code, out = _run_cli(["--registry", dirty, "--taxonomy", str(TAXONOMY), "--json"])
        report = json.loads(out)
        assert code != 0
        assert report["ok"] is False
        assert report["fatal"] >= 1
        assert {f["rule"] for f in report["findings"]} >= {"R1.family_unknown"}
        for field in ("rule", "severity", "stage", "where", "message", "fix"):
            assert field in report["findings"][0], f"--json findings need {field}"


def test_cli_strict_fails_on_uncalibrated():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reg.json")
        _write_registry(path, stage(budgets={
            "timeout_s": 900, "max_turns": 80, "par_turns": None,
        }))
        code, _ = _run_cli(["--registry", path, "--taxonomy", str(TAXONOMY)])
        assert code == 0, "uncalibrated ships by default — exit 0, counted in the summary"
        code, out = _run_cli(["--registry", path, "--taxonomy", str(TAXONOMY), "--strict"])
        assert code != 0, "--strict must fail on uncalibrated"
        code, out = _run_cli([
            "--registry", path, "--taxonomy", str(TAXONOMY), "--strict", "--json",
        ])
        report = json.loads(out)
        assert report["uncalibrated"] == ["lintfix_probe_t1"]
        assert report["uncalibrated_count"] == 1


def test_cli_stage_filter():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reg.json")
        _write_registry(path, CLEAN_STAGE, stage(id="lintfix_other_t1", family="mining"))

        code, _ = _run_cli([
            "--registry", path, "--taxonomy", str(TAXONOMY),
            "--stage", "lintfix_probe_t1",
        ])
        assert code == 0, "--stage must not report on stages it was not asked about"

        code, out = _run_cli([
            "--registry", path, "--taxonomy", str(TAXONOMY), "--json",
            "--stage", "lintfix_other_t1",
        ])
        report = json.loads(out)
        assert code != 0
        assert {f["stage"] for f in report["findings"]} == {"lintfix_other_t1"}

        code, out = _run_cli([
            "--registry", path, "--taxonomy", str(TAXONOMY), "--json",
            "--stage", "no_such_stage",
        ])
        report = json.loads(out)
        assert code != 0
        assert {f["rule"] for f in report["findings"]} == {"R0.stage_not_found"}


def test_cli_stage_filter_still_sees_registry_wide_uniqueness():
    """--stage narrows the REPORT, not the rule: id uniqueness is a property of
    the whole registry and a filtered run must not lose it."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reg.json")
        _write_registry(path, CLEAN_STAGE, stage(title="the twin"))
        code, out = _run_cli([
            "--registry", path, "--taxonomy", str(TAXONOMY), "--json",
            "--stage", "lintfix_probe_t1",
        ])
        report = json.loads(out)
        assert code != 0
        assert "R1.id_not_unique" in {f["rule"] for f in report["findings"]}


# --------------------------------------------------------------------------
# the real registry
# --------------------------------------------------------------------------

# What the live registry is allowed to be wrong about, and why. Everything else
# is a regression. Nothing here is a wildcard: each entry names a specific rule
# id, so a NEW class of breakage in a future authoring wave fails this test even
# while these remain outstanding.
ACCEPTED_FATAL: set[str] = set()

# Outstanding registry debt, named PER STAGE rather than per rule.
#
# The entries below are a completion predicate that is a state counter. They
# are REGISTRY repairs, not linter bugs — this file does not own stages.json,
# and softening the rule to make them go away would defeat the rule.
#
#   combat_retreat / combat_drowned — `play_time >= 2400`, i.e. "he was alive
#     two minutes later". Both are already disabled and both say so in their
#     own comments. The honest predicate each needs cannot be written from the
#     registry side today: combat_retreat wants "no zombie within R of HIM",
#     and every entity box the runner has is anchored at the JOIN point, so the
#     closest available statement ("the spawn area is clear") is only
#     reachable by running off the ±12 prepared platform, since the actors'
#     own minimum summon distance is 12. combat_drowned's choreography (does
#     he start wet or dry?) is undesigned. Repairing either means authoring a
#     new drill, not editing the registry entry in place.
#
# Scoped to (stage, rule) on purpose. A bare rule id here would accept the same
# defect on every stage authored from now on, which is the opposite of what
# this allowance is for: a stage with a play_time completion still fails the
# build while these two are being repaired.
#
# --dry-scaffold cannot see a state-counter completion, because the stage
# completes on a play_time clock that never reads true at t0 — the linter is
# the only half of the gate that catches this shape.
ACCEPTED_FATAL_BY_STAGE: dict[str, set[str]] = {
    "combat_retreat": {"R2.completion_state_counter"},
    "combat_drowned": {"R2.completion_state_counter"},
}

# A ratchet: two stages of state-counter debt; it may shrink, never grow.
MAX_STATE_COUNTER_DEBT = 2

# Every stage must state its laziest-policy paragraph — a stage that ships
# without one is a build failure, which is the whole point of rule 4. Note
# that some of those paragraphs say the laziest policy DOES fire the
# predicate (shelter_nightfall, build_hut_t1, chat_reply_t1) — rule 4 asks
# for the answer written down where a reviewer sees it, not for the answer to
# be flattering.

ACCEPTED_NOTES = {
    # Rule 8's designed-visible case: every stage in the registry is
    # uncalibrated today. It SHIPS, but visibly.
    "R8.uncalibrated",
    # A par set without naming the batch it came from. Visible, not fatal.
    "R8.par_without_provenance",
    # craft_pickaxe_t2's leaf fills replace air on a cleared arena — legal, and
    # the advisory is there so the next author copying the shape sees the trap.
    "R7.filtered_fill_silent",
    # Authored-ahead probes/guards on stages that are correctly disabled.
    "R2.milestone_type_absent",
    "R3.guard_type_absent",
    # Only fires if run_stages.sh's site enumeration cannot be read.
    "R7.site_list_unavailable",
    # respawn_recovery, build_hut_t1 and night_wait_t1 complete on `dawn`. This
    # is the half of section 6's state-counter refusal the linter deliberately
    # does NOT decide: the clock advances whether or not he acts, but
    # night_wait_t1's capability IS waiting until morning, and refusing the type
    # outright would delete the focus family to catch shelter v7's mistake. The
    # unambiguous version of that mistake — a clock started just short of
    # sunrise — is fatal under R2.dawn_free_pass; the rest is the LAZIEST POLICY
    # paragraph's job and W3's gameability critic's.
    "R2.completion_clock_only",
    # portal_cast_t0's item_lost floor names `bucket` while its kit hands him a
    # `water_bucket`. A real question with two possible right answers (the
    # emptied bucket IS a different item), which is exactly why the rule is a
    # note: whether an item is obtainable in a given world is not decidable from
    # the registry. Flagged for the registry owner rather than decided here.
    "R3.item_lost_item_not_in_kit",
}

# A ratchet, not a target: it may shrink, never grow. Raising it means a new
# stage shipped without the paragraph, which is the thing rule 4 exists to
# stop.
MAX_LAZIEST_POLICY_DEBT = 0


def _unexpected_fatal(findings) -> list[L.Finding]:
    """Fatal findings that are neither a globally accepted rule nor one of the
    named per-stage debts. A new stage with an old defect lands here."""
    return [
        f for f in findings
        if f.severity == "fatal"
        and f.rule not in ACCEPTED_FATAL
        and f.rule not in ACCEPTED_FATAL_BY_STAGE.get(f.stage or "", set())
    ]


def test_the_real_registry_lints_with_only_known_findings():
    findings, meta = L.lint(str(REGISTRY), str(TAXONOMY))

    unexpected_fatal = _unexpected_fatal(findings)
    assert not unexpected_fatal, (
        f"{REGISTRY} has fatal findings nobody wrote down: "
        f"{sorted({(f.stage, f.rule) for f in unexpected_fatal})}\n"
        + "\n".join(f.render() for f in unexpected_fatal)
    )

    debt = {
        f.stage for f in findings
        if f.rule in ("R2.completion_state_counter", "R2.completion_proximity")
    }
    assert len(debt) <= MAX_STATE_COUNTER_DEBT, (
        f"{len(debt)} stages complete on a state counter ({sorted(debt)}), up from "
        f"{MAX_STATE_COUNTER_DEBT}. BREADTH_PLAN section 6's first refusal is that "
        "no scenario ships with one."
    )
    assert debt == set(ACCEPTED_FATAL_BY_STAGE), (
        "the state-counter debt list has moved: "
        f"registry says {sorted(debt)}, this file says "
        f"{sorted(ACCEPTED_FATAL_BY_STAGE)}. If a stage was repaired, drop it here "
        "and lower MAX_STATE_COUNTER_DEBT."
    )

    unexpected_notes = sorted(
        {f.rule for f in findings if f.severity == "note"} - ACCEPTED_NOTES
    )
    assert not unexpected_notes, \
        f"{REGISTRY} has notes nobody wrote down: {unexpected_notes}"

    debt = sum(1 for f in findings if f.rule == "R4.laziest_policy_missing")
    assert debt <= MAX_LAZIEST_POLICY_DEBT, (
        f"{debt} stages have no LAZIEST POLICY paragraph, up from "
        f"{MAX_LAZIEST_POLICY_DEBT}. A new stage shipped without one."
    )

    assert meta["stages"] >= 37, "the registry lost stages"


def test_the_real_registry_is_reachable_stage_by_stage():
    """Every stage lints in isolation too — the W3 pipeline lints one stage at a
    time as it clears the critics, and a rule that only works on a whole-file
    pass would silently do nothing there."""
    registry = L.load_registry(str(REGISTRY))
    ids = [s["id"] for s in registry["stages"]]
    for sid in ids:
        findings, _ = L.lint(str(REGISTRY), str(TAXONOMY), only=[sid])
        assert all(f.stage in (sid, None) for f in findings), \
            f"linting --stage {sid} reported on another stage"
        assert not _unexpected_fatal(findings), \
            f"--stage {sid} reports a fatal the whole-registry pass does not"


def test_taxonomy_tool_surface_matches_the_runtime_tool_table():
    """taxonomy.tools.surface claims to track data/mc/tools_controls1.json verb
    for verb. If it drifts, rule 5 gates against a surface that no longer
    exists — and the taxonomy says so itself."""
    with open(REPO / "data" / "mc" / "tools_controls1.json", encoding="utf-8") as handle:
        tools = json.load(handle)
    if isinstance(tools, dict):
        live = tools.get("tools") or tools.get("functions") or []
    else:
        live = tools
    names = set()
    for entry in live:
        if isinstance(entry, dict):
            fn = entry.get("function", entry)
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                names.add(fn["name"])
    assert names, "could not read verb names out of tools_controls1.json"
    assert names == set(_TAXONOMY.tool_surface), (
        "taxonomy.tools.surface has drifted from the runtime tool table: "
        f"only in taxonomy {sorted(set(_TAXONOMY.tool_surface) - names)}, "
        f"only in tools_controls1.json {sorted(names - set(_TAXONOMY.tool_surface))}"
    )


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
