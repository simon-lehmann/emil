"""T7 — synthesize_thinks is genuinely action-blind and its gates are real:

* the generator's obs render strips `plan` (with its `[next]` marker),
  `progression` and `craftable_now` — the fields that pre-answer the decision
  the forward pass exists to make independently;
* turns whose PRIMARY call errored are excluded (the old keepability check
  accepted them whenever any later call succeeded);
* `actions_agree` compares tool name + NORMALIZED args (object tokens, `#N`
  target refs, coordinates, counts) — never substring containment;
* `_CAUSAL_RE` passes only on a real causal connective (to/so/for/have/no are
  gone; with them the gate was vacuous).
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import synthesize_thinks as st  # noqa: E402


def _obs(**extra) -> str:
    base = {
        "events": [], "hostile_mobs": [], "players_nearby": [], "recent_chat": [],
        "you": {"health": 20.0, "holding": None, "hunger": 20,
                "inventory": ["OakLog x3"], "pos": [10, 64, -4],
                "biome": "forest", "time": "day (tick 1000)"},
        "nearby_blocks": ["OakLog", "Stone"],
    }
    base.update(extra)
    return json.dumps(base, sort_keys=True)


def _pair(name, args=None, result="ok", is_error=False):
    return {"name": name, "arguments": args or {}, "repairs": [],
            "result": result, "is_error": is_error, "round": None}


def test_generator_obs_render_strips_plan_progression_and_craftable_now():
    obs = _obs(plan="1. craft planks [next]\n2. craft sticks",
               progression="wood age: get a WoodenPickaxe",
               craftable_now=["OakPlanks", "CraftingTable"])
    rendered = st.render_obs(obs)
    assert rendered, "obs still renders"
    assert "PLAN" not in rendered and "craft planks" not in rendered
    assert "[next]" not in rendered
    assert "GOAL" not in rendered and "WoodenPickaxe" not in rendered
    assert "CRAFTABLE" not in rendered and "CraftingTable" not in rendered
    # the world-truth fields survive
    assert "OakLog x3" in rendered and "NEARBY BLOCKS" in rendered


def test_plan_markers_are_scrubbed_even_outside_the_plan_field():
    obs = _obs(events=["plan updated: 2. mine stone [next]"])
    assert "[next]" not in st.render_obs(obs)


def test_errored_primary_turns_are_excluded_even_with_a_later_success():
    turn = {"obs": _obs(), "recall_snippets": None, "pairs": [
        _pair("craft", {"item": "WoodenPickaxe"},
              result='{"cause":"missing_ingredients"}', is_error=True),
        _pair("craft", {"item": "OakPlanks"}),  # later success kept the old gate happy
    ]}
    ok, reason = st.turn_eligibility(turn)
    assert not ok and reason == "primary-errored"
    # control: the same turn with a successful primary is eligible
    turn_ok = {"obs": _obs(), "recall_snippets": None,
               "pairs": [_pair("craft", {"item": "OakPlanks"})]}
    assert st.turn_eligibility(turn_ok) == (True, "")


def test_agreement_rejects_matching_names_with_differing_coords():
    logged = {"x": 10, "y": 64, "z": -5}
    assert st.actions_agree("goto", logged, "goto", "10 64 -5")
    assert not st.actions_agree("goto", logged, "goto", "10 64 20")
    assert not st.actions_agree("goto", logged, "goto", "12 64 -5")


def test_agreement_compares_objects_normalized_never_substring():
    # the old `lo in go or go in lo` accepted these
    assert not st.actions_agree("craft", {"item": "OakPlanks"},
                                "craft", "OakPlanksAndSticks")
    assert not st.actions_agree("hit", {"target": "Oak"}, "hit", "OakLog")
    # normalization: case/underscore folding is equality, not substring
    assert st.actions_agree("craft", {"item": "oak_planks"}, "craft", "OakPlanks")
    assert not st.actions_agree("craft", {"item": "WoodenPickaxe"},
                                "craft", "StonePickaxe")


def test_agreement_compares_target_refs_and_counts():
    assert st.actions_agree("hit", {"target": "#3"}, "hit", "#3")
    assert not st.actions_agree("hit", {"target": "#3"}, "hit", "#4")
    assert st.actions_agree("hit", {"target": "Cow", "count": 2}, "hit", "Cow 2")
    assert not st.actions_agree("hit", {"target": "Cow", "count": 2}, "hit", "Cow 5")
    # a side that states no comparable feature does not disagree
    assert st.actions_agree("hit", {"target": "Cow", "count": 2}, "hit", "Cow")


def test_system_prompt_action_examples_name_only_live_tools():
    # The ACTION-line examples once named mine_block/pillar_up/eat — verbs off
    # the controls-1 surface the same prompt's cheatsheet lists. A generator
    # imitating them emits names outside TOOL_NAMES, wasting every attempt as
    # a forced disagreement and biasing toward legacy verbs.
    examples = re.findall(r"'([^']+)'", st._SYSTEM)
    assert examples, "the ACTION line keeps concrete examples"
    for ex in examples:
        head = ex.split()[0]
        assert head in st.bd.TOOL_NAMES, \
            f"prompt example names a tool off the live surface: {ex!r}"


def test_agreement_treats_use_intent_tokens_as_glue_not_the_object():
    # 'use hand RottenFlesh' (the prompt's own example shape): the intent enum
    # is a mode selector, never the object the call acts on.
    assert st.actions_agree("use", {"intent": "hand", "item": "RottenFlesh"},
                            "use", "hand RottenFlesh")
    assert not st.actions_agree("use", {"intent": "hand", "item": "Bread"},
                                "use", "hand RottenFlesh")
    # a bare intent states no object -> not a disagreement
    assert st.actions_agree("use", {"intent": "focus"}, "use", "focus")


def test_causal_gate_rejects_glue_word_only_thinks():
    # each of these passed the old gate on to/so/for/have/no alone
    for t in ("I mine the stone to get cobblestone.",
              "I craft planks so sticks.",
              "I look for logs.",
              "I have logs.",
              "I see no mobs."):
        ok, why = st.gate_decision(t)
        assert not ok and why == "no-because", t
    for t in ("Since my pickaxe broke, I craft another.",
              "I need planks because my stock is low.",
              "Only three logs left, the closest oak is east."):
        assert st.gate_decision(t) == (True, ""), t


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
