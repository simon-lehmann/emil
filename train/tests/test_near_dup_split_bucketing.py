"""T10 — near-duplicate examples share a split bucket: minhash over word
shingles unions their ex_ids and the split keys on the cluster representative.
Exact-hash dedup alone let a scenario variant one coordinate apart land in val
while its twin trained.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402


def _scenario(scn_id: str, z: int) -> dict:
    return {
        "id": scn_id, "tool_surface": "controls-1",
        "situation": {
            "health": 20, "hunger": 14, "position": {"x": 120, "y": 64, "z": z},
            "inventory": {"OakLog": 6, "Cobblestone": 12, "WoodenPickaxe": 1,
                          "Bread": 2, "Stick": 4},
            "nearby_blocks": ["OakLog", "Stone", "Dirt", "Grass", "Sand"],
            "events": ["you hear water to the east"],
        },
        "ideal_actions": [
            {"tool": "goto", "args": {"x": 130, "y": 64, "z": z},
             "why": "the oak stand is just east"},
            {"tool": "craft", "args": {"item": "OakPlanks"},
             "why": "planks before sticks"},
        ],
        "results": ["arrived at the oak stand", "crafted 4 OakPlanks"],
    }


def _build_pair():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "s.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_scenario("scn-oak-a", -40)) + "\n")
            fh.write(json.dumps(_scenario("scn-oak-b", -41)) + "\n")
            fh.write(json.dumps({
                "id": "scn-unrelated", "tool_surface": "controls-1",
                "situation": {"health": 6, "hunger": 3,
                              "position": {"x": -900, "y": 12, "z": 555},
                              "inventory": {"RottenFlesh": 1},
                              "nearby_blocks": ["Lava", "Netherrack"]},
                "ideal_actions": [{"tool": "wait", "args": {"seconds": 5},
                                   "why": "let the lava settle"}],
            }) + "\n")
        examples, _ = bd.build_from_scenarios(d, "SYS")
    return examples


def _side(train, val, ex_id):
    if any(ex.ex_id == ex_id for ex in train):
        return "train"
    assert any(ex.ex_id == ex_id for ex in val)
    return "val"


def test_identical_system_prompt_does_not_make_unrelated_content_cluster():
    # The persona prompt is identical by construction on EVERY example — with
    # it in the shingle signature a 26-id all-episode build chained into 2
    # clusters and val came out empty. A fat shared system message plus
    # unrelated conversations must not cluster.
    boiler = " ".join(f"PERSONA-{i} rule shared prompt line" for i in range(400))
    def ex(eid, body):
        return bd.Example(
            ex_id=eid, source="episodes", score=1.0,
            messages=[{"role": "system", "content": boiler},
                      {"role": "user", "content": body},
                      {"role": "assistant", "content": "",
                       "tool_calls": [{"id": "c1", "name": "wait",
                                       "arguments": {"seconds": 5}}]}])
    a = ex("ep-1-Emil", " ".join(f"oak stand east ridge {i}" for i in range(60)))
    b = ex("ep-2-Emil", " ".join(f"lava cave bats depth {i}" for i in range(60)))
    key_map, stats = bd.near_dup_clusters([a, b])
    assert key_map == {} and stats["clusters"] == 0, \
        "shared system boilerplate alone must never union two ids"


def test_one_coordinate_apart_variants_cluster_and_unrelated_content_does_not():
    examples = _build_pair()
    key_map, stats = bd.near_dup_clusters(examples)
    assert key_map.get("scn-oak-a") == key_map.get("scn-oak-b") is not None
    assert "scn-unrelated" not in key_map
    assert stats["clusters"] == 1
    assert stats["ids_in_clusters"] == 2
    assert stats["largest_cluster"] == 2


def test_near_dup_variants_land_on_the_same_side_of_the_split():
    examples = _build_pair()
    key_map, _ = bd.near_dup_clusters(examples)
    # Find seeds where the PLAIN id-keyed split separates the twins — the
    # leakage this guard exists for — then assert the cluster key heals them.
    diverging = []
    for i in range(200):
        seed = f"leak-seed-{i}"
        train, val = bd.split_examples(examples, 0.5, seed)
        if _side(train, val, "scn-oak-a") != _side(train, val, "scn-oak-b"):
            diverging.append(seed)
    assert diverging, "expected some seed to split the twins without clustering"
    for seed in diverging:
        train, val = bd.split_examples(examples, 0.5, seed, key_map=key_map)
        assert _side(train, val, "scn-oak-a") == _side(train, val, "scn-oak-b")


def test_clustering_is_deterministic_across_runs():
    examples = _build_pair()
    assert bd.near_dup_clusters(examples) == bd.near_dup_clusters(examples)
    # representative is order-independent: reversed input, same map
    key_map_fwd, _ = bd.near_dup_clusters(examples)
    key_map_rev, _ = bd.near_dup_clusters(list(reversed(examples)))
    assert key_map_fwd == key_map_rev


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
