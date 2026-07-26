#!/usr/bin/env python3
"""E2: inventory-milestone item ids are register-probed like stat criteria,
and bench.sh refuses to start a suite with a rejected name.

An unknown item id never failed at bench time — `clear <player> <bad-item> 0`
errors on every poll and the milestone reads 0 forever, indistinguishable
from an agent that never got there.
"""
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import check_criteria  # noqa: E402

SPEC = {
    "suite_version": 99,
    "criteria_sets": {"any_log": ["minecraft.mined:minecraft.oak_log"]},
    "scenarios": [{
        "id": "s2", "milestones": [
            {"id": "logs", "type": "stat", "criteria_set": "any_log"},
            {"id": "pickaxe", "type": "inventory",
             "item": "minecraft:wooden_pickaxe"},
            {"id": "typo", "type": "inventory",
             "item": "minecraft:wooden_pickax"},
        ],
    }],
}


def fake_rcon(cmd: str) -> str:
    if cmd.startswith("scoreboard objectives add"):
        return "Created new objective"
    if cmd.startswith("scoreboard objectives remove"):
        return ""
    if cmd.startswith("clear "):
        item = cmd.split()[2]
        if item == "minecraft:wooden_pickaxe":
            return "No player was found"
        return f"Unknown item '{item}'"
    raise AssertionError(f"unexpected rcon command: {cmd}")


def test_collect_items_maps_ids_to_milestones():
    items = check_criteria.collect_items(SPEC)
    assert items == {"minecraft:wooden_pickaxe": ["s2.pickaxe"],
                     "minecraft:wooden_pickax": ["s2.typo"]}


def test_typoed_item_id_is_rejected_and_valid_one_accepted():
    results = check_criteria.probe_items(check_criteria.collect_items(SPEC),
                                         fake_rcon)
    by_item = {r["item"]: r for r in results}
    assert by_item["minecraft:wooden_pickaxe"]["ok"]
    bad = by_item["minecraft:wooden_pickax"]
    assert not bad["ok"]
    assert "Unknown item" in bad["detail"]
    assert bad["refs"] == ["s2.typo"]


def test_probe_uses_a_player_that_parses_item_before_player():
    seen = []

    def spy_rcon(cmd):
        seen.append(cmd)
        return "No player was found"

    check_criteria.probe_items({"minecraft:torch": ["s5.torches"]}, spy_rcon)
    assert seen == [f"clear {check_criteria.PROBE_PLAYER} minecraft:torch 0"]


def test_bench_sh_runs_the_check_before_the_scenario_loop():
    src = (EVAL / "bench.sh").read_text()
    check_at = src.index('check_criteria.py')
    loop_at = src.index("# ---- scenario loop")
    assert check_at < loop_at, "suite-start validation must precede the stages"
    line = next(l for l in src.splitlines() if "check_criteria.py" in l
                and "python3" in l)
    assert "|| die" in src[src.index(line):src.index(line) + 200].replace(
        "\n", " "), "a rejected name must abort the run"


if __name__ == "__main__":
    test_collect_items_maps_ids_to_milestones()
    test_typoed_item_id_is_rejected_and_valid_one_accepted()
    test_probe_uses_a_player_that_parses_item_before_player()
    test_bench_sh_runs_the_check_before_the_scenario_loop()
    print("test_e2_typoed_inventory_item_id_fails_fast: OK")
