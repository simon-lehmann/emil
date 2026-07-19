#!/usr/bin/env python3
"""Situation-card sampler for the scenario factory (Stream E).

Emits deterministic situation cards (constraints, not full observations) that the
generation step turns into candidate scenarios. Diversity comes from randomizing the
generator's INPUTS (APIGen lesson): locale x time x vitals x inventory archetype x
threats x distractor x phase, crossed with a taxonomy leaf.

Usage:
  python3 sampler.py --per-leaf 40 --seed 42 --out cards.jsonl
  python3 sampler.py --emit-prompts cards.jsonl --gold exemplars/gold.jsonl --out prompts.jsonl

Stdlib only. The API driver (generate.py) consumes prompts.jsonl.
"""

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAXONOMY = HERE / "taxonomy.json"

# Concrete inventory archetypes (PascalCase azalea Debug names only).
ARCHETYPES = {
    "fresh-spawn(empty)": {"inv": {}, "holding": "", "phases": ["wood"]},
    "wood-age(logs+wood tools)": {
        "inv": {"OakLog": 6, "OakPlanks": 8, "Stick": 4, "WoodenPickaxe": 1, "WoodenAxe": 1},
        "holding": "WoodenPickaxe", "phases": ["wood", "stone"]},
    "stone-age(stone kit+torches)": {
        "inv": {"StonePickaxe": 1, "StoneSword": 1, "StoneAxe": 1, "Cobblestone": 34,
                 "Torch": 7, "Coal": 5, "Bread": 2, "OakPlanks": 6, "Stick": 3},
        "holding": "StonePickaxe", "phases": ["stone", "iron", "base-building", "farming"]},
    "iron-age(iron kit+food+shield)": {
        "inv": {"IronPickaxe": 1, "IronSword": 1, "Shield": 1, "CookedBeef": 6, "Torch": 12,
                 "Cobblestone": 48, "IronIngot": 3, "CraftingTable": 1},
        "holding": "IronPickaxe", "phases": ["iron", "diamond", "base-building", "farming"]},
    "nether-prep(iron+obsidian+food)": {
        "inv": {"IronPickaxe": 1, "IronSword": 1, "Shield": 1, "CookedBeef": 8, "Torch": 10,
                 "Cobblestone": 64, "Obsidian": 10, "FlintAndSteel": 1},
        "holding": "IronSword", "phases": ["nether", "blaze-rods"]},
    "endgame(diamond+pearls+rods)": {
        "inv": {"DiamondPickaxe": 1, "DiamondSword": 1, "Shield": 1, "CookedBeef": 12,
                 "EnderPearl": 7, "BlazeRod": 5, "Torch": 16, "Cobblestone": 64},
        "holding": "DiamondSword", "phases": ["pearls", "stronghold", "end-fight"]},
}

Y_BANDS = {
    "surface-forest": (62, 78), "surface-plains": (62, 72), "surface-hills": (66, 95),
    "riverbank": (60, 65), "village": (63, 72), "base-interior": (62, 72),
    "cave-shallow": (18, 52), "cave-deep(y<0)": (-58, -2), "ravine": (12, 45),
    "nether-wastes": (34, 80), "nether-fortress": (48, 74),
}
UNDERGROUND = {"cave-shallow", "cave-deep(y<0)", "ravine"}
NETHER = {"nether-wastes", "nether-fortress"}

# Per-leaf constraints: which dims are forced or excluded so cards stay coherent.
LEAF_RULES = {
    "threat-response":    {"threats_any": ["zombie-close(<=4)", "creeper-close(<=6)", "skeleton-ranged(8-15)", "multiple-hostiles"]},
    "attention-interrupt": {"threats_any": ["zombie-close(<=4)", "creeper-close(<=6)", "skeleton-ranged(8-15)", "night-falling"], "distractor_required": True},
    "mob-farming":        {"threats_any": ["none", "passive-only(cow/chicken/pig)"], "phase_any": ["iron", "nether", "blaze-rods", "pearls", "farming"]},
    "social-chat":        {"needs_player_chat": True, "threats_any": ["none", "passive-only(cow/chicken/pig)"]},
    "error-recovery":     {"needs_error_event": True},
    "food-hunger":        {"hunger_max": 9},
    "torch-light-safety": {"locale_any": sorted(UNDERGROUND | {"base-interior"})},
    "vertical-mobility":  {"locale_any": sorted(UNDERGROUND | {"surface-hills"})},
    "hazard-environment": {"locale_any": sorted(UNDERGROUND | NETHER | {"surface-hills"})},
    "smelt-fuel":         {"locale_any": ["base-interior", "village", "surface-plains"], "phase_any": ["iron", "stone"]},
    "route-progression":  {"threats_any": ["none"]},
    "build-step":         {"locale_any": ["base-interior", "surface-plains", "surface-forest", "village"], "phase_any": ["base-building", "farming", "iron"]},
    "gather-basic":       {},
    "tool-progression":   {},
    "equip-loadout":      {},
    "navigation-goal":    {},
    "memory-write":       {},
    "idle-priority":      {"threats_any": ["none", "passive-only(cow/chicken/pig)"]},
}

ERROR_TEMPLATES = [
    "craft {Item} failed: unknown item '{Misspelling}' — check spelling/case (e.g. {Item})",
    "mine_block {Ore} at ({x},{y},{z}) failed: needs a {RequiredTool} or better — holding {HeldTool}",
    "place_block {Item} at ({x},{y},{z}) failed: nothing solid next to the target to place against — pick empty space or mine it first",
    "craft {Item} failed: not enough {Ingredient} — have {have}, need {need}",
    "eat failed: no food in inventory",
    "goto ({x},{y},{z}) failed: no path found within budget — target may be sealed off",
]

DIFFICULTY = {
    "easy":   {"health": (16, 20), "hunger": (12, 20), "distractor_p": 0.15},
    "medium": {"health": (10, 17), "hunger": (8, 17),  "distractor_p": 0.45},
    "hard":   {"health": (4, 11),  "hunger": (5, 12),  "distractor_p": 0.75},
}


def load_taxonomy():
    with open(TAXONOMY, encoding="utf-8") as f:
        return json.load(f)


def sample_card(rng, tax, leaf_def, difficulty, idx):
    dims = tax["situation_dimensions"]
    leaf = leaf_def["leaf"]
    rules = LEAF_RULES.get(leaf, {})
    dcfg = DIFFICULTY[difficulty]

    # archetype + phase first: they anchor everything else
    arch_name = rng.choice(sorted(ARCHETYPES))
    arch = ARCHETYPES[arch_name]
    phase_pool = rules.get("phase_any") or arch["phases"]
    phase = rng.choice([p for p in phase_pool if p in arch["phases"]] or arch["phases"])

    locale_pool = rules.get("locale_any") or dims["locale"]
    # nether locales only make sense with nether-capable kits
    if "nether" not in phase and "blaze" not in phase and "pearls" not in phase:
        locale_pool = [l for l in locale_pool if l not in NETHER] or locale_pool
    locale = rng.choice(sorted(locale_pool))

    if locale in UNDERGROUND:
        time = "n/a underground"
    elif locale in NETHER:
        time = "n/a nether"
    else:
        time = rng.choice(["day", "day", "dusk", "night", "dawn"])

    threats_pool = rules.get("threats_any")
    if not threats_pool:
        # unconstrained leaves: keep the threat level below the leaf's own subject
        # matter so e.g. an easy gather card doesn't become a de-facto combat scenario
        threats_pool = {
            "easy": ["none", "none", "passive-only(cow/chicken/pig)", "night-falling"],
            "medium": ["none", "passive-only(cow/chicken/pig)", "zombie-close(<=4)",
                        "skeleton-ranged(8-15)", "night-falling"],
            "hard": dims["threats"],
        }[difficulty]
    threat = rng.choice(sorted(threats_pool))
    if time == "day" and threat in {"zombie-close(<=4)", "multiple-hostiles"} and locale not in UNDERGROUND | NETHER:
        threat = "none" if "threats_any" not in rules else rng.choice(sorted(threats_pool))

    distractor = "none"
    if rules.get("distractor_required") or rng.random() < dcfg["distractor_p"]:
        distractor = rng.choice([d for d in dims["distractors"] if d != "none"])

    ylo, yhi = Y_BANDS[locale]
    card = {
        "card_id": f"{leaf}-{difficulty}-{idx:04d}",
        "leaf": leaf,
        "difficulty": difficulty,
        "locale": locale,
        "time_of_day": time,
        "health": rng.randint(*dcfg["health"]),
        "hunger": max(4, min(20, rng.randint(*dcfg["hunger"]))),
        "archetype": arch_name,
        "inventory": arch["inv"],
        "holding": arch["holding"],
        "position": {"x": rng.randint(-600, 600), "y": rng.randint(ylo, yhi), "z": rng.randint(-600, 600)},
        "threats": threat,
        "distractor": distractor,
        "phase": phase,
    }
    if rules.get("hunger_max"):
        card["hunger"] = min(card["hunger"], rules["hunger_max"])
    if rules.get("needs_player_chat"):
        card["recent_chat_seed"] = rng.choice([
            "asks emil to come help build", "asks where emil is", "asks emil to follow",
            "asks for food", "greets emil", "asks emil what he is doing",
        ])
    if rules.get("needs_error_event"):
        card["error_template"] = rng.choice(ERROR_TEMPLATES)
    return card


PROMPT_HEADER = """You write training scenarios for emil, a Minecraft survival NPC driven by tool calls.
Output: EXACTLY {k} JSON lines (JSONL, no markdown fences), each a scenario object with keys
id, situation, context, ideal_actions, teach, tags — exactly like the examples below.

Hard rules (violations are auto-rejected):
- Tools: only chat{{message}}, hunt_player{{name}}, hunt_mob{{kind}}, goto{{x,y,z,allow_break?}},
  follow_player{{name}}, wait{{seconds}}, mine_block{{x,y,z}}|{{kind,count<=16,radius<=32}},
  eat{{item?}}, craft{{item,count}}, equip{{item?}}, place_block{{item,x,y,z}}|{{item,count<=4 pillar}}, remember{{name,body}}.
- wait REQUIRES an integer "seconds" (1-60). NEVER wait{{}}, never "ticks" — "until dawn" is
  wait{{"seconds":60}}. eat's optional arg is named "item", never "food".
- craft ONLY these outputs: OakPlanks, Stick, CraftingTable, Torch, Furnace, Chest, Bread, Shield,
  WoodenPickaxe, WoodenAxe, WoodenSword, StonePickaxe, StoneAxe, StoneSword, IronPickaxe, IronAxe,
  IronSword, IronIngot, CookedBeef, CookedPorkchop. Nothing else — Charcoal, EyeOfEnder, armor,
  buckets, and diamond gear are NOT craftable by this bot.
- All item/block/mob names: exact PascalCase registry form (OakLog, DeepslateDiamondOre, Zombie).
  nearby_blocks holds REAL BLOCK names only — never scenery/abstract nouns (Village, River,
  Forest, OakTree, CaveOpening, Fall are all invalid) and never mobs (mobs go in nearby_mobs).
  Traps: grass underfoot is GrassBlock, the plant is ShortGrass; deepslate is Deepslate; generic
  "wood" is OakLog; a spawner is Spawner. Unsure of an exotic block name? Use a common one.
- Compass math: E=+x, W=-x, S=+z, N=-z (U=+y, D=-y). An xyz-mode mine_block/place_block target
  must be the EXACT derived coordinate of a same-kind nearby_blocks entry ("IronOre E4" from
  x=112 means mine at x=116; tolerance 1). No matching percept entry? Use kind-mode mine_block
  instead of inventing coordinates. goto may travel far, but keep y within [-64, 320].
- The situation key is spelled time_of_day — exactly (no variants).
- situation keys exactly: health, hunger, inventory, holding, position, time_of_day, nearby_blocks,
  nearby_mobs, items_on_ground, recent_chat, events.
- 1-3 ideal_actions; each why is ONE short situated sentence referencing observation facts.
- hunt_mob is the combat tool; never claim there is no mob-attack tool. Creepers are the exception:
  wall/retreat, never casual melee.
- tags must include "difficulty:{difficulty}", "phase:{phase}", "leaf:{leaf}", "gen:factory-v1".
- ids: "factory-{leaf}-" + a short unique suffix of your choice.

Decision leaf: {leaf} — {desc}
Rubric (the judge scores against this): {rubric}
Known WRONG answers to avoid: {distractors}

Gold examples of format and register:
{exemplars}

Now write {k} NEW scenarios for this situation card (vary the concrete details, respect every
constraint; the card gives constraints, you invent the coherent specifics):
{card}
"""


def render_prompt(card, tax, gold_by_leaf, recycled_by_leaf, k):
    leaf_def = next(l for l in tax["leaves"] if l["leaf"] == card["leaf"])
    ex = list(gold_by_leaf.get(card["leaf"], []))
    # pad with gold from other leaves for format coverage (6 gold + up to 2 recycled)
    other = [e for lf, lines in sorted(gold_by_leaf.items()) if lf != card["leaf"] for e in lines]
    ex = (ex + other)[:6] + list(recycled_by_leaf.get(card["leaf"], []))[:2]
    return PROMPT_HEADER.format(
        k=k, leaf=leaf_def["leaf"], desc=leaf_def["desc"], rubric=leaf_def["rubric"],
        distractors="; ".join(leaf_def["distractors"]),
        difficulty=card["difficulty"], phase=card["phase"],
        exemplars="\n".join(ex),
        card=json.dumps(card, sort_keys=True),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-leaf", type=int, default=40, help="cards per taxonomy leaf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--emit-prompts", metavar="CARDS_JSONL", help="render prompts for existing cards instead of sampling")
    ap.add_argument("--gold", default=str(HERE / "exemplars" / "gold.jsonl"))
    ap.add_argument("--recycled", default="", help="optional verified-output jsonl recycled as extra exemplars")
    ap.add_argument("--k", type=int, default=4, help="scenarios requested per prompt")
    args = ap.parse_args()

    tax = load_taxonomy()

    if args.emit_prompts:
        def by_leaf(path):
            out = {}
            if path and Path(path).exists():
                for line in Path(path).read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    leaf = next((t.split(":", 1)[1] for t in json.loads(line).get("tags", []) if t.startswith("leaf:")), "")
                    out.setdefault(leaf, []).append(line.strip())
            return out
        gold, recycled = by_leaf(args.gold), by_leaf(args.recycled)
        n = 0
        with open(args.out, "w", encoding="utf-8") as f:
            for line in Path(args.emit_prompts).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                card = json.loads(line)
                f.write(json.dumps({"card_id": card["card_id"], "leaf": card["leaf"],
                                    "prompt": render_prompt(card, tax, gold, recycled, args.k)},
                                   sort_keys=True) + "\n")
                n += 1
        print(f"rendered {n} prompts -> {args.out}")
        return

    rng = random.Random(args.seed)
    per_diff = {"easy": 0.4, "medium": 0.4, "hard": 0.2}
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for leaf_def in tax["leaves"]:
            idx = 0
            for diff, frac in per_diff.items():
                for _ in range(max(1, round(args.per_leaf * frac))):
                    card = sample_card(rng, tax, leaf_def, diff, idx)
                    f.write(json.dumps(card, sort_keys=True) + "\n")
                    idx += 1
                    n += 1
    print(f"sampled {n} cards across {len(tax['leaves'])} leaves -> {args.out}")


if __name__ == "__main__":
    main()
