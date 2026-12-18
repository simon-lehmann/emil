"""Shared bits of the bake: which logged steps are used, and the two states built from a
logged row — the student's (what the bot was shown) and the teacher's (the same plus one
line saying where the thing that serves his purpose is; plus the skills, when given)."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

HEADERS = ("\nYour goal (set", "\nPictures:", "\nChat:", "\nWhat happened:", "\nYour last controls", "\nCrosshair:")


def read_skills(skills_dir: Path) -> list[tuple[str, str]]:
    """(name, body) of every skill file, by file name."""
    out = []
    for p in sorted(skills_dir.glob("*.md")):
        text = p.read_text()
        name, body = p.stem, text
        if text.startswith("---"):
            front, _, body = text[3:].partition("\n---")
            for line in front.splitlines():
                if line.startswith("name:"):
                    name = line.split(":", 1)[1].strip()
        out.append((name, body.strip()))
    return out


def strip_skill(state: str) -> str:
    """The logged state without its `Your skill "<name>":` section."""
    start = state.find('\nYour skill "')
    if start < 0:
        return state
    ends = [i for i in (state.find(h, start + 1) for h in HEADERS) if i >= 0]
    end = min(ends) if ends else len(state)
    return state[:start] + state[end:]


def with_skills(state: str, skills: list[tuple[str, str]]) -> str:
    """The stripped state with every skill in the place the bot puts the one it picked."""
    bare = strip_skill(state)
    first, sep, rest = bare.partition("\n")
    block = "".join(f'Your skill "{n}":\n{b}\n' for n, b in skills)
    return first + sep + block + rest


def purposes(registry: Path) -> dict[str, dict]:
    """stage id -> its `purpose` ({"goal", "served_by"}), for the stages that have one."""
    stages = json.loads(registry.read_text())["stages"]
    return {s["id"]: s["purpose"] for s in stages if s.get("purpose")}


def _words(kind: str) -> str:
    """"CraftingTable" -> "crafting table"."""
    out = []
    for c in kind:
        if c.isupper() and out:
            out.append(" ")
        out.append(c.lower())
    return "".join(out)


def thing(kind: str) -> str:
    """What a player would call it, with its article: a log is a tree, an ore is ore
    whatever rock holds it, a bed is a bed whatever its colour."""
    w = _words(kind).replace("_", " ")
    if w.endswith(" log"):
        w = w[:-4].replace("stripped ", "") + " tree"
    elif w.endswith(" ore"):
        return w.replace("deepslate ", "")
    elif w.endswith(" bed"):
        w = "bed"
    return ("an " if w[0] in "aeiou" else "a ") + w


def served(row: dict):
    """The nearest thing in his line of sight that serves the rollout's purpose:
    (kind, degrees right (+) or left (-) of where he faces, horizontal distance, blocks
    up (+) or down (-) from his feet). None when the step has no purpose, no position,
    or nothing of the kind is in sight."""
    purpose, pos, sees = row.get("_purpose"), row.get("pos"), row.get("sees")
    if not purpose or not pos or not sees:
        return None
    wanted = purpose["served_by"]
    found = [(k, p) for k, p in sees.get("blocks", []) if any(k.endswith(w) for w in wanted)]
    found += [(k, p) for k, p in sees.get("creatures", []) if k in wanted]
    best = None
    for kind, p in found:
        centre = 0.5 if isinstance(p[0], int) else 0.0
        dx, dz = p[0] + centre - pos[0], p[2] + centre - pos[2]
        dist = math.hypot(dx, dz)
        if best is None or dist < best[2]:
            # The game's yaw: 0 = south (+z), 90 = west (-x); a larger yaw is a turn to the right.
            rel = (math.degrees(math.atan2(-dx, dz)) - row["yaw"] + 180) % 360 - 180
            best = (kind, rel, dist, p[1] - pos[1])
    return best


def fact(row: dict):
    """The teacher's one extra line: where the thing that serves his purpose is, in plain
    words. It states what is there and says nothing of what to do. The student never
    reads it."""
    s = served(row)
    if s is None:
        return None
    kind, rel, dist, dy = s
    side, off = ("right" if rel > 0 else "left"), abs(rel)
    if off <= 12:
        where = "straight ahead of you"
    elif off < 25:
        where = f"ahead and slightly to your {side}"
    elif off < 70:
        where = f"ahead and to your {side}"
    elif off <= 110:
        where = f"to your {side}"
    elif off < 160:
        where = f"behind you and to your {side}"
    else:
        where = "behind you"
    height = f", {abs(round(dy))} blocks {'above' if dy > 0 else 'below'} you" if abs(dy) >= 3 else ""
    name = thing(kind)
    verb = "is" if name.split()[0] in ("a", "an") else "is some"
    return f"There {verb} {name} about {max(round(dist), 1)} blocks away, {where}{height}."


def good_controls(row: dict):
    """A SCORE for the reports, never a training target: the controls that bring him to
    the thing that serves his purpose — walk when it is within 25 degrees of where he
    faces, else turn to its side; within reach and ahead, also the two clicks. None when
    nothing that serves the purpose is in sight."""
    s = served(row)
    if s is None:
        return None
    _, rel, dist, _ = s
    side = "right" if rel > 0 else "left"
    if abs(rel) > 25:
        return [f"turn_{side}_30", f"turn_{side}_10"]
    good = ["forward", "hold_forward", "jump_forward"]
    return good + ["attack", "use"] if dist < 4 else good


def bearing(row: dict):
    s = served(row)
    return None if s is None else (s[1], s[2])


def teacher_state(row: dict, skills: list[tuple[str, str]]) -> str:
    """The student's state plus the fact line under his goal (and every skill, when any
    are given)."""
    state = with_skills(row["state"], skills) if skills else strip_skill(row["state"])
    f = fact(row)
    if f:
        head, sep, rest = state.partition("\nYour goal (set")
        if sep:
            line, nl, tail = rest.partition("\n")
            state = head + sep + line + nl + f + "\n" + tail
    return state


def steps(episodes_dir: Path, since: int, pattern: str = "ep-*-EmilC.jsonl", registry: Path | None = None):
    """Every world step (no open screen) with the HUD in the picture, oldest first:
    (episode stem, menu row, clef row, [frame paths]). Episodes are searched under
    `episodes_dir` at any depth (a stage batch keeps one folder per rollout). A step of a
    stage rollout carries that stage's purpose as row["_purpose"]."""
    known = purposes(registry) if registry and registry.is_file() else {}
    out = []
    for ep in sorted(episodes_dir.rglob(pattern), key=lambda p: p.name):
        if int(ep.name.split("-")[1]) < since:
            continue
        fdir = ep.parent / (ep.stem + ".frames")
        menu, purpose = None, None
        for line in ep.open(errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "session":
                purpose = known.get((r.get("stage") or {}).get("id"))
            elif r.get("kind") == "clef_menu":
                menu = r
            elif r.get("kind") == "clef" and menu and not r.get("screen") and "hud" in r:
                frames = [fdir / f"{f}.png" for f in [*r.get("past_frames", []), r["frame"]]]
                if all(f.is_file() for f in frames):
                    # A step was sent the hold OR the let-go of each key (clef.rs
                    # `offered`); its "probs" keys are the options it had.
                    sent = {k: v for k, v in menu["criteria"].items() if k in (r.get("probs") or menu["criteria"])}
                    if purpose:
                        r["_purpose"] = purpose
                    out.append((ep.stem, {**menu, "criteria": sent}, r, frames))
    return out


def split(all_steps: list, val_every: int = 7, seed: int = 1):
    """Held-out = whole episodes (every `val_every`-th by a hash of its name): steps of
    one rollout are near-duplicates of each other, so a split inside a rollout would
    leak. Returned in a mixed order so a partial run has both."""
    import zlib
    train = [s for s in all_steps if zlib.crc32(s[0].encode()) % val_every]
    val = [s for s in all_steps if not zlib.crc32(s[0].encode()) % val_every]
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(val)
    order, ti, vi = [], 0, 0
    while ti < len(train) or vi < len(val):
        for _ in range(5):
            if ti < len(train):
                order.append(("train", train[ti])); ti += 1
        if vi < len(val):
            order.append(("val", val[vi])); vi += 1
    return order
