"""Shared plumbing for the Clef evals: episode reading, Clef calls, frame cases."""
from __future__ import annotations

import base64
import gzip
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ROOT / "data" / "episodes"
CASES = ROOT / "eval" / "frames"
RESULTS = ROOT / "eval" / "results"
CLEF_URL = "http://127.0.0.1:11437"
LLM_URL = "http://127.0.0.1:8000/v1"


def read_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written last line of a live episode


def clef_episodes() -> list[Path]:
    """Episodes the decision model drove, newest first."""
    out = []
    for p in sorted(EPISODES.glob("ep-*.jsonl*"), key=lambda p: p.stat().st_mtime, reverse=True):
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", errors="replace") as fh:
            head = "".join(fh.readline() for _ in range(5))
        if '"kind":"clef' in head or '"driver":"clef"' in head:
            out.append(p)
    return out


def frames_dir(episode: Path) -> Path:
    return episode.parent / (episode.name.split(".jsonl")[0] + ".frames")


def step_menu(menu: dict, row: dict) -> dict:
    """The menu as this step was sent it: held keys swap hold_* for release_*
    (clef.rs `offered`), and the row's "probs" keys are the options it had."""
    probs = row.get("probs")
    if not isinstance(probs, dict) or not probs:
        return menu
    return {**menu, "criteria": {k: v for k, v in menu["criteria"].items() if k in probs}}


def episode_steps(episode: Path):
    """(menu row, clef row, frame path or None) for every step of an episode."""
    menu, fdir = None, frames_dir(episode)
    for r in read_rows(episode):
        if r.get("kind") == "clef_menu":
            menu = r
        elif r.get("kind") == "clef" and menu is not None:
            frame = fdir / f"{r.get('frame', '')}.png"
            yield step_menu(menu, r), r, frame if frame.is_file() else None


def ask_clef(state: str, png: bytes, instructions: str, criteria: dict, url: str = CLEF_URL,
             timeout: float = 60) -> tuple[dict, float]:
    """The request the bot sends (clef.rs `choose`) -> (probabilities, latency ms)."""
    body = json.dumps({
        "model": "clef",
        "state": state,
        "images": [base64.b64encode(png).decode()],
        "questions": {"pick": {"type": "choice", "instructions": instructions, "criteria": criteria}},
    }).encode()
    req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    probs = out["answers"]["pick"]["probabilities"]
    return probs, out.get("latency_ms", (time.time() - t0) * 1000)


def clef_health(url: str = CLEF_URL) -> dict:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001 — reported, not raised
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------- frame cases
#
# A case is one frozen decision: the exact picture and state text Clef was
# shown, the menu as sent, and labels. eval/frames/<id>/{case.json,frame.png}.
#   acceptable  controls a person judged fine here (human cases only)
#   wrong       controls judged wrong here; for `auto` cases, controls that
#               provably cannot do anything in this state (see noop_controls)
#   logged      Clef's probabilities when the bot made this decision live


def case_id(episode: str, step: int) -> str:
    return f"{episode.removeprefix('ep-')}-{step:06d}"


def save_case(case: dict, png: bytes) -> Path:
    d = CASES / case["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "frame.png").write_bytes(png)
    (d / "case.json").write_text(json.dumps(case, indent=1, ensure_ascii=False) + "\n")
    return d


def load_cases(source: str | None = None) -> list[tuple[dict, bytes]]:
    out = []
    for cj in sorted(CASES.glob("*/case.json")):
        case = json.loads(cj.read_text())
        if source and case.get("source") != source:
            continue
        out.append((case, (cj.parent / "frame.png").read_bytes()))
    return out


def case_from_step(episode: Path, menu: dict, row: dict, source: str) -> dict:
    ep = episode.name.split(".jsonl")[0]
    return {
        "id": case_id(ep, row["step"]),
        "source": source,
        "episode": ep,
        "step": row["step"],
        "state": row["state"],
        "hud": row.get("hud", ""),
        "instructions": menu["instructions"],
        "criteria": menu["criteria"],
        "logged": {"choice": row.get("choice"), "probs": row.get("probs"), "outcome": row.get("outcome")},
        "acceptable": [],
        "wrong": [],
        "note": "",
    }


# ------------------------------------------------------- mechanical no-ops
#
# Controls that cannot change anything in the state as written — facts read
# off the state text, never a judgment of what good play is. A policy putting
# probability on these is pressing a key that does nothing.

def facts(row: dict) -> str:
    """The state text plus what the picture's HUD showed (the bot logs it as
    `hud` since the health, hotbar and crosshair lines moved into the frame)."""
    return f"{row.get('state', '')}\n{row.get('hud', '')}"


def crosshair(state: str) -> str | None:
    m = re.search(r"^Crosshair: (.+)$", state, re.M)
    return m.group(1).strip() if m else None


def hotbar(state: str) -> tuple[list[str], int | None]:
    """(slot contents 1..9, selected index 0-based) from the HUD line."""
    m = re.search(r"^Hotbar \(selected in brackets\): (.+)$", state, re.M)
    if not m:
        return [], None
    slots, sel = [], None
    for i, part in enumerate(p.strip() for p in m.group(1).split(", ")):
        if part.startswith("["):
            sel = i
            part = part.strip("[]")
        slots.append(part.split(" ", 1)[1] if " " in part else "")
    return slots, sel


def noop_controls(state: str, criteria: dict) -> dict[str, str]:
    """control id -> why it cannot do anything here."""
    out: dict[str, str] = {}
    ch = crosshair(state)
    slots, sel = hotbar(state)
    held = slots[sel] if sel is not None and sel < len(slots) else None
    empty_hand = held in (None, "", "empty")
    if ch == "nothing within reach" and "attack" in criteria:
        out["attack"] = "crosshair on nothing within reach: the swing hits nothing"
    if ch == "nothing within reach" and empty_hand and "use" in criteria:
        out["use"] = "empty hand and nothing under the crosshair"
    if sel is not None and f"hotbar_{sel + 1}" in criteria:
        out[f"hotbar_{sel + 1}"] = "that slot is already selected"
    if empty_hand and "pillar_up" in criteria:
        out["pillar_up"] = "empty hand: there is no block to place"
    return out
