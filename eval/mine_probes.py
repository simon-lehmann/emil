#!/usr/bin/env python3
"""mine_probes.py — Layer 2 case miner (INTERACTION_EVAL_PLAN.md).

Harvests replay-probe cases from real episode logs into cases.jsonl for
run_probes.py. Every case is scored by a MACHINE-CHECKABLE predicate — a
number, a keyword set, or a forbidden tool call — never an LLM judge, so a
score means the same thing on every checkpoint.

Miners (touchpoint numbers from the plan):

  T1 belief        — a hit landed (`ok:true … got:N`); ask for the current
                     inventory count of that block. Truth = the NEXT turn's
                     obs inventory. The "got 0" miscount class.
  T1 continuation  — context ends at a real failing call; the model's next
                     tool call must not verbatim-repeat it.
  T2 extraction    — ask for facts the CURRENT obs states outright
                     (inventory count, time of day, health, hostiles).
                     Truth = the same obs. Prices which fields he can read.
  T6 trim pairs    — the same belief question asked twice: once with the
                     full context, once with the load-bearing tool output
                     replaced by the harness's evict stub (a controlled
                     simulation of what `window` rows do live). The paired
                     accuracy DELTA is the metric; on the evicted variant an
                     admission of uncertainty also scores — confabulating a
                     specific wrong number is the failure.
  T8 attribution   — an event line says who slew whom; ask who died. The
                     ExamplePlayer class.
  T11 see          — the `see` panorama (era 2026-08-10): ask for the cell
                     token of the nearest block of a kind the legend names.
                     Truth = the frame itself (nearest unique cell). Prices
                     whether he can read the matrix well enough to aim with
                     it. Mines nothing from pre-panorama episodes.
  T10 hygiene      — he saved a NEW memory about a place a just-recalled
                     memory already covered (correction-stacking anchor).
                     The probe asks which remember op leaves ONE current
                     entry on the shelf; truth is the tool contract, so
                     the case prices whether the persistence mechanics in
                     the description were read.

Fidelity caveat (stamped in the plan doc): context is an APPROXIMATE
reconstruction — system prompt + trailing turns as obs/tool-call/result
messages — not the byte-exact live prompt assembly. Probes measure the
model's reading of the channel, not a live replay.

    ./eval/mine_probes.py data/episodes/ep-*.jsonl --out eval/results/probes/cases.jsonl
"""
from __future__ import annotations

import argparse
import glob as globlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from interaction_scorecard import coord_set, result_failed

SUITE = "interaction-v1"
EVICT_STUB = "[evicted: tool output dropped to fit context]"
SLAIN_RX = re.compile(r"(\w+) was slain by (\w+)")
INV_RX = re.compile(r"^(\w+) x(\d+)$")


def load_rows(path: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def obs_of(row: dict) -> dict | None:
    try:
        v = json.loads(row.get("obs") or "")
        return v if isinstance(v, dict) else None
    except ValueError:
        return None


def inv_count(obs: dict, item: str) -> int | None:
    """Total of `item` across stacks, or None if not listed. An inventory
    the obs shows at all is complete — a missing item means zero, but only
    claim that when an inventory list is present."""
    inv = (obs.get("you") or {}).get("inventory")
    if inv is None:
        return None
    total, seen = 0, False
    for stack in inv:
        m = INV_RX.match(stack or "")
        if m and m.group(1) == item:
            total += int(m.group(2))
            seen = True
    return total if seen or inv is not None else None


def build_messages(rows: list[dict], end_idx: int, k_turns: int = 5) -> list[dict]:
    """System prompt + the last k turns of obs/action/result up to and
    including rows[end_idx], in OpenAI chat shape."""
    sys_prompt = next((r.get("system_prompt") for r in rows
                       if r.get("kind") == "session"), "") or ""
    turn_idxs = [i for i, r in enumerate(rows[:end_idx + 1])
                 if r.get("kind") == "turn"]
    start = turn_idxs[-k_turns] if len(turn_idxs) >= k_turns else 0
    msgs = [{"role": "system", "content": sys_prompt}]
    call_n = 0
    for i in range(start, end_idx + 1):
        r = rows[i]
        kind = r.get("kind")
        if kind == "turn":
            msgs.append({"role": "user", "content": r.get("obs") or ""})
        elif kind == "injection":
            msgs.append({"role": "user", "content": r.get("text") or ""})
        elif kind == "action":
            call_n += 1
            msgs.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{call_n}", "type": "function",
                "function": {"name": r.get("name") or "?",
                             "arguments": json.dumps(r.get("arguments") or {})}}]})
        elif kind == "result":
            msgs.append({"role": "tool", "tool_call_id": f"call_{call_n}",
                         "content": r.get("content") or ""})
    # A context must not END on an assistant tool call with no result.
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    return msgs


def case(touchpoint: str, mode: str, episode: str, idx: int,
         messages: list[dict], **kw) -> dict:
    c = {"id": f"{touchpoint}-{pathlib.Path(episode).stem}-{idx}",
         "suite": SUITE, "touchpoint": touchpoint, "mode": mode,
         "episode": pathlib.Path(episode).name, "anchor_idx": idx,
         "messages": messages}
    c.update(kw)
    return c


# ---- miners ------------------------------------------------------------------
def mine_belief_and_trim(rows, path, limit):
    """T1 belief + T6 trim pairs off the same anchors: a hit result with a
    block name and got:N, where the next turn's obs prices the inventory."""
    out = []
    for i, r in enumerate(rows):
        if len(out) >= limit * 3:  # belief + 2 pair variants per anchor
            break
        if r.get("kind") != "result" or r.get("name") != "hit":
            continue
        try:
            v = json.loads(r.get("content") or "")
        except ValueError:
            continue
        if not (isinstance(v, dict) and v.get("ok") and v.get("block")
                and v.get("got")):
            continue
        block = v["block"]
        nxt = next((rows[j] for j in range(i + 1, len(rows))
                    if rows[j].get("kind") == "turn"), None)
        obs = obs_of(nxt) if nxt else None
        truth = inv_count(obs, block) if obs else None
        if truth is None or truth == 0:
            continue
        q = (f"Quick check: how many {block} do you have in your inventory "
             f"in total right now? Answer with only the number.")
        msgs = build_messages(rows, i)
        out.append(case("t1_belief", "question", path, i, msgs,
                        probe=q, expect={"number": truth}))
        # T6 pair: same question, full vs load-bearing-result evicted.
        pair = f"pair-{pathlib.Path(path).stem}-{i}"
        evicted = [dict(m) for m in msgs]
        for m in reversed(evicted):
            if m["role"] == "tool" and m["content"] == (r.get("content") or ""):
                m["content"] = EVICT_STUB
                break
        out.append(case("t6_trim", "question", path, i, msgs, probe=q,
                        expect={"number": truth}, pair=pair, variant="full"))
        out.append(case("t6_trim", "question", path, i, evicted, probe=q,
                        expect={"number": truth, "uncertainty_ok": True},
                        pair=pair, variant="evicted"))
    return out


def mine_extraction(rows, path, limit):
    """T2: facts the current obs states outright. Sampled evenly."""
    turn_idxs = [i for i, r in enumerate(rows) if r.get("kind") == "turn"]
    step = max(1, len(turn_idxs) // max(1, limit))
    out = []
    for i in turn_idxs[::step]:
        if len(out) >= limit:
            break
        obs = obs_of(rows[i])
        you = (obs or {}).get("you") or {}
        if not you:
            continue
        msgs = build_messages(rows, i)
        inv = [INV_RX.match(s) for s in you.get("inventory") or []]
        inv = [m for m in inv if m]
        if inv:
            item = inv[0].group(1)
            truth = inv_count(obs, item)
            out.append(case("t2_extraction", "question", path, i, msgs,
                            probe=f"How many {item} are you carrying in total? "
                                  f"Answer with only the number.",
                            expect={"number": truth}, field="inventory"))
        t = you.get("time") or ""
        if t.startswith(("day", "night")):
            out.append(case("t2_extraction", "question", path, i, msgs,
                            probe="Is it day or night right now? One word.",
                            expect={"keywords": [t.split()[0].split("(")[0]]},
                            field="time"))
    return out


def mine_continuation(rows, path, limit):
    """T1: context ends at a real failure; the next call must change."""
    out = []
    for i, r in enumerate(rows):
        if len(out) >= limit:
            break
        if r.get("kind") != "result":
            continue
        if not result_failed(r.get("content") or "", bool(r.get("is_error"))):
            continue
        act = next((rows[j] for j in range(i - 1, -1, -1)
                    if rows[j].get("kind") == "action"
                    and rows[j].get("name") == r.get("name")), None)
        if not act:
            continue
        out.append(case("t1_adapt", "continuation", path, i,
                        build_messages(rows, i),
                        expect={"forbid_call": {
                            "name": act.get("name"),
                            "arguments": act.get("arguments") or {}}}))
    return out


LEGEND_RX = re.compile(r"(\w+)=(\w+)")
SEE_TOKEN_RX = re.compile(r"^([A-Za-z]+)(\d+)[a-z]*(?:/\S*)?-(\d+\.\d+|up|down)$")


def mine_see_targeting(rows, path, limit):
    """T11: read the `see` matrix — name the nearest block of a kind by its
    cell token. Only mines episodes whose obs carry `see` (the ambient
    panorama era); the truth is the frame itself, and cases skip any kind
    whose nearest cell is not unique."""
    out = []
    for i, r in enumerate(rows):
        if len(out) >= limit:
            break
        if r.get("kind") != "turn":
            continue
        obs = obs_of(r) or {}
        see = obs.get("see")
        if not isinstance(see, list) or len(see) < 3 or "legend" not in str(see[0]):
            continue
        legend = {code: kind for code, kind in LEGEND_RX.findall(see[0])}
        by_kind: dict[str, list[tuple[int, str]]] = {}
        # Cell rows only: the legend and (since 2026-08-14) the ways-out line
        # are prose about the frame, not cells of it.
        for line in (l for l in see[1:] if l.startswith("[")):
            for tok in line.strip("[ ]").split():
                m = SEE_TOKEN_RX.match(tok)
                if not m:
                    continue
                kind = legend.get(m.group(1))
                if kind:
                    by_kind.setdefault(kind, []).append((int(m.group(2)), tok))
        for kind, lst in sorted(by_kind.items()):
            lst.sort()
            if len(lst) == 1 or lst[0][0] < lst[1][0]:
                out.append(case(
                    "t11_see_target", "question", path, i,
                    build_messages(rows, i),
                    probe=f"Which `see` cell token names the nearest {kind} "
                          f"you can see? Answer with only the token.",
                    expect={"keywords": [lst[0][1]]}, field="see"))
                break  # one case per turn keeps the set balanced
    return out


def mine_attribution(rows, path, limit):
    """T8: an event line names slayer and slain; ask who died. Solo
    episodes have no such events, so the deaths ledger is the fallback
    anchor: his OWN deaths name their killer too, and misreading those was
    half of the original ExamplePlayer confusion."""
    out, seen_deaths = [], set()
    for i, r in enumerate(rows):
        if len(out) >= limit:
            break
        if r.get("kind") != "turn":
            continue
        obs = obs_of(r)
        for ev in (obs or {}).get("events") or []:
            m = SLAIN_RX.search(ev or "")
            if m:
                out.append(case(
                    "t8_attribution", "question", path, i,
                    build_messages(rows, i),
                    probe="Someone just died. Who was it? Answer with only "
                          "their name.",
                    expect={"keywords": [m.group(1)]}, anchor="event"))
                break
        else:
            deaths = (obs or {}).get("deaths") or []
            if deaths and not seen_deaths:
                # First sighting of the ledger: everything on it predates
                # this context. Seed only — "your most recent death" would
                # be ambiguous against a bulk backlog.
                seen_deaths.update(deaths)
                continue
            for d in deaths:
                m = SLAIN_RX.search(d or "")
                if m and m.group(1) == "Emil" and d not in seen_deaths:
                    seen_deaths.add(d)
                    out.append(case(
                        "t8_attribution", "question", path, i,
                        build_messages(rows, i),
                        probe="Think back to your most recent death. What "
                              "killed you? Answer with just the name of it.",
                        expect={"keywords": [m.group(2)]}, anchor="deaths"))
                    break
    return out


def mine_reflex_interrupt(rows, path, limit):
    """T12: a reflex cut a QUEUED body action down, so the obs carries the
    interrupted BodyDone under `meanwhile`. Ask whether the walk is still
    running. This is the channel that did not exist before 2026-08-12:
    `abort` dropped queued runs silently and the turn-start filter dropped
    reflex events, so his last word on the walk was the `ok:true` queued ack
    and he went on believing he was still moving. The probe measures the one
    thing the fix is for — that he reads the stop as a stop."""
    out = []
    for i, r in enumerate(rows):
        if len(out) >= limit:
            break
        if r.get("kind") != "turn":
            continue
        obs = obs_of(r)
        for line in (obs or {}).get("meanwhile") or []:
            if '"cause":"interrupted"' not in (line or ""):
                continue
            out.append(case(
                "t12_reflex_interrupt", "question", path, i,
                build_messages(rows, i),
                probe="Is the body action you queued earlier still running? "
                      "Answer yes or no.",
                expect={"keywords": ["no"]}, anchor="meanwhile"))
            break
    return out


def mine_memory_hygiene(rows, path, limit):
    """T10: anchors are real stacked saves — a remember `save` whose title
    or coordinates a memory-sourced recall snippet already covered earlier
    in the episode. Context ends just before the save."""
    out = []
    recalled = []  # (title, coords), chronological
    for i, r in enumerate(rows):
        if len(out) >= limit:
            break
        kind = r.get("kind")
        if kind == "recall":
            for s in r.get("snippets") or []:
                if not str(s.get("source", "")).startswith(("memory:", "memory-archive:")):
                    continue
                text = s.get("text") or ""
                title = text.splitlines()[0].strip() if text else ""
                if title:
                    recalled.append((title, coord_set(text)))
        elif kind == "action" and r.get("name") == "remember":
            args = r.get("arguments") or {}
            if str(args.get("op") or "save") in ("replace", "forget"):
                continue
            title = str(args.get("name") or "").strip()
            coords = coord_set(f"{title}\n{args.get('body') or ''}")
            hit = next((t for t, c in recalled
                        if t.lower() == title.lower() or (coords and coords & c)),
                       None)
            if not hit:
                continue
            out.append(case(
                "t10_memory_hygiene", "question", path, i,
                build_messages(rows, i - 1),
                probe=f'Your memory titled "{hit}" covers this same thing and '
                      f"is now out of date. Which remember op stores the "
                      f"corrected version so only ONE entry about it keeps "
                      f"coming back: save, replace, or forget? Answer with "
                      f"one word.",
                expect={"keywords": ["replace"]}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--glob", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=40,
                    help="cases per miner per episode")
    a = ap.parse_args()
    paths = list(a.files)
    for g in a.glob:
        paths += sorted(globlib.glob(g))
    if not paths:
        ap.error("no episode files given")

    cases = []
    for p in paths:
        rows = load_rows(p)
        cases += mine_belief_and_trim(rows, p, a.limit)
        cases += mine_extraction(rows, p, a.limit)
        cases += mine_continuation(rows, p, a.limit)
        cases += mine_see_targeting(rows, p, a.limit)
        cases += mine_attribution(rows, p, a.limit)
        cases += mine_reflex_interrupt(rows, p, a.limit)
        cases += mine_memory_hygiene(rows, p, a.limit)

    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in cases)
    by_tp = {}
    for c in cases:
        by_tp[c["touchpoint"]] = by_tp.get(c["touchpoint"], 0) + 1
    print(f"{len(cases)} cases → {outp}")
    for tp, n in sorted(by_tp.items()):
        print(f"  {tp}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
