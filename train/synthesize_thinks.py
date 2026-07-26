#!/usr/bin/env python3
"""synthesize_thinks.py — action-BLIND decision-reasoning synthesis for SFT thinks.

WHY: distill_thinks.py only covers the ~13% of episode turns that logged a
`reasoning` block. The other ~87% fall through to build_dataset.py::_fallback_think,
which composes one sentence FROM THE ACTION ITSELF ("Next: mine 3 Stone, then
craft pickaxe.") — a PATTERN, not a DECISION. This tool fills that gap with
genuine pre-action decision reasoning, writing the SAME train/data/thinks.jsonl
sidecar so build_dataset.py attaches it identically (reasoning_content on the
first assistant message → rendered inside <think>…</think>).

THE ONE GUARDRAIL — why this design, and not the obvious one:
We do NOT show the generator the logged action and ask it to justify it. Showing
the answer and asking for a rationale is MOTIVATED REASONING: it manufactures a
confident, fact-rich rationale for whatever action it is handed — including the
~87%-error flail turns the logs are full of — which is exactly the failure that
lobotomized v6/v7/v8 (places items it doesn't hold, mines air its stale plan
invented, fabricates progress — see emil-empty-think-lobotomy).

Instead we run the base REASONING model FORWARD from the pre-action state ALONE
(observation + retrieved memory; action-blind AND outcome-blind), let it decide
for itself, and KEEP its reasoning ONLY IF its independently-chosen action AGREES
with what was actually logged. Agreement is a free, deterministic discard of
bad-action turns — no is_error leakage, no colluding LLM judge. Prior art is
unambiguous: answer-EXPOSED synthesis scored −0.47 BELOW the base model, while
hidden-answer forward synthesis scored +3.79 (Context-CoT, arXiv 2605.25354);
STaR keeps only rationales that reach the target; on-policy same-family
generation preserves the model's own <think> voice (Thinking Machines,
on-policy distillation). The single LLM call per turn is the forward pass; every
gate below is deterministic, so the model never approves its own future targets.

PIPELINE ORDER (prepare_data.sh): run distill_thinks.py FIRST, then this. Both
append to train/data/thinks.jsonl and gap-fill on the (ep_id, turn) `done` set, so
authentic distilled thinks (compressed from the model's REAL logged reasoning)
always win; synthesis only fills turns distillation left empty. On ANY gate
failure we SKIP (write nothing) → build's _fallback_think covers the turn, never
empty, never worse than today. Idempotent/incremental: reruns only pay for new
turns.

  python3 train/synthesize_thinks.py [--episodes-dir data/episodes] \
      [--out train/data/thinks.jsonl] [--base http://127.0.0.1:8000/v1] \
      [--limit N] [--dry-run]

IMPORTANT: point --base at a server running the UNTUNED Nemotron base (or the
strongest available reasoning model) — NEVER a lobotomized emil finetune. A
checkpoint with the pathology authoring 87% of its own next-cycle targets is the
fastest path to a 4th wasted run.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sys
import urllib.request

# Frozen tool vocabulary — imported so this stays in lockstep with the gate that
# guards the SFT set (build_dataset.py transcribes bot/src/skills.rs). build_dataset
# has no heavy import-time work, so this is cheap.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "train"))
import build_dataset as bd  # noqa: E402  (TOOL_SCHEMAS / TOOL_NAMES)

# Tools that are body-not-brain movement/register noise: build's diversity gate
# drops turns whose only action is one of these, so synthesizing for them is wasted
# work (and they carry no decision worth teaching). Coarse mirror of build's filter;
# build does the authoritative drop, so this only saves LLM calls.
_MOVEMENT_META = frozenset({"goto", "wait", "follow_player", "hunt_player",
                            "chat", "end_turn"})
# The discriminative object argument per tool, in priority order — used for the
# agreement check (same tool + same object = same decision; counts/coords ignored).
_OBJ_KEYS = ("item", "kind", "name", "entity", "plan")

# Capitalized words that are ordinary English (sentence starts, pronouns, glue) —
# NOT game entities. Any OTHER capitalized token in a think must trace to the obs.
_CAP_STOPWORDS = frozenset({
    "I", "I'll", "I'm", "I've", "I'd", "The", "A", "An", "My", "Me", "To", "For",
    "So", "Since", "Now", "Next", "Then", "It", "Its", "If", "But", "And", "Or",
    "No", "Not", "With", "Without", "This", "That", "These", "Those", "Here",
    "There", "Need", "Get", "Go", "Going", "Mine", "Craft", "Place", "Use", "Eat",
    "Keep", "Stay", "Head", "Move", "Wait", "First", "Before", "While", "Better",
    "Best", "Safer", "Closest", "Nearest", "Low", "Only", "Still", "Should",
    "Because", "They", "Their", "Them", "He", "She", "We", "Our", "You", "Your",
    "North", "South", "East", "West", "Northeast", "Northwest", "Southeast",
    "Southwest", "Up", "Down", "Left", "Right", "Emil", "Minecraft",
})
# Result-conditioned phrasings — a think written BEFORE acting cannot contain these.
_HINDSIGHT_RE = re.compile(
    r"\b(it worked|it failed|turned out|now i (?:have|had|hold|own)|"
    r"that (?:gave|got) me|succeeded|failed to|didn'?t work|"
    r"couldn'?t (?:find|reach|place|get|craft|mine)|as expected|"
    r"got \d|obtained|managed to|ended up)\b", re.I)
# Meta / assistant / third-person register the slow lane must never learn.
_META_RE = re.compile(
    r"\b(as an ai|assistant|language model|the player|the npc|analyz|"
    r"observation shows|in this scenario|the situation|step by step)\b", re.I)
_TIME_RE = re.compile(r"\b(night|day(?:time|light)?|dark|dawn|dusk|sunrise|"
                      r"sunset|nightfall|daybreak|tick)\b", re.I)
# Causal/decision words — a think with NONE of these is a bare restatement.
_CAUSAL_RE = re.compile(
    r"\b(because|since|need|so|to|for|before|while|low|out of|no |only|"
    r"closest|nearest|safer|first|then|without|have|don'?t|can'?t|"
    r"but|rather|instead|enough|still|already|must|should|want)\b", re.I)


# ---------------------------------------------------------------------------------
# Episode I/O — cloned from distill_thinks.py so the two tools segment identically.
# ---------------------------------------------------------------------------------
def _open_episode(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _episode_paths(episodes_dir: str) -> list[str]:
    plain = glob.glob(os.path.join(episodes_dir, "ep-*.jsonl"))
    plain_set = set(plain)
    return sorted(
        plain
        + [g for g in glob.glob(os.path.join(episodes_dir, "ep-*.jsonl.gz"))
           if g[:-len(".gz")] not in plain_set])


def _episode_id(path: str) -> str:
    base = os.path.basename(path)
    return base[:-len(".jsonl.gz")] if base.endswith(".jsonl.gz") \
        else os.path.splitext(base)[0]


def _read_records(path: str) -> list[dict]:
    recs = []
    try:
        with _open_episode(path) as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except (EOFError, gzip.BadGzipFile, OSError) as exc:
        print(f"WARN: {path}: unreadable/truncated ({exc}) — using readable prefix",
              file=sys.stderr)
    return recs


def _segment(records: list[dict]) -> tuple[list[dict], bool]:
    """Split the flat record stream into turns, byte-for-byte matching the
    segmentation build_from_episodes uses so our (ep_id, turn) key equals build's
    `ti = enumerate(turns)`. Returns (turns, sandboxed)."""
    sandboxed = any(r.get("kind") == "session" and r.get("sandboxed")
                    for r in records)
    turns: list[dict] = []
    cur: dict | None = None

    def flush():
        nonlocal cur
        if cur is not None:
            turns.append(cur)
            cur = None

    for rec in records:
        kind = rec.get("kind")
        if kind == "session":
            flush()
        elif kind == "turn":
            flush()
            cur = {"obs": rec.get("obs", ""), "pairs": [], "recall": None,
                   "_pending": []}
        elif kind == "step":  # self-contained obs+action+result single-action turn
            flush()
            act = rec.get("action") or {}
            cur = {"obs": rec.get("obs", ""), "recall": None, "_pending": [],
                   "pairs": [(act.get("name"), act.get("arguments") or {},
                              rec.get("result", ""), bool(rec.get("is_error")))]}
            flush()
        elif kind == "action":
            if cur is not None:
                cur["_pending"].append(rec)
        elif kind == "result":
            if cur is not None and cur["_pending"]:
                act = cur["_pending"].pop(0)
                cur["pairs"].append((act.get("name"), act.get("arguments") or {},
                                     rec.get("content", ""),
                                     bool(rec.get("is_error"))))
        elif kind == "recall":
            if cur is not None and cur["recall"] is None and rec.get("snippets"):
                cur["recall"] = rec["snippets"]
        # reasoning/event/text/speculation/repair: irrelevant to our forward pass
    flush()
    return turns, sandboxed


# ---------------------------------------------------------------------------------
# Renderers — obs/recall as the model saw them (the grounding evidence bag).
# ---------------------------------------------------------------------------------
def render_obs(obs_str: str) -> str:
    try:
        o = json.loads(obs_str)
    except (json.JSONDecodeError, TypeError):
        return ""
    you = o.get("you") or {}
    L = []
    if o.get("progression"):
        L.append("GOAL: " + str(o["progression"]))
    plan = o.get("plan")
    if plan:
        steps = [s.strip() for s in re.split(r"\n", str(plan))
                 if s.strip() and not s.strip().startswith("(plan set")]
        if steps:
            L.append("PLAN: " + " ".join(steps[:4]))
    L.append(
        f"YOU: pos {you.get('pos')}, hp {round(you.get('health', 0))}/20, "
        f"hunger {you.get('hunger')}/20, holding {you.get('holding') or 'nothing'}, "
        f"biome {you.get('biome')}, {you.get('time')}")
    inv = you.get("inventory") or []
    L.append("INVENTORY: " + (", ".join(map(str, inv)) if inv else "empty"))
    craft = o.get("craftable_now") or []
    if craft:
        L.append("CRAFTABLE NOW: " + ", ".join(map(str, craft)))
    nb = o.get("nearby_blocks") or []
    L.append("NEARBY BLOCKS: " + (", ".join(map(str, nb)) if nb else "none in sight"))
    hm = o.get("hostile_mobs") or []
    if hm:
        L.append("HOSTILES: " + ", ".join(map(str, hm)))
    pl = o.get("players_nearby") or []
    if pl:
        L.append("PLAYERS: " + ", ".join(map(str, pl)))
    kp = o.get("known_places") or []
    if kp:
        L.append("KNOWN PLACES: " + ", ".join(map(str, kp)))
    if o.get("explored"):
        L.append("EXPLORED: " + str(o["explored"]))
    rc = [c for c in (o.get("recent_chat") or [])
          if "joined the game" not in c and "left the game" not in c]
    if rc:
        L.append("RECENT CHAT: " + " | ".join(map(str, rc)))
    ev = [e for e in (o.get("events") or []) if e
          and "spawned into the world" not in str(e)]
    if ev:
        L.append("EVENTS: " + " | ".join(map(str, ev)))
    return "\n".join(L)[:1900]


def render_recall(snippets) -> str:
    if not snippets:
        return "(no memory retrieved)"
    out = []
    for s in snippets[:4]:
        src = s.get("source", "") if isinstance(s, dict) else ""
        txt = (s.get("text", "") if isinstance(s, dict) else str(s))[:400]
        out.append(f"[{src}] {txt}".strip())
    return "\n".join(out)


def _obj_of(args: dict) -> str:
    for k in _OBJ_KEYS:
        v = (args or {}).get(k)
        if v not in (None, ""):
            return str(v)
    return ""


def tool_cheatsheet() -> str:
    lines = []
    for name, sch in bd.TOOL_SCHEMAS.items():
        if name in _MOVEMENT_META and name not in ("goto", "follow_player"):
            pass  # keep them listed so the model can still legitimately pick them
        req = sch.get("required", [])
        opt = sch.get("optional", [])
        sig = ", ".join(req + [f"{o}?" for o in opt])
        lines.append(f"- {name}({sig})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------
# The single LLM call: forward derivation (action-blind, outcome-blind).
# ---------------------------------------------------------------------------------
_SYSTEM = (
    "You ARE Emil, a person living in a Minecraft survival world — not an "
    "assistant. You are about to take your very next action. You can see ONLY your "
    "current observation and retrieved memory below; you do NOT know what happens "
    "after you act.\n\n"
    "Decide your single next action, and capture the brief thought behind it.\n\n"
    "Available actions (choose exactly one):\n{tools}\n\n"
    "Reply with EXACTLY these two lines and nothing else:\n"
    "THOUGHT: <1 to 3 short first-person present-tense sentences. State the one or "
    "two decisive facts from your observation or memory and WHY this action serves "
    "your goal right now, over the obvious alternative. Explain the DECISION — do "
    "not just name the action. Use only facts shown above. Never mention how it "
    "turns out.>\n"
    "ACTION: <one action name from the list followed by its key argument, e.g. "
    "'mine_block Cobblestone' or 'craft WoodenPickaxe' or 'pillar_up Dirt' or "
    "'eat RottenFlesh'>")


def _post(url: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def forward(base: str, model: str, obs_s: str, rec_s: str, temp: float,
            thinking: bool, max_tokens: int) -> tuple[str, str, str]:
    """One action-blind forward pass. Returns (thought, action_name, action_obj).

    NOTE on thinking=True: the base opens a `<think>` and can overrun `max_tokens`
    without ever closing it — the reasoning-parser then returns empty content and
    we get no THOUGHT/ACTION (the is_reasoning_end/overrun failure). Give it a
    generous budget (≥3072). thinking=False writes the THOUGHT directly to content,
    can't overrun-empty, and is ~3× cheaper — it's the default for that reason."""
    body = {
        "model": model, "max_tokens": max_tokens, "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": [
            {"role": "system", "content": _SYSTEM.format(tools=tool_cheatsheet())},
            {"role": "user",
             "content": f"OBSERVATION\n{obs_s}\n\nMEMORY\n{rec_s}"},
        ],
    }
    msg = _post(base + "/chat/completions", body)["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    # If the server thought in the content channel anyway, drop the block.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    m_t = re.search(r"THOUGHT:\s*(.+?)(?:\n\s*ACTION:|\Z)", content, re.S | re.I)
    m_a = re.search(r"ACTION:\s*(.+?)(?:\n|\Z)", content, re.I)
    thought = re.sub(r"\s+", " ", m_t.group(1)).strip() if m_t else ""
    name, obj = "", ""
    if m_a:
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m_a.group(1))
        for t in toks:
            if t in bd.TOOL_NAMES:
                name = t
                break
        if name:
            rest = [t for t in toks[toks.index(name) + 1:]
                    if t.lower() not in ("kind", "item", "name", "entity", "count",
                                         "the", "a", "an", "to", "of", "at")]
            obj = rest[0] if rest else ""
    return thought, name, obj


def actions_agree(logged_name: str, logged_args: dict,
                  gen_name: str, gen_obj: str) -> bool:
    if not gen_name or gen_name != logged_name:
        return False
    lo = _obj_of(logged_args).lower()
    go = gen_obj.lower()
    if lo and go:
        return lo == go or lo in go or go in lo
    return True  # same tool, no conflicting object → same decision


# ---------------------------------------------------------------------------------
# Deterministic gates (the generator never judges its own output).
# ---------------------------------------------------------------------------------
def _sentences(t: str) -> int:
    return len([s for s in re.split(r"[.!?]+", t) if s.strip()])


def gate_style(t: str, max_chars: int) -> tuple[bool, str]:
    if "<" in t or ">" in t:
        return False, "tags"
    if not t:
        return False, "empty"
    low = t.lower()
    if not (low.startswith("i ") or low.startswith("i'") or " i " in low
            or " my " in low or " me " in low or low.startswith("since ")):
        return False, "not-first-person"
    if _META_RE.search(t):
        return False, "meta-voice"
    if _sentences(t) > 3:
        return False, "too-many-sentences"
    if len(t) > max_chars:
        return False, "too-long"
    if t[-1] not in ".!?":
        return False, "no-terminator"
    return True, ""


def gate_grounding(t: str, evidence: str) -> tuple[bool, str]:
    """Every game-entity token the think names must trace to obs/recall. CamelCase
    (multi-hump, e.g. BirchLog) is always an entity → always checked. Single
    Capitalized words are entity candidates only MID-sentence (a sentence-initial
    'Using'/'Since' is ordinary English, not an item) — checked minus stopwords."""
    ev = evidence.lower()
    for tok in re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]+\b", t):  # CamelCase, anywhere
        if tok.lower() not in ev:
            return False, f"ungrounded:{tok}"
    for sent in re.split(r"(?<=[.!?])\s+", t):
        for w in sent.split()[1:]:  # skip the sentence-initial word
            m = re.match(r"([A-Z][a-zA-Z]+)", w)
            if not m or m.group(1) in _CAP_STOPWORDS:
                continue
            if m.group(1).lower() not in ev:
                return False, f"ungrounded:{m.group(1)}"
    for num in re.findall(r"\b(\d+)\b", t):
        if int(num) >= 3 and num not in ev:
            return False, f"ungrounded#:{num}"
    return True, ""


def gate_leak(t: str, result_texts: list[str]) -> tuple[bool, str]:
    if _HINDSIGHT_RE.search(t):
        return False, "hindsight-phrase"
    t_toks = set(re.findall(r"[a-z']{4,}", t.lower()))
    for r in result_texts:
        r_toks = re.findall(r"[a-z']{4,}", str(r).lower())
        # 3-gram overlap with a result string ⇒ likely outcome-derived
        for i in range(len(r_toks) - 2):
            gram = r_toks[i:i + 3]
            if all(g in t_toks for g in gram):
                return False, "result-echo"
    return True, ""


def gate_decision(t: str) -> tuple[bool, str]:
    low = t.lower().strip()
    if low.startswith("next:"):
        return False, "restatement-next"
    if not _CAUSAL_RE.search(t):
        return False, "no-because"
    return True, ""


def _time_frozen(turns: list[dict]) -> bool:
    ticks = []
    for tn in turns:
        try:
            o = json.loads(tn["obs"])
            m = re.search(r"tick (\d+)", str((o.get("you") or {}).get("time", "")))
            if m:
                ticks.append(m.group(1))
        except (json.JSONDecodeError, TypeError):
            continue
    return len(ticks) >= 5 and len(set(ticks)) == 1


def _inventory_contradicted(turn: dict) -> bool:
    """A same-turn result that says an obs-listed item isn't held ⇒ the obs
    inventory is stale (a known bug); grounding in it would teach a false fact."""
    try:
        inv = " ".join((json.loads(turn["obs"]).get("you") or {})
                       .get("inventory", [])).lower()
    except (json.JSONDecodeError, TypeError):
        return False
    for (_n, _a, r, _e) in turn["pairs"]:
        m = re.search(r"don'?t have any (\w+)", str(r), re.I)
        if m and m.group(1).lower() in inv:
            return True
    return False


# ---------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-dir", default=os.path.join(_REPO, "data", "episodes"))
    ap.add_argument("--out", default=os.path.join(_REPO, "train", "data", "thinks.jsonl"),
                    help="SAME sidecar as distill_thinks.py — gap-fills it")
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="served model (default: first at /models)")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--temps", default="0.3,0.6,0.9",
                    help="temperature per forward attempt (csv)")
    ap.add_argument("--max-out-chars", type=int, default=300)
    ap.add_argument("--forward-thinking", default="0",
                    help="0 (default)=thinking OFF; the base writes its decision "
                         "THOUGHT directly — robust, ~3× cheaper. 1=thinking ON "
                         "(bigger budget, can overrun-empty on hard turns).")
    ap.add_argument("--gen-max-tokens", type=int, default=0,
                    help="forward-pass token budget (0=auto: 1024 off / 3072 on)")
    ap.add_argument("--limit", type=int, default=0, help="author at most N turns (0=all)")
    ap.add_argument("--dry-run", action="store_true",
                    help="generate+gate+print, write nothing")
    args = ap.parse_args()

    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    thinking = args.forward_thinking != "0"
    gen_max = args.gen_max_tokens or (3072 if thinking else 1024)

    if args.model is None:
        with urllib.request.urlopen(args.base + "/models", timeout=10) as r:
            args.model = json.load(r)["data"][0]["id"]
    print(f"[synthesize_thinks] generator model={args.model} thinking={thinking} "
          f"— MUST be the untuned base, not an emil finetune", file=sys.stderr)

    done: set[tuple[str, int]] = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add((row["ep_id"], row["turn"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    n_new = n_skip = n_disagree = n_gate = n_indefensible = n_notkeep = 0
    out_f = None if args.dry_run else open(args.out, "a")
    try:
        for path in _episode_paths(args.episodes_dir):
            ep_id = _episode_id(path)
            turns, sandboxed = _segment(_read_records(path))
            if sandboxed:
                continue
            frozen = _time_frozen(turns)
            for ti, turn in enumerate(turns):
                if args.limit and n_new >= args.limit:
                    break
                if (ep_id, ti) in done:
                    n_skip += 1
                    continue
                # keepability: build drops turns with no successful substantive action
                good = [(n, a) for (n, a, r, e) in turn["pairs"]
                        if not e and n and n not in _MOVEMENT_META]
                if not good:
                    n_notkeep += 1
                    continue
                if _inventory_contradicted(turn):
                    n_indefensible += 1  # stale-obs turn — let the neutral fallback cover it
                    continue
                primary_name, primary_args = None, {}
                for (n, a, r, e) in turn["pairs"]:  # think sits on the FIRST call
                    if n:
                        primary_name, primary_args = n, (a or {})
                        break
                obs_s = render_obs(turn["obs"])
                if not obs_s:
                    n_notkeep += 1
                    continue
                rec_s = render_recall(turn["recall"])
                evidence = f"{obs_s}\n{rec_s}".lower()
                result_texts = [r for (_n, _a, r, _e) in turn["pairs"]]

                accepted = None
                agreed_once = False
                for temp in temps[:args.max_attempts]:
                    try:
                        thought, gname, gobj = forward(
                            args.base, args.model, obs_s, rec_s, temp, thinking, gen_max)
                    except Exception as exc:  # noqa: BLE001
                        print(f"WARN {ep_id}:t{ti}: {exc}", file=sys.stderr)
                        continue
                    if not thought or not gname:
                        continue
                    if not actions_agree(primary_name, primary_args, gname, gobj):
                        continue  # forward pass chose otherwise ⇒ not a defensible/known target
                    agreed_once = True
                    # truncate over-long at a sentence boundary (as distill does)
                    if len(thought) > args.max_out_chars:
                        cut = thought[:args.max_out_chars]
                        thought = cut[:cut.rfind(".") + 1] or cut
                    ok_s, why_s = gate_style(thought, args.max_out_chars)
                    ok_d, why_d = gate_decision(thought) if ok_s else (False, why_s)
                    ok_g, why_g = gate_grounding(thought, evidence) if ok_d else (False, why_d)
                    ok_l, why_l = gate_leak(thought, result_texts) if ok_g else (False, why_g)
                    if frozen and _TIME_RE.search(thought):
                        ok_l, why_l = False, "frozen-clock-time-ref"
                    if ok_s and ok_d and ok_g and ok_l:
                        accepted = (thought, gname, temp)
                        break
                    why = why_s or why_d or why_g or why_l
                    print(f"WARN {ep_id}:t{ti}: gate={why} temp={temp}", file=sys.stderr)

                if accepted is None:
                    if agreed_once:
                        n_gate += 1
                    else:
                        n_disagree += 1
                    continue
                thought, gname, temp = accepted
                row = {"ep_id": ep_id, "turn": ti, "think": thought,
                       "source": "synth",
                       "gen": {"temp": temp, "primary": primary_name,
                               "primary_error": any(e for (n, a, r, e) in turn["pairs"]
                                                    if n == primary_name)}}
                if args.dry_run:
                    print(json.dumps({"ep": ep_id, "t": ti, "action": primary_name,
                                      "think": thought}, ensure_ascii=False))
                else:
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()
                done.add((ep_id, ti))
                n_new += 1
            if args.limit and n_new >= args.limit:
                break
    finally:
        if out_f is not None:
            out_f.close()

    print(f"synthesized {n_new} thinks "
          f"({n_skip} already present, {n_disagree} skipped: forward pass disagreed "
          f"with logged action, {n_gate} skipped: failed a gate, "
          f"{n_indefensible} skipped: stale-obs, {n_notkeep} not keepable) "
          f"-> {'(dry-run)' if args.dry_run else args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
