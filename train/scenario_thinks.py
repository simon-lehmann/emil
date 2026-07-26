#!/usr/bin/env python3
"""scenario_thinks.py — first-person decision thinks for scenarios, distilled from
their AUTHORED `why` fields.

build_from_scenarios DELIBERATELY dropped each ideal_action's `why` ("imperative
voice, not first-person model text") — so all 939 scenario examples trained on the
_fallback_think "Next: {action}" restatement (0% decision coverage), the exact
"patterns not decisions" failure. But the `why` IS the decision reasoning, hand
authored. This distills (situation + the opening move(s) + their why) into Emil's
own brief first-person thought, FAITHFUL to the authored rationale, and writes a
sidecar keyed by scenario id. build_from_scenarios attaches it as reasoning_content
on the scenario's first assistant message.

No agreement filter (unlike episode synthesis): the action AND its rationale are
authored-correct, so we distill rather than re-derive. Grounding + voice gates only.

  python3 train/scenario_thinks.py [--scenarios-dir data/datasets/scenarios] \
      [--out train/data/scenario_thinks.jsonl] [--base http://127.0.0.1:8000/v1]

Point --base at the UNTUNED base (voice consistency), never a finetune.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import sys
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "train"))
import build_dataset as bd          # render_situation_to_obs, _read_scenario_objects
import synthesize_thinks as st      # reuse _post + deterministic gates

_SYSTEM = (
    "You ARE Emil, a person living in a Minecraft survival world — not an assistant. "
    "You are about to make your next move. Below is your current situation and the "
    "move(s) you are about to make, each with the reason it is the right move.\n\n"
    "Write your own brief private thought RIGHT BEFORE acting: 1 to 2 short "
    "first-person present-tense sentences explaining WHY you make this move now, "
    "grounded in your situation. Stay faithful to the reason(s) given — do not invent "
    "new facts. Explain the decision; do not just name the action.\n\n"
    "HARD RULES: first person (\"I\", \"I'll\", \"Since I\"); use only facts in the "
    "situation or the given reasons; no tags, no markdown, no meta-talk about being an "
    "AI/assistant/model; plain text, at most ~280 characters, end with a period. "
    "Output ONLY the sentences.")


def _render_action(act: dict) -> tuple[str, str]:
    name = act.get("tool", act.get("name"))
    args = act.get("args", act.get("arguments")) or {}
    argstr = ", ".join(f"{k}={v}" for k, v in args.items())
    why = (act.get("why") or "").strip()
    return f"{name}({argstr})", why


def distill(base: str, model: str, obs_s: str, moves: list[dict], temp: float) -> str:
    lines = []
    for a in moves:
        sig, why = _render_action(a)
        lines.append(f"- {sig}" + (f": {why}" if why else ""))
    user = f"SITUATION\n{obs_s}\n\nMY NEXT MOVE(S) AND WHY\n" + "\n".join(lines) + \
           "\n\nWrite my thought."
    body = {"model": model, "max_tokens": 512, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": user}]}
    msg = st._post(base + "/chat/completions", body)["choices"][0]["message"]
    out = (msg.get("content") or msg.get("reasoning") or "").strip()
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
    return re.sub(r"\s+", " ", out).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios-dir", default=os.path.join(_REPO, "data", "datasets", "scenarios"))
    ap.add_argument("--out", default=os.path.join(_REPO, "train", "data", "scenario_thinks.jsonl"))
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--temps", default="0.3,0.6,0.9")
    ap.add_argument("--max-out-chars", type=int, default=300)
    ap.add_argument("--first-n", type=int, default=3, help="opening moves to motivate")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    temps = [float(x) for x in args.temps.split(",") if x.strip()]

    if args.model is None:
        with urllib.request.urlopen(args.base + "/models", timeout=10) as r:
            args.model = json.load(r)["data"][0]["id"]
    print(f"[scenario_thinks] model={args.model} — MUST be the untuned base", file=sys.stderr)

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try: done.add(json.loads(line)["scn_id"])
            except (json.JSONDecodeError, KeyError): continue

    paths = sorted(glob.glob(os.path.join(args.scenarios_dir, "*.json")) +
                   glob.glob(os.path.join(args.scenarios_dir, "*.jsonl")))
    n_new = n_skip = n_gate = n_noobs = 0
    out_f = None if args.dry_run else open(args.out, "a")
    try:
        for path in paths:
            for obj in bd._read_scenario_objects(path):
                if args.limit and n_new >= args.limit:
                    break
                scn_id = obj.get("id") or os.path.splitext(os.path.basename(path))[0]
                if scn_id in done:
                    n_skip += 1; continue
                ideal = [a for a in (obj.get("ideal_actions") or [])
                         if a.get("tool", a.get("name")) != "chat"]
                if not ideal:
                    continue
                situation = obj.get("situation")
                if situation is None:
                    continue
                try:
                    obs_s = bd.render_situation_to_obs(situation)
                except Exception:
                    n_noobs += 1; continue
                moves = ideal[:args.first_n]
                # evidence = obs + the moves' own signatures (their coords/items are
                # legitimately citable) + the authored whys.
                sigs = " ".join(_render_action(a)[0] for a in moves)
                whys = " ".join((a.get("why") or "") for a in moves)
                evidence = f"{obs_s} {sigs} {whys}".lower()

                accepted = None
                for temp in temps[:args.max_attempts]:
                    try:
                        think = distill(args.base, args.model, obs_s, moves, temp)
                    except Exception as exc:
                        print(f"WARN {scn_id}: {exc}", file=sys.stderr); continue
                    if not think:
                        continue
                    if len(think) > args.max_out_chars:
                        cut = think[:args.max_out_chars]; think = cut[:cut.rfind(".") + 1] or cut
                    ok_s, why_s = st.gate_style(think, args.max_out_chars)
                    ok_g, why_g = st.gate_grounding(think, evidence) if ok_s else (False, why_s)
                    if ok_s and ok_g:
                        accepted = (think, temp); break
                    print(f"WARN {scn_id}: gate={why_s or why_g} temp={temp}", file=sys.stderr)
                if accepted is None:
                    n_gate += 1; continue
                think, temp = accepted
                row = {"scn_id": scn_id, "think": think, "source": "scenario_why", "temp": temp}
                if args.dry_run:
                    print(json.dumps({"scn": scn_id, "think": think}, ensure_ascii=False))
                else:
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n"); out_f.flush()
                done.add(scn_id); n_new += 1
            if args.limit and n_new >= args.limit:
                break
    finally:
        if out_f is not None: out_f.close()
    print(f"scenario thinks: {n_new} new ({n_skip} present, {n_gate} gate-skip, "
          f"{n_noobs} unrenderable) -> {'(dry-run)' if args.dry_run else args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
