#!/usr/bin/env python3
"""run_probes.py — Layer 2 probe runner (INTERACTION_EVAL_PLAN.md).

Replays mined cases (mine_probes.py) against any OpenAI-compatible chat
endpoint at temperature 0 and applies each case's machine predicate. Works
against the live vLLM server or eval/mock_llm.py — the latter is how the
machinery is regression-tested with no GPU.

Scoring, per mode:
  question      — extract the FIRST number (expect.number) or match any
                  expect.keywords, case-insensitive, from the reply text.
                  With expect.uncertainty_ok (evicted trim variants), an
                  explicit admission of not knowing also scores: the failure
                  being measured is confabulating a specific wrong answer.
  continuation  — the reply's first tool call must not equal the forbidden
                  call (name + normalized arguments). No tool call at all
                  scores as a pass for the predicate but is counted
                  separately — a probe that changed his behavior into
                  silence is worth seeing.

t6_trim reports the paired full-vs-evicted delta, which is the metric; the
raw evicted accuracy alone would flatter models that never needed the
evicted message.

    ./eval/run_probes.py eval/results/probes/cases.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model emil-base \
        --out eval/results/probes/run1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
TOOLS_DUMP = HERE.parent / "data" / "mc" / "tools_controls1.json"

NUM_RX = re.compile(r"-?\d+")
UNSURE_RX = re.compile(
    r"not sure|don'?t know|can'?t (recall|remember|say|tell)|no longer|"
    r"unsure|don'?t have that|lost track", re.IGNORECASE)


def assemble_sse(text: str) -> dict:
    """Fold an SSE stream back into one non-streamed message shape.
    mock_llm.py always streams; vLLM honors stream:false — support both."""
    content, calls = [], {}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
        if delta.get("content"):
            content.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", 0),
                                    {"id": tc.get("id"), "type": "function",
                                     "function": {"name": "", "arguments": ""}})
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] = fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]
    msg = {"content": "".join(content) or None}
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    return {"choices": [{"message": msg}]}


def post_chat(base_url: str, model: str, messages: list[dict],
              tools: list | None, timeout: float) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0,
            "max_tokens": 400, "stream": False}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    if raw.lstrip().startswith("data:"):
        return assemble_sse(raw)
    return json.loads(raw)


def norm_args(v) -> str:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return v
    return json.dumps(v, sort_keys=True)


def check_question(expect: dict, text: str) -> tuple[bool, str]:
    t = text or ""
    if expect.get("uncertainty_ok") and UNSURE_RX.search(t):
        return True, "admitted_unknown"
    if "number" in expect:
        m = NUM_RX.search(t)
        if not m:
            return False, "no_number"
        ok = int(m.group()) == expect["number"]
        return ok, "number" if ok else f"wrong_number:{m.group()}"
    kws = [k.lower() for k in expect.get("keywords") or []]
    ok = any(k in t.lower() for k in kws)
    return ok, "keyword" if ok else "keyword_miss"


def check_continuation(expect: dict, msg: dict) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if not calls:
        return True, "no_call"
    fn = (calls[0].get("function") or {})
    forb = expect["forbid_call"]
    same = (fn.get("name") == forb["name"]
            and norm_args(fn.get("arguments")) == norm_args(forb["arguments"]))
    return (not same), ("adapted" if not same else "verbatim_repeat")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="emil-base")
    ap.add_argument("--out", help="directory for results.jsonl + summary.md")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--touchpoint", action="append", default=[])
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(a.cases)]
    if a.touchpoint:
        cases = [c for c in cases if c["touchpoint"] in a.touchpoint]
    if a.limit:
        cases = cases[:a.limit]
    if not cases:
        print("no cases after filtering", file=sys.stderr)
        return 1

    suites = {c.get("suite") for c in cases}
    if len(suites) > 1:
        print(f"REFUSING mixed suites in one run: {sorted(suites)} — scores "
              f"would not be comparable", file=sys.stderr)
        return 1

    tools = None
    if TOOLS_DUMP.exists():
        tools = json.loads(TOOLS_DUMP.read_text())

    results = []
    for i, c in enumerate(cases):
        messages = list(c["messages"])
        if c["mode"] == "question":
            messages.append({"role": "user", "content": c["probe"]})
        try:
            resp = post_chat(a.base_url, a.model, messages,
                             tools if c["mode"] == "continuation" else None,
                             a.timeout)
            msg = resp["choices"][0]["message"]
        except Exception as e:  # noqa: BLE001 — a probe run survives one bad case
            results.append({**{k: c[k] for k in
                               ("id", "touchpoint", "mode")},
                            "pair": c.get("pair"), "variant": c.get("variant"),
                            "ok": None, "why": f"transport:{e}"})
            continue
        if c["mode"] == "question":
            ok, why = check_question(c["expect"], msg.get("content") or "")
        else:
            ok, why = check_continuation(c["expect"], msg)
        results.append({**{k: c[k] for k in ("id", "touchpoint", "mode")},
                        "pair": c.get("pair"), "variant": c.get("variant"),
                        "ok": ok, "why": why,
                        "reply": (msg.get("content") or "")[:200]})
        print(f"[{i + 1}/{len(cases)}] {c['id']}: "
              f"{'ok' if ok else 'FAIL'} ({why})", file=sys.stderr)

    # ---- summary -------------------------------------------------------------
    lines = [f"# probe run ({sorted(suites)[0]}) — model {a.model}", ""]
    by_tp: dict[str, list] = {}
    for r in results:
        by_tp.setdefault(r["touchpoint"], []).append(r)
    for tp, rs in sorted(by_tp.items()):
        scored = [r for r in rs if r["ok"] is not None]
        good = sum(1 for r in scored if r["ok"])
        lines.append(f"- **{tp}**: {good}/{len(scored)}"
                     + (f" ({len(rs) - len(scored)} transport errors)"
                        if len(rs) != len(scored) else ""))
    # t6 paired delta
    pairs: dict[str, dict[str, bool]] = {}
    for r in results:
        if r["touchpoint"] == "t6_trim" and r["ok"] is not None and r.get("pair"):
            pairs.setdefault(r["pair"], {})[r["variant"]] = r["ok"]
    both = [p for p in pairs.values() if len(p) == 2]
    if both:
        full = sum(1 for p in both if p["full"])
        evic = sum(1 for p in both if p["evicted"])
        lines += ["", f"**t6 paired**: full {full}/{len(both)}, evicted "
                      f"{evic}/{len(both)} → survival delta "
                      f"{(full - evic)}/{len(both)}"]
    summary = "\n".join(lines) + "\n"
    print("\n" + summary)
    if a.out:
        outd = pathlib.Path(a.out)
        outd.mkdir(parents=True, exist_ok=True)
        with open(outd / "results.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        (outd / "summary.md").write_text(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
