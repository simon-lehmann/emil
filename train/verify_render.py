#!/usr/bin/env python3
"""
verify_render.py — the recorded=served byte gate: rebuild request message
lists from episode rows and byte-diff them
against what the wire actually carried.

Three modes:

  --self-check
      Replays a synthetic episode fixture written to the docs/INTERFACES.md §2 row
      shapes (round/injection/window/context rows, cancelled results, recall) and
      byte-compares every rebuilt first-request body against independently
      hand-built expected bodies — including the context-hash algorithm — then
      proves a single mutated byte is caught. Exit 0 only on zero diffs.

  --episode EP.jsonl --request BODY.json [--turn N]
      Rebuilds the episode's per-turn first requests and byte-diffs one against a
      captured request-body JSON (the lc-provider debug dump: an object with
      "messages" and "tools"). Without --turn, the turn is matched by content.
      Also diffs body["tools"] against data/mc/tools_controls1.json.

  --episode EP.jsonl
      Replays the episode and verifies every recorded `context` row's hash
      against the rebuilt messages (the recorded=served anchor). Reports
      verified/mismatched/unhashed counts; exit 0 only if nothing mismatched.

Byte rules (mirrors crates/lc-provider/src/body.rs, which serializes with a
BTreeMap-backed serde_json — object keys sorted, compact separators, UTF-8
unescaped): tool_calls nest as {"id","type":"function","function":{"name",
"arguments":<compact JSON string>}}; the system prompt is messages[0]; the
context hash is sha256 over the compact serialization of the messages array
(docs/INTERFACES.md §2 `context`).

Start-version honesty: episode `action` rows do not yet record the wire
tool-call `id` (Lane A / A3 journal work). Rows carrying an "id" field replay
byte-exactly (the fixture does); rows without one get deterministic synthesized
ids, which verify structure but CANNOT reproduce a live context hash — such
turns report as mismatched, not silently patched.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DUMP_PATH = os.path.join(_REPO_ROOT, "data", "mc", "tools_controls1.json")


# --------------------------------------------------------------------------------------
# Wire-shape serialization (byte-parity with lc_provider::messages_json/tools_json)
# --------------------------------------------------------------------------------------
def compact(value) -> str:
    """serde_json::to_string parity: sorted object keys (BTreeMap), compact
    separators, non-ASCII unescaped."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=True)


def wire_user(content: str) -> dict:
    return {"role": "user", "content": content}


def wire_assistant(content: str, calls: list | None = None) -> dict:
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"],
                          "arguments": compact(c.get("arguments") or {})}}
            for c in calls]
    return msg


def wire_tool(call_id: str, content: str) -> dict:
    return {"role": "tool", "content": content, "tool_call_id": call_id}


def messages_json(system: str, history: list) -> list:
    """The exact body["messages"] value: system prompt at [0], then the history."""
    return [{"role": "system", "content": system}] + list(history)


def context_hash(messages_value: list) -> str:
    """docs/INTERFACES.md §2 `context.hash`: sha256 (full 64 hex) over the UTF-8
    bytes of the compact serialization of the messages array."""
    return hashlib.sha256(compact(messages_value).encode("utf-8")).hexdigest()


# The recall injection, byte-identical to lc-agent assemble() (see
# build_dataset.RECALL_FRAMING — pinned there by digest against the Rust literal).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import render_recall_block


# --------------------------------------------------------------------------------------
# Replay: episode rows -> per-turn first-request message lists
# --------------------------------------------------------------------------------------
def _synth_call_id(turn_i: int, seq: int, name: str) -> str:
    raw = json.dumps([turn_i, seq, name], sort_keys=True)
    return "call-" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def rebuild_requests(records: list) -> list[dict]:
    """Replay episode rows into the turn-level first-request bodies.

    Returns one dict per turn that carried a `context` row (or at least an
    observation): {"turn", "messages" (system included), "recorded_hash",
    "rebuilt_hash", "synthesized_ids": bool}. Window ops mutate the running
    history exactly as recorded (docs/INTERFACES.md §2 `window`); the recall
    block rides only in the request, never in the retained history — matching
    assemble().
    """
    system = ""
    history: list[dict] = []
    out: list[dict] = []
    turn_i = -1
    snippets: list | None = None
    cur_calls: list[dict] = []
    cur_results: list[tuple] = []
    seq = 0
    synthesized = False

    def flush_round():
        nonlocal cur_calls, cur_results
        if cur_calls:
            history.append(wire_assistant("", cur_calls))
            for call_id, content in cur_results:
                history.append(wire_tool(call_id, content))
        cur_calls, cur_results = [], []

    for rec in records:
        kind = rec.get("kind")
        if kind == "session":
            flush_round()
            system = rec.get("system_prompt") or system
        elif kind == "turn":
            flush_round()
            turn_i += 1
            snippets = None
            history.append(wire_user(rec.get("obs", "")))
        elif kind == "recall":
            if rec.get("snippets"):
                snippets = rec["snippets"]
        elif kind == "window":
            op = rec.get("op")
            targets = rec.get("targets") or []
            if op == "evict":
                for t in targets:
                    i = t.get("i")
                    if isinstance(i, int) and 0 <= i < len(history):
                        history[i] = dict(history[i], content=t.get("stub", ""))
            elif op == "trim":
                drop = {i for i in targets if isinstance(i, int)}
                history[:] = [m for i, m in enumerate(history) if i not in drop]
            elif op == "reset":
                # targets are authoritative: the removed indices (everything
                # except the kept newest user message); the note is the exact
                # marker user-message text inserted before the survivor(s)
                drop = {i for i in targets if isinstance(i, int)}
                survivors = [m for i, m in enumerate(history) if i not in drop]
                history[:] = [wire_user(rec.get("note", ""))] + survivors
        elif kind == "round":
            flush_round()
        elif kind == "context":
            # the turn's FIRST request goes out now: history + the ephemeral
            # recall message (assemble() appends it per-request; it is never
            # retained in history)
            req = list(history)
            if snippets:
                req.append(wire_user(render_recall_block(snippets)))
            msgs = messages_json(system, req)
            out.append({"turn": turn_i, "messages": msgs,
                        "recorded_hash": rec.get("hash"),
                        "rebuilt_hash": context_hash(msgs),
                        "synthesized_ids": synthesized})
        elif kind == "action":
            call_id = rec.get("id")
            if call_id is None:
                call_id = _synth_call_id(turn_i, seq, rec.get("name", "?"))
                synthesized = True
            seq += 1
            cur_calls.append({"id": call_id, "name": rec.get("name"),
                              "arguments": rec.get("arguments") or {}})
        elif kind == "result":
            n_res = len(cur_results)
            if n_res < len(cur_calls):
                cur_results.append((cur_calls[n_res]["id"],
                                    rec.get("content", "")))
        elif kind == "injection":
            # raw push_str onto the round's last tool message — that message may
            # still be buffered in the current round, or already in history
            if cur_results:
                cid, content = cur_results[-1]
                cur_results[-1] = (cid, content + rec.get("text", ""))
            else:
                for m in reversed(history):
                    if m.get("role") == "tool":
                        m["content"] = m["content"] + rec.get("text", "")
                        break
        elif kind == "text":
            flush_round()
            if rec.get("text"):
                history.append({"role": "assistant", "content": rec["text"]})
        # unknown kinds: ignored by contract (docs/INTERFACES.md §2)
    flush_round()
    return out


# --------------------------------------------------------------------------------------
# Diffing
# --------------------------------------------------------------------------------------
def byte_diff(expected, got, label: str) -> bool:
    """True when byte-identical under the wire serialization; prints a unified
    diff of the pretty forms otherwise."""
    a, b = compact(expected), compact(got)
    if a == b:
        return True
    pa = json.dumps(expected, indent=2, ensure_ascii=False, sort_keys=True)
    pb = json.dumps(got, indent=2, ensure_ascii=False, sort_keys=True)
    print(f"DIFF {label}:")
    for line in difflib.unified_diff(pa.splitlines(), pb.splitlines(),
                                     fromfile="expected", tofile="rebuilt",
                                     lineterm="", n=2):
        print("  " + line)
    return False


def _read_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------------------
def run_against_request(episode_path: str, request_path: str,
                        turn: int | None, tools_path: str) -> int:
    with open(request_path, encoding="utf-8") as fh:
        body = json.load(fh)
    rebuilt = rebuild_requests(_read_jsonl(episode_path))
    if not rebuilt:
        print("ERROR: episode contains no rebuildable requests "
              "(no `context` rows — pre-journal episode?)")
        return 2
    ok = True

    if "tools" in body:
        with open(tools_path, encoding="utf-8") as fh:
            dump = json.load(fh)
        ok &= byte_diff(dump, body["tools"], "tools vs data/mc dump")

    want = body.get("messages")
    if turn is not None:
        cand = [r for r in rebuilt if r["turn"] == turn]
        if not cand:
            print(f"ERROR: no rebuilt request for turn {turn}")
            return 2
    else:
        exact = [r for r in rebuilt if compact(r["messages"]) == compact(want)]
        if exact:
            print(f"MATCH: request body == rebuilt turn {exact[0]['turn']} "
                  f"(byte-identical)")
            return 0 if ok else 1
        # nearest candidate: same final user content (the current observation)
        def last_user(msgs):
            return next((m["content"] for m in reversed(msgs)
                         if m.get("role") == "user"), None)
        cand = [r for r in rebuilt
                if last_user(r["messages"]) == last_user(want)] or rebuilt[-1:]
    ok &= byte_diff(want, cand[0]["messages"],
                    f"messages vs rebuilt turn {cand[0]['turn']}")
    if cand[0]["synthesized_ids"]:
        print("NOTE: episode action rows carry no wire call ids — ids were "
              "synthesized; byte parity is impossible until the journal records "
              "them (Lane A).")
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


def run_hash_verify(episode_path: str) -> int:
    rebuilt = rebuild_requests(_read_jsonl(episode_path))
    verified = mismatched = unhashed = 0
    for r in rebuilt:
        if not r["recorded_hash"]:
            unhashed += 1
        elif r["recorded_hash"] == r["rebuilt_hash"]:
            verified += 1
        else:
            mismatched += 1
            print(f"MISMATCH turn {r['turn']}: recorded {r['recorded_hash'][:12]}… "
                  f"rebuilt {r['rebuilt_hash'][:12]}…"
                  + (" (synthesized call ids)" if r["synthesized_ids"] else ""))
    print(f"context hashes: {verified} verified, {mismatched} mismatched, "
          f"{unhashed} unhashed, over {len(rebuilt)} first requests")
    return 0 if mismatched == 0 and rebuilt else (1 if mismatched else 2)


# --------------------------------------------------------------------------------------
# Self-check: synthetic fixture per docs/INTERFACES.md §2
# --------------------------------------------------------------------------------------
def _fixture() -> tuple[list[dict], list[list]]:
    """(episode rows, expected first-request messages per turn). The expected
    bodies are HAND-BUILT literals — an independent construction of the same
    contract — so the self-check exercises the replay, not itself."""
    system = "You are Emil. VRTEST"
    obs1 = '{"events":[],"you":{"pos":[1.0,64.0,2.0]}}'
    obs2 = '{"events":["day"],"you":{"pos":[3.0,64.0,2.0]}}'
    obs3 = '{"events":["night"],"you":{"pos":[3.0,64.0,9.0]}}'
    snips = [{"source": "diary/base", "text": "tower at (10,64,10)"}]
    recall_msg = {"role": "user", "content": render_recall_block(snips)}
    cancel = "cancelled: an earlier call in this response failed"
    meanwhile = "\n[meanwhile] <Simon> hi"
    stub = "[old tool result dropped]"
    reset_note = "[context reset: overflow]"

    # ---- expected first-request bodies (independent literals) --------------------
    exp1 = [{"role": "system", "content": system},
            {"role": "user", "content": obs1},
            recall_msg]
    t1_asst1 = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "hit", "arguments": '{"target":"#3"}'}},
        {"id": "c2", "type": "function",
         "function": {"name": "craft",
                      "arguments": '{"count":4,"item":"OakPlanks"}'}}]}
    # Never asserted against directly: turn 2's history evicts this message
    # (it only documents what sat at index 2 before the evict).
    _t1_tool1 = {"role": "tool", "content": '{"broke":"OakLog","got":1}' + meanwhile,
                 "tool_call_id": "c1"}
    t1_tool2 = {"role": "tool", "content": cancel, "tool_call_id": "c2"}
    t1_asst2 = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c3", "type": "function",
         "function": {"name": "end_turn", "arguments": "{}"}}]}
    t1_tool3 = {"role": "tool", "content": "ok", "tool_call_id": "c3"}
    t1_text = {"role": "assistant", "content": "done for now."}
    # turn 2: first request carries turn 1's full history + the new obs, after
    # an evict (index 2 = _t1_tool1) and NO recall
    exp2 = [{"role": "system", "content": system},
            {"role": "user", "content": obs1},
            t1_asst1,
            {"role": "tool", "content": stub, "tool_call_id": "c1"},
            t1_tool2, t1_asst2, t1_tool3, t1_text,
            {"role": "user", "content": obs2}]
    # turn 3: hard reset keeps only the newest user message behind the note
    exp3 = [{"role": "system", "content": system},
            {"role": "user", "content": reset_note},
            {"role": "user", "content": obs3}]

    rows = [
        {"kind": "session", "ts": 1, "npc": "Emil", "model": "test",
         "system_prompt": system, "sandboxed": True, "mc_port": 25599,
         "tool_surface": "controls-1", "config": {}},
        # ---- turn 1 -------------------------------------------------------------
        {"kind": "turn", "ts": 1, "ts_ms": 1000, "obs": obs1},
        {"kind": "recall", "ts": 1, "snippets": snips},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "context", "ts": 1, "hash": context_hash(exp1),
         "est_tokens": 64},
        {"kind": "action", "ts": 1, "ts_ms": 1100, "id": "c1", "name": "hit",
         "arguments": {"target": "#3"}},
        {"kind": "action", "ts": 1, "ts_ms": 1101, "id": "c2", "name": "craft",
         "arguments": {"item": "OakPlanks", "count": 4}},
        {"kind": "result", "ts": 1, "ts_ms": 1200, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        {"kind": "injection", "ts": 1, "ts_ms": 1250, "text": meanwhile},
        {"kind": "result", "ts": 1, "ts_ms": 1251, "name": "craft",
         "content": cancel, "is_error": True, "cancelled": True},
        {"kind": "round", "ts": 2, "n": 2},
        {"kind": "action", "ts": 2, "ts_ms": 2000, "id": "c3", "name": "end_turn",
         "arguments": {}},
        {"kind": "result", "ts": 2, "ts_ms": 2050, "name": "end_turn",
         "content": "ok", "is_error": False},
        {"kind": "text", "ts": 2, "text": "done for now."},
        # ---- turn 2: evict fires during window enforcement ----------------------
        {"kind": "turn", "ts": 3, "ts_ms": 3000, "obs": obs2},
        {"kind": "round", "ts": 3, "n": 1},
        {"kind": "window", "ts": 3, "op": "evict",
         "targets": [{"i": 2, "stub": stub}]},
        {"kind": "context", "ts": 3, "hash": context_hash(exp2),
         "est_tokens": 96},
        {"kind": "action", "ts": 3, "ts_ms": 3100, "id": "c4", "name": "wait",
         "arguments": {"seconds": 5}},
        {"kind": "result", "ts": 3, "ts_ms": 3200, "name": "wait",
         "content": "waited", "is_error": False},
        # ---- turn 3: hard reset — everything but the newest user message goes ---
        {"kind": "turn", "ts": 4, "ts_ms": 4000, "obs": obs3},
        {"kind": "round", "ts": 4, "n": 1},
        # history is 11 messages here (turn-1 rounds + text + obs2 + wait round +
        # obs3); the reset removes indices 0..9 — everything except the newest
        # user message (obs3, index 10)
        {"kind": "window", "ts": 4, "op": "reset",
         "targets": list(range(10)), "note": reset_note},
        {"kind": "context", "ts": 4, "hash": context_hash(exp3),
         "est_tokens": 24},
    ]
    return rows, [exp1, exp2, exp3]


def run_self_check() -> int:
    rows, expected = _fixture()
    rebuilt = rebuild_requests(rows)
    failures = 0
    if len(rebuilt) != len(expected):
        print(f"FAIL: {len(expected)} turns expected, {len(rebuilt)} rebuilt")
        return 1
    for i, (exp, got) in enumerate(zip(expected, rebuilt)):
        if not byte_diff(exp, got["messages"], f"self-check turn {i}"):
            failures += 1
        if got["recorded_hash"] != got["rebuilt_hash"]:
            print(f"FAIL: context hash mismatch on turn {i}")
            failures += 1
        if got["synthesized_ids"]:
            print(f"FAIL: fixture ids were not honored on turn {i}")
            failures += 1
    # a single flipped byte must be caught (the harness itself is under test)
    mutated = json.loads(compact(expected[0]))
    mutated[1]["content"] += " "
    sys_stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        caught = not byte_diff(mutated, rebuilt[0]["messages"], "mutation")
    finally:
        sys.stdout.close()
        sys.stdout = sys_stdout
    if not caught:
        print("FAIL: mutated body was not flagged")
        failures += 1
    print(f"self-check: {len(expected)} turns, {failures} failure(s)")
    return 1 if failures else 0


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", help="episode JSONL to rebuild from")
    ap.add_argument("--request", help="captured request-body JSON to diff against")
    ap.add_argument("--turn", type=int, default=None,
                    help="turn index to compare (default: match by content)")
    ap.add_argument("--tools", default=TOOLS_DUMP_PATH,
                    help="tools dump for the body['tools'] diff")
    ap.add_argument("--self-check", action="store_true",
                    help="run the synthetic-fixture self check")
    args = ap.parse_args(argv)

    if args.self_check:
        return run_self_check()
    if args.episode and args.request:
        return run_against_request(args.episode, args.request, args.turn,
                                   args.tools)
    if args.episode:
        return run_hash_verify(args.episode)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
