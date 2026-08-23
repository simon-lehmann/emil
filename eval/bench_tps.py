#!/usr/bin/env python3
"""bench_tps.py — quick serve-side A/B bench for model candidates (stdlib only).

Measures what matters for the live bot: single-stream decode tok/s and
tool-call wire reliability against the OpenAI-compat endpoint on :8000.
Not the project measuring stick (that's run_eval.sh) — this is the cheap
first gate for a candidate model.

  python3 eval/bench_tps.py [--base http://127.0.0.1:8000/v1] [--runs 3] [--tool-trials 10]
"""
import argparse
import json
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "goto",
        "description": "Walk the NPC to a position in the world.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
            "required": ["x", "y", "z"]}}},
    {"type": "function", "function": {
        "name": "say",
        "description": "Say something in chat.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}}, "required": ["text"]}}},
]

def post(base, path, body, timeout=600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def get_model(base):
    with urllib.request.urlopen(base + "/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]

def bench_decode(base, model, runs):
    speeds = []
    for i in range(runs):
        body = {"model": model, "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 512, "temperature": 0.7,
                "messages": [{"role": "user", "content":
                    f"Tell a detailed story about a miner exploring a cave system. Variant {i}."}]}
        t0 = time.monotonic(); t_first = None; usage = None
        with post(base, "/chat/completions", body) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if t_first is None and chunk.get("choices") and (
                        chunk["choices"][0].get("delta", {}).get("content")
                        or chunk["choices"][0].get("delta", {}).get("reasoning_content")):
                    t_first = time.monotonic()
        t_end = time.monotonic()
        ntok = usage["completion_tokens"] if usage else 0
        decode_s = t_end - (t_first or t0)
        tps = ntok / decode_s if decode_s > 0 else 0
        ttft = (t_first or t_end) - t0
        speeds.append(tps)
        print(f"  run {i+1}: {ntok} tok, ttft {ttft*1000:.0f} ms, decode {tps:.1f} tok/s")
    return speeds

def bench_tools(base, model, trials):
    ok = 0
    prompts = [
        "Go to coordinates x=120, y=64, z=-33.",
        "Walk over to 10, 70, 10 please.",
        "Tell everyone hello in chat.",
        "Head to the position x=-5 y=63 z=200.",
        "Greet the player named Simon in chat.",
    ]
    for i in range(trials):
        body = {"model": model, "max_tokens": 1024, "temperature": 0.7,
                "tools": TOOLS,
                "messages": [
                    {"role": "system", "content": "You are Emil, a Minecraft NPC. Use tools to act."},
                    {"role": "user", "content": prompts[i % len(prompts)]}]}
        try:
            with post(base, "/chat/completions", body) as r:
                msg = json.load(r)["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            good = bool(calls)
            for c in calls:
                json.loads(c["function"]["arguments"])  # must be valid JSON
        except Exception as e:
            good = False
            print(f"  trial {i+1}: ERROR {e}")
        else:
            print(f"  trial {i+1}: {'ok ' + calls[0]['function']['name'] if good else 'NO TOOL CALL: ' + repr((msg.get('content') or '')[:120])}")
        ok += good
    return ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tool-trials", type=int, default=10)
    a = ap.parse_args()
    model = get_model(a.base)
    print(f"model: {model}")
    print("decode bench:")
    speeds = bench_decode(a.base, model, a.runs)
    print("tool-call bench:")
    ok = bench_tools(a.base, model, a.tool_trials)
    print(f"\nSUMMARY {model}: decode {sum(speeds)/len(speeds):.1f} tok/s "
          f"(min {min(speeds):.1f} max {max(speeds):.1f}), "
          f"tool calls {ok}/{a.tool_trials} valid")

if __name__ == "__main__":
    main()
