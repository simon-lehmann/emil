#!/usr/bin/env python3
"""A scripted, OpenAI-compatible stand-in for the model server — GPU-free.

Why this exists: the bench ladder's scores are only meaningful if we know each
stage is *winnable* in its timeout (task validity) and that its checker
*fires* when it is won (outcome validity). Both need a reference agent that is
not the model under test. This server is that reference: it speaks just enough
of the OpenAI streaming chat API for `lc-provider` to talk to it, and answers
every request with the next tool call from a fixed script.

That gives two calibration runs the real harness can execute end to end with
no GPU and no weights:

  * ORACLE — a hand-written competent play-through per stage. If the oracle
    can't clear a stage inside its timeout, the stage is mis-specified and
    every model score on it has been noise.
  * FLOOR — a script that only ends its turn. If a stage passes on the floor
    script, the kit alone satisfies the objective and the stage measures
    nothing.

Determinism is the point: the same script yields the same calls every run, so
a stage's par time is a property of the world and the body, not of a sampler.

    ./eval/mock_llm.py --script eval/oracle_scripts/s1_wood.json --port 8001

The bot is pointed at it exactly like a real server:

    LLM_BASE_URL=http://127.0.0.1:8001/v1 run/npc.sh
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "mock-oracle"


def load_script(path: str) -> list[dict]:
    """Expand a script file into a flat list of one-call-per-request steps.

    Script format (JSON):

        {"comment": "...",
         "default_hold_s": 45,
         "steps": [
           {"tool": "mine_block", "args": {"kind": "OakLog", "count": 3},
            "repeat": 2, "hold_s": 60}
         ]}

    `repeat` retries a step on later turns; alternatives (other wood species,
    other stone kinds) are written as separate steps. The script never chooses
    between them — it just walks the list, and `_next_step` skips ahead as soon
    as the world reports a failure. Overshooting is free: the harness stops the
    stage the instant the completion milestone latches.

    `hold_s` (per step, or `default_hold_s` for the file) is what keeps the
    script paced to the world instead of to the request rate. Body work —
    walking, mining, smelting — runs asynchronously, and the agent is woken by
    the events it produces, so a purely step-per-request script drains itself
    in about a second: seven turns fired inside 0.1s in the first calibration
    attempt, burning every species fallback while the body was still walking to
    the first tree. Worse, re-issuing a queued action *restarts it from
    scratch* ("Queue it ONCE" — the tool says so itself), so a fast script
    actively prevents the work from finishing.

    With `hold_s`, after answering a step the server answers `end_turn` until
    that many seconds have passed. That is precisely the behaviour the tools
    ask for: issue one call, end the turn, let the body work, then act again.
    """
    raw = json.loads(pathlib.Path(path).read_text())
    default_hold = float(raw.get("default_hold_s", 30))
    steps: list[dict] = []
    for i, step in enumerate(raw.get("steps", [])):
        if "tool" not in step:
            raise ValueError(f"step {i} has no 'tool': {step}")
        hold = float(step.get("hold_s", default_hold))
        for _ in range(int(step.get("repeat", 1))):
            steps.append({"tool": step["tool"], "args": step.get("args", {}),
                          "hold_s": hold})
    if not steps:
        raise ValueError(f"{path}: script has no steps")
    return steps


# --- object references (OBSERVATION_OVERHAUL.md P3) --------------------------
#
# With EMIL_OBS_V2=1 the observation numbers what it can see:
#
#     "objects": ["#3 SpruceTree (5,64,0) 5m E — 5 visible, 5 tall", ...]
#
# and the acting tools take `target: "#3"`. A static script cannot know the
# number, so it writes `"target": "$object:SpruceTree"` and this binds it to
# whichever object in the CURRENT observation carries that label.
#
# This stays a reference, not a policy: the script still says what to act on,
# in the order it chose. All that is resolved here is the id — the same lookup
# a human reading the observation would do with their eyes.
OBJECT_ROW_RX = re.compile(r"#(\d+)\s+(\S+)")
OBJECT_PLACEHOLDER = "$object:"


def observation_objects(body: dict) -> list[tuple[str, str]]:
    """[(id, label)] from the newest observation in the request, newest first."""
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") != "user":
            continue
        try:
            obs = json.loads(str(m.get("content") or ""))
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obs, dict) or "objects" not in obs:
            continue
        out = []
        for row in obs.get("objects") or []:
            hit = OBJECT_ROW_RX.match(str(row))
            if hit:
                out.append((hit.group(1), hit.group(2)))
        return out
    return []


def bind_object_refs(args: dict, body: dict):
    """Resolve `$object:<Label>` placeholders. `None` = nothing in view matches."""
    if not any(isinstance(v, str) and v.startswith(OBJECT_PLACEHOLDER)
               for v in args.values()):
        return args
    objects = observation_objects(body)
    bound = dict(args)
    for key, val in args.items():
        if not (isinstance(val, str) and val.startswith(OBJECT_PLACEHOLDER)):
            continue
        want = val[len(OBJECT_PLACEHOLDER):].lower()
        hit = next((oid for oid, label in objects if want in label.lower()), None)
        if hit is None:
            return None
        bound[key] = f"#{hit}"
    return bound


def sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Set by main().
    steps: list[dict] = []
    cursor = 0
    last_step_at: float | None = None
    last_hold_s: float = 0.0
    lock = threading.Lock()
    trace_path: pathlib.Path | None = None

    def log_message(self, fmt, *args):  # quieter than the stdlib default
        sys.stderr.write("[mock-llm] " + fmt % args + "\n")

    # -- routes ---------------------------------------------------------------
    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list",
                        "data": [{"id": MODEL_ID, "object": "model"}]})
        else:
            self._json({"error": "not found"}, code=404)

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json({"error": "not found"}, code=404)
            return
        body = self._read_body()
        step = self._next_step(body)
        self._trace(body, step)
        self._stream_tool_call(step)

    # -- helpers --------------------------------------------------------------
    def _read_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    def _next_step(self, body: dict) -> dict:
        """The next scripted call if it's time for one, else `end_turn`.

        It is time when either the previous step's hold has expired, or the
        world has already reported that the previous step failed. The second
        condition is the only reactivity in this server, and it is there
        because holds and failures pull in opposite directions: a hold long
        enough to let the body walk to a tree and fell it is also long enough
        to waste the whole stage idling after "no OakLog within 32 blocks at
        all", which the body answers instantly and for free. Waiting out a
        hold that the world has already invalidated isn't a competent agent's
        behaviour, and the oracle exists to be one.

        This stays a *reference*, not a policy: it reads only whether the last
        action failed, never what to do instead.

        Running off the end of the script is normal, not an error — a stage
        that finishes early keeps polling until the harness stops it, and
        letting the body finish undisturbed is the best use of the remaining
        time.
        """
        yield_turn = {"tool": "end_turn", "args": {}}
        with Handler.lock:
            if Handler.cursor >= len(Handler.steps):
                return yield_turn
            now = time.monotonic()
            if Handler.last_step_at is not None:
                held = now - Handler.last_step_at
                # Failure is the primary advance trigger; the hold is only a
                # deadlock guard. It has to be this way round. Advancing on a
                # timer interrupts work that is going fine — re-issuing a
                # queued action restarts it — and calibration measured the
                # cost: the oracle mined one of three logs, then a 60s hold
                # expired and the next species fallback fired, wiping the
                # partial progress. Keep holds generously long.
                if held < Handler.last_hold_s and not self._last_action_settled(body):
                    return yield_turn
            step = Handler.steps[Handler.cursor]
            Handler.cursor += 1
            Handler.last_step_at = now
            Handler.last_hold_s = step.get("hold_s", 0.0)
            args = bind_object_refs(step["args"], body)
            if args is None:
                # A `$object:` placeholder with nothing matching in view. The
                # reference cannot be invented, so skip this step rather than
                # send a call that is guaranteed to bounce; the next turn picks
                # up the following step immediately.
                Handler.last_hold_s = 0.0
                return yield_turn
            return {"tool": step["tool"], "args": args}

    # Body outcomes surface in the observation's `events` as
    # "<tool> failed: <why>" or "<tool> done: <what>". Either one means the
    # body is idle and the next step should go out now.
    #
    # Waiting out a hold the world has already resolved is not a competent
    # agent's behaviour, and it is expensive in both directions: on the first
    # reference-form calibration run the oracle got TWO actions into a 360 s
    # stage because each one sat out its full 180 s deadlock guard after the
    # body had already reported back.
    SETTLED_RX = re.compile(r"\b[a-z_]+ (?:failed|done):")

    @staticmethod
    def _last_action_settled(body: dict) -> bool:
        msgs = body.get("messages") or []
        last_user = next((m.get("content") for m in reversed(msgs)
                          if m.get("role") == "user"), None)
        return bool(last_user and Handler.SETTLED_RX.search(str(last_user)))

    def _trace(self, body: dict, step: dict) -> None:
        """Record what the bot asked and what we answered.

        The last tool-result message is kept because it is the only place a
        calibration run can see *why* an oracle step failed — the script
        itself never branches on it.
        """
        if Handler.trace_path is None:
            return
        msgs = body.get("messages") or []
        last_result = next(
            (m.get("content") for m in reversed(msgs) if m.get("role") == "tool"), None)
        row = {
            "cursor": Handler.cursor,
            "answered": step,
            "messages": len(msgs),
            "last_tool_result": (str(last_result)[:300] if last_result else None),
        }
        with Handler.lock:
            with open(Handler.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def _json(self, obj, code: int = 200) -> None:
        payload = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _stream_tool_call(self, step: dict) -> None:
        """Emit one tool call as an SSE stream, shaped like vLLM's output.

        Arguments go out as a single complete JSON fragment so the decoder's
        eager-emission path fires immediately — this deliberately does NOT
        reproduce the fragmented streaming of a real model. Calibration is
        measuring the world and the body, and a stand-in that streams
        character by character would only add its own timing artifacts.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        chunks = [
            {"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0,
                "id": f"call_{Handler.cursor}",
                "type": "function",
                "function": {"name": step["tool"],
                             "arguments": json.dumps(step["args"])},
            }]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
             "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
        ]
        out = b"".join(sse(c) for c in chunks) + b"data: [DONE]\n\n"
        # Chunked framing, written by hand: the handler already declared
        # Transfer-Encoding, so the body must carry its own size prefix.
        self.wfile.write(b"%x\r\n" % len(out) + out + b"\r\n0\r\n\r\n")
        self.wfile.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--script", required=True, help="JSON script of tool calls")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--trace", help="append a JSONL request/answer trace here")
    args = ap.parse_args()

    Handler.steps = load_script(args.script)
    Handler.cursor = 0
    Handler.last_step_at = None
    Handler.last_hold_s = 0.0
    if args.trace:
        Handler.trace_path = pathlib.Path(args.trace)
        Handler.trace_path.parent.mkdir(parents=True, exist_ok=True)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[mock-llm] {len(Handler.steps)} steps from {args.script} "
          f"on http://127.0.0.1:{args.port}/v1", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
