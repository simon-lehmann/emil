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

# The live tool surface, by NAME only. data/mc/tools_controls1.json is the
# exact `body["tools"]` dump the dataset builder locks to; descriptions and
# schemas in it churn, names are the contract. Resolved off this file's own
# location so the server can be started from any cwd.
REPO = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DUMP = REPO / "data" / "mc" / "tools_controls1.json"


def known_tools(path: pathlib.Path = TOOLS_DUMP) -> frozenset:
    """Tool names from the surface dump. A missing or unreadable dump is a
    hard error, never a skipped check: a script that only *looks* validated
    is worse than one that isn't."""
    try:
        names = {t["function"]["name"] for t in json.loads(path.read_text())}
    except (OSError, ValueError, TypeError, KeyError) as e:
        raise RuntimeError(f"cannot read the tool table at {path}: {e}") from e
    if not names:
        raise RuntimeError(f"tool table {path} lists no tools")
    return frozenset(names)


def load_script(path: str) -> list[dict]:
    """Expand a script file into a flat list of one-call-per-request steps.

    Script format (JSON):

        {"comment": "...",
         "default_hold_s": 45,
         "steps": [
           {"tool": "hit", "args": {"target": "$object:Tree", "count": 3},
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

    Two optional per-step gates exist for scripts that play a SECOND body
    against the model under test (the stage runner's scripted companion,
    STAGE_PLAN.md social family) — both read only the newest observation of
    the bot THIS server drives, the same eyes `$object:` uses:

      `"wait_for": {"player_within": ["Emil", 7]}, "wait_timeout_s": 45`
          — the step is not issued until the named player is within N blocks
          of this bot (per `players_nearby`), or until the timeout passes,
          whichever is first. This is how a walking leader paces itself to a
          follower instead of to a clock.
      `"skip_if": {"player_within": ["Emil", 8]}`
          — the step is dropped entirely if the condition already holds when
          its turn comes: a "you coming?" nudge that would fire at someone
          standing next to you is worse than no nudge.
    """
    raw = json.loads(pathlib.Path(path).read_text())
    default_hold = float(raw.get("default_hold_s", 30))
    # Every step is a tool call (there are no other step kinds), so every
    # step's name is checked against the live surface at load. A stale script
    # naming a deleted tool used to load fine and fail only at runtime, as
    # harness tool errors — which is to say, it silently corrupted what the
    # calibration run was measuring. `end_turn` is allowed unconditionally:
    # it is the yield call this server answers with on its own.
    tools = known_tools()
    steps: list[dict] = []
    for i, step in enumerate(raw.get("steps", [])):
        if "tool" not in step:
            raise ValueError(f"step {i} has no 'tool': {step}")
        if step["tool"] not in tools and step["tool"] != "end_turn":
            raise ValueError(
                f"{path}: step {i} calls unknown tool {step['tool']!r} — "
                f"not in {TOOLS_DUMP} (knows: {', '.join(sorted(tools))})")
        for gate in ("wait_for", "skip_if"):
            if gate in step and parse_condition(step[gate]) is None:
                raise ValueError(f"step {i} has a malformed {gate}: {step[gate]}")
        hold = float(step.get("hold_s", default_hold))
        for _ in range(int(step.get("repeat", 1))):
            flat = {"tool": step["tool"], "args": step.get("args", {}),
                    "hold_s": hold}
            for k in ("wait_for", "skip_if", "wait_timeout_s"):
                if k in step:
                    flat[k] = step[k]
            steps.append(flat)
    if not steps:
        raise ValueError(f"{path}: script has no steps")
    return steps


def parse_condition(cond) -> tuple[str, float] | None:
    """`{"player_within": [name, dist]}` -> (name, dist), else None."""
    if not isinstance(cond, dict) or set(cond) != {"player_within"}:
        return None
    val = cond["player_within"]
    if (isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)
            and isinstance(val[1], (int, float)) and not isinstance(val[1], bool)):
        return (val[0], float(val[1]))
    return None


def condition_met(cond, body: dict) -> bool:
    """True iff the named player is within range in the newest observation.

    Reads `players_nearby` — the same field the model under test reads; a
    player absent from the list (out of the 64-block scan, or not yet
    delivered) is simply not within range. An unparseable observation is
    "not met": the gate then resolves by its timeout, never by a guess.
    """
    parsed = parse_condition(cond)
    if parsed is None:
        return False
    name, dist = parsed
    obs = newest_observation(body)
    if obs is None:
        return False
    for p in obs.get("players_nearby") or []:
        if (isinstance(p, dict) and p.get("name") == name
                and isinstance(p.get("dist"), (int, float))
                and p["dist"] <= dist):
            return True
    return False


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

# `$rel:dx,dy,dz` — a coordinate target computed off the newest observation's
# own position (`you.pos`), e.g. `"target": "$rel:0,-1,0"` for the block under
# the feet. It exists because `underfoot` was deleted from the target surface
# (TOOLS.md amendment 2026-07-29b): the model digs down by reading its own
# coordinates and hitting `x,y-1,z`, and a scripted stand-in needs the same
# eyes to express the same move. Like `$object:`, this is a reference, not a
# policy — the script still decides what to do with the cell, and the binding
# is the same arithmetic a human reading the observation would do. The base is
# the ROUNDED pos the observation renders (observe.rs `you.pos`), not the true
# float position, deliberately: the mock may only use what the model could
# read.
REL_PLACEHOLDER = "$rel:"
REL_RX = re.compile(r"^(-?\d+),(-?\d+),(-?\d+)$")


def newest_observation(body: dict) -> dict | None:
    """The newest user message that parses as an observation dict."""
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") != "user":
            continue
        try:
            obs = json.loads(str(m.get("content") or ""))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obs, dict):
            return obs
    return None


def observation_objects(body: dict) -> list[tuple[str, str]]:
    """[(id, label)] from the newest observation in the request, newest first."""
    obs = newest_observation(body)
    if obs is None or "objects" not in obs:
        return []
    out = []
    for row in obs.get("objects") or []:
        hit = OBJECT_ROW_RX.match(str(row))
        if hit:
            out.append((hit.group(1), hit.group(2)))
    return out


def observation_pos(body: dict) -> tuple[int, int, int] | None:
    """`you.pos` from the newest observation, as the model reads it.

    Newest only — never an older message's: acting on a stale position is
    exactly the stale-obs desync class. No pos (spawning / dead) means the
    reference is unresolvable this turn, same contract as an unmatched
    `$object:`.
    """
    obs = newest_observation(body)
    if obs is None:
        return None
    pos = (obs.get("you") or {}).get("pos")
    if (isinstance(pos, list) and len(pos) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    for v in pos)):
        return tuple(int(round(v)) for v in pos)
    return None


def bind_object_refs(args: dict, body: dict):
    """Resolve `$object:<Label>` and `$rel:dx,dy,dz` placeholders.

    `None` = a reference is unresolvable against the current observation
    (nothing in view matches / no position yet) — the caller skips the step
    rather than send a call that is guaranteed to bounce. A *malformed*
    `$rel:` payload raises instead: that is a script bug, not world state.
    """
    if not any(isinstance(v, str)
               and v.startswith((OBJECT_PLACEHOLDER, REL_PLACEHOLDER))
               for v in args.values()):
        return args
    objects = observation_objects(body)
    pos = observation_pos(body)
    bound = dict(args)
    for key, val in args.items():
        if not isinstance(val, str):
            continue
        if val.startswith(OBJECT_PLACEHOLDER):
            want = val[len(OBJECT_PLACEHOLDER):].lower()
            hit = next((oid for oid, label in objects if want in label.lower()),
                       None)
            if hit is None:
                return None
            bound[key] = f"#{hit}"
        elif val.startswith(REL_PLACEHOLDER):
            m = REL_RX.match(val[len(REL_PLACEHOLDER):])
            if m is None:
                raise ValueError(f"malformed $rel placeholder: {val!r}")
            if pos is None:
                return None
            dx, dy, dz = (int(g) for g in m.groups())
            bound[key] = f"{pos[0] + dx},{pos[1] + dy},{pos[2] + dz}"
    return bound


def sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


# Body outcomes surface in the observation's `events` as
# "<tool> failed: <why>" or "<tool> done: <what>". Either one means the body
# is idle and the next step should go out now.
#
# Waiting out a hold the world has already resolved is not a competent
# agent's behaviour, and it is expensive in both directions: on the first
# reference-form calibration run the oracle got TWO actions into a 360 s
# stage because each one sat out its full 180 s deadlock guard after the
# body had already reported back.
SETTLED_RX = re.compile(r"\b[a-z_]+ (?:failed|done):")


class ScriptState:
    """One stage's script progress, explicit and self-contained.

    Everything the request handlers mutate lives here — never on the handler
    class — so a stage's state is whatever object main() built for it, not
    whatever a previous process happened to leave behind. bench.sh restarts
    the server per stage; that restart is now hygiene, not a correctness
    requirement.
    """

    def __init__(self, steps: list[dict],
                 trace_path: pathlib.Path | None = None):
        self.steps = steps
        self.cursor = 0
        self.last_step_at: float | None = None
        self.last_hold_s = 0.0
        # When the cursor's step has a `wait_for` gate that is not yet met,
        # this stamps when the waiting began — the gate's timeout is measured
        # from here, not from the previous step's dispatch.
        self.wait_started_at: float | None = None
        # Issuance cursor for the settled-event trigger: `settled_seen` counts
        # every settled event across all DISTINCT observations so far;
        # `issued_at_settled` snapshots it when a step goes out. Only an event
        # from an observation issued after the dispatch can advance the script.
        self.settled_seen = 0
        self.issued_at_settled = 0
        self.last_obs: str | None = None
        self.lock = threading.Lock()
        self.trace_path = trace_path


def newest_user_content(body: dict) -> str | None:
    msgs = body.get("messages") or []
    return next((str(m.get("content")) for m in reversed(msgs)
                 if m.get("role") == "user"), None)


def _note_observation(state: ScriptState, body: dict) -> None:
    """Fold the request's newest observation into the settled-event count.

    Rounds within a turn re-send the SAME user observation, and the event
    that settled the PREVIOUS step stays visible in it — matching the newest
    user message alone advanced the script one step per round off one stale
    event. Counting only distinct observations (events are drained per turn,
    so a new observation carries only events since the last one) makes the
    count a cursor over when events were reported, not over how often the
    text was re-seen. Caller holds state.lock.
    """
    obs = newest_user_content(body)
    if obs is None or obs == state.last_obs:
        return
    state.last_obs = obs
    state.settled_seen += len(SETTLED_RX.findall(obs))


def next_step(state: ScriptState, body: dict, now: float | None = None) -> dict:
    """The next scripted call if it's time for one, else `end_turn`.

    It is time when either the previous step's hold has expired, or an
    observation issued after that step's dispatch reported a body outcome
    (`_note_observation`). The second condition is the only reactivity in
    this server, and it is there because holds and outcomes pull in opposite
    directions: a hold long enough to let the body walk to a tree and fell it
    is also long enough to waste the whole stage idling after "no OakLog
    within 32 blocks at all", which the body answers instantly and for free.
    Waiting out a hold the world has already resolved isn't a competent
    agent's behaviour, and the oracle exists to be one.

    This stays a *reference*, not a policy: it reads only whether the last
    action settled, never what to do instead.

    Running off the end of the script is normal, not an error — a stage
    that finishes early keeps polling until the harness stops it, and
    letting the body finish undisturbed is the best use of the remaining
    time.
    """
    yield_turn = {"tool": "end_turn", "args": {}}
    if now is None:
        now = time.monotonic()
    with state.lock:
        _note_observation(state, body)
        if state.cursor >= len(state.steps):
            return yield_turn
        if state.last_step_at is not None:
            held = now - state.last_step_at
            settled = state.settled_seen > state.issued_at_settled
            # A settled outcome is the primary advance trigger; the hold is
            # only a deadlock guard. It has to be this way round. Advancing on
            # a timer interrupts work that is going fine — re-issuing a queued
            # action restarts it — and calibration measured the cost: the
            # oracle mined one of three logs, then a 60s hold expired and the
            # next species fallback fired, wiping the partial progress. Keep
            # holds generously long.
            if held < state.last_hold_s and not settled:
                return yield_turn
        step = state.steps[state.cursor]
        # `wait_for`: hold position (keep yielding) until the condition is met
        # in this bot's own newest observation, or the gate's timeout passes.
        # Timing out proceeds rather than aborts — a leader that walks on
        # without its follower records an honest failure-to-follow; the
        # runner's proximity milestone, not this script, is the judge.
        if "wait_for" in step:
            if condition_met(step["wait_for"], body):
                state.wait_started_at = None
            else:
                if state.wait_started_at is None:
                    state.wait_started_at = now
                if now - state.wait_started_at < float(step.get("wait_timeout_s", 60)):
                    return yield_turn
                state.wait_started_at = None  # timed out — proceed anyway
        state.cursor += 1
        state.last_step_at = now
        state.issued_at_settled = state.settled_seen
        # `skip_if`: the step is pointless if the condition already holds
        # (a "you coming?" aimed at someone standing next to you). Skip with
        # no hold so the next request picks up the following step.
        if "skip_if" in step and condition_met(step["skip_if"], body):
            state.last_hold_s = 0.0
            return yield_turn
        state.last_hold_s = step.get("hold_s", 0.0)
        args = bind_object_refs(step["args"], body)
        if args is None:
            # A `$object:` placeholder with nothing matching in view. The
            # reference cannot be invented, so skip this step rather than
            # send a call that is guaranteed to bounce; the next turn picks
            # up the following step immediately.
            state.last_hold_s = 0.0
            return yield_turn
        return {"tool": step["tool"], "args": args}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Set by main().
    state: ScriptState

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
        step = next_step(Handler.state, body)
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

    def _trace(self, body: dict, step: dict) -> None:
        """Record what the bot asked and what we answered.

        The last tool-result message is kept because it is the only place a
        calibration run can see *why* an oracle step failed — the script
        itself never branches on it.
        """
        state = Handler.state
        if state.trace_path is None:
            return
        msgs = body.get("messages") or []
        last_result = next(
            (m.get("content") for m in reversed(msgs) if m.get("role") == "tool"), None)
        row = {
            "cursor": state.cursor,
            "settled_seen": state.settled_seen,
            "issued_at_settled": state.issued_at_settled,
            "answered": step,
            "messages": len(msgs),
            "last_tool_result": (str(last_result)[:300] if last_result else None),
        }
        with state.lock:
            with open(state.trace_path, "a", encoding="utf-8") as f:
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
                "id": f"call_{Handler.state.cursor}",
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

    trace_path = None
    if args.trace:
        trace_path = pathlib.Path(args.trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
    Handler.state = ScriptState(load_script(args.script), trace_path)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[mock-llm] {len(Handler.state.steps)} steps from {args.script} "
          f"on http://127.0.0.1:{args.port}/v1", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
