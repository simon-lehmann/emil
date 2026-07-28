#!/usr/bin/env python3
"""chatctl — deliver dashboard messages to Emil as ordinary in-game chat.

The dashboard cannot reach docker, on purpose (see emil-dash.service: the
docker socket would hand a web-facing process root-equivalent reach). So the
same split the camera uses applies here: the dashboard writes a message into
outbox.jsonl in the runtime dir and asks systemd to start this unit; THIS
script is what holds the rcon reach.

The important property is that no caller string is ever run as a command. This
script reads a sanitized payload and builds the `tellraw` itself, with
json.dumps doing the escaping, and hands it to rcon-cli as one argv element —
never through a shell.

Why tellraw and not something bot-side: azalea parses an incoming system
message back into a sender and a body when it looks like vanilla chat
(`^<(\\w{1,16})> (.+)$` in azalea-client's split_sender_and_content). So
`tellraw @a {"text":"<Simon> come back up"}` arrives at the bot as a genuine
chat message from Simon, travels the normal chat path — wakes the brain, ranks
for salience, lands in recent_chat — and needs no bot code at all. It also
shows up for any human on the server, which is correct: it IS chat.

Usage: chatctl.py            # drain the outbox and exit
Env:   CHAT_DIR              outbox.jsonl / sent.jsonl live here (required)
       RCON_CONTAINER        docker container to rcon into (default minecraft)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CHAT_DIR = Path(os.environ.get("CHAT_DIR", f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/emil-chat"))
RCON_CONTAINER = os.environ.get("RCON_CONTAINER", "minecraft")
OUTBOX = CHAT_DIR / "outbox.jsonl"
WORK = CHAT_DIR / ".outbox.working.jsonl"
SENT = CHAT_DIR / "sent.jsonl"

# Kept in step with server.py, which sanitizes first. Doing it again here is
# deliberate: this side is the one with the reach, so it does not trust the
# file to have come from a version of the dashboard that agrees with it.
NAME_RE = re.compile(r"^\w{1,16}$")
MAX_LEN = 256
SENT_KEEP = 200
RCON_MAX_BYTES = 1200  # under the ~1460-byte rcon packet the server reads


def clean(text: str) -> str:
    """A single chat line: no control characters, no section-sign formatting
    codes, no runs of whitespace, length-capped the way vanilla chat is."""
    text = "".join(" " if (ord(c) < 0x20 or ord(c) == 0x7F) else c for c in text)
    return " ".join(text.replace("§", "").split())[:MAX_LEN]


def record(entry: dict) -> None:
    """Append one delivery outcome, trimming the log so it cannot grow forever
    in a tmpfs. The dashboard reads this back as the sent side of the chat.

    Never raises: a full tmpfs must not abort the batch. The message has already
    been delivered by the time we get here, so failing here would lose the rest
    of the queue over a bookkeeping problem."""
    try:
        lines = SENT.read_text().splitlines() if SENT.exists() else []
        lines.append(json.dumps(entry))
        tmp = CHAT_DIR / ".sent.tmp.jsonl"
        tmp.write_text("\n".join(lines[-SENT_KEEP:]) + "\n")
        tmp.replace(SENT)
    except OSError as e:
        print(f"[chat] could not record delivery: {e}", file=sys.stderr, flush=True)


def deliver(msg: dict) -> dict:
    who, text = str(msg.get("from", "")), clean(str(msg.get("text", "")))
    entry = {"ts": time.time(), "from": who, "text": text}
    if not NAME_RE.match(who) or not text:
        return {**entry, "ok": False, "error": "rejected: bad sender or empty message"}
    # The bot sees exactly this line. `<name> text` is the vanilla chat shape
    # azalea's regex expects; anything else arrives as an unattributed system
    # line that does not wake the brain.
    #
    # The length cap upstream counts CHARACTERS; rcon's packet buffer counts
    # BYTES, and json.dumps escapes every non-ASCII char to \uXXXX — 6 bytes
    # each, 12 for anything outside the BMP. 256 characters of CJK or emoji is
    # a ~1.5-3 KB command, past what the server will read in one packet. Trim
    # against the encoded command, which is the thing that actually has a limit.
    while True:
        cmd = "tellraw @a " + json.dumps({"text": f"<{who}> {text}"})
        if len(cmd.encode()) <= RCON_MAX_BYTES or not text:
            break
        text = text[:-8]
    if not text:
        return {**entry, "ok": False, "error": "message could not be encoded within the rcon packet limit"}
    entry["text"] = text
    try:
        p = subprocess.run(
            ["docker", "exec", RCON_CONTAINER, "rcon-cli", cmd],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {**entry, "ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    if p.returncode != 0:
        return {**entry, "ok": False, "error": (p.stderr or p.stdout).strip()[:200] or "rcon failed"}
    return {**entry, "ok": True}


def drain() -> int:
    """Deliver everything currently queued.

    The rename is what makes this safe against the dashboard appending while we
    work: it is atomic, so a message written after it lands in a fresh outbox
    and is picked up by the next pass rather than being truncated away.
    """
    # Anything left in WORK is a previous run's queue that was interrupted
    # mid-batch — a stop, a TimeoutStartSec, a reboot. It has to be carried over
    # before the rename, or the rename destroys it and those messages vanish
    # with no trace in sent.jsonl.
    carried = []
    try:
        carried = WORK.read_text().splitlines()
    except OSError:
        pass
    try:
        OUTBOX.replace(WORK)
        queued = carried + WORK.read_text().splitlines()
    except (FileNotFoundError, OSError):
        queued = carried
    if not queued:
        WORK.unlink(missing_ok=True)
        return 0

    n = 0
    while queued:
        line = queued.pop(0)
        # Persist the remainder BEFORE delivering, so a kill mid-batch loses at
        # most the message in flight rather than re-sending everything already
        # delivered. Emil hearing an instruction twice is worse than a rare
        # dropped one — he acts on both.
        try:
            WORK.write_text("\n".join(queued) + ("\n" if queued else ""))
        except OSError:
            pass
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue  # a bare JSON list or string would AttributeError in deliver
        out = deliver(msg)
        record(out)
        n += 1
        if not out["ok"]:
            print(f"[chat] FAILED {out.get('error')}", file=sys.stderr, flush=True)
        else:
            print(f"[chat] <{out['from']}> {out['text']}", flush=True)
    WORK.unlink(missing_ok=True)
    return n


def main() -> None:
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    # Drain until it stays quiet. A message appended in the instant between our
    # last read and our exit would otherwise sit there until the next send:
    # systemd merges a start request into an already-running job, so that second
    # request cannot be relied on to come back for it.
    quiet = 0
    while quiet < 2:
        quiet = 0 if drain() else quiet + 1
        if quiet < 2:
            time.sleep(1)


if __name__ == "__main__":
    main()
