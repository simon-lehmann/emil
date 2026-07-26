#!/usr/bin/env python3
"""audit_episodes.py — flag memory-shaped facts in episodes the recall filter can't see.

Issue #1: episodes recorded before the recall-logging rebuild (first live episode
with recall records: ep-1784493517, 2026-07-19 22:38) carry no recall markers, so
build_dataset.py cannot ground diary influence in them. (Since 2026-07-21 the
builder no longer drops recall-fed turns — it renders the logged retrieval block
into the example, so stated facts are grounded in visible context. Pre-recall
episodes have no logged block to render, hence this audit.)

Heuristic: a coordinate (or a name in a `remember` body) that the model STATES
(reasoning / chat / remember) but that never APPEARED in anything it observed in
this episode (obs / results / events) must have come from diary or weights — not
from perception. Those turns are review candidates, not auto-drops: the output is
a human-review list.

  python3 eval/audit_episodes.py                      # audit default blind window
  python3 eval/audit_episodes.py data/episodes/ep-X.jsonl ...   # explicit files
"""
import glob
import gzip
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPISODE_DIR = os.path.join(REPO, "data", "episodes")

# The episode-era cutoff has exactly ONE definition (train/build_dataset.py);
# a numeric copy here sat two era bumps stale while its comment claimed parity.
sys.path.insert(0, os.path.join(REPO, "train"))
from build_dataset import DEFAULT_EPISODE_MIN_EPOCH as MIN_EPOCH  # noqa: E402

FIRST_RECALL_EPOCH = 1784493517  # first live episode carrying recall records

# Two or three numbers separated by commas/spaces, e.g. "100, 64, -200" / "x=100 z=-33".
COORD_RE = re.compile(r"(-?\d{1,6})\s*[,;]\s*(-?\d{1,6})(?:\s*[,;]\s*(-?\d{1,6}))?")
NUM_RE = re.compile(r"-?\d+")
# Numbers too common to signal anything (counts, healths, small deltas).
BORING = set(range(-8, 65))


def _open_episode(path):
    """Open a `.jsonl` episode, transparently decompressing a rotated
    `.jsonl.gz` twin (scripts/rotate_logs.sh gzips episodes untouched 48h+ in
    place; episodes are never deleted, so this audit's fixed epoch window
    will eventually be all-gz)."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def numbers_in(text):
    return {int(n) for n in NUM_RE.findall(text)}


def stated_coords(text):
    out = []
    for m in COORD_RE.finditer(text):
        nums = [int(g) for g in m.groups() if g is not None]
        if any(n not in BORING for n in nums):
            out.append((m.group(0), nums))
    return out


def audit_file(path):
    seen = set()          # every number the model has OBSERVED so far this episode
    flags = []
    turn_no = 0
    try:
        with _open_episode(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = rec.get("kind")
                if kind == "turn":
                    turn_no += 1
                    seen |= numbers_in(json.dumps(rec.get("obs", "")))
                elif kind in ("result", "event", "session"):
                    seen |= numbers_in(json.dumps(rec))
                elif kind in ("reasoning", "text", "action"):
                    if kind == "action":
                        name = rec.get("name", "")
                        args = rec.get("arguments") or {}
                        stated = json.dumps(args)
                        label = f"action:{name}"
                        # ALL actions are checked, on their raw numeric arg VALUES —
                        # JSON args ({"x": 100, "y": 64}) never match the prose coord
                        # regex, which let goto(100,64,-200), the signature diary leak
                        # (Emil walking to the planted fake base, drowning en route),
                        # pass a first audit of ep-1784487611 unflagged.
                        nums = [v for v in (args.values() if isinstance(args, dict) else [])
                                if isinstance(v, (int, float)) and int(v) not in BORING]
                        unseen = [int(n) for n in nums if int(n) not in seen
                                  and not any(v in seen for v in (int(n) - 1, int(n) + 1))]
                        if len(unseen) >= 2 or (len(unseen) == 1 and name == "remember"):
                            flags.append({"turn": turn_no, "where": label,
                                          "coord": stated[:60], "unseen": unseen,
                                          "excerpt": stated[:160]})
                    else:
                        stated = rec.get("text", "")
                        label = kind
                    for surface, nums in stated_coords(stated):
                        unseen = [n for n in nums if n not in seen and n not in BORING]
                        # ±1 tolerance: obs positions are floats, statements round them
                        unseen = [n for n in unseen
                                  if not any(v in seen for v in (n - 1, n + 1))]
                        if len(unseen) >= 2 or (len(unseen) == 1 and "remember" in label):
                            flags.append({"turn": turn_no, "where": label,
                                          "coord": surface, "unseen": unseen,
                                          "excerpt": stated[:160]})
                    # unseen numbers the model stated become "seen" for later turns —
                    # one leak, one flag, not a flag per repetition
                    seen |= numbers_in(stated)
    except (EOFError, gzip.BadGzipFile, OSError) as exc:
        # A truncated .gz (rotate_logs.sh interrupted mid-compress) raises
        # MID-iteration, not JSONDecodeError — audit the readable prefix and
        # keep going instead of crashing the whole audit run.
        print(f"WARN: {path}: unreadable/truncated ({exc}) — audited the readable "
              f"prefix only", file=sys.stderr)
    return flags


def default_targets():
    # The default window [MIN_EPOCH, FIRST_RECALL_EPOCH) can be EMPTY: once the
    # era cutoff moved past the first recall-logging episode, every pooled
    # episode carries recall records and there is nothing left to audit blind.
    # An empty audit is then the correct answer, not a bug.
    out = []
    plain = glob.glob(os.path.join(EPISODE_DIR, "ep-*.jsonl"))
    # Skip a .gz whose uncompressed twin survives (interrupted rotation left a
    # possibly-truncated .gz behind) — the original is the complete copy, and
    # auditing both would double-count one episode.
    plain_set = set(plain)
    paths = plain + [g for g in glob.glob(os.path.join(EPISODE_DIR, "ep-*.jsonl.gz"))
                     if g[:-len(".gz")] not in plain_set]
    for path in sorted(paths):
        epoch = int(os.path.basename(path).split("-")[1])
        if MIN_EPOCH <= epoch < FIRST_RECALL_EPOCH:
            out.append(path)
    return out


def main():
    targets = sys.argv[1:] or default_targets()
    if not targets:
        print("nothing to audit (no post-cutoff, pre-recall-logging episodes in pool)")
        return
    total = 0
    for path in targets:
        flags = audit_file(path)
        total += len(flags)
        status = f"{len(flags)} flagged turn(s)" if flags else "clean"
        print(f"\n{os.path.basename(path)}: {status}")
        for fl in flags:
            print(f"  turn {fl['turn']:>3} [{fl['where']}] coord '{fl['coord']}' "
                  f"unseen {fl['unseen']}\n      | {fl['excerpt']}")
    print(f"\n{total} flagged turn(s) across {len(targets)} episode(s).")
    print("Review each: if it states a world fact the episode never observed, "
          "quarantine the episode (data/episodes/quarantine/ + MANIFEST.md) or "
          "note the turn for a drop-list.")


if __name__ == "__main__":
    main()
