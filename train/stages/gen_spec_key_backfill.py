#!/usr/bin/env python3
"""Generate train/stages/spec_key_backfill.json (SPEC_HASH_DECISION.md §5 step 5).

Rows written before 2026-08-03 carry only `spec_hash` — sha256 of the whole
stage object, the full-object PROVENANCE identity. Selection now pools on
`spec_key`, the BEHAVIORAL identity (spec_key.jq: descriptive denylist removed,
criteria_set references expanded inline). This script derives the bridge for
old rows, from committed content and nothing else:

    {old_spec_hash: {"spec_key": ..., "git_rev": ...}}

It walks every committed revision of stages.json (oldest first), recomputes
both hashes for every stage exactly the way run_stages.sh does (`jq -cS ... |
sha256sum`, spec_key through spec_key.jq — one statement of the algorithm,
three consumers), and emits one entry per reproducible spec_hash. `git_rev` is
the oldest commit whose registry content reproduces that hash.

What deliberately gets NO entry: any spec_hash recorded in results.jsonl that
no committed revision reproduces (runs against a dirty registry). Nobody can
say which spec those rows ran, so no map may claim to; selection keeps
excluding them (counted as no_spec_key). The runner now refuses to start on a
dirty registry without STAGE_ALLOW_DIRTY_REGISTRY=1, so this class stops
growing.

The output file is GENERATED — never edit it by hand; rerun this script after
new commits touch stages.json (older entries can only be added to, never
change: committed content is immutable).

Usage:  python3 train/stages/gen_spec_key_backfill.py [-o OUT]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

STAGES_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(STAGES_DIR))
REGISTRY_RELPATH = "train/stages/stages.json"
SPEC_KEY_JQ = os.path.join(STAGES_DIR, "spec_key.jq")
DEFAULT_OUT = os.path.join(STAGES_DIR, "spec_key_backfill.json")


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _sha256_of_jq(args: list[str], stdin: str) -> str:
    """sha256 of jq's output INCLUDING its trailing newline — byte-identical to
    the runner's `jq ... | sha256sum` pipe."""
    proc = _run(["jq"] + args, input=stdin)
    if proc.returncode != 0:
        raise RuntimeError(f"jq {' '.join(args)} failed: {proc.stderr.strip()}")
    return hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()


def registry_at(rev: str) -> str | None:
    proc = _run(["git", "-C", REPO, "show", f"{rev}:{REGISTRY_RELPATH}"])
    return proc.stdout if proc.returncode == 0 else None


def committed_revs() -> list[str]:
    """Every commit touching the registry, OLDEST first — git_rev then names
    the first commit whose content reproduces a hash."""
    proc = _run(["git", "-C", REPO, "log", "--reverse", "--format=%H",
                 "--", REGISTRY_RELPATH])
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed: {proc.stderr.strip()}")
    return [line for line in proc.stdout.split() if line]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    revs = committed_revs()
    if not revs:
        print("ERROR: no committed revisions of "
              f"{REGISTRY_RELPATH} found", file=sys.stderr)
        return 1

    backfill: dict[str, dict] = {}
    stages_seen: set[str] = set()
    for rev in revs:
        text = registry_at(rev)
        if text is None:
            continue
        try:
            ids = json.loads(text).get("stages", [])
            ids = [s["id"] for s in ids if isinstance(s, dict) and "id" in s]
        except (json.JSONDecodeError, TypeError):
            print(f"WARN: {rev[:12]}: registry does not parse — skipped",
                  file=sys.stderr)
            continue
        for sid in ids:
            stages_seen.add(sid)
            spec_hash = _sha256_of_jq(
                ["-cS", "--arg", "id", sid,
                 ".stages[] | select(.id == $id)"], text)
            spec_key = _sha256_of_jq(
                ["-cS", "--arg", "id", sid, "-f", SPEC_KEY_JQ], text)
            prev = backfill.get(spec_hash)
            if prev is None:
                backfill[spec_hash] = {"spec_key": spec_key, "git_rev": rev}
            elif prev["spec_key"] != spec_key:
                # The SAME stage object under DIFFERENT criteria_sets content
                # produces an ambiguous hash — no honest map can carry it,
                # a human has to look.
                print(f"ERROR: spec_hash {spec_hash[:12]} ({sid}) maps to two "
                      f"spec_keys ({prev['spec_key'][:12]} at "
                      f"{prev['git_rev'][:12]}, {spec_key[:12]} at {rev[:12]})"
                      " — a criteria_sets edit changed the behavior of an "
                      "unchanged stage object. Refusing to emit an ambiguous "
                      "map.", file=sys.stderr)
                return 1

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(backfill, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"{args.out}: {len(backfill)} spec_hash entr(y/ies) from "
          f"{len(revs)} committed revision(s), {len(stages_seen)} stage id(s)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
