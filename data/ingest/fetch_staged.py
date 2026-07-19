#!/usr/bin/env python3
"""
fetch_staged.py — reproducibly (re)download the NEXT-CYCLE SFT source material into
data/ingest/staged/ (which is gitignored). These sources are parked, not yet converted;
STAGED.md documents provenance, license, and the intended converter for each.

This does NO training and NO GPU work — it only downloads. Heavy sources are opt-in so a
plain run doesn't pull ~900 MB by surprise.

Usage:
    python data/ingest/fetch_staged.py --only voyager           # small, MIT (~7 MB)
    python data/ingest/fetch_staged.py --only qa700k            # 299 MB, CC BY-NC-SA
    python data/ingest/fetch_staged.py --only craftassist       # 562 MB, MIT (needs id remap)
    python data/ingest/fetch_staged.py --only andy4             # 172 MB, Andy 1.0 (naming clause!)
    python data/ingest/fetch_staged.py --only craftassist_dialogue  # 22 MB, MIT
    python data/ingest/fetch_staged.py --only arqade            # 241 MB, CC BY-SA (archive.org)
    python data/ingest/fetch_staged.py --list                   # show sources + sizes
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGED = os.path.join(REPO_ROOT, "data", "ingest", "staged")

SOURCES = {
    "voyager": {
        "desc": "MineDojo/Voyager skill library (NL description + mineflayer JS) — MIT, ~7 MB",
        "kind": "git-sparse",
        "repo": "https://github.com/MineDojo/Voyager.git",
        "sparse": "skill_library",
        "dest": "voyager",
    },
    "qa700k": {
        "desc": "naklecha/minecraft-question-answer-700k train.json — CC BY-NC-SA-3.0, 299 MB",
        "kind": "http",
        "url": "https://huggingface.co/datasets/naklecha/minecraft-question-answer-700k/"
               "resolve/main/train.json",
        "dest": "minecraft-qa-700k/train.json",
    },
    "craftassist": {
        "desc": "facebookresearch CraftAssist house_data (block grids + build actions) — "
                "MIT, 562 MB (needs pre-flattening block-id -> minecraft: name remap)",
        "kind": "http",
        "url": "https://craftassist.s3-us-west-2.amazonaws.com/pubr/house_data.tar.gz",
        "dest": "craftassist/house_data.tar.gz",
    },
    "andy4": {
        "desc": "Sweaterdog/Andy-4-base ShareGPT decision corpus (47,437 convs) — "
                "Andy 1.0 license (naming/credit clause, see STAGED.md), 172 MB",
        "kind": "http-multi",
        "files": [
            {"url": "https://huggingface.co/datasets/Sweaterdog/Andy-4-base/"
                    "resolve/main/Dataset-base-1.parquet",
             "dest": "andy4/Dataset-base-1.parquet",
             "sha256": "db47aa4c63efbf7be82e9f965178651830ff56778a7ed76cede7581cbb49040c",
             "size": 171612045},
            {"url": "https://huggingface.co/datasets/Sweaterdog/Andy-4-base/"
                    "resolve/main/README.md", "dest": "andy4/README.md"},
            {"url": "https://huggingface.co/datasets/Sweaterdog/Andy-4-base/"
                    "resolve/main/LICENSE", "dest": "andy4/LICENSE"},
        ],
    },
    "craftassist_dialogue": {
        "desc": "facebookresearch CraftAssist DIALOGUE corpus (NL -> action dicts) — "
                "MIT, 22 MB",
        "kind": "http",
        "url": "https://craftassist.s3-us-west-2.amazonaws.com/pubr/dialogue_data.tar.gz",
        "dest": "craftassist/dialogue_data.tar.gz",
        "sha256": "0e5608d863ca868550607633f20d9fa3687e4d062a4f9cda2284260ffd4295e7",
        "size": 22412856,
    },
    "arqade": {
        "desc": "Arqade (gaming.stackexchange.com) 2025-12-31 community dump — "
                "CC BY-SA, 241 MB (archive.org mirror, see STAGED.md for rationale)",
        "kind": "http",
        "url": "https://archive.org/download/stackexchange_20251231/"
               "stackexchange_20251231/gaming.stackexchange.com.7z",
        "dest": "arqade/gaming.stackexchange.com.7z",
        "sha256": "3640f07537021e89b5fca8f954416cd65ee424005bdbf4d4caf4753166fa12e2",
        "size": 252773696,
    },
}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _intact(path: str, sha256: str | None, size: int | None) -> bool:
    """True iff path exists and matches every integrity field that is recorded."""
    if not os.path.isfile(path):
        return False
    if size is not None and os.path.getsize(path) != size:
        return False
    if sha256 is not None and _sha256(path) != sha256:
        return False
    return True


def _http(url: str, dest: str, sha256: str | None = None, size: int | None = None) -> None:
    if (sha256 or size) and _intact(dest, sha256, size):
        print(f"  {dest} already present, integrity verified; skipping", file=sys.stderr)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  GET {url}\n   -> {dest}", file=sys.stderr)
    part = dest + ".part"
    try:
        urllib.request.urlretrieve(url, part)  # noqa: S310 (fixed trusted hosts)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    if (sha256 or size) and not _intact(part, sha256, size):
        got = os.path.getsize(part)
        os.remove(part)
        raise SystemExit(f"  INTEGRITY FAIL {dest}: got {got} bytes, sha256/size do not "
                         f"match SOURCES; partial file deleted — retry the fetch")
    os.replace(part, dest)
    print(f"  done: {os.path.getsize(dest) / 1048576:.0f} MB", file=sys.stderr)


def _git_sparse(repo: str, sparse: str, dest: str) -> None:
    dest_abs = os.path.join(STAGED, dest)
    if os.path.exists(dest_abs):
        if os.path.isdir(os.path.join(dest_abs, sparse)):
            print(f"  {dest_abs} exists with {sparse}/ checked out; skipping "
                  f"(rm -rf to refetch)", file=sys.stderr)
            return
        raise SystemExit(f"  {dest_abs} exists but {sparse}/ is missing (half-initialized "
                         f"clone?) — rm -rf {dest_abs} and rerun")
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    repo, dest], cwd=STAGED, check=True)
    subprocess.run(["git", "sparse-checkout", "set", sparse],
                   cwd=dest_abs, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(SOURCES), help="fetch just one source")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    args = ap.parse_args()

    if args.list or not args.only:
        print("Staged SFT sources (see STAGED.md for converters):\n")
        for key, s in SOURCES.items():
            print(f"  {key:20} {s['desc']}")
        print("\nRun with --only <name> to fetch one.")
        return 0

    os.makedirs(STAGED, exist_ok=True)
    s = SOURCES[args.only]
    print(f"fetching {args.only}: {s['desc']}", file=sys.stderr)
    if s["kind"] == "http":
        _http(s["url"], os.path.join(STAGED, s["dest"]), s.get("sha256"), s.get("size"))
    elif s["kind"] == "http-multi":
        for f in s["files"]:
            _http(f["url"], os.path.join(STAGED, f["dest"]), f.get("sha256"), f.get("size"))
    elif s["kind"] == "git-sparse":
        _git_sparse(s["repo"], s["sparse"], s["dest"])
    print("staged.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
