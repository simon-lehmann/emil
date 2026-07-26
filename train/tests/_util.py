"""Dual-mode test support: files run under `python -m pytest` when it is installed,
or standalone (`python3 train/tests/test_*.py`) on a box without it. Skips use
unittest.SkipTest, which pytest honors natively."""

from __future__ import annotations

import os
import sys
import traceback
from unittest import SkipTest

# Make train/ and train/tests/ importable regardless of the caller's cwd.
TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (TRAIN_DIR, os.path.join(TRAIN_DIR, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)


def skip(reason: str):
    raise SkipTest(reason)


def run_standalone(module_globals: dict) -> int:
    """Run every test_* function in the module; return a process exit code."""
    fns = [v for k, v in sorted(module_globals.items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except SkipTest as exc:
            print(f"SKIP {fn.__name__}: {exc}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(fns)} test(s), {failed} failure(s)")
    return 1 if failed else 0
