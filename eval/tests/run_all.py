#!/usr/bin/env python3
"""Run every eval regression test in this directory.

Each test_*.py is a standalone assert script (also collectable by pytest,
which this box does not ship). Non-zero exit if any fails.
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main() -> int:
    failed = []
    for test in sorted(HERE.glob("test_*.py")):
        proc = subprocess.run([sys.executable, str(test)])
        if proc.returncode != 0:
            failed.append(test.name)
    if failed:
        print(f"\n{len(failed)} test file(s) FAILED: {', '.join(failed)}")
        return 1
    print("\nall eval tests green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
