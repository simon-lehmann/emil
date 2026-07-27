#!/usr/bin/env python3
"""E7: the episode-era cutoff is defined once, in train/build_dataset.py.

audit_episodes.py used to carry a numeric copy (1784292620) whose comment
claimed it WAS build_dataset's DEFAULT_EPISODE_MIN_EPOCH — the real value had
moved twice. This pins: audit imports the cutoff, and no integer literal for
it survives in eval/audit_episodes.py.
"""
import pathlib
import re
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
REPO = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(REPO / "train"))


def test_audit_min_epoch_is_build_datasets():
    import audit_episodes
    import build_dataset
    assert audit_episodes.MIN_EPOCH == build_dataset.DEFAULT_EPISODE_MIN_EPOCH


def test_no_min_epoch_literal_in_audit_source():
    src = (EVAL / "audit_episodes.py").read_text()
    assert not re.search(r"MIN_EPOCH\s*=\s*\d", src), \
        "audit_episodes.py defines a numeric MIN_EPOCH again — import it instead"
    # FIRST_RECALL_EPOCH is audit-local (a property of the episode log, not of
    # the dataset builder) and stays a literal here on purpose.
    assert re.search(r"FIRST_RECALL_EPOCH\s*=\s*\d", src)


if __name__ == "__main__":
    test_audit_min_epoch_is_build_datasets()
    test_no_min_epoch_literal_in_audit_source()
    print("test_e7_min_epoch_has_one_definition: OK")
