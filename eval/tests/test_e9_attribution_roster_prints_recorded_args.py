#!/usr/bin/env python3
"""E9: the dataset roster prints the builder args a MANIFEST actually records.

The roster had pinned `multicall` — a key retired with _merge_runs — so every
new manifest rendered 'multicall=None' while the args that now steer a build
(episode_min_epoch, keep_error_context, include_knowledge_qa, ...) never
showed at all. The roster must render what is recorded: current keys when
present, retired keys only when an old manifest genuinely carries them, and
never a painted-in None for a key a manifest does not have.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]


def test_roster_renders_current_args_and_never_a_retired_key_as_none():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / "eval" / "results").mkdir(parents=True)
        (root / "train" / "data").mkdir(parents=True)
        # the args build_dataset.py::build_manifest writes today
        (root / "train" / "data" / "MANIFEST.json").write_text(json.dumps({
            "dataset_id": "ds-newstyle00000",
            "args": {"sources": "all", "min_score": 1.0,
                     "episode_min_epoch": 1784722062,
                     "keep_error_context": False,
                     "include_knowledge_qa": False, "max_knowledge_qa": 2000,
                     "max_converted": 4000, "real_floor": 0.15,
                     "val_frac": 0.1, "split_seed": "emil-sft-v1"},
        }))
        # an old stamped manifest that genuinely recorded the retired key
        ck = root / "train" / "checkpoints" / "npc-v5"
        ck.mkdir(parents=True)
        (ck / "dataset_manifest.json").write_text(json.dumps({
            "dataset_id": "ds-oldstyle00000",
            "args": {"sources": "all", "min_score": 1.0, "multicall": True},
        }))
        out = subprocess.run(
            [sys.executable, str(EVAL / "attribution.py"), "--root", str(root)],
            capture_output=True, text=True, check=True).stdout
        blocks = out.split("\n\n")
        new = next(b for b in blocks if "ds-newstyle00000" in b)
        for frag in ("episode_min_epoch=1784722062", "keep_error_context=False",
                     "include_knowledge_qa=False", "real_floor=0.15",
                     "split_seed=emil-sft-v1"):
            assert frag in new, (frag, new)
        assert "multicall" not in new, new
        old = next(b for b in blocks if "ds-oldstyle00000" in b)
        assert "multicall=True" in old, old  # recorded data still renders
        assert "None" not in old, old        # absence tolerated, not painted in


if __name__ == "__main__":
    test_roster_renders_current_args_and_never_a_retired_key_as_none()
    print("test_e9_attribution_roster_prints_recorded_args: OK")
