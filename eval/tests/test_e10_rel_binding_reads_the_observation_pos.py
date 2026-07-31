#!/usr/bin/env python3
"""E10: `$rel:dx,dy,dz` binds against the NEWEST observation's `you.pos`,
exactly as `$object:` binds against `objects` — skip-if-unresolvable, never
invented, never stale.

The placeholder exists because `underfoot` left the target surface (TOOLS.md
2026-07-29b): a scripted oracle digs down the way the model does, by reading
its own coordinates and hitting `x,y-1,z`. The binding may only use what the
model could read — the rounded rendered pos — and only from the newest
observation, because acting on an older one is the stale-obs desync class.
"""
import json
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import mock_llm  # noqa: E402


def _body(*observations):
    """messages containing each observation as a user message, oldest first."""
    return {"messages": [{"role": "user", "content": json.dumps(o)}
                         for o in observations]}


def test_rel_binds_to_pos_plus_offset():
    body = _body({"you": {"pos": [-51.0, 83.0, -24.0]}})
    out = mock_llm.bind_object_refs({"target": "$rel:0,-1,0", "count": 1}, body)
    assert out == {"target": "-51,82,-24", "count": 1}


def test_rel_uses_the_newest_observation_not_an_older_one():
    body = _body({"you": {"pos": [0.0, 100.0, 0.0]}},
                 {"you": {"pos": [-51.0, 70.0, -24.0]}})
    out = mock_llm.bind_object_refs({"target": "$rel:0,-1,0"}, body)
    assert out == {"target": "-51,69,-24"}


def test_no_pos_means_skip_not_invent():
    # Spawning / dead: `you.pos` is null. Same contract as an unmatched
    # `$object:` — the caller skips the step.
    assert mock_llm.bind_object_refs(
        {"target": "$rel:0,-1,0"}, _body({"you": {"pos": None}})) is None
    assert mock_llm.bind_object_refs({"target": "$rel:0,-1,0"}, _body()) is None


def test_newest_obs_without_pos_is_not_rescued_by_an_older_one():
    body = _body({"you": {"pos": [5.0, 64.0, 5.0]}},
                 {"you": {"pos": None}, "events": ["you died"]})
    assert mock_llm.bind_object_refs({"target": "$rel:0,-1,0"}, body) is None


def test_malformed_rel_is_a_script_bug_and_raises():
    body = _body({"you": {"pos": [0.0, 64.0, 0.0]}})
    try:
        mock_llm.bind_object_refs({"target": "$rel:down"}, body)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed $rel payload must raise, not skip")


def test_object_and_rel_bind_together_in_one_args_dict():
    body = _body({"you": {"pos": [10.0, 64.0, -3.0]},
                  "objects": ["#7 SpruceTree (12,64,-3) 2m E — 5 visible"]})
    out = mock_llm.bind_object_refs(
        {"target": "$object:SpruceTree", "aux": "$rel:0,-1,0"}, body)
    assert out == {"target": "#7", "aux": "10,63,-3"}


def test_plain_args_pass_through_untouched():
    args = {"target": "12,68,-4", "count": 3}
    assert mock_llm.bind_object_refs(args, _body()) == args


if __name__ == "__main__":
    test_rel_binds_to_pos_plus_offset()
    test_rel_uses_the_newest_observation_not_an_older_one()
    test_no_pos_means_skip_not_invent()
    test_newest_obs_without_pos_is_not_rescued_by_an_older_one()
    test_malformed_rel_is_a_script_bug_and_raises()
    test_object_and_rel_bind_together_in_one_args_dict()
    test_plain_args_pass_through_untouched()
    print("test_e10_rel_binding_reads_the_observation_pos: OK")
