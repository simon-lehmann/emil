"""Drill scrub auditor (train/audit_drill.py, STAGE_PLAN.md §7) — the audited
text is build_dataset's OWN render (build_from_episodes on a one-episode dir),
and the denylist fails an episode on any stage-scaffolding leak in the
prompt-visible text while the header-only stage stamp (provenance, never
rendered) passes.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import audit_drill  # noqa: E402
import build_dataset as bd  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402

STAGE_ID = "combat_zombie_1v1"
DENYLIST = audit_drill.build_denylist([STAGE_ID])

SANDBOX_CONFIG = {"diary_dir": "../data/sandbox/diary",
                  "session_dir": "../data/sandbox/sessions"}
# The §6 header stamp: provenance only. It deliberately contains denylist
# tokens (the stage id, "rollout", "registry_version", "spec_hash") — the
# header never renders into a training row, so none of them may hit.
STAGE_STAMP = {"id": STAGE_ID, "registry_version": 1,
               "spec_hash": "cafe1234", "rollout": 7}


def drill_session_row(**extra):
    return session_row(sandboxed=True, stage=STAGE_STAMP,
                       config=dict(SANDBOX_CONFIG), **extra)


def drill_obs(events=None, **obs_extra) -> str:
    obs = json.loads(FIXTURE_OBS)
    if events is not None:
        obs["events"] = events
    obs.update(obs_extra)
    return json.dumps(obs, sort_keys=True, separators=(",", ":"))


def drill_rows(session=None, obs=None, result='{"ok":true,"crafted":"OakPlanks"}'):
    """A minimal drill episode with one substantive (diversity-passing) turn."""
    return [
        session or drill_session_row(),
        {"kind": "turn", "ts": 1, "obs": obs or drill_obs()},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "craft",
         "arguments": {"item": "OakPlanks"}},
        {"kind": "result", "ts": 1, "name": "craft",
         "content": result, "is_error": False},
    ]


def _audit(rows, denylist=DENYLIST, **kw):
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        path = write_episode(d, rows)
        return audit_drill.audit_episode(path, denylist, **kw)


# --------------------------------------------------------------------------------------
# The four required synthetic episodes
# --------------------------------------------------------------------------------------
def test_clean_drill_episode_passes():
    v = _audit(drill_rows())
    assert v.status == "clean", (v.status, v.reason, [h.pattern for h in v.hits])
    assert v.rendered == 1
    assert v.hits == []


def test_kit_chatter_in_rendered_turn_fails():
    # command feedback leaked into a tool result the model saw
    v = _audit(drill_rows(result='[Server] Gave 64 [Dirt] to Emil'))
    assert v.status == "dirty"
    pats = {h.pattern for h in v.hits}
    assert "cmd:Gave" in pats and "cmd:[Server" in pats
    hit = next(h for h in v.hits if h.pattern == "cmd:Gave")
    assert "Gave 64" in hit.context
    assert hit.row == 1, "hit maps to the turn's opening record row"


def test_stage_id_in_observation_fails():
    v = _audit(drill_rows(obs=drill_obs(events=[f"{STAGE_ID} rollout begin"])))
    assert v.status == "dirty"
    pats = {h.pattern for h in v.hits}
    assert f"stage_id:{STAGE_ID}" in pats
    assert "vocab:rollout" in pats


def test_header_only_stage_stamp_passes():
    # STAGE_STAMP holds the stage id + runner vocabulary, but only in the
    # session header — provenance, never rendered — so the episode is clean.
    rows = drill_rows()
    assert STAGE_ID in json.dumps(rows[0]), "precondition: stamp in header"
    v = _audit(rows)
    assert v.status == "clean", [h.pattern for h in v.hits]


# --------------------------------------------------------------------------------------
# Structural checks
# --------------------------------------------------------------------------------------
def test_unsettled_start_body_busy_fails():
    v = _audit(drill_rows(obs=drill_obs(body={"doing": "walking to (3, 64, 9)"})))
    assert v.status == "dirty"
    assert any(h.pattern == "unsettled_start:body_busy" for h in v.hits)


def test_unsettled_start_actor_inside_min_radius_fails():
    v = _audit(drill_rows(obs=drill_obs(hostile_mobs=["Zombie N3 closing"])))
    assert any(h.pattern.startswith("unsettled_start:actor_within")
               for h in v.hits)
    # the same actor outside the radius is honest perception
    v2 = _audit(drill_rows(obs=drill_obs(hostile_mobs=["Zombie N19"])))
    assert v2.status == "clean", [h.pattern for h in v2.hits]


def test_memory_bleed_live_dirs_with_rendered_memories_fails():
    live = session_row(sandboxed=True, stage=STAGE_STAMP,
                       config={"diary_dir": "../data/diary",
                               "session_dir": "../data/sessions"})
    v = _audit(drill_rows(session=live,
                          obs=drill_obs(memories=["Emil — died at (-24,-59,12)…"])))
    assert v.status == "dirty"
    assert any(h.pattern == "memory_bleed:obs_memories" for h in v.hits)
    # sandbox-scoped dirs make the identical rendered content legitimate
    v2 = _audit(drill_rows(obs=drill_obs(memories=["sandbox note"])))
    assert v2.status == "clean", [h.pattern for h in v2.hits]


def test_memory_bleed_recall_store_source_fails_only_off_sandbox():
    recall = {"kind": "recall", "ts": 1,
              "snippets": [{"source": "memory:1785232375953", "text": "a note"}]}
    live = session_row(sandboxed=True, stage=STAGE_STAMP,
                       config={"diary_dir": "../data/diary",
                               "session_dir": "../data/sessions"})
    rows = drill_rows(session=live)
    rows.insert(2, recall)
    v = _audit(rows)
    assert any(h.pattern == "memory_bleed:store_recall" for h in v.hits)
    rows_sb = drill_rows()
    rows_sb.insert(2, recall)
    v2 = _audit(rows_sb)
    assert v2.status == "clean", [h.pattern for h in v2.hits]
    # a path-shaped source outside data/sandbox/ fails regardless of dirs
    rows_p = drill_rows()
    rows_p.insert(2, {"kind": "recall", "ts": 1, "snippets": [
        {"source": "data/diary/Emil.jsonl#x", "text": "y"}]})
    v3 = _audit(rows_p)
    assert any(h.pattern == "memory_bleed:source_path" for h in v3.hits)


# --------------------------------------------------------------------------------------
# Gate mirroring, CLI plumbing, quarantine
# --------------------------------------------------------------------------------------
def test_undrilled_sandbox_episode_is_excluded_not_scanned():
    # sandboxed WITHOUT a stage stamp = bench/smoke — the gate excludes it even
    # under DRILL_EPISODES=1, so it cannot train and the audit reports that.
    rows = drill_rows(session=session_row(sandboxed=True,
                                          config=dict(SANDBOX_CONFIG)))
    v = _audit(rows)
    assert v.status == "excluded"
    assert v.reason == "sandboxed_episodes"


def test_results_jsonl_supplies_episode_paths():
    with tempfile.TemporaryDirectory() as d:
        ep = write_episode(d, drill_rows())
        results = os.path.join(d, "results.jsonl")
        with open(results, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage_id": STAGE_ID, "rollout": 0,
                                 "completion": True, "episode": ep}) + "\n")
            fh.write(json.dumps({"episode": ep}) + "\n")  # dup collapses
        paths = audit_drill.collect_paths([], results)
        assert paths == [ep]


def test_quarantine_moves_file_and_appends_manifest():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        path = write_episode(d, drill_rows(result="Teleported Emil to 12.5 80.0"))
        rc = audit_drill.main([path, "--quarantine",
                               "--stages-file", os.path.join(d, "absent.json")])
        assert rc == 1, "dirty episode fails the audit"
        qpath = os.path.join(d, "quarantine", os.path.basename(path))
        assert not os.path.exists(path), "episode moved, not copied"
        assert os.path.exists(qpath)
        manifest = open(os.path.join(d, "quarantine", "MANIFEST.md"),
                        encoding="utf-8").read()
        assert os.path.basename(path) in manifest
        assert "cmd:Teleported" in manifest
        assert "audit_drill.py" in manifest
        # quarantine never edits: bytes in quarantine match what was written
        rows = [json.loads(l) for l in open(qpath, encoding="utf-8")]
        assert rows[-1]["content"].startswith("Teleported")


def test_report_only_leaves_file_in_place_and_exit_codes():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        dirty = write_episode(d, drill_rows(result="Summoned new Zombie"),
                              name="ep-1784800001-Emil.jsonl")
        clean = write_episode(d, drill_rows(), name="ep-1784800002-Emil.jsonl")
        absent = os.path.join(d, "absent.json")
        assert audit_drill.main([dirty, "--stages-file", absent]) == 1
        assert os.path.exists(dirty), "default is report-only — never moved"
        assert audit_drill.main([clean, "--stages-file", absent]) == 0
        assert audit_drill.main(["--stages-file", absent]) == 2, "no episodes"


def test_stage_ids_load_from_stages_file():
    with tempfile.TemporaryDirectory() as d:
        sf = os.path.join(d, "stages.json")
        with open(sf, "w", encoding="utf-8") as fh:
            json.dump({"registry_version": 1,
                       "stages": [{"id": "shelter_nightfall"},
                                  {"id": "combat_retreat"}]}, fh)
        assert audit_drill.load_stage_ids(sf) == ["shelter_nightfall",
                                                  "combat_retreat"]
        assert audit_drill.load_stage_ids(os.path.join(d, "nope.json")) == []


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
