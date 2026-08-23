"""Drill-episode SELECTION in the dataset builder.

Admission (episode_gate, DRILL_EPISODES) says a drill MAY train; these tests pin
the layer above: DRILL_RESULTS joins the runner's world-truth result rows to the
episodes, and only rollouts the rows call worth imitating are selected —
completion AND guards_ok AND turns inside ceil(K_eff * par_turns), null-par
fallback marked "uncalibrated", an admissible drill with NO row failing the
build (a bug, not data), near-dup dedup on ordered tool-call NAME sequences,
the per-stage cap preferring lowest turns, the frac cap trimming drills
(highest-turns first) and never live data, and per-stage provenance in the
MANIFEST. With every knob unset the builder is inert — byte-identical to a
build from before this source existed.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
import episode_turns  # noqa: E402
from fixtures import FIXTURE_EPOCH, FIXTURE_OBS, session_row, write_episode  # noqa: E402

STAGE_ID = "combat_zombie_1v1"

_DRILL_ENV_KEYS = ("DRILL_EPISODES", "DRILL_RESULTS", "DRILL_K_EFF",
                   "DRILL_K_REC", "DRILL_SETBACK_MARKERS",
                   "DRILL_MAX_PER_STAGE", "DRILL_MAX_FRAC")


@contextlib.contextmanager
def drill_env(**kw):
    """All DRILL_* env cleared, then the given values set; always restored."""
    saved = {k: os.environ.get(k) for k in _DRILL_ENV_KEYS}
    try:
        for k in _DRILL_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in kw.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _stage_stamp(rollout: int) -> dict:
    return {"id": STAGE_ID, "registry_version": 1, "spec_hash": "cafe01",
            "rollout": rollout}


def _obs(salt) -> str:
    """A per-episode-unique observation so exact-dedup can't collapse examples
    across trajectories in the end-to-end build."""
    obs = json.loads(FIXTURE_OBS)
    obs["you"]["inventory"] = [f"OakLog x{salt}"]
    return json.dumps(obs, sort_keys=True, separators=(",", ":"))


def write_drill(dir_path: str, epoch: int, calls, result='{"ok":true}') -> str:
    """One drill episode: stage-stamped sandbox session + one turn per call
    (every call substantive + successful, so each turn renders)."""
    rows = [session_row("controls-1", sandboxed=True, mc_port=25566,
                        stage=_stage_stamp(epoch % 100))]
    for i, (name, args) in enumerate(calls):
        rows += [
            {"kind": "turn", "ts": i, "obs": _obs(f"{epoch % 997}-{i}")},
            {"kind": "action", "ts": i, "name": name, "arguments": args},
            {"kind": "result", "ts": i, "name": name, "content": result,
             "is_error": False},
        ]
    return write_episode(dir_path, rows, name=f"ep-{epoch}-Emil.jsonl")


def result_row(episode: str, rollout: int, *, completion=True, guards_ok=True,
               turns=5, par_turns=4, stage_id=STAGE_ID, registry_version=1,
               spec_hash="cafe01", spec_key="key-cafe01") -> dict:
    """A runner result row in the FIXED run_stages.sh contract shape.
    spec_key=None renders a legacy row (no field at all — those rows
    resolve through the backfill map or drop as no_spec_key)."""
    row = {"stage_id": stage_id, "registry_version": registry_version,
           "spec_hash": spec_hash, "rollout": rollout,
           "seed": f"emil-stage-{rollout}", "variant": 0,
           "completion": completion, "guards_ok": guards_ok, "turns": turns,
           "par_turns": par_turns, "wall_s": 60, "episode": episode}
    if spec_key is not None:
        row["spec_key"] = spec_key
    return row


def write_results(dir_path: str, rows: list) -> str:
    path = os.path.join(dir_path, "results.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    return path


def _gate(**kw) -> bd.GateConfig:
    return bd.GateConfig(tool_surface="controls-1", allow_drill=True, **kw)


CRAFT = ("craft", {"item": "OakPlanks", "count": 4})
CRAFT2 = ("craft", {"item": "Stick", "count": 2})
HIT = ("hit", {"target": "#3"})


# --------------------------------------------------------------------------------------
# Unset knobs = unchanged behavior
# --------------------------------------------------------------------------------------
def test_unset_knobs_leave_the_build_untouched():
    bd.set_tool_surface("controls-1")
    with drill_env():
        assert bd.drill_results_spec() is None
    # DRILL_RESULTS without the DRILL_EPISODES admission opt-in is a warned no-op
    # — the gate admits no drills, so there is nothing to select.
    with drill_env(DRILL_RESULTS="/nonexistent/results.jsonl"):
        assert bd.drill_results_spec() is None
    # And build_from_episodes without skip_ids keeps its historical drop-stat
    # set: no drill key appears, no episode is skipped.
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [
            session_row("controls-1"),
            {"kind": "turn", "ts": 0, "obs": _obs(1)},
            {"kind": "action", "ts": 0, "name": "craft",
             "arguments": {"item": "OakPlanks", "count": 4}},
            {"kind": "result", "ts": 0, "name": "craft",
             "content": '{"ok":true}', "is_error": False},
        ])
        with drill_env():
            examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    assert len(examples) == 1
    assert "drill_selected_elsewhere" not in drops


# --------------------------------------------------------------------------------------
# The selection rule
# --------------------------------------------------------------------------------------
def test_selection_rule_completion_guards_and_par():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        eps = {n: write_drill(d, FIXTURE_EPOCH + n, calls)
               for n, calls in ((1, [CRAFT]), (2, [CRAFT]), (3, [CRAFT]),
                                (4, [CRAFT]), (5, [HIT]))}
        rows = [
            result_row(eps[1], 1, completion=False),
            result_row(eps[2], 2, guards_ok=False),
            result_row(eps[3], 3, turns=7),   # ceil(1.5 * 4) = 6 < 7 -> over par
            result_row(eps[4], 4, turns=6),   # exactly the ceiling -> selected
            result_row(eps[5], 5, turns=3),   # selected
        ]
        # K_rec pinned to K_eff: this test is about the EFFICIENT boundary;
        # the recovery band between the two knobs has its own tests below.
        with drill_env(DRILL_EPISODES="1", DRILL_K_REC="1.5"):
            examples, drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert len(examples) == 2
    assert all(ex.source == "drills" for ex in examples)
    assert all(ex.meta["stage"] == STAGE_ID for ex in examples)
    assert sorted(ex.meta["drill_turns"] for ex in examples) == [3, 6]
    (st,) = meta["stages"]
    assert st["stage_id"] == STAGE_ID
    assert st["registry_versions"] == [1] and st["spec_key"] == "key-cafe01"
    assert st["spec_hashes"] == ["cafe01"]
    assert st["rollouts_seen"] == 5 and st["selected"] == 2
    assert st["dropped_by_reason"]["no_completion"] == 1
    assert st["dropped_by_reason"]["guard_tripped"] == 1
    assert st["dropped_by_reason"]["over_par"] == 1
    assert st["dropped_by_reason"]["dedup"] == 0
    assert "par" not in st, "calibrated stage must not carry the uncalibrated marker"
    assert meta["k_eff"] == 1.5 and meta["max_per_stage"] == 50


def test_selection_rule_honors_the_k_eff_knob():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        eps = {4: write_drill(d, FIXTURE_EPOCH + 4, [CRAFT]),
               5: write_drill(d, FIXTURE_EPOCH + 5, [HIT])}
        rows = [result_row(eps[4], 4, turns=6),   # 6 > ceil(1.0 * 4) now
                result_row(eps[5], 5, turns=3)]
        with drill_env(DRILL_EPISODES="1", DRILL_K_EFF="1.0", DRILL_K_REC="1.0"):
            examples, _drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert [ex.meta["drill_turns"] for ex in examples] == [3]
    assert meta["stages"][0]["dropped_by_reason"]["over_par"] == 1
    assert meta["k_eff"] == 1.0


def test_null_par_fallback_selects_but_marks_the_stage_uncalibrated():
    # While par_turns is null the runner's own max_turns budget is the only
    # ceiling (a blowout can't reach completion), so completion+guards_ok is
    # accepted as-is — and the looseness is VISIBLE in the stats, never silent.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        rows = [result_row(ep, 1, turns=50, par_turns=None)]
        with drill_env(DRILL_EPISODES="1"):
            examples, _drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert len(examples) == 1
    (st,) = meta["stages"]
    assert st["selected"] == 1
    assert st["par"] == "uncalibrated"
    assert st["dropped_by_reason"]["over_par"] == 0


def test_mixed_registry_versions_at_one_spec_hash_are_one_population():
    # The grouping key is the SPEC, not the registry version.
    # run_stages.sh hashes the stage object alone, so a global registry_version
    # bump leaves this stage's spec_hash untouched — its rows describe the same
    # drill and must select together, or no batch ever accumulates across an
    # authoring wave. The versions seen are recorded, not silently collapsed.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep1 = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(d, FIXTURE_EPOCH + 2, [HIT])
        rows = [result_row(ep1, 1, registry_version=1, turns=5),
                result_row(ep2, 2, registry_version=2, turns=3)]
        selected, meta = bd.select_drills(rows, _gate(), k_eff=1.5,
                                          max_per_stage=50)
    assert sorted(r["rollout"] for r in selected) == [1, 2]
    (st,) = meta["stages"]
    assert st["rollouts_seen"] == 2 and st["selected"] == 2
    assert st["spec_key"] == "key-cafe01"
    assert st["registry_versions"] == [1, 2], \
        "the stats must record BOTH versions — keeping only the first would " \
        "hide the mixing selection now allows"
    assert "registry_version" not in st, \
        "the scalar field is gone: a population may span several versions"


def test_mixed_spec_keys_for_one_stage_still_fail_the_build():
    # The residual guard, and the reason B5 is a narrowing rather than a
    # removal: a stage whose BEHAVIORAL spec changed is a different drill,
    # and ranking turns-to-outcome across it compares two different tasks.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep1 = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(d, FIXTURE_EPOCH + 2, [HIT])
        rows = [result_row(ep1, 1, spec_key="key-cafe01"),
                result_row(ep2, 2, spec_key="key-beef02")]
        try:
            bd.select_drills(rows, _gate(), k_eff=1.5, max_per_stage=50)
        except bd.DrillSelectionError as exc:
            assert "spec_key" in str(exc)
        else:
            raise AssertionError("mixed spec keys must fail the build")


def test_mixed_spec_hashes_at_one_spec_key_are_one_population():
    # SPEC_HASH_DECISION §5: a descriptive edit (comment, lanes_max, a
    # par_turns calibration) mints a new spec_hash but the same spec_key —
    # exactly the 140-row orphaning the migration exists to stop. Both hashes
    # ride into the stats; the population selects together.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep1 = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(d, FIXTURE_EPOCH + 2, [HIT])
        rows = [result_row(ep1, 1, spec_hash="cafe01", turns=5),
                result_row(ep2, 2, spec_hash="beef02", turns=3)]
        selected, meta = bd.select_drills(rows, _gate(), k_eff=1.5,
                                          max_per_stage=50)
    assert sorted(r["rollout"] for r in selected) == [1, 2]
    (st,) = meta["stages"]
    assert st["spec_key"] == "key-cafe01"
    assert st["spec_hashes"] == ["beef02", "cafe01"], \
        "both provenance hashes must stay visible in the stats"


def test_old_rows_resolve_spec_key_through_the_backfill_map():
    # Rows written before the field exists carry only spec_hash; the GENERATED
    # map (spec_key_backfill.json) answers for every hash reproducible from a
    # committed registry. An unmapped hash ran a spec nobody committed: the
    # row is excluded and COUNTED — unauditable is unpoolable, never silent.
    bd.set_tool_surface("controls-1")
    backfill = {"cafe01": {"spec_key": "key-cafe01", "git_rev": "deadbeef"}}
    with tempfile.TemporaryDirectory() as d:
        ep1 = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(d, FIXTURE_EPOCH + 2, [HIT])
        rows = [result_row(ep1, 1, spec_key=None, spec_hash="cafe01", turns=3),
                result_row(ep2, 2, spec_key=None, spec_hash="0ddba11")]
        selected, meta = bd.select_drills(rows, _gate(), k_eff=1.5,
                                          max_per_stage=50, backfill=backfill)
    assert [r["rollout"] for r in selected] == [1], \
        "the mapped row selects; the never-committed one may not"
    (st,) = meta["stages"]
    assert st["spec_key"] == "key-cafe01"
    assert st["rollouts_seen"] == 2 and st["selected"] == 1
    assert st["dropped_by_reason"]["no_spec_key"] == 1


def test_a_runner_stamped_spec_key_outranks_the_backfill_map():
    # The map exists only for rows with no field. A stamped row must never be
    # re-answered by the map (the runner saw the registry; the map guesses
    # from history).
    bd.set_tool_surface("controls-1")
    backfill = {"cafe01": {"spec_key": "key-WRONG", "git_rev": "deadbeef"}}
    with tempfile.TemporaryDirectory() as d:
        ep = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        rows = [result_row(ep, 1, spec_hash="cafe01")]
        _selected, meta = bd.select_drills(rows, _gate(), k_eff=1.5,
                                           max_per_stage=50, backfill=backfill)
    assert meta["stages"][0]["spec_key"] == "key-cafe01"


def test_the_manifest_carries_the_registry_version_set_per_stage():
    # End-to-end through build_from_drills: what select_drills records is what
    # the MANIFEST `drills` block ships, since manifest["drills"] is that meta
    # verbatim. Provenance, never a comparison key.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep1 = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(d, FIXTURE_EPOCH + 2, [HIT])
        ep3 = write_drill(d, FIXTURE_EPOCH + 3, [CRAFT, HIT])
        rows = [result_row(ep1, 1, registry_version=12, turns=3),
                result_row(ep2, 2, registry_version=9, turns=3),
                result_row(ep3, 3, registry_version=12, turns=4)]
        with drill_env(DRILL_EPISODES="1"):
            examples, _drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert len(examples) == 4, "all three trajectories select and render"
    (st,) = meta["stages"]
    # Deduped and sorted NUMERICALLY — a string sort would read [12, 9].
    assert st["registry_versions"] == [9, 12]
    assert st["selected"] == 3 and st["rollouts_seen"] == 3


# --------------------------------------------------------------------------------------
# Missing result row = a bug, not data
# --------------------------------------------------------------------------------------
def test_an_admissible_drill_with_no_result_row_fails_the_build():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        try:
            bd.drill_skip_ids(d, [], _gate())
        except bd.DrillSelectionError as exc:
            assert "NO result row" in str(exc)
        else:
            raise AssertionError("a rowless admissible drill must fail the build")


def test_a_drill_with_a_result_row_is_deferred_from_the_episodes_dir():
    # The selection path owns it; the normal dir skips it (counted) so one
    # trajectory can never ride into the dataset twice.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        rows = [result_row(ep, 1)]
        skip = bd.drill_skip_ids(d, rows, _gate())
        assert skip == frozenset({episode_turns.episode_id(ep)})
        with drill_env(DRILL_EPISODES="1"):
            examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0,
                                                     skip_ids=skip)
    assert not examples
    assert drops["drill_selected_elsewhere"] == 1


def test_live_episodes_in_the_dir_are_not_drills_and_raise_nothing():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [
            session_row("controls-1"),
            {"kind": "turn", "ts": 0, "obs": _obs(9)},
            {"kind": "action", "ts": 0, "name": "craft",
             "arguments": {"item": "OakPlanks", "count": 4}},
            {"kind": "result", "ts": 0, "name": "craft",
             "content": '{"ok":true}', "is_error": False},
        ])
        assert bd.drill_skip_ids(d, [], _gate()) == frozenset()


# --------------------------------------------------------------------------------------
# Near-dup dedup: ordered tool-call NAME sequences
# --------------------------------------------------------------------------------------
def test_dedup_is_on_ordered_call_names_and_keeps_the_lowest_turns():
    # CRAFT vs CRAFT2 differ only in arguments — same NAME sequence, so they are
    # one solution and the lower-turns rollout represents it. HIT is distinct.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep_slow = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT])
        ep_fast = write_drill(d, FIXTURE_EPOCH + 2, [CRAFT2])
        ep_other = write_drill(d, FIXTURE_EPOCH + 3, [HIT])
        rows = [result_row(ep_slow, 1, turns=5),
                result_row(ep_fast, 2, turns=3),
                result_row(ep_other, 3, turns=6, par_turns=5)]
        with drill_env(DRILL_EPISODES="1"):
            examples, _drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert sorted(ex.meta["drill_turns"] for ex in examples) == [3, 6], \
        "the 5-turn copy of the craft-shaped solution must be the dedup victim"
    (st,) = meta["stages"]
    assert st["selected"] == 2
    assert st["dropped_by_reason"]["dedup"] == 1


# --------------------------------------------------------------------------------------
# Caps
# --------------------------------------------------------------------------------------
def test_per_stage_cap_prefers_lowest_turns():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        eps = [write_drill(d, FIXTURE_EPOCH + 1, [CRAFT]),
               write_drill(d, FIXTURE_EPOCH + 2, [HIT]),
               write_drill(d, FIXTURE_EPOCH + 3, [CRAFT, HIT])]
        rows = [result_row(eps[0], 1, turns=9, par_turns=10),
                result_row(eps[1], 2, turns=3, par_turns=10),
                result_row(eps[2], 3, turns=5, par_turns=10)]
        with drill_env(DRILL_EPISODES="1", DRILL_MAX_PER_STAGE="2"):
            examples, _drops, meta = bd.build_from_drills(rows, "SYS", 1.0)
    assert sorted(set(ex.meta["drill_turns"] for ex in examples)) == [3, 5], \
        "the cap must keep the LOWEST-turns trajectories"
    (st,) = meta["stages"]
    assert st["selected"] == 2
    assert st["dropped_by_reason"]["per_stage_cap"] == 1
    assert meta["max_per_stage"] == 2


def test_frac_cap_trims_drills_highest_turns_first_and_never_live_data():
    # 3 live + 4 drill examples at max_frac 0.4: allowed drills =
    # floor(0.4/0.6 * 3) = 2, so the 9-turn trajectory (both its examples) goes
    # and the 3-turn one stays — live data is untouched by construction.
    def ex(ex_id, source, **meta):
        return bd.Example(ex_id=ex_id, source=source, messages=[], meta=meta)

    live = [ex(f"ep-{FIXTURE_EPOCH + i}-Live", "episodes") for i in range(3)]
    fast = [ex("ep-100-Emil", "drills", stage=STAGE_ID, drill_turns=3)
            for _ in range(2)]
    slow = [ex("ep-200-Emil", "drills", stage=STAGE_ID, drill_turns=9)
            for _ in range(2)]
    stages_meta = [{"stage_id": STAGE_ID, "registry_versions": [1],
                    "spec_key": "key-cafe01", "spec_hashes": ["cafe01"],
                    "rollouts_seen": 4, "selected": 2,
                    "dropped_by_reason": {k: 0 for k in bd.DRILL_DROP_REASONS}}]
    kept, stats = bd.apply_drill_frac_cap(live + fast + slow, stages_meta,
                                          max_frac=0.4)
    assert [e for e in kept if e.source == "episodes"] == live, \
        "live data is never trimmed"
    assert all(e.ex_id == "ep-100-Emil" for e in kept if e.source == "drills")
    assert stats["trimmed_trajectories"] == 1
    assert stats["trimmed_examples"] == 2
    assert stats["trimmed_trajectory_ids"] == ["ep-200-Emil"]
    (st,) = stages_meta
    assert st["dropped_by_reason"]["frac_cap"] == 1
    assert st["selected"] == 1, "the trim must be visible in the stage's counts"

    # Under the cap: nothing trimmed, stats say so.
    kept2, stats2 = bd.apply_drill_frac_cap(live + fast, list(stages_meta),
                                            max_frac=0.4)
    assert len(kept2) == 5 and stats2["trimmed_examples"] == 0


# --------------------------------------------------------------------------------------
# Scrub preflight
# --------------------------------------------------------------------------------------
def test_a_dirty_selected_drill_fails_the_build_with_the_audit_report():
    # "Teleported" is command-feedback chatter — a P1 leak. The scrub runs
    # BEFORE anything renders into the dataset and refuses the whole build;
    # quarantine is a human decision, never a silent skip.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep = write_drill(d, FIXTURE_EPOCH + 1, [CRAFT],
                         result="Teleported Emil to 10 64 -4")
        rows = [result_row(ep, 1)]
        with drill_env(DRILL_EPISODES="1"):
            try:
                bd.build_from_drills(rows, "SYS", 1.0)
            except bd.DrillSelectionError as exc:
                assert "Teleported" in str(exc)
                assert "quarantine" in str(exc)
            else:
                raise AssertionError("a dirty drill must fail the build")


# --------------------------------------------------------------------------------------
# DRILL_RESULTS resolution
# --------------------------------------------------------------------------------------
def test_results_spec_expands_colons_and_globs_and_refuses_typos():
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "run-a"); os.makedirs(a)
        b = os.path.join(d, "run-b"); os.makedirs(b)
        pa = write_results(a, [result_row("/x/ep-1-Emil.jsonl", 1)])
        pb = write_results(b, [result_row("/x/ep-2-Emil.jsonl", 2)])
        got = bd.resolve_drill_results(f"{pa}:{os.path.join(d, 'run-*', 'results.jsonl')}")
        assert got == [pa, pb], "dedup keeps spec order"
        assert len(bd.load_drill_results(got)) == 2
        try:
            bd.resolve_drill_results(os.path.join(d, "nope", "results.jsonl"))
        except bd.DrillSelectionError:
            pass
        else:
            raise AssertionError("a path matching nothing must be an error, "
                                 "never a silent zero-rollout build")


# --------------------------------------------------------------------------------------
# End-to-end: main() + MANIFEST provenance
# --------------------------------------------------------------------------------------
def test_end_to_end_build_writes_drill_provenance_into_the_manifest():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as root:
        epdir = os.path.join(root, "episodes"); os.makedirs(epdir)
        rundir = os.path.join(root, "run"); os.makedirs(rundir)
        outdir = os.path.join(root, "out")
        empty = {n: os.path.join(root, n) for n in
                 ("scenarios", "qa", "conv", "replays")}
        for p in empty.values():
            os.makedirs(p)

        # Live corpus: three organic episodes (frac-cap headroom + system prompt).
        for i in range(3):
            write_episode(epdir, [
                session_row("controls-1"),
                {"kind": "turn", "ts": 0, "obs": _obs(f"live-{i}")},
                {"kind": "action", "ts": 0, "name": "craft",
                 "arguments": {"item": "OakPlanks", "count": 4 + i}},
                {"kind": "result", "ts": 0, "name": "craft",
                 "content": '{"ok":true}', "is_error": False},
            ], name=f"ep-{FIXTURE_EPOCH + 10 + i}-Emil.jsonl")

        # Drill run: two selectable rollouts (distinct call-name shapes) and one
        # failed one, one result row each — the runner's contract.
        ep1 = write_drill(rundir, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(rundir, FIXTURE_EPOCH + 2, [HIT])
        ep3 = write_drill(rundir, FIXTURE_EPOCH + 3, [CRAFT, HIT])
        results = write_results(rundir, [
            result_row(ep1, 1, turns=3),
            result_row(ep2, 2, turns=5),
            result_row(ep3, 3, completion=False),
        ])

        argv = ["build_dataset.py", "--episodes-dir", epdir,
                "--scenarios-dir", empty["scenarios"], "--qa-dir", empty["qa"],
                "--conv-dir", empty["conv"], "--replays-dir", empty["replays"],
                "--out-dir", outdir, "--real-floor", "0"]
        old_argv = sys.argv
        try:
            sys.argv = argv
            with drill_env(DRILL_EPISODES="1", DRILL_RESULTS=results,
                           DRILL_MAX_FRAC="0.9"):
                rc = bd.main()
        finally:
            sys.argv = old_argv
        assert rc == 0

        with open(os.path.join(outdir, "MANIFEST.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        d = manifest["drills"]
        assert d["k_eff"] == 1.5 and d["max_per_stage"] == 50
        assert d["results_files"] == [results]
        (st,) = d["stages"]
        assert st["stage_id"] == STAGE_ID
        assert st["rollouts_seen"] == 3 and st["selected"] == 2
        assert st["dropped_by_reason"] == {
            "no_spec_key": 0, "no_completion": 1, "guard_tripped": 0,
            "over_par": 0,
            "no_setback": 0, "gate_excluded": 0, "no_engagement": 0,
            "dedup": 0, "per_stage_cap": 0, "frac_cap": 0}
        assert d["frac_cap"]["max_frac"] == 0.9
        assert d["frac_cap"]["trimmed_examples"] == 0
        assert "drills" in manifest["drops"]

        mix = manifest["mix"]
        n_drills = mix["train"].get("drills", 0) + mix["val"].get("drills", 0)
        assert n_drills == 2, f"both selected drill turns must be written ({mix})"

        metas = []
        for split in ("train.jsonl", "val.jsonl"):
            with open(os.path.join(outdir, split), encoding="utf-8") as fh:
                for line in fh:
                    metas.append(json.loads(json.loads(line)["meta"]))
        drill_metas = [m for m in metas if m["source"] == "drills"]
        assert len(drill_metas) == 2
        assert all(m["stage"] == STAGE_ID for m in drill_metas)
        assert sorted(m["drill_turns"] for m in drill_metas) == [3, 5]


def test_drills_always_land_in_train_never_val():
    # The val split measures held-out ORGANIC play; drills are selection-gated
    # and evaluated by bench + the next rollout batch. With a handful of drill
    # ids the id-hash split can strand most of a family in val. val_frac 0.99
    # shoves every organic id into val — the drills must still train.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as root:
        epdir = os.path.join(root, "episodes"); os.makedirs(epdir)
        rundir = os.path.join(root, "run"); os.makedirs(rundir)
        outdir = os.path.join(root, "out")
        empty = {n: os.path.join(root, n) for n in
                 ("scenarios", "qa", "conv", "replays")}
        for p in empty.values():
            os.makedirs(p)
        for i in range(3):
            write_episode(epdir, [
                session_row("controls-1"),
                {"kind": "turn", "ts": 0, "obs": _obs(f"live-{i}")},
                {"kind": "action", "ts": 0, "name": "craft",
                 "arguments": {"item": "OakPlanks", "count": 4 + i}},
                {"kind": "result", "ts": 0, "name": "craft",
                 "content": '{"ok":true}', "is_error": False},
            ], name=f"ep-{FIXTURE_EPOCH + 10 + i}-Emil.jsonl")
        ep1 = write_drill(rundir, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(rundir, FIXTURE_EPOCH + 2, [HIT])
        results = write_results(rundir, [
            result_row(ep1, 1, turns=3),
            result_row(ep2, 2, turns=5),
        ])
        argv = ["build_dataset.py", "--episodes-dir", epdir,
                "--scenarios-dir", empty["scenarios"], "--qa-dir", empty["qa"],
                "--conv-dir", empty["conv"], "--replays-dir", empty["replays"],
                "--out-dir", outdir, "--real-floor", "0",
                "--val-frac", "0.99"]
        old_argv = sys.argv
        try:
            sys.argv = argv
            with drill_env(DRILL_EPISODES="1", DRILL_RESULTS=results,
                           DRILL_MAX_FRAC="0.9"):
                rc = bd.main()
        finally:
            sys.argv = old_argv
        assert rc == 0
        with open(os.path.join(outdir, "MANIFEST.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        mix = manifest["mix"]
        assert mix["val"].get("drills", 0) == 0, mix
        assert mix["train"].get("drills", 0) == 2, mix
        assert mix["val"].get("episodes", 0) > 0, \
            f"val_frac 0.99 must actually shove organic play into val ({mix})"


def test_organic_near_dup_twin_of_a_drill_is_pinned_to_train():
    # key_map spans ALL examples but drills bypass the split — before the pin,
    # a drill trained unconditionally while its >=0.7-Jaccard organic near-twin
    # could land in val, so val scored held-out play on a paraphrase of a
    # training row. The twin here repeats the CRAFT drill's exact call with an
    # obs one inventory-salt apart (measured: they cluster); val_frac 0.99
    # would shove every organic id into val, twin included, without the pin.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as root:
        epdir = os.path.join(root, "episodes"); os.makedirs(epdir)
        rundir = os.path.join(root, "run"); os.makedirs(rundir)
        outdir = os.path.join(root, "out")
        empty = {n: os.path.join(root, n) for n in
                 ("scenarios", "qa", "conv", "replays")}
        for p in empty.values():
            os.makedirs(p)
        # the organic near-twin of the CRAFT drill
        twin = f"ep-{FIXTURE_EPOCH + 10}-Emil"
        write_episode(epdir, [
            session_row("controls-1"),
            {"kind": "turn", "ts": 0, "obs": _obs("live-0")},
            {"kind": "action", "ts": 0, "name": "craft",
             "arguments": {"item": "OakPlanks", "count": 4}},
            {"kind": "result", "ts": 0, "name": "craft",
             "content": '{"ok":true}', "is_error": False},
        ], name=f"{twin}.jsonl")
        # unrelated organic play — must still hold out (the pin is surgical)
        for i in (1, 2):
            write_episode(epdir, [
                session_row("controls-1"),
                {"kind": "turn", "ts": 0, "obs": _obs(f"live-{i}")},
                {"kind": "action", "ts": 0, "name": "craft",
                 "arguments": {"item": "OakPlanks", "count": 5 + i}},
                {"kind": "result", "ts": 0, "name": "craft",
                 "content": '{"ok":true}', "is_error": False},
            ], name=f"ep-{FIXTURE_EPOCH + 10 + i}-Emil.jsonl")
        ep1 = write_drill(rundir, FIXTURE_EPOCH + 1, [CRAFT])
        ep2 = write_drill(rundir, FIXTURE_EPOCH + 2, [HIT])
        results = write_results(rundir, [
            result_row(ep1, 1, turns=3),
            result_row(ep2, 2, turns=5),
        ])
        argv = ["build_dataset.py", "--episodes-dir", epdir,
                "--scenarios-dir", empty["scenarios"], "--qa-dir", empty["qa"],
                "--conv-dir", empty["conv"], "--replays-dir", empty["replays"],
                "--out-dir", outdir, "--real-floor", "0",
                "--val-frac", "0.99"]
        old_argv = sys.argv
        try:
            sys.argv = argv
            with drill_env(DRILL_EPISODES="1", DRILL_RESULTS=results,
                           DRILL_MAX_FRAC="0.9"):
                rc = bd.main()
        finally:
            sys.argv = old_argv
        assert rc == 0
        sides: dict = {}
        for split in ("train", "val"):
            with open(os.path.join(outdir, f"{split}.jsonl"),
                      encoding="utf-8") as fh:
                for line in fh:
                    meta = json.loads(json.loads(line)["meta"])
                    sides[meta["id"]] = split
        assert sides[twin] == "train", sides
        assert any(side == "val" for ex_id, side in sides.items()
                   if ex_id != twin), \
            f"unrelated organic ids must still hold out ({sides})"


def test_combat_rows_require_an_engine_engagement():
    """A combat-family completion without the engine's `engaging` ack is an
    incidental kill (e.g. the defensive-swing reflex killing the stage zombie
    while the brain looked elsewhere) and must not select; the same
    trajectory WITH the ack selects. Rows without `family` predate the
    field (pre-v3 runner) and skip the check."""
    bd.set_tool_surface("controls-1")
    engaging = '{"ok":true,"engaging":"Zombie","dist_m":11}'
    with tempfile.TemporaryDirectory() as d:
        silent = write_drill(d, FIXTURE_EPOCH + 11, [CRAFT])
        engaged = write_drill(d, FIXTURE_EPOCH + 12, [HIT], result=engaging)
        rows = [
            {**result_row(silent, 1), "family": "combat"},
            {**result_row(engaged, 2, turns=4), "family": "combat"},
        ]
        with drill_env(DRILL_EPISODES="1"):
            selected, meta = bd.select_drills(rows, _gate())
        assert [r["rollout"] for r in selected] == [2]
        (st,) = meta["stages"]
        assert st["dropped_by_reason"]["no_engagement"] == 1

        # No family field -> legacy row -> check skipped
        with drill_env(DRILL_EPISODES="1"):
            selected, _ = bd.select_drills([result_row(silent, 3)], _gate())
        assert [r["rollout"] for r in selected] == [3]


def test_combat_stage_may_opt_out_of_the_engagement_ack():
    """ENGAGE-SELECT: a retreat-shaped combat completion is
    equip+use — no engagement verb — so the stage declares
    selection.engage_ack_required: false and the runner stamps it into the
    rollout's milestones.json. With the stamp the unengaged completion
    selects; without the file (old runner, plain fixture) the default stays
    True and the reflex-kill hole stays closed."""
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        ep_dir = os.path.join(d, "rollout-001", "episodes")
        os.makedirs(ep_dir)
        retreat = write_drill(ep_dir, FIXTURE_EPOCH + 13, [CRAFT])
        with open(os.path.join(d, "rollout-001", "milestones.json"),
                  "w", encoding="utf-8") as fh:
            json.dump({"milestones": [], "engage_ack_required": False}, fh)
        rows = [{**result_row(retreat, 1), "family": "combat"}]
        with drill_env(DRILL_EPISODES="1"):
            selected, meta = bd.select_drills(rows, _gate())
        assert [r["rollout"] for r in selected] == [1]
        (st,) = meta["stages"]
        assert st["dropped_by_reason"]["no_engagement"] == 0


# --------------------------------------------------------------------------------------
# K_rec recovery admission + variant-aware ranking
# --------------------------------------------------------------------------------------
def _obs_health(salt, health) -> str:
    obs = json.loads(FIXTURE_OBS)
    obs["you"]["inventory"] = [f"OakLog x{salt}"]
    obs["you"]["health"] = health
    return json.dumps(obs, sort_keys=True, separators=(",", ":"))


def write_drill_with_health(dir_path: str, epoch: int, healths,
                            result='{"ok":true}') -> str:
    """One craft-turn per health value — a falling sequence is the `damage`
    setback marker, read off the observations like the selector does."""
    rows = [session_row("controls-1", sandboxed=True, mc_port=25566,
                        stage=_stage_stamp(epoch % 100))]
    for i, h in enumerate(healths):
        rows += [
            {"kind": "turn", "ts": i, "obs": _obs_health(f"{epoch % 997}-{i}", h)},
            {"kind": "action", "ts": i, "name": "craft",
             "arguments": {"item": "OakPlanks", "count": 4}},
            {"kind": "result", "ts": i, "name": "craft", "content": result,
             "is_error": False},
        ]
    return write_episode(dir_path, rows, name=f"ep-{epoch}-Emil.jsonl")


def test_recovery_needs_a_setback_and_the_k_rec_budget():
    # par 4, K_eff 1.5 -> efficient <= 6; K_rec 2.0 -> recovery <= 8.
    with tempfile.TemporaryDirectory() as d, drill_env():
        eff = write_drill(d, 1784800101, [CRAFT])                        # turns 5
        rec = write_drill(d, 1784800102, [CRAFT, CRAFT2],                # turns 8
                          result='{"ok":false,"cause":"unreachable"}')   # setback
        slow = write_drill(d, 1784800103, [HIT])                         # turns 8, clean
        rows = [
            result_row(eff, 1, turns=5),
            result_row(rec, 2, turns=8),
            result_row(slow, 3, turns=8),
            result_row(write_drill(d, 1784800104, [CRAFT]), 4, turns=9),  # over K_rec
        ]
        selected, meta = bd.select_drills(rows, _gate())
        assert sorted(r["rollout"] for r in selected) == [1, 2]
        stats = meta["stages"][0]
        assert stats["dropped_by_reason"]["no_setback"] == 1, \
            "slow-but-clean must drop as no_setback, not ride the recovery class"
        assert stats["dropped_by_reason"]["over_par"] == 1
        sel = meta["selected_as"]
        assert sel[os.path.abspath(eff)]["class"] == "efficient"
        assert sel[os.path.abspath(rec)]["class"] == "recovery"
        assert "failed_call" in sel[os.path.abspath(rec)]["setbacks"]
        assert stats["selected_by_class"] == {"efficient": 1, "recovery": 1}


def test_a_health_drop_is_a_damage_setback():
    with tempfile.TemporaryDirectory() as d, drill_env():
        hurt = write_drill_with_health(d, 1784800111, [20, 14])  # damage mid-run
        rows = [result_row(hurt, 1, turns=8)]                    # past K_eff
        selected, meta = bd.select_drills(rows, _gate())
        assert [r["rollout"] for r in selected] == [1]
        info = meta["selected_as"][os.path.abspath(hurt)]
        assert info["class"] == "recovery" and "damage" in info["setbacks"]
        # ...and with the damage marker disabled, the same trajectory is
        # just slow: the marker list is an explicit dial, not a heuristic.
        with drill_env(DRILL_SETBACK_MARKERS="failed_call"):
            selected2, meta2 = bd.select_drills(rows, _gate())
        assert selected2 == []
        assert meta2["stages"][0]["dropped_by_reason"]["no_setback"] == 1


def test_per_stage_cap_round_robins_across_variants():
    # Two kits; raw-turns ranking would keep both easy-kit runs. The cap must
    # take the best of EACH variant first (P6: k distinct solutions).
    with tempfile.TemporaryDirectory() as d, drill_env():
        rows = []
        for rollout, (vidx, turns, calls) in enumerate([
                (0, 1, [CRAFT]), (0, 2, [HIT, CRAFT]),
                (1, 3, [HIT]), (1, 4, [CRAFT, HIT])], start=1):
            ep = write_drill(d, 1784800120 + rollout, calls)
            row = result_row(ep, rollout, turns=turns)
            row["variant"] = {"idx": vidx, "inventory": [], "scaffold": []}
            rows.append(row)
        selected, meta = bd.select_drills(rows, _gate(), max_per_stage=2)
        assert sorted(r["rollout"] for r in selected) == [1, 3], \
            "cap must keep the best of each variant, not the two easiest-kit runs"
        stats = meta["stages"][0]
        assert stats["dropped_by_reason"]["per_stage_cap"] == 2
        assert stats["selected_by_variant"] == {"v0": 1, "v1": 1}


def test_dedup_is_scoped_to_the_variant():
    # The same call-name sequence under two kits is two solutions; under one
    # kit it is one solution twice.
    with tempfile.TemporaryDirectory() as d, drill_env():
        rows = []
        for rollout, vidx in [(1, 0), (2, 0), (3, 1)]:
            ep = write_drill(d, 1784800130 + rollout, [CRAFT])
            row = result_row(ep, rollout, turns=2)
            row["variant"] = {"idx": vidx, "inventory": [], "scaffold": []}
            rows.append(row)
        selected, meta = bd.select_drills(rows, _gate())
        assert sorted(r["rollout"] for r in selected) == [1, 3]
        assert meta["stages"][0]["dropped_by_reason"]["dedup"] == 1


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
