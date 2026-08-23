#!/usr/bin/env python3
"""`--dry-scaffold`'s contract, pinned without a server.

The mode itself can only be proven against a live Paper 26.2 sandbox, and it
is — one JSON report per stage, checked into `results/dry-*/`. What this file
pins is the statements that can drift *silently* between sweeps:

  1. `taxonomy.json` claims the mode exists. run_stages.sh must actually
     implement every flag it claims, and the report schema string must be the
     one the script writes — otherwise W4 aggregates on a version that moved.
  2. **Every milestone and guard type the runner accepts has a `dry_units`
     case.** This is the one that matters as §2's probes land: an author adding
     `block_at` to the runner without adding it here gets a report saying
     `"unit": "unknown"` on the very probe the sweep exists to read, and a
     sweep whose units are unknown is a sweep nobody can act on.
  3. The two properties that make the sweep runnable in CI at all: the LLM
     preflight is skipped in dry mode, and the go file is touched in exactly
     one place — the real rollout. A dry sweep that released the brain would
     start making requests, and the "no GPU needed" claim would be false.
  4. **The four holes a fixture drives a stage through.** Each
     of those fixtures is a stage that reached `verdict: pass` / exit 0 while
     handing Emil the answer, and each fix below is pinned by a test that runs
     the shipped code rather than grepping for it:
       - `near` never asked its world question, so a companion inside the
         radius at t0 swept clean (`fx8_near_at_join`);
       - `dawn` never asked its world question, so a clock 100 ticks short of
         sunrise swept clean (`fx11_dawn_at_23900`);
       - the sweep probed kit variant 0 only and still said `pass`
         (`fx9_variant_hides_it`);
       - a load-time t0 finding was filed as `scaffold-aborted`, the slug that
         means "this world would not build" (`fx7_dimension_is_start`).
     A test here that only asserts a rule *exists* is worth little — the rule
     can be present and wrong — so the verdict logic and the `dawn` arithmetic
     are EXTRACTED FROM THE SCRIPT AND EXECUTED against fixture inputs.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone, skip  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO / "train" / "stages" / "run_stages.sh"
TAXONOMY = REPO / "train" / "stages" / "taxonomy.json"
REGISTRY = REPO / "train" / "stages" / "stages.json"

SOURCE = RUNNER.read_text(encoding="utf-8")
TAX = json.loads(TAXONOMY.read_text(encoding="utf-8"))
MODE = TAX["runner_modes"]["entries"]["dry_scaffold"]


def _case_labels(source: str, header: str) -> set[str]:
    """The labels of the `case` block that starts at `header`.

    Stops at the block's own `esac`, and reads only lines shaped like a case
    arm (`label)` or `a|b)`), so comments and bodies cannot contribute.
    """
    start = source.index(header)
    end = source.index("esac", start)
    labels: set[str] = set()
    for line in source[start + len(header):end].splitlines():
        match = re.match(r"\s{2,}([A-Za-z_|:]+)\)", line)
        if match:
            labels.update(part for part in match.group(1).split("|") if part)
    return labels


def runner_milestone_types() -> set[str]:
    return _case_labels(SOURCE, 'case "$m_type" in') - {"*"}


def runner_guard_types() -> set[str]:
    return _case_labels(SOURCE, 'case "$g_type" in') - {"*"}


def dry_unit_types() -> set[str]:
    body = SOURCE[SOURCE.index("dry_units() {"):]
    return _case_labels(body, 'case "$1" in') - {"*"}


def dry_units(kind: str) -> tuple[str, str, str]:
    """`dry_units <type>` as the script itself answers it: (target, value, probe)."""
    body = SOURCE[SOURCE.index("dry_units() {"):]
    body = body[:body.index("\n}\n") + 3]
    out = _bash(body + f'\ndry_units {kind}\n')
    target, value, probe = out.split()
    return target, value, probe


def _bash(script: str, **kwargs) -> str:
    """Run a bash snippet and return its stdout, asserting it exited 0."""
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          timeout=60, **kwargs)
    assert proc.returncode == 0, (
        f"bash snippet exited {proc.returncode}\n--- stdout\n{proc.stdout}"
        f"\n--- stderr\n{proc.stderr}")
    return proc.stdout.strip()


def _lift(block: str) -> str:
    """Make a function-body excerpt runnable at top level.

    Only `local` is in the way: a bare `local a b c` declaration is dropped and
    `local x=…` becomes `x=…`. Nothing else about the excerpt is touched — the
    point of these tests is to run the code that ships, not a paraphrase of it.
    """
    block = re.sub(r"(?m)^\s*local [a-z_ ]+$\n", "", block)
    return re.sub(r"(?m)^(\s*)local ", r"\1", block)


def _excerpt(start: str, after: str, end: str) -> str:
    """The script text from `start` to the first `end` following `after`."""
    i = SOURCE.index(start)
    j = SOURCE.index(end, SOURCE.index(after, i)) + len(end)
    return SOURCE[i:j]


def _fn(name: str) -> str:
    """The script's own definition of `name()`, verbatim, closer included."""
    start = SOURCE.index(f"\n{name}() {{") + 1
    return SOURCE[start:SOURCE.index("\n}\n", start) + 3]


def _const(name: str) -> str:
    """A top-level `NAME=value` assignment, as the script writes it."""
    return re.search(rf"(?m)^{name}=(.*)$", SOURCE).group(1)


def verdict_of(variants: list, n_var: int) -> tuple[str, list]:
    """Run run_dry_scaffold's OWN verdict block over a fixture variant list."""
    block = _lift(_excerpt("  local reasons verdict swept\n", "verdict=pass", "\n  fi\n"))
    script = (
        "set -euo pipefail\n"
        f"DRY_VARIANTS={json.dumps(json.dumps(variants))}\n"
        f"N_VAR={n_var}\n"
        f"{block}\n"
        'printf "%s\\n%s\\n" "$verdict" "$reasons"\n')
    verdict, reasons = _bash(script).split("\n", 1)
    return verdict, json.loads(reasons)


def dark_ticks_left(day_tick: int, target_days: int) -> int:
    """Run the script's own `dawn_dark_left`."""
    block = _excerpt("dawn_dark_left() {", "dawn_dark_left() {", "\n}\n")
    return int(_bash(f"{block}\ndawn_dark_left {day_tick} {target_days}\n"))


def dawn_floor() -> int:
    return int(re.search(r"^DAWN_DARK_FLOOR=(\d+)$", SOURCE, re.MULTILINE).group(1))


def _milestone(**kw) -> dict:
    base = {"id": "m", "type": "near", "completion": True,
            "true_at_t0": False, "free_at_t0": False}
    base.update(kw)
    return base


def _variant(idx: int = 0, milestones=None, guards=None) -> dict:
    return {"idx": idx, "milestones": milestones or [_milestone()],
            "guards": guards or []}


def test_taxonomy_flags_are_all_implemented():
    for flag in MODE["flags"]:
        assert f"{flag})" in SOURCE, (
            f"taxonomy.json says --dry-scaffold takes {flag}, but "
            f"run_stages.sh's argument parser has no arm for it")


def test_taxonomy_report_schema_matches_the_script():
    written = re.search(r'--arg schema "([^"]+)"', SOURCE)
    assert written, "could not find the dry report's schema string in run_stages.sh"
    assert written.group(1) == MODE["report_schema"], (
        f"taxonomy says the report schema is {MODE['report_schema']!r} but "
        f"run_stages.sh writes {written.group(1)!r}")


def test_the_mode_is_present_and_llm_free():
    assert MODE["present"] is True
    assert MODE["needs_llm"] is False, (
        "the whole value of the sweep is that it runs without a GPU")


def test_every_runner_probe_type_has_a_dry_unit():
    known = runner_milestone_types() | runner_guard_types()
    assert known, "could not parse the runner's milestone/guard type lists"
    missing = sorted(known - dry_unit_types())
    assert not missing, (
        f"run_stages.sh accepts probe type(s) {missing} that dry_units() does "
        "not know — a --dry-scaffold report would call their numbers "
        '"unknown". Add a case to dry_units() naming the target unit, the '
        "value unit, and whether the probe reads the world or loop state.")


def test_dry_units_invents_no_types():
    known = runner_milestone_types() | runner_guard_types()
    extra = sorted(dry_unit_types() - known)
    assert not extra, (
        f"dry_units() names probe type(s) {extra} the runner does not accept")


def test_the_llm_preflight_is_skipped_in_dry_mode():
    call = SOURCE.index('curl -sf --max-time 10 "$LLM_BASE_URL/models"')
    guard = SOURCE.rindex('if [ "$DRY_SCAFFOLD" = "0" ]; then', 0, call)
    between = SOURCE[guard:call]
    assert "\nfi\n" not in between, (
        "the LLM preflight curl is no longer inside the "
        '`if [ "$DRY_SCAFFOLD" = "0" ]` guard — a dry sweep would demand a '
        "model server it never calls")


def test_the_go_file_is_touched_only_on_the_real_path():
    touches = SOURCE.count('touch "$GO_FILE"')
    assert touches == 1, (
        f"the go signal is touched in {touches} places; it must exist exactly "
        "once, on the rollout path. --dry-scaffold's no-LLM guarantee is that "
        "the brain is never released")
    at = SOURCE.index('touch "$GO_FILE"')
    # The nearest function header above it must be run_rollout's: bash has no
    # scoping to lean on here, so "which function is this line in" is answered
    # by position, the same way the results-contract test reads the jq template.
    headers = [(m.start(), m.group(1))
               for m in re.finditer(r"^([a-z_]+)\(\) \{", SOURCE, re.MULTILINE)
               if m.start() < at]
    assert headers and headers[-1][1] == "run_rollout", (
        f"the go signal is touched inside {headers[-1][1] if headers else '<top level>'}(), "
        "not run_rollout() — only the real rollout may release the brain")


# ---- hole 1: `near` is the predicate the sweep refused to ask -----------------

def test_near_reads_the_world_at_t0():
    """`near`'s arm must ask near_probe, not assume the counter answers."""
    arm = _excerpt("      near)\n", "      near)\n", "\n      entity_in_box)")
    assert "near_probe" in arm, (
        "the dry-scaffold `near` arm does not call near_probe(). `near` is the "
        "predicate the SHIPPED follow_leader completes on, the runner places "
        "the companion 10-12 blocks out, and any radius >= 10 is therefore "
        "satisfiable from the join point by standing still. One rcon answers "
        "it; a consecutive-poll counter never will.")
    assert "mtrue=true" in arm, (
        "the `near` arm reads the world but never sets true_at_t0 from it — "
        "the reading has to reach the report's verdict, not just its prose")


def test_near_and_dawn_declare_that_they_read_the_world():
    for kind in ("near", "dawn"):
        _, _, probe = dry_units(kind)
        assert "world" in probe, (
            f"dry_units({kind}) says probe={probe!r}. Both types now ask a "
            "world question at t0, and a reader who learned "
            '"probe:loop_state can never fail the sweep" has to see that '
            "change in the field itself")
        assert probe != "world", (
            f"dry_units({kind}) says probe={probe!r}, but `value` really is a "
            "loop counter that is 0 by construction — claiming it is a world "
            "read would be the opposite lie")


def test_near_in_radius_at_t0_fails_a_completion():
    near = _milestone(type="near", true_at_t0=True, radius=12, t0_in_radius=True)
    verdict, reasons = verdict_of([_variant(milestones=[near])], 1)
    assert verdict == "fail", (
        "a body already inside the companion radius at t0 is the registry's "
        "own cautionary tale (a following drill completed by standing still); "
        f"the sweep answered {verdict!r}")
    assert reasons == ["completion-true-at-t0:m@v0"], reasons


# ---- hole 2: `dawn` is the same shape ----------------------------------------

def test_dawn_reads_both_the_clock_and_the_knob():
    arm = _excerpt("      dawn)\n", "      dawn)\n", "\n      near)")
    assert "day_tick" in arm, (
        "the dry-scaffold `dawn` arm never reads the world clock — "
        "`world.time` set just short of sunrise then completes 'survive the "
        "night' on a motionless body and the sweep reports pass")
    assert "dawn_dark_left" in arm and "$W_TIME" in arm, (
        "the `dawn` arm must ask the question of BOTH sources: the live clock "
        "(what the body faces at go) and world.time (what the author wrote). "
        "A stage that only clears the floor because a slow cargo build ticked "
        "the clock past its own sunrise is a drill whose difficulty depends "
        "on build time")


def test_dawn_dark_arithmetic():
    """The measured cases, including the red-team fixture and its opposites."""
    cases = {
        (23900, 1): 0,       # fx11_dawn_at_23900 — the night is already over
        (23000, 1): 0,       # sunrise has begun
        (22500, 1): 500,     # a sliver of dark, under the floor
        (13000, 1): 10000,   # `time set night` — the whole dark window
        (13500, 1): 9500,    # respawn_recovery
        (11200, 1): 10000,   # shelter_nightfall
        (9400, 1): 10000,    # build_hut_t1 — afternoon, whole night ahead
        (0, 1): 10000,       # dawn just broke; a full day AND night to sit
        (23900, 2): 10000,   # one free wrap, then a real night — honest
    }
    for (tick, days), want in cases.items():
        got = dark_ticks_left(tick, days)
        assert got == want, (
            f"dawn_dark_left({tick}, {days}) = {got}, expected {want} "
            "(dark window is ticks 13000..23000 of each day)")


def test_dawn_with_no_night_left_fails_a_completion():
    dawn = _milestone(type="dawn", free_at_t0=True, t0_day_tick=23900,
                      dark_ticks_left=0, registry_time=23900)
    verdict, reasons = verdict_of([_variant(milestones=[dawn])], 1)
    assert verdict == "fail", (
        f"a dawn completion with no dark in front of it swept {verdict!r} — "
        "it completes on the second or third poll of a motionless body")
    assert reasons == ["completion-free-at-t0:m@v0"], reasons


def test_free_at_t0_is_not_reported_as_true_at_t0():
    """The two are different statements and the report must not conflate them."""
    dawn = _milestone(type="dawn", free_at_t0=True)
    _, reasons = verdict_of([_variant(milestones=[dawn])], 1)
    assert reasons == ["completion-free-at-t0:m@v0"], (
        "a dawn milestone is NOT true at t0 — no wrap has happened. What is "
        f"true is that the world reaches it unaided. Got {reasons}")
    telemetry = _milestone(type="dawn", completion=False, free_at_t0=True)
    verdict, reasons = verdict_of([_variant(milestones=[telemetry])], 1)
    assert (verdict, reasons) == ("warn", ["milestone-free-at-t0:m@v0"]), (
        f"a NON-completion free-at-t0 milestone is a warn, got {verdict} {reasons}")


def test_the_four_shipped_dawn_stages_are_honest():
    """Calibration, kept honest: the rule must not fire on the registry.

    This is the test that would have caught the rule being wrong. If it goes
    red because a NEW dawn stage was authored short of the floor, that is the
    gate working — the registry is what changes, not the floor.
    """
    stages = json.loads(REGISTRY.read_text(encoding="utf-8"))["stages"]
    floor = dawn_floor()
    seen = 0
    for stage in stages:
        for ms in stage.get("milestones", []):
            if ms.get("type") != "dawn":
                continue
            seen += 1
            time = stage["world"].get("time")
            assert isinstance(time, int), (
                f"{stage['id']}: a dawn milestone with no world.time knob")
            dark = dark_ticks_left(time, ms.get("target", 1))
            assert dark >= floor, (
                f"{stage['id']}/{ms['id']}: world.time {time} leaves {dark} "
                f"dark ticks before the dawn it waits for (floor {floor}) — "
                "the drill says 'survive the night' and there is no night")
    assert seen >= 4, (
        f"expected the four shipping dawn milestones, found {seen} — if dawn "
        "stages were removed, re-read this test rather than deleting it")


# ---- hole 3: variant-0-only was a gate that reported pass ---------------------

def test_every_variant_is_swept_by_default():
    assert re.search(r"^DRY_ALL_VARIANTS=1$", SOURCE, re.MULTILINE), (
        "--dry-scaffold no longer defaults to every kit variant. 19 of 43 "
        "stages carry variants and a variant is a different world: a "
        "completion satisfied at t0 in variant 1 was never built and never "
        "read, and the report still said pass / exit 0")
    assert "--variant-0-only)" in SOURCE, (
        "the opt-out flag is gone; a fast local loop needs one")
    assert re.search(r'\$DRY_VARIANT_ARG"?\s*=\s*"one".*DRY_ALL_VARIANTS=0',
                     SOURCE, re.DOTALL | re.MULTILINE), (
        "nothing clears DRY_ALL_VARIANTS, so --variant-0-only does nothing")


def test_a_partial_sweep_cannot_report_pass():
    verdict, reasons = verdict_of([_variant()], 2)
    assert verdict != "pass", (
        "a sweep that built 1 of 2 variant worlds reported `pass`. The "
        "disclosure used to live in an `all_variants` field; CI and the W4 "
        "loop key on the verdict and the exit code")
    assert reasons == ["variants-not-swept:1/2"], reasons


def test_a_full_clean_sweep_still_passes():
    """The other half of not-over-rejecting: a clean stage must still be clean."""
    verdict, reasons = verdict_of([_variant(0), _variant(1)], 2)
    assert (verdict, reasons) == ("pass", []), (
        f"a clean two-variant sweep reported {verdict} {reasons}")


def test_a_legacy_report_without_free_at_t0_still_passes():
    """`free_at_t0` is additive: an older variant.json must not turn into a fail."""
    old = {"id": "m", "type": "stat", "completion": True, "true_at_t0": False}
    verdict, reasons = verdict_of([{"idx": 0, "milestones": [old], "guards": []}], 1)
    assert (verdict, reasons) == ("pass", []), (verdict, reasons)


# ---- holes 4 + 5: the load-time findings --------------------------------------
# These run the REAL runner against a throwaway registry, with a `docker` stub
# first on PATH so that a regression cannot start a Minecraft server from a unit
# test: every load-time check below happens before the first docker call, so the
# stub is never reached on the paths under test, and on the paths that ARE
# reached it fails closed.

LOAD_TIME_WORLD = {"seed": ["emil-stage-contract"], "difficulty": "peaceful",
                   "time": 1000, "weather": "clear", "site": "flat_open"}


# A completion no untouched world satisfies, for fixtures whose subject is the
# LOAD-TIME check rather than the milestone.
_NEVER_TRUE = {"id": "never", "desc": "never true on an untouched world",
               "type": "stat",
               "criteria": ["minecraft.mined:minecraft.diamond_ore"],
               "target": 7, "completion": True}


def _load_time_stage(stage_id: str, milestone: dict, world: dict | None = None,
                     actors: list | None = None) -> dict:
    return {
        "id": stage_id, "family": "portal", "title": "contract fixture",
        "comment": "LAZIEST POLICY: nothing. Never played; load-time only.",
        "tags": ["overworld"], "capability": "contract fixture",
        "ladder": {"id": "ct", "rung": 0, "below": None},
        "requires": {"tools": [], "runner": [], "blocked_by": []},
        "enabled": False, "world": dict(world or LOAD_TIME_WORLD),
        "kit": {"inventory": [], "variants": []}, "actors": actors or [],
        "budgets": {"timeout_s": 300, "max_turns": 5,
                    "par_turns": None, "calibrated_from": None},
        "milestones": [milestone], "guards": []}


def _run_load_time(stage: dict) -> dict:
    if not shutil.which("jq"):
        skip("jq is not on PATH; the runner needs it before any check runs")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        stub = tmp / "bin"
        stub.mkdir()
        (stub / "docker").write_text(
            '#!/bin/sh\necho "docker stub (unit test): refusing" >&2\nexit 1\n')
        (stub / "docker").chmod(0o755)
        reg = tmp / "registry.json"
        reg.write_text(json.dumps(
            {"registry_version": 0, "criteria_sets": {}, "stages": [stage]}))
        dry = tmp / "dry"
        env = dict(os.environ)
        env["PATH"] = f"{stub}{os.pathsep}{env['PATH']}"
        env["STAGE_REGISTRY"] = str(reg)
        proc = subprocess.run(
            ["bash", str(RUNNER), "--stage", stage["id"], "--dry-scaffold",
             "--sides", "e", "--dry-dir", str(dry)],
            capture_output=True, text=True, timeout=180, env=env, cwd=str(REPO))
        # The side lock is taken BEFORE the dry report is opened, so a busy
        # side leaves no report to read — detect it on stderr and skip rather
        # than report a hole that is really a second run on this box.
        if "owned by another run" in proc.stderr:
            skip("stage side e is locked by another run on this box")
        report_path = dry / f"{stage['id']}.json"
        assert report_path.exists(), (
            "a --dry-scaffold abort left NO report — W4 cannot tell that apart "
            f"from a stage that was never attempted\n{proc.stdout}\n{proc.stderr}")
        report = json.loads(report_path.read_text())
        report["_rc"] = proc.returncode
        return report


def test_a_load_time_t0_finding_is_not_filed_as_a_build_failure():
    """dimension_is: the one predicate with a load-time t0 check (hole 4)."""
    report = _run_load_time(_load_time_stage("ct_dimension_is_start", {
        "id": "arrived", "desc": "standing in the overworld",
        "type": "dimension_is", "dimension": "overworld",
        "target": 1, "completion": True}))
    assert report["verdict"] == "fail" and report["_rc"] != 0, report
    assert report["reasons"] == ["completion-true-at-t0:arrived@load"], (
        "a completion that is already true on the untouched world was filed "
        f"as {report['reasons']} — README tells W4 to aggregate on these "
        "slugs, and 'scaffold-aborted' means 'this world would not build', "
        "which is a different finding with a different fix")


def test_entity_in_box_need_zero_is_refused_by_the_runner_too():
    """Hole 5: the linter can be bypassed with STAGE_REGISTRY; this cannot."""
    report = _run_load_time(_load_time_stage("ct_need_zero", {
        "id": "penned", "desc": "cows in the pen", "type": "entity_in_box",
        "box": [0, 0, 0, 4, 3, 4], "entity": "cow", "need": 0,
        "target": 3, "completion": True}))
    assert report["verdict"] == "fail" and report["_rc"] != 0, report
    assert report["reasons"] == ["completion-true-at-t0:penned@load"], (
        "entity_in_box with need 0 tests `count >= 0`, which holds on every "
        "poll of an EMPTY box, so the milestone completes on the empty "
        f"trajectory. Got {report['reasons']}")


def test_an_ordinary_load_time_abort_is_still_scaffold_aborted():
    """The control: only a classified finding gets to keep its own slug."""
    report = _run_load_time(_load_time_stage("ct_malformed_box", {
        "id": "spot", "desc": "a box with four numbers in it",
        "type": "in_box", "box": [0, 0, 0, 4], "target": 1, "completion": True}))
    assert report["verdict"] == "fail" and report["_rc"] != 0, report
    assert report["reasons"] == ["scaffold-aborted"], (
        "a malformed spec is a stage that would not build and must keep the "
        f"generic slug; got {report['reasons']}")


# ---- hole 6: the docs were a SUBSET of the code and that was called agreement -
# test_taxonomy_flags_are_all_implemented above checks listed -> implemented and
# never the mirror, which is exactly how `--variant-0-only` can sit
# undocumented while this file is under test and green.

def cli_flags() -> set[str]:
    """Every `--flag)` arm in run_stages.sh's own argument parser."""
    start = SOURCE.index("while [ $# -gt 0 ]; do")
    end = SOURCE.index("esac\ndone", start)
    flags: set[str] = set()
    for line in SOURCE[start:end].splitlines():
        match = re.match(r"\s*(-[-A-Za-z0-9|]+)\)", line)
        if match:
            flags.update(part for part in match.group(1).split("|") if part)
    return flags


def test_every_implemented_flag_is_in_the_taxonomy():
    """The mirror: implemented -> listed. A one-directional test is doc rot."""
    documented = {f for mode in TAX["runner_modes"]["entries"].values()
                  for f in mode["flags"]}
    # `-h`/`--help` prints this file's own header and belongs to no mode; it is
    # named here so the allowance is a decision rather than a silent gap.
    parsed = cli_flags() - {"-h", "--help"}
    assert parsed, "could not parse run_stages.sh's argument parser"
    undocumented = sorted(parsed - documented)
    assert not undocumented, (
        f"run_stages.sh implements flag(s) {undocumented} that no mode in "
        "taxonomy.json lists. This is the direction "
        "test_taxonomy_flags_are_all_implemented cannot see, and it is how "
        "--variant-0-only stayed undocumented while this file was green: a "
        "check that only asks listed->implemented makes the docs a SUBSET of "
        "the code and calls that agreement")


def test_help_prints_the_whole_header():
    """`--help` IS the runner's documentation; it must not end mid-sentence.

    A magic line number in a file whose header is the docs is a guarantee of
    drift.
    """
    out = _bash(f"bash {RUNNER} --help")
    header = []
    for line in SOURCE.splitlines()[1:]:
        if not line.startswith("#"):
            break
        header.append(line)
    assert len(out.splitlines()) == len(header), (
        f"--help printed {len(out.splitlines())} lines of a "
        f"{len(header)}-line header")
    assert out.rstrip().endswith("--dry-dir train/stages/results/dry-sweep"), (
        f"--help stops before the last usage example:\n…{out[-200:]}")


def test_the_two_flag_directions_are_both_tested():
    """Guard the guard: the pair must stay a pair."""
    here = pathlib.Path(__file__).read_text(encoding="utf-8")
    for name in ("test_taxonomy_flags_are_all_implemented",
                 "test_every_implemented_flag_is_in_the_taxonomy"):
        assert f"def {name}(" in here, (
            f"{name} is gone. Flag documentation needs BOTH directions; "
            "deleting either one restores the drift this pair exists to stop")


# ---- hole 7: the report payload grew twice without the schema string moving ---

def _jq_keys(anchor: str) -> set[str]:
    """The object keys of the jq template literal containing `anchor`."""
    i = SOURCE.index(anchor)
    body = SOURCE[SOURCE.rindex("'", 0, i):SOURCE.index("'", i)]
    return set(re.findall(r"([A-Za-z_][A-Za-z_0-9]*):", body))


REPORT_SCHEMA_2 = {
    "report": {"schema", "stage_id", "family", "registry_version", "spec_hash",
               "enabled", "site", "verdict", "reasons", "variants", "wall_s",
               "runner_rev", "at"},
    "extra": {"all_variants", "variants_in_registry", "dimension",
              "llm_contacted"},
    "variant": {"idx", "seed", "build_ok", "inventory", "scaffold_cmds", "join",
                "actors", "actors_summoned_after_probes", "companion",
                "milestones", "guards"},
    "milestone": {"id", "type", "desc", "completion", "target", "target_unit",
                  "value", "value_unit", "need", "probe", "true_at_t0",
                  "free_at_t0"},
    "guard": {"id", "type", "max", "min", "value", "value_unit", "probe",
              "over_max_at_t0", "min_checked"},
}


def test_the_report_payload_is_frozen_to_the_schema_it_declares():
    """The structural fix for §10.8: the payload cannot grow in silence.

    `dry_scaffold/1` named two different shapes because `free_at_t0` and the
    extra block were added and the version string was not. Freezing the key
    sets means the next growth turns THIS test red, and the only two ways to
    green it are to undo the growth or to bump the schema — which is the
    decision that was skipped twice.
    """
    got = {
        "report": _jq_keys("{schema: $schema,"),
        "extra": _jq_keys("{all_variants: $all,"),
        "variant": _jq_keys("{idx: $idx, seed: $seed, build_ok"),
        "milestone": _jq_keys("true_at_t0: $true_at_t0"),
        "guard": _jq_keys("min_checked: false"),
    }
    for block, want in REPORT_SCHEMA_2.items():
        assert got[block] == want, (
            f"the {block} block of the --dry-scaffold report now writes "
            f"{sorted(got[block])}, not {sorted(want)}. A payload change is a "
            "SCHEMA change: bump `--arg schema` in run_stages.sh and "
            "taxonomy.json's report_schema together, then update this set. "
            "Adding the field and leaving the version alone is what made "
            "`dry_scaffold/1` name two shapes")


def test_the_schema_string_is_version_2():
    written = re.search(r'--arg schema "([^"]+)"', SOURCE).group(1)
    assert written == "dry_scaffold/2", (
        f"the report schema is {written!r}. It was bumped from "
        "`dry_scaffold/1` when the payload it names was frozen above; moving "
        "it again means the payload moved, and the frozen set has to move with "
        "it")


# ---- the rcon-silence defect: `execute at <sel>` swallows runtime outcomes ----
# MEASURED on mc-stage-e (Paper 26.2, send_command_feedback=false).
# Every reply below is a verbatim transcript line, and the tests run the
# runner's OWN scaffold_silence_verdict against them with `rcon` scripted.

MEASURED = {
    "fill_noop": "No blocks were filled",
    "fill_ok": "Successfully filled 4 block(s)",
    "setblock_noop": "Could not set the block",
    "setblock_ok": "Changed the block at 0, 80, 0",
    "not_loaded": "That position is not loaded",
    "anchor_ok": "Test passed. Count: 1",
    "anchor_dead": "Test failed",
    "pos": "Emil has the following entity data: [10.5d, 68.0d, -3.5d]",
    "rot": "Emil has the following entity data: [90.0f, 0.0f]",
}


def _rcon_stub(replies: dict[str, str]) -> str:
    """A bash `rcon` that replays measured replies and answers silence for the
    rest — silence being the condition every one of these tests is about."""
    arms = "".join(f"    {shlex.quote(cmd)}) printf '%s' {shlex.quote(reply)} ;;\n"
                   for cmd, reply in replies.items())
    return 'rcon() {\n  case "$2" in\n' + arms + '    *) : ;;\n  esac\n}\n'


def silence_verdict(cmd: str, want: str, replies: dict[str, str],
                    dimension: str = "overworld") -> tuple[int, str]:
    """Run the SHIPPED scaffold_silence_verdict with a scripted rcon."""
    script = (
        "set -uo pipefail\n"
        f"W_DIMENSION={dimension}\n"
        'die() { echo "DIE $*"; exit 1; }\n'
        'log() { echo "LOG $*"; }\n'
        + _rcon_stub(replies)
        + _fn("floor_i") + _fn("scaffold_is_idempotent") + _fn("entity_pos_i")
        + _fn("entity_rot")
        + f"SCAFFOLD_NOOP_RE={_const('SCAFFOLD_NOOP_RE')}\n"
        + _fn("scaffold_silence_verdict")
        + f"scaffold_silence_verdict ctr {shlex.quote(cmd)} {shlex.quote(want)} WHAT\n"
        'echo "RC=$?"\n')
    proc = subprocess.run(["bash", "-c", script], capture_output=True,
                          text=True, timeout=60)
    return proc.returncode, proc.stdout + proc.stderr


ANCHOR_ALIVE = {
    "execute if entity Emil": MEASURED["anchor_ok"],
    "data get entity Emil Pos": MEASURED["pos"],
    "data get entity Emil Rotation": MEASURED["rot"],
}
UNFORKED_FILL = ("execute in minecraft:overworld positioned 10 68 -4 "
                 "rotated 90.0 0.0 run fill ~2 ~ ~0 ~3 ~1 ~0 minecraft:air")
FORKED_FILL = "execute at Emil run fill ~2 ~ ~0 ~3 ~1 ~0 minecraft:air"


def test_a_fill_that_legitimately_changed_nothing_is_not_an_abort():
    """strip_mine_t1's actual row, on a seed whose cave already emptied it."""
    rc, out = silence_verdict(
        FORKED_FILL, "filled",
        {**ANCHOR_ALIVE, UNFORKED_FILL: MEASURED["fill_noop"]})
    assert rc == 0, (
        "a kit-scaffold `fill … air` over cells a cave already emptied still "
        f"aborts the world. That is the defect W0_REPORT §10.7 item 11 "
        f"names, and it killed about two runs in three.\n{out}")
    assert "already has the shape" in out, out


def test_a_setblock_that_changed_nothing_is_not_an_abort():
    cmd = "execute at Emil run setblock ~2 ~3 ~0 minecraft:air"
    unforked = ("execute in minecraft:overworld positioned 10 68 -4 "
                "rotated 90.0 0.0 run setblock ~2 ~3 ~0 minecraft:air")
    rc, out = silence_verdict(
        cmd, "Changed the block",
        {**ANCHOR_ALIVE, unforked: MEASURED["setblock_noop"]})
    assert rc == 0, (
        "`setblock` has the same shape as `fill`: the server answers 'Could "
        f"not set the block' when the block is already what was asked for\n{out}")


def test_a_lost_reply_is_recovered_rather_than_guessed():
    """The other benign case: the row really had not landed, so re-ask lands it."""
    rc, out = silence_verdict(
        FORKED_FILL, "filled",
        {**ANCHOR_ALIVE, UNFORKED_FILL: MEASURED["fill_ok"]})
    assert rc == 0, out
    assert "lost, not verdicts" in out, (
        "a row that only landed on the unforked re-ask must be logged as a "
        f"recovered lost answer, not as an already-satisfied postcondition\n{out}")


def test_a_no_op_is_not_mislabelled_as_a_recovered_lost_answer():
    """Order matters: 'No blocks were filled' CONTAINS the `expect` 'filled'."""
    _, out = silence_verdict(
        FORKED_FILL, "filled",
        {**ANCHOR_ALIVE, UNFORKED_FILL: MEASURED["fill_noop"]})
    assert "lost, not verdicts" not in out, (
        "the no-op reading has to be tested BEFORE the `expect` substring, or "
        f"every fill no-op is reported as a recovered lost answer\n{out}")


def test_an_anchor_that_matches_nothing_still_dies():
    """The failure that looks most like the benign one, and is the worst."""
    cmd = "execute at @e[tag=nosuch,limit=1] run fill ~2 ~ ~0 ~3 ~1 ~0 minecraft:stone"
    rc, out = silence_verdict(cmd, "filled", {
        "execute if entity @e[tag=nosuch,limit=1]": MEASURED["anchor_dead"]})
    assert rc != 0, (
        "a scaffold row whose anchor selector matches nothing reached NO "
        f"world at all, and it is silent for exactly the same reason a benign "
        f"no-op is. Accepting it would be the hole this fix must not open\n{out}")
    assert "matches no entity" in out, out


def test_an_unloaded_region_still_dies():
    cmd = "execute at Emil run fill ~2 ~3 ~2000 ~3 ~4 ~2000 minecraft:stone"
    unforked = ("execute in minecraft:overworld positioned 10 68 -4 "
                "rotated 90.0 0.0 run fill ~2 ~3 ~2000 ~3 ~4 ~2000 minecraft:stone")
    rc, out = silence_verdict(
        cmd, "filled", {**ANCHOR_ALIVE, unforked: MEASURED["not_loaded"]})
    assert rc != 0 and "That position is not loaded" in out, (
        "'That position is not loaded' is swallowed by the fork and stated "
        f"plainly without it — the re-ask exists to surface exactly this\n{out}")


def test_a_row_that_is_not_idempotent_is_never_re_asked():
    """Re-issuing a `summon` would spawn a second mob; silence stays fatal."""
    rc, out = silence_verdict(
        "execute at Emil run summon minecraft:cow ~2 ~ ~0", "Summoned",
        ANCHOR_ALIVE)
    assert rc != 0, out
    assert "would repeat its effect" in out, (
        f"a non-declarative row must die on silence, not be re-asked\n{out}")


def test_an_unforked_row_that_says_nothing_is_still_unexplained():
    """The fork is the only measured cause; anything else stays fatal."""
    rc, out = silence_verdict("fill 0 80 0 1 81 1 minecraft:air", "filled", {})
    assert rc != 0 and "not anchored on" in out, out


def test_the_anchor_and_the_inner_command_split_at_the_FIRST_run():
    """A nested `run` must not steal the anchor."""
    cmd = ("execute at Emil run execute if block ~ ~ ~ minecraft:air "
           "run fill ~2 ~ ~0 ~3 ~1 ~0 minecraft:air")
    rc, out = silence_verdict(cmd, "filled", ANCHOR_ALIVE)
    # The anchor parsed as `Emil` (so the anchor probe passed) and the inner
    # command is the whole `execute if …`, which is not declarative.
    assert rc != 0 and "would repeat its effect" in out, (
        f"the anchor/inner split moved: expected anchor 'Emil', inner "
        f"'execute …'\n{out}")
    assert "matches no entity" not in out, out


def scaffold_reply(reply_sequence: list[str], want: str) -> tuple[int, str]:
    """Run the SHIPPED rcon_scaffold against a scripted sequence of replies."""
    arr = " ".join(shlex.quote(r) for r in reply_sequence)
    script = (
        "set -uo pipefail\n"
        'die() { echo "DIE $*"; exit 1; }\n'
        f"REPLIES=({arr})\n"
        # The counter lives in a FILE: `rcon` is called inside `$( )`, so a
        # shell variable would be incremented in a subshell and every call
        # would replay reply 0 — which would make the retry look tested when
        # it was not.
        'CNT=$(mktemp); echo 0 >"$CNT"\n'
        'rcon() { local n; n=$(cat "$CNT"); echo $((n + 1)) >"$CNT"; '
        'printf \'%s\' "${REPLIES[$n]:-}"; }\n'
        'sleep() { :; }\n'
        'scaffold_silence_verdict() { echo "VERDICT-CALLED"; return 0; }\n'
        + _fn("rcon_scaffold")
        + f"rcon_scaffold ctr CMD {shlex.quote(want)} WHAT\n"
        'echo "RC=$?"\n')
    proc = subprocess.run(["bash", "-c", script], capture_output=True,
                          text=True, timeout=60)
    return proc.returncode, proc.stdout + proc.stderr


def test_rcon_scaffold_judges_a_reply_with_text_exactly_as_before():
    """The passing twin AND the protection: only silence changed."""
    rc, out = scaffold_reply(["Successfully filled 4 block(s)"], "filled")
    assert rc == 0 and "VERDICT-CALLED" not in out, (
        f"a matching first reply must return immediately\n{out}")

    rc, out = scaffold_reply(["Unknown block type 'minecraft:not_a_block'"], "filled")
    assert rc != 0 and "VERDICT-CALLED" not in out, (
        "a reply with text in it is the server's verdict and is judged on the "
        f"spot — parse errors are NOT swallowed by the fork and never were\n{out}")

    rc, out = scaffold_reply(["", "Successfully filled 4 block(s)"], "filled")
    assert rc == 0 and "VERDICT-CALLED" not in out, (
        f"one empty reply is a lost answer and must still be retried\n{out}")

    rc, out = scaffold_reply(["", "", ""], "filled")
    assert rc == 0 and "VERDICT-CALLED" in out, (
        f"three empty replies must reach scaffold_silence_verdict\n{out}")


def test_the_scaffold_rows_go_through_the_scaffold_path():
    block = _excerpt("  local s_cmd s_expect\n", "s_cmd", "@tsv'")
    assert "rcon_scaffold " in block, (
        "the kit-scaffold loop is back on rcon_expect, which reads the fork's "
        "silence as three lost answers and kills the world")


# ---- the water anchor: a declared geometry the runner used to throw away ------

def water_cells(dmin, dmax) -> list[tuple[int, int]]:
    """Run the script's own `water_anchor_cells`."""
    out = _bash(_water_env() + f"water_anchor_cells {dmin} {dmax}\n")
    return [tuple(int(v) for v in line.split()) for line in out.splitlines() if line]


def water_reach() -> tuple[float, float]:
    out = _bash(_water_env() + "water_anchor_reach\n")
    lo, hi = out.split()
    return float(lo), float(hi)


def _water_env() -> str:
    consts = "".join(f"{n}={_const(n)}\n" for n in
                     ("WATER_DX_MIN", "WATER_DX_MAX", "WATER_DZ_MIN",
                      "WATER_DZ_MAX", "WATER_DY"))
    return consts + _fn("water_anchor_cells") + _fn("water_anchor_reach")


def test_the_water_anchor_matches_the_site_it_reads():
    """Two statements of one geometry in one file — pin them together."""
    fill = re.search(
        r'run fill ~(-?\d+) ~(-?\d+) ~(-?\d+) ~(-?\d+) ~(-?\d+) ~(-?\d+) '
        r'minecraft:water" "site arena:shore', SOURCE)
    assert fill, "arena:shore's water fill is gone or was reshaped"
    x0, y0, z0, x1, y1, z1 = (int(v) for v in fill.groups())
    assert (int(_const("WATER_DX_MIN")), int(_const("WATER_DX_MAX"))) == (min(x0, x1), max(x0, x1))
    assert (int(_const("WATER_DZ_MIN")), int(_const("WATER_DZ_MAX"))) == (min(z0, z1), max(z0, z1))
    assert int(_const("WATER_DY")) == max(y0, y1), (
        "an actor on the water anchor is summoned on the TOP water layer; the "
        "constant no longer names it")


def test_the_water_anchor_reach_is_the_basins_own():
    lo, hi = water_reach()
    assert (lo, hi) == (6.0, 14.56), (
        f"arena:shore's water reaches {lo}..{hi} blocks from the join point; "
        "the numbers in combat_drowned's refusal message come from here")


def test_a_declared_band_is_honoured_inside_the_anchor():
    cells = water_cells(12, 14)
    assert cells, "a band the basin holds must yield cells to summon into"
    for dx, dz in cells:
        assert int(_const("WATER_DX_MIN")) <= dx <= int(_const("WATER_DX_MAX"))
        assert int(_const("WATER_DZ_MIN")) <= dz <= int(_const("WATER_DZ_MAX"))
        d = (dx * dx + dz * dz) ** 0.5
        assert 12 <= d <= 14, (
            f"cell {dx},{dz} is {d:.2f} blocks out, outside the declared band")


def test_the_water_anchor_is_no_longer_a_fixed_point():
    assert not re.search(r'(?m)^\s*coords="~10 ~-1 ~0"', SOURCE), (
        "the water branch is back to a hard-coded point. That point ignored "
        "`distance` entirely AND sat 10 blocks out — two under the "
        "honest-perception minimum the same file enforces on every other actor")


def actor_load_check(actors: list, site: str = "arena:shore") -> tuple[int, str]:
    """Run the runner's OWN load-time actor block over a fixture actor list.

    Not through `_run_load_time`: a fixture that PASSES the geometry check goes
    on to build a world, and against the docker stub that is a 300 s hang that
    holds the side lock for every test after it. The block under test is
    top-level bash and needs no server at all.
    """
    block = _excerpt(
        "for a in $(seq 0 $((N_ACT - 1))); do\n  DMIN=",
        "names unknown site_anchor", "\ndone\n")
    script = (
        "set -uo pipefail\n"
        'die() { echo "DIE $*"; exit 1; }\n'
        'die_slug() { echo "SLUG $1"; shift; die "$@"; }\n'
        "STAGE_ID=fixture\n"
        f"W_SITE={shlex.quote(site)}\n"
        f"STAGE_JSON={shlex.quote(json.dumps({'actors': actors}))}\n"
        "N_ACT=$(jq '.actors | length' <<<\"$STAGE_JSON\")\n"
        + _water_env() + block + "\necho PASSED-LOAD\n")
    proc = subprocess.run(["bash", "-c", script], capture_output=True,
                          text=True, timeout=60)
    return proc.returncode, proc.stdout + proc.stderr


def test_the_honest_perception_minimum_no_longer_exempts_an_anchor():
    rc, out = actor_load_check([{"summon": "drowned", "count": 1,
                                 "distance": [10, 14], "site_anchor": "water"}])
    assert rc != 0 and "12-block honest-perception minimum" in out, (
        "`site_anchor` used to skip the 12-block minimum entirely, which is "
        "how a drowned ended up 10 blocks from a body that had not moved "
        f"yet\n{out}")


def test_a_band_the_anchor_cannot_reach_is_refused_at_load():
    """combat_drowned's own declaration, verbatim."""
    rc, out = actor_load_check([{"summon": "drowned", "count": 1,
                                 "distance": [12, 20], "site_anchor": "water"}])
    assert rc != 0, (
        "actors[0].distance was DECLARED and thrown away: the water branch "
        f"hard-coded a point 10 blocks out and read neither number\n{out}")
    assert "SLUG actor-distance-off-anchor" in out, (
        "a declared-but-unreachable actor band is the sweep's OWN finding, "
        "arrived at without building anything, so it may not reach the report "
        f"as `scaffold-aborted` ('this world would not build')\n{out}")
    assert "6.00..14.56" in out, (
        f"the refusal must name the geometry the author has to work with\n{out}")


def test_a_band_the_anchor_can_reach_is_accepted():
    """The passing twin: the rule must not refuse a band the basin holds."""
    rc, out = actor_load_check([{"summon": "drowned", "count": 1,
                                 "distance": [12, 14], "site_anchor": "water"}])
    assert rc == 0 and "PASSED-LOAD" in out, (
        f"[12, 14] fits arena:shore's basin (6.00..14.56) and must be let "
        f"through — a gate that rejects correct input is worse than the hole "
        f"it closed\n{out}")


def test_an_unanchored_actor_is_judged_exactly_as_before():
    """The other passing twin: nothing about ring/front placement moved."""
    rc, out = actor_load_check(
        [{"summon": "zombie", "count": 3, "distance": [12, 12]}],
        site="arena:flat")
    assert rc == 0 and "PASSED-LOAD" in out, out
    rc, out = actor_load_check(
        [{"summon": "zombie", "count": 1, "distance": [8, 12]}],
        site="arena:flat")
    assert rc != 0 and "12-block honest-perception minimum" in out, out


def test_an_unknown_site_anchor_is_still_refused_at_load():
    rc, out = actor_load_check([{"summon": "drowned", "count": 1,
                                 "distance": [12, 14], "site_anchor": "lava"}])
    assert rc != 0 and "unknown site_anchor" in out, out


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
