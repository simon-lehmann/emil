#!/usr/bin/env python3
"""interaction_scorecard.py — Layer 1 of INTERACTION_EVAL_PLAN.md.

Scores the MODEL's side of the harness contracts from episode logs alone:
given the (already-audited-honest) messages the harness sent, did Emil react
to them correctly? No GPU, no world, no server — a pure pass over episode
jsonl, so it runs retroactively over every era and every bench/drill batch.

What it measures (touchpoint numbers from the plan doc):

  T1  adaptation after failure — for every failing call (sync result rows
      AND async `[meanwhile]` settles), what the NEXT action did about it:
      verbatim_repeat / same_target_variant / same_tool_retarget /
      different_tool / none. Plus identical-failing-call streaks — the
      metric that flags a long same-call streak as it happens instead of in
      a hand audit weeks later.
  T3  turn structure — calls per round vs how many came back cancelled by
      round abort. A high wasted share on long rounds means he commits to
      call chains his own observation already refuted.
  T4  the ack gap — a queued call answers `{"ack":…}` NOW and settles in a
      `[meanwhile]` injection LATER. Actions issued in between, and
      same-tool pile-ons in particular, are him treating the ack as the
      outcome.
  T5  refusal recovery — after a harness refusal (breaker/dedupe), a
      same-tool same-target re-issue is him fighting the breaker rather
      than backing off.
  T9  think length vs next-result success — correlational ONLY (long
      thinks cluster on hard turns; this is a pointer, not a causal curve).
  T11 `see`-cell targeting (era 2026-08-10, ambient panorama) — how often a
      target arg is a panorama cell token vs raw coordinates, and how many
      cell-token calls failed to resolve ("isn't in view": a stale or
      invented id). Adoption + misuse of the new addressing form.
  T12 reflex interrupts reaching him — queued actions that settled as
      `interrupted`. Before 2026-08-12 `activity::abort` dropped queued runs
      without a BodyDone, so a reflex-killed plan never settled at all and his
      last word on it was the `ok:true` queued ack.
  T10 memory-write hygiene — the remember op mix (save/replace/forget) and
      stacked saves: a `save` about a place or title a memory-sourced
      recall snippet ALREADY covered earlier in the episode. Diary entries
      persist and recall independently, so a correction saved beside a
      stale entry leaves both coming back — the iron-ore/coal-ore
      correction-stacking class (live 2026-08-10).

Error classification is imported from bench_score.py — one taxonomy in the
repo, not two drifting copies.

    ./eval/interaction_scorecard.py data/episodes/ep-*.jsonl
    ./eval/interaction_scorecard.py --glob 'eval/results/sweep-*/s*/episodes/*.jsonl' --json out.json

Comparable within one era only: tool surface and obs shape are era-cut
boundaries, the same rule the bench suite applies.
"""
from __future__ import annotations

import argparse
import glob as globlib
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_score import cause_of, classify

SUITE = "interaction-v1"

# Re-issuing one of these before its settle REPLACES it — that is steering,
# by design, not a pile-on. Pile-on is only pathological for discrete
# acquisitions (hit, use, transfer, …): a second queued hit at the same log
# because the ack read like success.
SUPERSEDING_TOOLS = {"goto", "wait", "follow"}

MEANWHILE_RX = re.compile(r"\[meanwhile\]\s+(\w+)\s+(failed|done):\s*(.*)", re.DOTALL)

# The same settle line as the observation carries it. `describe` renders
# "<tool> failed: <json>" and the "[meanwhile]" tag is added only by the
# mid-turn injector, so the obs lane has no prefix to match on.
SETTLE_RX = re.compile(r"^(\w+)\s+(failed|done):\s*(.*)", re.DOTALL)

# A block coordinate as diary entries and obs render it: "(-46,3,22)",
# with or without spaces. Whitespace-normalized before set comparison.
COORD_RX = re.compile(r"-?\d+\s*,\s*-?\d+\s*,\s*-?\d+")

# T11: a `see` panorama cell token as a target arg — mirrors
# bot/src/pano.rs::is_cell_token: "13.16", "T8sw-6.15", "G1u-down",
# optional ":face" suffix; bare "up"/"down" deliberately do NOT match.
PANO_ID_RX = re.compile(r"^\d+\.\d+$")

# T13: a `goto` that reported success without moving him. Both wordings, so
# the metric spans the 2026-08-14 note change ("you're already at (x, y, z)"
# → "(x, y, z) is 0.5 m away — you are already standing there").
NOOP_WALK_RX = re.compile(r"already at \(|already standing there")
COORD_TARGET_RX = re.compile(r"^\s*-?\d+[\s,]+-?\d+[\s,]+-?\d+\s*$")


def is_pano_cell(t: str) -> bool:
    t = (t or "").split(":")[0].strip()
    if not t or "," in t or any(ch.isspace() for ch in t):
        return False
    body, sep, tail = t.rpartition("-")
    if sep and body and tail.lower() in ("up", "down"):
        return True
    tail = tail if sep else t
    return bool(PANO_ID_RX.match(tail))


def coord_set(text: str) -> set[str]:
    return {re.sub(r"\s", "", m) for m in COORD_RX.findall(text or "")}

# The argument key that names WHAT a call is aimed at, per the 21-tool
# surface. First present key wins; calls with none (end_turn, wait) have no
# target and can only repeat verbatim or not at all.
TARGET_KEYS = ("target", "kind", "item", "block", "name", "player", "text")

ADAPTATION_CLASSES = (
    "verbatim_repeat", "same_target_variant", "same_tool_retarget",
    "different_tool", "none",
)


def primary_target(args: dict) -> str | None:
    for k in TARGET_KEYS:
        if isinstance(args, dict) and k in args:
            return f"{k}={args[k]}"
    return None


def adaptation(fail_name: str, fail_args: dict, nxt: dict | None) -> str:
    if nxt is None:
        return "none"
    if nxt["name"] != fail_name:
        return "different_tool"
    if nxt["args"] == fail_args:
        return "verbatim_repeat"
    ft, nt = primary_target(fail_args), primary_target(nxt["args"])
    if ft is not None and ft == nt:
        return "same_target_variant"
    return "same_tool_retarget"


def result_failed(content: str, is_error: bool) -> bool:
    """A result row is a failure if the loop flagged it OR its JSON says so.

    ok:true results that lie are a harness-side bug (audited elsewhere);
    here the row is taken at its word — this scorer judges the model, not
    the harness. `interrupted` is NOT a failure: he superseded his own
    activity, and reacting to it is rational.
    """
    if cause_of(content or "") == "interrupted":
        return False
    if is_error:
        return True
    c = content or ""
    if c.startswith("{"):
        try:
            v = json.loads(c)
            if isinstance(v, dict) and v.get("ok") is False:
                return True
        except ValueError:
            pass
    return False


def is_ack(content: str) -> bool:
    c = content or ""
    if not c.startswith('{"ack"'):
        return False
    try:
        return isinstance(json.loads(c), dict)
    except ValueError:
        return False


def score_episode(path: str) -> dict:
    """One pass, chronological. Actions pair with sync results FIFO per tool
    name; an ack result promotes its action to in-flight until a
    `[meanwhile]` settle for that tool closes it (oldest first)."""
    failures = []          # {name, args, class, idx, streak-bookkeeping}
    acks = []              # {name, args, idx, gap_actions, pile_on, settled}
    rounds = []            # {calls, cancelled}
    refusals = []          # {name, args, idx}
    thinks = []            # {chars, idx}
    actions = []           # chronological {name, args, idx}

    pending = {}           # tool name -> [action] awaiting a sync result
    inflight = {}          # tool name -> [ack record] awaiting a settle
    cur_round = None
    idx = -1
    turn_no = 0

    # T10: memory-sourced recall snippets seen so far — {title, coords} —
    # against which each remember save is checked for stacking.
    recalled_mem = []
    remember_ops = {"save": 0, "replace": 0, "forget": 0}
    stacked_saves = 0

    # T12: settles attributable to a reflex taking the body.
    reflex_settles = []

    # T11: `see`-cell adoption.
    pano_targets = 0
    coord_targets = 0
    pano_unresolved = 0

    # T13: identical successful calls, and the walk that moved nothing.
    repeat_sigs: dict[tuple, int] = {}
    noop_walks = 0

    # A queued call that is superseded (his own goto cancels queued hits)
    # never emits a `[meanwhile]` line — the ack:settle ratio in real logs
    # is ~4:1. Left in the queue, those dead acks poison the FIFO matching
    # and their gap counters grow without bound. Settles arrive within a
    # turn or two of their ack in practice, so an in-flight ack this many
    # turns old is treated as superseded and stops counting.
    ACK_TTL_TURNS = 3

    for line in open(path, encoding="utf-8", errors="replace"):
        idx += 1
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = r.get("kind")

        if kind == "round" or kind == "turn":
            if cur_round and cur_round["calls"]:
                rounds.append(cur_round)
            cur_round = {"calls": 0, "cancelled": 0}
            if kind == "turn":
                turn_no += 1
                for name in inflight:
                    inflight[name] = [rec for rec in inflight[name]
                                      if turn_no - rec["turn"] <= ACK_TTL_TURNS]
                # THE live settle lane. The events cut (2026-08-10) stopped
                # writing `injection` rows entirely and moved these lines into
                # the observation, so this scorer was reading a row kind the
                # harness no longer emits: T4 reported "0 settled" against
                # thousands of acks for every episode of this era, and that
                # zero was an artifact, not a finding.
                try:
                    obs = json.loads(r.get("obs") or "")
                    obs = obs if isinstance(obs, dict) else None
                except ValueError:
                    obs = None
                for line in (obs or {}).get("meanwhile") or []:
                    m = SETTLE_RX.search((line or "").strip())
                    if not m:
                        continue
                    settle_name, outcome, body = m.group(1), m.group(2), m.group(3)
                    fl = inflight.get(settle_name) or []
                    rec = fl.pop(0) if fl else None
                    if rec:
                        rec["settled"] = True
                    if '"cause":"interrupted"' in body:
                        reflex_settles.append({"name": settle_name, "idx": idx})
                    if outcome == "failed" or result_failed(body.strip(), False):
                        if rec:
                            rec["settle_failed"] = True
                        failures.append({"name": settle_name,
                                         "args": rec["args"] if rec else {},
                                         "class": classify(body.strip()), "idx": idx})

        elif kind == "recall":
            for s in r.get("snippets") or []:
                if not str(s.get("source", "")).startswith(("memory:", "memory-archive:")):
                    continue
                text = s.get("text") or ""
                title = text.splitlines()[0].strip().lower() if text else ""
                if title:
                    recalled_mem.append({"title": title, "coords": coord_set(text)})

        elif kind == "action":
            a = {"name": r.get("name") or "?",
                 "args": r.get("arguments") if isinstance(r.get("arguments"), dict) else {},
                 "idx": idx}
            if a["name"] == "remember":
                op = str(a["args"].get("op") or "save")
                remember_ops[op if op in remember_ops else "save"] += 1
                if op not in ("replace", "forget"):
                    title = str(a["args"].get("name") or "").strip().lower()
                    coords = coord_set(f"{title}\n{a['args'].get('body') or ''}")
                    if any(m["title"] == title or (coords and coords & m["coords"])
                           for m in recalled_mem):
                        stacked_saves += 1
            tgt = a["args"].get("target")
            if isinstance(tgt, str):
                if is_pano_cell(tgt):
                    pano_targets += 1
                elif COORD_TARGET_RX.match(tgt):
                    coord_targets += 1
            actions.append(a)
            pending.setdefault(a["name"], []).append(a)
            if cur_round is not None:
                cur_round["calls"] += 1
            for fl in inflight.values():
                for rec in fl:
                    rec["gap_actions"] += 1
                    if a["name"] == rec["name"] and a["name"] not in SUPERSEDING_TOOLS:
                        rec["same_tool_gap"] += 1

        elif kind == "result":
            name, content = r.get("name") or "?", r.get("content") or ""
            q = pending.get(name) or []
            act = q.pop(0) if q else {"name": name, "args": {}, "idx": idx}
            if r.get("cancelled") and cur_round is not None:
                cur_round["cancelled"] += 1
                continue
            if is_ack(content):
                rec = {"name": name, "args": act["args"], "idx": idx,
                       "turn": turn_no, "gap_actions": 0, "same_tool_gap": 0,
                       "settled": False, "settle_failed": False}
                acks.append(rec)
                inflight.setdefault(name, []).append(rec)
                continue
            # T13: the SUCCESS-shaped loop. A call that comes back `ok` with
            # the same answer to the same arguments changed nothing, and every
            # failure-side metric above is blind to it by construction.
            # `interrupted` is excluded on both sides: `result_failed` does not
            # count it as a failure, but it is not a success either — the world
            # answered the same way because a reflex kept taking the body.
            if (not result_failed(content, bool(r.get("is_error")))
                    and cause_of(content) != "interrupted"):
                sig = (name, json.dumps(act["args"], sort_keys=True), content)
                repeat_sigs[sig] = repeat_sigs.get(sig, 0) + 1
                if name == "goto" and NOOP_WALK_RX.search(content):
                    noop_walks += 1
            if result_failed(content, bool(r.get("is_error"))):
                cls = classify(content)
                failures.append({"name": name, "args": act["args"],
                                 "class": cls, "idx": idx})
                if cls == "harness_refusal":
                    refusals.append({"name": name, "args": act["args"], "idx": idx})
                tgtf = act["args"].get("target") if isinstance(act["args"], dict) else None
                if (isinstance(tgtf, str) and is_pano_cell(tgtf)
                        and "isn't in view" in content):
                    pano_unresolved += 1

        elif kind == "injection":
            # Legacy lane: the mid-turn injector wrote its own rows. Kept so
            # pre-2026-08-10 episodes still score; the events cut moved the
            # live lane into the turn row's obs (see `settle_lines` above).
            m = MEANWHILE_RX.search(r.get("text") or "")
            if not m:
                continue
            name, outcome, body = m.group(1), m.group(2), m.group(3)
            fl = inflight.get(name) or []
            rec = fl.pop(0) if fl else None
            if rec:
                rec["settled"] = True
            # T12: settles a reflex caused. Before 2026-08-12 this count was
            # structurally zero — `activity::abort` dropped queued runs without
            # a BodyDone, so a reflex-killed plan produced no settle at all and
            # the ack stayed an unanswered `ok:true`. A non-zero count here is
            # the fix working; the adaptation row for those failures is whether
            # he then re-plans instead of re-issuing.
            if '"cause":"interrupted"' in body:
                reflex_settles.append({"name": name, "idx": idx})
            if outcome == "failed" or result_failed(body.strip(), False):
                if rec:
                    rec["settle_failed"] = True
                failures.append({"name": name,
                                 "args": rec["args"] if rec else {},
                                 "class": classify(body.strip()), "idx": idx})

        elif kind == "reasoning":
            thinks.append({"chars": len(r.get("text") or ""), "idx": idx})

    if cur_round and cur_round["calls"]:
        rounds.append(cur_round)

    # ---- T1: adaptation + streaks ------------------------------------------
    by_class: dict[str, dict[str, int]] = {}
    for f in failures:
        nxt = next((a for a in actions if a["idx"] > f["idx"]), None)
        cls = adaptation(f["name"], f["args"], nxt)
        by_class.setdefault(f["class"], {k: 0 for k in ADAPTATION_CLASSES})[cls] += 1

    streaks: dict[str, int] = {}
    prev_key, run = None, 0
    for f in failures:
        key = f["name"] + " " + json.dumps(f["args"], sort_keys=True)
        run = run + 1 if key == prev_key else 1
        prev_key = key
        if run > streaks.get(key, 0):
            streaks[key] = run
    top_streaks = sorted(streaks.items(), key=lambda kv: -kv[1])[:5]
    top_streaks = [{"call": k, "len": v} for k, v in top_streaks if v >= 3]

    # ---- T5: refusal recovery ----------------------------------------------
    fighting = 0
    for f in refusals:
        nxt = next((a for a in actions if a["idx"] > f["idx"]), None)
        if adaptation(f["name"], f["args"], nxt) in ("verbatim_repeat", "same_target_variant"):
            fighting += 1

    # ---- T3: rounds ---------------------------------------------------------
    sizes = [r["calls"] for r in rounds]
    cancelled = sum(r["cancelled"] for r in rounds)
    issued = sum(sizes)
    by_size: dict[int, dict[str, int]] = {}
    for rr in rounds:
        b = by_size.setdefault(rr["calls"], {"rounds": 0, "cancelled": 0})
        b["rounds"] += 1
        b["cancelled"] += rr["cancelled"]

    # ---- T9: think length vs next result -----------------------------------
    ok_lens, fail_lens = [], []
    for t in thinks:
        nxt = next((a for a in actions if a["idx"] > t["idx"]), None)
        if not nxt:
            continue
        failed = any(f["idx"] > nxt["idx"] and f["name"] == nxt["name"]
                     and f["idx"] - nxt["idx"] < 8 for f in failures)
        (fail_lens if failed else ok_lens).append(t["chars"])

    # Queued dispatch pipelines discrete calls BY DESIGN, so stacking during
    # the gap is only judged on acks whose settle came back FAILED: every
    # same-tool call stacked on those inherited the failure sight-unseen.
    # Successful settles absolve their gap. Superseding tools
    # (goto/wait/follow) never count: re-issue replaces, silently, by design.
    settled_acks = [a for a in acks if a["settled"]]
    failed_settles = [a for a in settled_acks if a["settle_failed"]
                      and a["name"] not in SUPERSEDING_TOOLS]
    stacked = [a for a in failed_settles if a["same_tool_gap"] > 0]
    return {
        "suite": SUITE, "episode": pathlib.Path(path).name,
        "actions": len(actions), "failures": len(failures),
        "t1_adaptation": by_class,
        "t1_top_streaks": top_streaks,
        "t3_rounds": len(rounds), "t3_calls_issued": issued,
        "t3_cancelled": cancelled,
        "t3_wasted_rate": round(cancelled / issued, 4) if issued else None,
        "t3_by_round_size": {str(k): v for k, v in sorted(by_size.items())},
        "t4_acks": len(acks), "t4_settled": len(settled_acks),
        "t4_failed_settles": len(failed_settles),
        "t4_stacked_failures": len(stacked),
        "t4_stacked_calls": sum(a["same_tool_gap"] for a in stacked),
        "t4_mean_gap_actions": round(statistics.mean(
            [a["gap_actions"] for a in settled_acks]), 2) if settled_acks else None,
        "t5_refusals": len(refusals), "t5_fighting": fighting,
        "t9_think_chars_next_ok": round(statistics.median(ok_lens)) if ok_lens else None,
        "t9_think_chars_next_fail": round(statistics.median(fail_lens)) if fail_lens else None,
        "t10_remember_ops": remember_ops,
        "t10_stacked_saves": stacked_saves,
        "t11_pano_targets": pano_targets,
        "t11_coord_targets": coord_targets,
        "t11_pano_unresolved": pano_unresolved,
        "t12_reflex_settles": len(reflex_settles),
        "t13_noop_walks": noop_walks,
        "t13_repeat_calls": sum(n - 1 for n in repeat_sigs.values() if n > 1),
        "t13_top_repeats": [
            {"len": n, "call": f"{k[0]} {k[1]} → {k[2][:70]}"}
            for k, n in sorted(repeat_sigs.items(), key=lambda kv: -kv[1])[:5]
            if n >= 4
        ],
    }


def merge(eps: list[dict]) -> dict:
    agg = {"suite": SUITE, "episodes": len(eps)}
    for k in ("actions", "failures", "t3_rounds", "t3_calls_issued",
              "t3_cancelled", "t4_acks", "t4_settled", "t4_failed_settles",
              "t4_stacked_failures", "t4_stacked_calls",
              "t5_refusals", "t5_fighting", "t10_stacked_saves",
              "t11_pano_targets", "t11_coord_targets", "t11_pano_unresolved",
              "t12_reflex_settles", "t13_noop_walks", "t13_repeat_calls"):
        agg[k] = sum(e[k] for e in eps)
    agg["t10_remember_ops"] = {
        op: sum(e["t10_remember_ops"][op] for e in eps)
        for op in ("save", "replace", "forget")}
    agg["t3_wasted_rate"] = (round(agg["t3_cancelled"] / agg["t3_calls_issued"], 4)
                             if agg["t3_calls_issued"] else None)
    t1: dict[str, dict[str, int]] = {}
    for e in eps:
        for cause, classes in e["t1_adaptation"].items():
            tgt = t1.setdefault(cause, {k: 0 for k in ADAPTATION_CLASSES})
            for c, n in classes.items():
                tgt[c] += n
    agg["t1_adaptation"] = t1
    agg["t1_top_streaks"] = sorted(
        (s for e in eps for s in e["t1_top_streaks"]),
        key=lambda s: -s["len"])[:8]
    agg["t13_top_repeats"] = sorted(
        (s for e in eps for s in e["t13_top_repeats"]),
        key=lambda s: -s["len"])[:8]
    return agg


def render_md(agg: dict, eps: list[dict]) -> str:
    L = [f"# interaction scorecard ({SUITE})",
         f"{agg['episodes']} episode(s), {agg['actions']} actions, "
         f"{agg['failures']} failing calls", ""]
    L.append("## T1 — adaptation after failure (rows: cause; cols: what the next action did)")
    L.append("| cause | " + " | ".join(ADAPTATION_CLASSES) + " | repeat% |")
    L.append("|---" * (len(ADAPTATION_CLASSES) + 2) + "|")
    for cause, cl in sorted(agg["t1_adaptation"].items()):
        total = sum(cl.values()) or 1
        rep = cl["verbatim_repeat"] + cl["same_target_variant"]
        L.append(f"| {cause} | " + " | ".join(str(cl[c]) for c in ADAPTATION_CLASSES)
                 + f" | {100 * rep // total}% |")
    if agg["t1_top_streaks"]:
        L += ["", "## T1 — identical-failing-call streaks (len ≥ 3)"]
        for s in agg["t1_top_streaks"]:
            L.append(f"- {s['len']}× `{s['call']}`")
    L += ["", "## T3 — turn structure",
          f"- {agg['t3_calls_issued']} calls over {agg['t3_rounds']} rounds; "
          f"{agg['t3_cancelled']} cancelled by round abort "
          f"(wasted rate {agg['t3_wasted_rate']})"]
    L += ["", "## T4 — ack gap (stacking onto attempts that then FAILED)",
          f"- {agg['t4_acks']} queued acks, {agg['t4_settled']} settled, "
          f"{agg['t4_failed_settles']} discrete-tool settles failed; "
          f"{agg['t4_stacked_failures']} of those had same-tool calls stacked "
          f"in the gap ({agg['t4_stacked_calls']} calls inherited the failure "
          f"sight-unseen)"]
    L += ["", "## T5 — refusal recovery",
          f"- {agg['t5_refusals']} harness refusals; {agg['t5_fighting']} "
          f"answered by a near-identical re-issue (fighting the breaker)"]
    L += ["", "## T11 — `see`-cell targeting",
          f"- {agg['t11_pano_targets']} cell-token targets vs "
          f"{agg['t11_coord_targets']} raw-coordinate targets; "
          f"{agg['t11_pano_unresolved']} cell tokens failed to resolve "
          f"(stale or invented ids)"]
    L += ["", "## T13 — the success-shaped loop",
          f"- {agg['t13_repeat_calls']} calls returned `ok` with an answer "
          f"identical to an earlier call's ({agg['actions']} actions); "
          f"{agg['t13_noop_walks']} of them were walks that reported success "
          f"without moving him"]
    for s in agg["t13_top_repeats"]:
        L.append(f"- {s['len']}× `{s['call']}`")
    ops = agg["t10_remember_ops"]
    saves = ops["save"]
    L += ["", "## T12 — reflex interrupts reaching him",
          f"- {agg['t12_reflex_settles']} queued action(s) settled as "
          f"`interrupted`. Structurally 0 before 2026-08-12: `activity::abort` "
          f"dropped queued runs without a BodyDone, so a reflex-killed plan "
          f"never reported and the `ok:true` ack stood as his last word on it."]
    L += ["", "## T10 — memory-write hygiene",
          f"- remember ops: {saves} save / {ops['replace']} replace / "
          f"{ops['forget']} forget; {agg['t10_stacked_saves']} saves stacked "
          f"onto a memory already surfaced by recall (correction-stacking)"]
    L += ["", "## per-episode"]
    for e in eps:
        L.append(f"- `{e['episode']}`: {e['actions']} actions, "
                 f"{e['failures']} failures, wasted {e['t3_wasted_rate']}, "
                 f"stacked-on-failure {e['t4_stacked_failures']}/"
                 f"{e['t4_failed_settles']}, "
                 f"fighting {e['t5_fighting']}/{e['t5_refusals']}, "
                 f"think med ok/fail {e['t9_think_chars_next_ok']}/"
                 f"{e['t9_think_chars_next_fail']}")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="episode jsonl files")
    ap.add_argument("--glob", action="append", default=[])
    ap.add_argument("--json", help="write aggregate+per-episode json here")
    ap.add_argument("--md", help="write markdown here (default: stdout)")
    a = ap.parse_args()

    paths = list(a.files)
    for g in a.glob:
        paths += sorted(globlib.glob(g))
    if not paths:
        ap.error("no episode files given")

    eps = [score_episode(p) for p in paths]
    agg = merge(eps)
    md = render_md(agg, eps)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(
            {"aggregate": agg, "episodes": eps}, indent=1))
    if a.md:
        pathlib.Path(a.md).write_text(md)
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
