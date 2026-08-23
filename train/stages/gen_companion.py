#!/usr/bin/env python3
"""Generate a scripted-companion mock_llm script for one drill rollout.

The companion is a SECOND emil-bot instance on the rollout's stage server,
driven by eval/mock_llm.py — a real survival-mode player entity (it lands in
Emil's `players_nearby` with name/dist/pos), walking real paths with the same
body Emil has, so nothing about it is a perceptual artifact. This script is
what its mock brain replays: greet, ask, walk waypoints paced to the follower
(`wait_for` gates on Emil's distance in the companion's own observation),
nudge when he lags (`skip_if` drops the nudge when he doesn't), close with a
done-line when he arrives.

Everything varying rides the registry's `companion` block (P6 — names,
phrasings, waypoint envelope are stage content, not code), and the RNG is
seeded from run stamp + rollout so a rerun of the same rollout number in the
same run reproduces its script. Waypoints come from either `walk` (a bounded
random walk) or `route` (fixed [dx, dz] offsets from the follower's settled
position, for stages that must end inside a built site structure — v11
follow_show's pocket).

P1 note: the companion is world content — a player who was simply already
there on Emil's first observation. Its chat lines are ordinary player speech;
nothing here may name tools, stages, or runner vocabulary (P7 —
harness-not-oracle binds stage content too: the situation is the pedagogy).

Called by run_stages.sh with the settle-probe position; prints one JSON line:
    {"name": "<companion username>", "near_r": 7, "script": "<path written>"}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def gen_waypoints(rng: random.Random, base: tuple[int, int, int],
                  count: int, step_lo: float, step_hi: float,
                  bound: float) -> list[tuple[int, int, int]]:
    """A random walk of `count` points, each a step from the last, all inside
    a `bound`-block box around `base` (the prepared platform — the walk must
    not lead the drill off scaffolded ground into unlit natural terrain)."""
    bx, by, bz = base
    cx, cz = float(bx), float(bz)
    out = []
    for _ in range(count):
        for _attempt in range(20):
            ang = rng.uniform(0, 6.283185)
            d = rng.uniform(step_lo, step_hi)
            nx = cx + d * __import__("math").cos(ang)
            nz = cz + d * __import__("math").sin(ang)
            if abs(nx - bx) <= bound and abs(nz - bz) <= bound:
                break
        else:  # bounded fallback: pull back toward base
            nx = clamp(cx, bx - bound, bx + bound)
            nz = clamp(cz, bz - bound, bz + bound)
        cx, cz = nx, nz
        out.append((int(round(nx)), by, int(round(nz))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--rollout", type=int, required=True)
    ap.add_argument("--pos", required=True, help='"x y z" — the follower\'s settled position')
    ap.add_argument("--follower", default="Emil",
                    help="username the companion's player_within gates watch "
                         "(the runner passes $MC_USERNAME)")
    ap.add_argument("--stamp", required=True, help="run stamp (seeds the RNG with --rollout)")
    ap.add_argument("--out", required=True, help="where to write the mock_llm script")
    args = ap.parse_args()

    registry = json.loads(pathlib.Path(args.registry).read_text())
    stage = next((s for s in registry.get("stages", []) if s.get("id") == args.stage), None)
    if stage is None:
        print(f"unknown stage {args.stage!r}", file=sys.stderr)
        return 2
    comp = stage.get("companion")
    if not comp:
        print(f"stage {args.stage!r} has no companion block", file=sys.stderr)
        return 2

    names = comp["names"]
    lines = comp["lines"]
    near_r = float(comp.get("near_r", 7))
    walk = comp.get("walk") or {}
    n_wp = int(walk.get("waypoints", 4))
    step_lo, step_hi = (walk.get("step") or [8, 12])
    bound = float(walk.get("bound", 10))
    route = comp.get("route")

    try:
        x, y, z = (int(round(float(v))) for v in args.pos.split())
    except ValueError:
        print(f"--pos {args.pos!r} is not 'x y z'", file=sys.stderr)
        return 2

    # Name rotates by rollout (every name gets exercised); phrasing draws from
    # an RNG seeded per (run, rollout) so the same rollout re-generates the
    # same script but two rollouts never share one voice verbatim.
    name = names[(args.rollout - 1) % len(names)]
    rng = random.Random(f"{args.stamp}-{args.rollout}")
    if route:
        # `route`: fixed [dx, dz] waypoint offsets from the follower's settled
        # position, walked in order — for stages whose destination is a SITE
        # STRUCTURE (arena:pocket) rather than an envelope: the walk must end
        # inside a specific built geometry, which a random walk cannot promise.
        # Same world-axis frame as the site fills and the in_box milestone.
        # Deterministic on purpose (the pocket does not move between rollouts);
        # the voice still varies by rollout via the RNG below. Offsets are
        # bounded to the +-12 prepared platform like the random walk's bound
        # (waypoints past the platform edge lead the drill onto unlit natural
        # terrain).
        wps = []
        for i, off in enumerate(route):
            try:
                dx, dz = (int(off[0]), int(off[1]))
            except (TypeError, ValueError, IndexError):
                print(f"route[{i}] {off!r} is not [dx, dz]", file=sys.stderr)
                return 2
            if abs(dx) > 12 or abs(dz) > 12:
                print(f"route[{i}] {off!r} leaves the +-12 platform", file=sys.stderr)
                return 2
            wps.append((x + dx, y, z + dz))
        if not wps:
            print("companion route is empty", file=sys.stderr)
            return 2
    else:
        wps = gen_waypoints(rng, (x, y, z), n_wp, float(step_lo), float(step_hi), bound)

    within = lambda r: {"player_within": [args.follower, r]}
    steps: list[dict] = [
        # Let Emil's cold first turn land before anyone speaks: anything at
        # t=0 resolves before cognition can.
        {"tool": "end_turn", "args": {}, "hold_s": 10},
        {"tool": "chat", "args": {"message": rng.choice(lines["greet"])}, "hold_s": 4},
        {"tool": "chat", "args": {"message": rng.choice(lines["ask"])}, "hold_s": 5},
    ]
    nudges = list(lines["nudge"])
    rng.shuffle(nudges)
    for k, (wx, wy, wz) in enumerate(wps):
        if k > 0:
            # Departure from waypoint k-1 is gated on Emil having caught up
            # (wait_for on the goto below); the nudge right before it fires
            # only when he is actually lagging.
            steps.append({"tool": "chat",
                          "args": {"message": nudges[(k - 1) % len(nudges)]},
                          "skip_if": within(near_r + 2), "hold_s": 2})
        # No wait_timeout_s: the gate never expires. A leader that departs
        # only when Emil has actually caught up cannot walk itself into the
        # completion box unaccompanied.
        step = {"tool": "goto", "args": {"target": f"{wx},{wy},{wz}"}, "hold_s": 25}
        if k > 0:
            step["wait_for"] = within(near_r)
        steps.append(step)
    steps.append({"tool": "chat", "args": {"message": rng.choice(lines["done"])},
                  "wait_for": within(near_r), "hold_s": 3})
    # Script over: keep yielding while the runner decides the rollout's fate.
    steps.append({"tool": "end_turn", "args": {}, "hold_s": 600})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"comment": f"companion script — stage {args.stage} rollout {args.rollout}",
         "default_hold_s": 20, "steps": steps}, indent=1))
    print(json.dumps({"name": name, "near_r": near_r, "script": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
