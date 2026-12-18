# Evals — Emil with Clef driving and the LLM thinking

Emil is three parts that fail differently, so the evals are layered: the
cheap layers say *which part* is weak, the closed loop says *whether he can
do it*. An outcome number alone cannot tell a blind eye from a deaf policy
from a lying thought lane.

| part | job | eval |
|---|---|---|
| eye (`bot/src/eye.rs`) | render what he sees | indirect — frame cases are real renders |
| Clef | pick one control per step | layers 1, 2, 3a, 4 |
| thought lane (LLM) | say what he wants, in plain words | layer 3b |
| the link | Clef following the LLM | layer 3a |

All of it lives here; results go to `eval/results/` (gitignored).

## Layer 1 — behaviour metrics from episodes (`clef_metrics.py`)

No GPU, seconds. Reads the `clef` rows every step logs and reports what the
body actually did: effect rate (acting steps that changed something), waste
(blocked steps, swings at nothing, dropped digs, failed pillars, abandoned
chat), stuck runs (≥3 identical failing steps), dithering (a turn undone by
the opposite turn), wait share, Clef's confidence, latencies, blocks broken
and placed, metres moved, deaths, chat answered and how fast.

    eval/clef_metrics.py                 # newest Clef episode
    eval/clef_metrics.py --last 5

Health, food, hotbar and what the crosshair is on are drawn into the frame
(`bot/src/hud.rs`), not written in the state text; each `clef` row logs the
same facts in words as `hud`, which is what the evals read.

It describes; it does not grade. An unclassified outcome string is listed so
new bot wording shows up instead of silently miscounting.

## Layer 2 — Clef on frozen frames (`clef_frames.py`, `clef_label.py`)

Deterministic, ~0.6 s per case. Each case in `eval/frames/<id>/` is one real
decision: the exact PNG and state text Clef was shown, the menu as sent, and
labels.

- **auto** cases (`clef_frames.py seed-auto`): `wrong` = controls that
  provably do nothing in that state — attack with the crosshair on nothing,
  re-selecting the selected slot, pillar or use with an empty hand. Facts,
  not taste.
- **human** cases (`clef_label.py`, a page on http://127.0.0.1:8790):
  `acceptable` / `wrong` sets a person chose. Clef's own choice is hidden
  while labelling so it can't anchor the label. What counts as acceptable is
  Simon's call — this half of the set is the only place good play is defined.

`clef_frames.py run` scores the served Clef (top-1 in acceptable / in wrong,
probability mass on each) and replays every case against the probabilities
logged live — the same model on the same input must agree with itself, so
drift there means the serve or the request changed. `--menu file.json`
rewords the options to test menu wording; `compare A B` diffs two runs. This
is the gate for menu changes, state-text changes, quants and Clef-flash.

If Clef is ever fine-tuned on Emil's data, these frames are held out.

## Layer 3a — does Clef follow the LLM? (`clef_steer.py`)

Same frame, only the LLM's line swapped (the standing goal — or the older
thoughts list with `--format thoughts`): removed, then ten plain-words intents
("look down at the ground", "break the block in front of you", "wait") whose
matching controls are their literal meaning. Reports per intent the lift in
probability on the matching controls, the hit rate, the total shift, and
(`--stale`) the lift when the same intent is two minutes old.

First run (2026-10-03, 8 frames): mean lift +0.55, hit 82%; a 2-minute-old
goal pulls almost as hard as a fresh one (Clef does not discount stale intent).

## Layer 3b — is the thought lane grounded? (`thought_check.py`)

For sampled thoughts/goals, the record since the previous one (every control
and outcome, events, HUD) goes to a judge model (the local serve), which
lists the factual claims and marks each supported / contradicted /
unverifiable. Intent is never scored. Never send `response_format` to the
local serve — structured outputs with its MTP spec decode crash the engine.

## Layer 4 — closed-loop drills (`clef_drills.py`)

The whole stack in a fresh sandbox world per rollout, scored by world truth
over rcon (train/stages/run_stages.sh). Each drill's goal arrives as one
player's chat line — the only way to give him intent that does not teach.

- `motor`: one body link each — break a post 7 blocks away, walk to a gold
  block, dig down three, pillar up four.
- `task`: existing stages whose predicates need no tool surface or
  companion — hang a door, a zombie 1v1, seal a shelter.

Per stage: completion rate (scaffolding failures excluded), clean completion
(guards ok), median seconds and Clef steps to completion, and layer-1
behaviour over the rollouts. Results go to `eval/results/drills-<ts>/`, never
the training results tree. Score by seconds, not turns; use ≥8 rollouts and
fixed seeds before comparing two versions.

    eval/clef_drills.py --suite motor --rollouts 8
    eval/clef_drills.py --summarize eval/results/drills-<ts>

Clef serves one decision at a time: a drill next to a live Emil halves both
step rates.
