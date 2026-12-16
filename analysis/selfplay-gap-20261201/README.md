# Why ADR stops expanding, and why the policy cannot just play itself

December 1, 2026.  Checkpoints from the November `iw-push` runs: `b2` is seed 2's
best checkpoint (`football-selfplay-22897217-2/.../model_014800.pt`), `b6` seed
6's best (`football-selfplay-23410442-6/.../model_020800.pt`, the best push run),
`f6` seed 6's final checkpoint (`model_030729.pt`).  Raw results:
`/scratch/wz2445/experiments/autopsy-20261201/<label>.json`.

`scripts/autopsy.py` plays a checkpoint's attack against a defence on ADR scenes
(240 episodes) or in full 3000-step matches (30), and records how each episode
ends: goal, conceded, a goal kick (`wide`), corner, throw-in, free kick, penalty
or timeout, plus how long the ball lies loose and still (`dead`).  `match:3000` is
the stock kick-off with the scenes' physics (magnet off), not ending on goals or
out of play.

## 1. ADR's gate is the built-in bot, and the policy does not beat it

ADR widens a setting only when the attack scores against the probe defence at
that setting's edge, and the probe defence is the built-in bot at difficulty
0.05.  The policy does not beat that bot even on the start scene:

| goals per scene | start | difficulty 0.25 | difficulty 0.5 |
|---|---|---|---|
| vs idle defence (b2 / b6 / f6) | 0.78 / 0.75 / 0.80 | 0.79 / 0.82 / 0.80 | 0.75 / 0.84 / 0.68 |
| vs fixed defender | 0.76 / 0.70 / 0.82 | 0.79 / 0.90 / 0.76 | 0.67 / 0.87 / 0.73 |
| vs bot 0.05 | 0.38 / 0.48 / 0.51 | 0.33 / 0.49 / 0.45 | 0.20 / 0.29 / 0.16 |

- Against the bot 18–36% of scenes time out, 10–27% go wide and 6–21% go out
  for a throw-in.  Against no defence at all the attack scores only ~80%.
- The relative ADR rule then needs significant improvement at every edge; the
  runs stop improving by epoch 9–15k of 30.7k, after which the edges random-walk.
  The bot's bite check stays at 0.45–0.65, so the bot is never made harder.
- October runs that "expanded all the way" used a weak probe defence (random or
  the policy itself) or low thresholds, and those policies were worse.

The fixed defender, which rounds 1–4 were scored against, scores the same as
no defence (it regains the ball in ~5% of scenes).  Rounds 1–4 therefore
measured how well the attack beats an empty pitch, and picked checkpoints by
`vs_random`.  Scored against the bot during training, the ranking changes
(p2x, phid512, pprobe70 and pkeep ahead of push).

## 2. The learned defence fouls, because a foul ends the scene for free

Every scene ends at its first stoppage with no reward.  For the defence a foul
is therefore as good as winning the ball, and much easier.  Playing the
policy against itself:

| ended in a penalty (b2 / b6 / f6) | start | difficulty 0.25 | difficulty 0.5 |
|---|---|---|---|
| vs itself | 0.31 / 0.47 / 0.40 | 0.31 / 0.28 / 0.30 | 0.10 / 0.15 / 0.07 (+ free kicks 0.15 / 0.11 / 0.17) |
| vs bot 0.05 | 0.01 / 0.00 / 0.00 | 0.02 / 0.01 / 0.00 | 0.00 / 0.01 / 0.01 |

The defence presses sliding on almost every step, and in every foul probed
(`fk_probe`) it slid 0–2 steps before the whistle.  So the self-play defence
never learns to defend, the attack never has to keep the ball against a real
challenge, and it cannot beat the bot, which defends without fouling.  This is
the self-play half of section 1.

## 3. Why the policy cannot play full matches

Full 3000-step matches (magnet off):

| | vs itself (b2 / b6 / f6) | vs bot (b2 / b6 / f6) |
|---|---|---|
| ball loose and still | 82 / 89 / 94% | 90 / 93 / 94% |
| goals per match (both sides) | 0.8 / 0.7 / 0.4 | 0.13 / 0.13 / 0.27 |
| steps in a free kick | 15 / 42 / 41% | 2 / 3 / 3% |
| longest single set piece | 2649 / 2920 / 2996 steps | 1843 / 2867 / 2965 steps |

A set piece restarts only when its designated taker touches the ball
(`referee.cpp`), and the policy has never taken one: scenes end at the first
stoppage.  Its own free kicks, corners and goal kicks freeze the match for
thousands of steps; throw-ins and goal kicks that do get taken finish in ~26
steps.  Fouls from section 2 make free kicks common in self-play.

Most dead time is in normal play, though: 84–97% of steps in the bot matches
are normal play and the ball is still for 90–94% of them.  Tracing three bot
matches (b6, `setpiece_probe`), every 100-step dead stretch looked the same:

- a bot player stands 0.03–0.10 from the ball and the whole bot team has
  stopped moving.  With the magnet off the built-in AI walks up to the ball and
  never touches it, so the bot cannot be the opponent in full matches either.
- the policy's nearest player is 0.24–0.55 away and walking away from the ball
  (to 0.35–0.72 fifty steps later), pressing kicks, dribble and sliding as if
  it had the ball.  Scenes start with the ball next to an attacker; the policy
  never learned to go and get a ball that is far from everyone, which is the
  normal state of a full match.

## 4. Changes (branch `selfplay-gap`)

- `FOUL_REWARD` / `--foul-reward` (`puffer_env.foul_victim`, `foul_value`): a
  scene ending in a penalty pays the fouled team `FOUL_REWARD` (a goal) and a
  free kick after the other team's slide pays `FOUL_REWARD` times the fouled
  team's ball potential at the spot; the fouling team is charged as much.
  Infos report `attack_fouled`, `attack_penalty` and `defence_fouled`.
- `MATCH_FRACTION` / `--match-fraction`, `MATCH_STEPS`: that share of training
  episodes is a full self-play match from the kick-off (`adr.MATCH`), ending
  early once a set piece lasts 40 steps; infos report `match_*`.
- `scripts/pick_best.py`: picks each run's checkpoint by its in-training score
  against the bot and writes `autopsy.py` configs (bot, self-play, matches).
  `summarize.py` tabulates them; `chain.sbatch` runs both after a round.

## 5. Round 5 (queued 2026-12-01)

Push recipe with `HIDDEN_SIZE=512` (round 4's best arm, phid512, is the
control), seeds 0–2: `h5foul` (`FOUL_REWARD=1`) and `h5foulm` (`FOUL_REWARD=1`,
`MATCH_FRACTION=0.05`).  Report: `/scratch/wz2445/experiments/round5-score/report.txt`.

Results (scored 2026-12-02, `round5-score/report.txt`; best checkpoint by
in-training vs_bot, three seeds each):

| | vs bot, start | vs bot, d0.5 | vs itself, start: goal / penalty | full self-play match: ball dead |
|---|---|---|---|---|
| phid512 (control) | 0.41 (0.40/0.41/0.42) | 0.25 | 0.36 / 0.42 | 91% |
| h5foul | 0.54 (0.57/0.52/0.54) | 0.21 | 0.74 / 0.00 | 83% |
| h5foulm | 0.55 (0.68/0.57/0.39) | 0.22 | 0.72 / 0.00 | 90% |

The foul fix removes the penalties and raises the score against the bot at
the start scene by 0.13 on every seed, but not at difficulty 0.5, and final
checkpoints fall back to 0.40-0.43.  Without fouls the self-play defence
barely defends: its own attack scores 0.72-0.74, near the ~0.8 against no
defence.  The 5% of matches changed little.

Round 6 (queued 2026-12-07, foul-fix recipe, control h5foul): `h6poss`
(`POSSESSION_POTENTIAL=0.2`, pays the team winning the ball) and `h6bot`
(`ADR_PROBE_FRACTION=0.5`, half of training against the bot).  Report:
`/scratch/wz2445/experiments/round6-score/report.txt`.

Round 6 results (scored 2026-12-08, `round6-score/report.txt`):

| | vs bot, start | vs bot, d0.5 | vs itself, start: goal | self-play match: ball dead | vs bot match: goal difference |
|---|---|---|---|---|---|
| h5foul (control) | 0.54 | 0.21 (0.17/0.27/0.20) | 0.74 | 83% | +0.02 |
| h6poss | 0.52 | **0.33** (0.33/0.30/0.36) | **0.63** | **59%** | **+0.40** |
| h6bot | 0.56 | 0.29 (0.36/0.15/0.36) | 0.83 | 79% | +0.03 |

`POSSESSION_POTENTIAL` is the first change that helps beyond the start scene:
+0.12 at difficulty 0.5 on every seed, a defence that concedes less to its own
attack, much less dead ball in full matches, and final checkpoints that keep
0.50 at the start scene (h5foul falls to 0.40).  ADR still barely expands
(ball distance at most 0.23-0.41 of 1.0 in every run).

Round 7 (queued 2026-12-08, h6poss recipe, control h6poss): `h7pb`
(`POSSESSION_POTENTIAL=0.2`, `ADR_PROBE_FRACTION=0.5`) and `h7poss4`
(`POSSESSION_POTENTIAL=0.4`).  Report: `/scratch/wz2445/experiments/round7-score/report.txt`.

Round 7 results (scored 2026-12-09, `round7-score/report.txt`): neither arm
beats h6poss at the best checkpoint (vs bot start / d0.5: h7pb 0.43 / 0.27,
h7poss4 0.48 / 0.29, h6poss 0.52 / 0.33).  Adding bot training (h7pb) again
left one weak seed.  h7poss4 (`POSSESSION_POTENTIAL=0.4`) has the best final
checkpoints (0.57 at the start) and the widest ADR ranges.

ADR ranges at the end of training, as the share of each setting's full range
(mean over the eight scene settings and the seeds; 0.03 at the start):

| | push | phid512 | h5foul | h6poss | h7poss4 |
|---|---|---|---|---|---|
| mean coverage | 0.18 | 0.22 | 0.20 | 0.26 | **0.32** |
| ball distance | 0.14 | 0.10 | 0.10 | 0.18 | 0.22 |
| attackers ahead | 0.10 | 0.17 | 0.14 | 0.22 | 0.47 |
| held share | 0.13 | 0.27 | 0.20 | 0.37 | 0.50 |

Push stops widening by epoch ~15k (0.16 then 0.18 at 30k); h7poss4 is still
widening at 30k (0.27, 0.31, 0.33 at 20k, 25k, 30k).

Round 8 (queued 2026-12-11, control h7poss4 and h6poss): `h8p4x2`
(`POSSESSION_POTENTIAL=0.4`, 2B steps) and `h8poss6` (`POSSESSION_POTENTIAL=0.6`).
Report: `/scratch/wz2445/experiments/round8-score/report.txt`.

Round 8 results (scored 2026-12-11, `round8-score/report.txt`): neither arm
beats h6poss or h7poss4 by more than the seeds differ.

| | h6poss | h7poss4 | h8p4x2 | h8poss6 |
|---|---|---|---|---|
| vs bot start, best / final | 0.52 / 0.50 | 0.48 / 0.57 | 0.59 / 0.44 | 0.50 / 0.44 |
| vs bot d0.5, best / final | 0.33 / 0.19 | 0.29 / 0.21 | 0.31 / 0.16 | 0.35 / 0.23 |
| self-play d0.5 goals, best | 0.22 | 0.24 | 0.20 | 0.55 |
| ADR mean coverage at the end | 0.26 | 0.32 | 0.19 | 0.23 |

Twice the steps did not widen ADR.  h8p4x2's mean coverage is 0.19, 0.19,
0.22, 0.22, 0.22, 0.20 at epochs 10k to 60k: ball distance grows to 0.33 of
its range while held share falls from 0.23 to 0.  Its schedules stretch with
the run (the touch anneal ends at 80% of 2B steps), so its epoch 30k is not
h7poss4's.  With `POSSESSION_POTENTIAL=0.6` the attack scores 0.55 against
its own defence at d0.5 (0.20-0.24 in the other arms) and no more against
the bot, so the defence is weaker.  Between 0.2 and 0.6 the possession
potential has no more to give.

How far a score moves by chance: one checkpoint (h8poss6 seed 0, best)
scored again on the same 240 scenes with 30 workers instead of 14, which
changes the engine's episode order, gave bot start 0.48 (0.50), self start
0.70 (0.75) and self d0.5 0.61 (0.59).  Differences of 0.02-0.05 between
single runs are noise; the arms above differ by about that.

What a fully self-playing policy still needs after the foul fix, in order:
scenes that start with the attack's own set piece (free kick, corner, goal
kick, throw-in) so the taker learns to take it; scenes with the ball far from
every player, so both sides learn to fetch it; and an ADR gate that does not
rely on the built-in bot, which stops working once the ball is loose.

## 6. Merged with main (2026-12-16)

Branch `selfplay-gap` now holds origin/main 90b193c (the merge commit lists
what was combined and how it was checked).  For this line of runs:

- The launcher's scenes changed by default: `KEEPER_MARGIN=0.10` and
  `ADR_HEAD_START_MIN=0.10` start the attack nearer a loose ball than the
  keeper and the nearest defender.  Rounds 1-8 ran without them; pass both
  as empty strings to train on those scenes.  Evaluation scenes and
  `autopsy.py` scores are unchanged: 720 episodes of a round 8 checkpoint
  come out identical before and after the merge.
- main has its own payment for fouls, `PENALTY_VALUE`: the attack's penalties
  only.  `FOUL_REWARD` also pays free kicks after a slide, to either team.
  The trainer refuses the two together.
- `FSP_DEFENCE_FRACTION` (the learner defends against an older snapshot's
  attack; needs `ADR_PROBE_DEFENCE=pool`) aims at the weak defence of
  section 5, and `ADR_RULE=ratio` at the stalled ranges.  Neither has been
  run on this recipe.
- The repo's engine is still the 2026-09-10 build, which plays these
  scenes identically to one built from this tree
  (`/scratch/wz2445/engine-main-20261216`; pass it as `ENGINE_DIR` for
  `PITCH_SCALE_LADDER` or 16 and more directions).
- The trainer itself changed too: main's boundary GAE trains on the last
  step of every 32-step segment, which earlier runs masked out.  A run on
  this branch therefore differs from rounds 1-8 in more than its scenes, and
  needs its own control.

Round 9 (queued 2026-12-16, on this merge; controls h7poss4 and h6poss from
the earlier code): `h9base` (the h7poss4 recipe unchanged: push,
`HIDDEN_SIZE=512`, `FOUL_REWARD=1`, `POSSESSION_POTENTIAL=0.4`, on the new
default scenes) and `h9ratio` (the same with `ADR_RULE=ratio`), seeds 0-2.
h9base is the control for later rounds; h9ratio asks whether main's ratio
rule widens the ranges that stalled at 0.19-0.32 coverage.  Report:
`/scratch/wz2445/experiments/round9-score/report.txt`.
