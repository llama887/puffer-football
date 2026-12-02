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
