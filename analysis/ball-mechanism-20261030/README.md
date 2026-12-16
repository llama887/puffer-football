# Why the agents ignore a loose ball, and what an annealed touch reward does

October 28 – November 3, 2026.  Every comparison is between final checkpoints
on the same scenes and evaluation seed.  The raw results stay on Torch under
`/scratch/fyy2003/experiments/` (paths below).

## 1. What the policies do with a still ball (`plots/behaviour_tests.png`)

`scripts/trace_running.py` and `scripts/trace_confirm.py` play one checkpoint's
attack at difficulty 0.5 (128 episodes) and record, by ball phase, what the
policy wants and holds.  `trace_confirm.py --intervention` changes one thing:
`no_hold` releases any held direction the policy did not press again, and `fetch`
scripts the nearest attacker to run at a still ball.

- The ball is loose and still for 76–94% of steps.
- Players run in straight lines, but releasing the held direction does not stop
  it for trial 17 or the fixed-reference runs (only for the October 4 run):
  with the key cleared they press the same direction again.
- Moving only the ball around the nearest attacker barely changes its direction
  choice: 12–20% toward the ball against 12.5% chance (October 4: 23–31%).
- A scripted fetcher cuts dead-ball time to 48–57% and raises ball recoveries,
  but goals clearly rise only for one arm.

## 2. Reward or network? (`plots/drill_results.png`, `plots/network_check.png`)

The fetch drill (`--fetch-reward`, `FETCH_REWARD`) is a still ball, idle hidden
defenders and an episode that ends on the first attacker touch.  Fresh weights,
300M steps, three seeds per reward
(`/scratch/fyy2003/experiments/football-fetch-drill-20261030`).

| Reward | Episodes reaching the ball at the end, per seed |
|---|---|
| none | 2 / 1 / 6% |
| team potential (strict) | 1 / 1 / 0% |
| per-agent potential (strict) | 9 / 42 / 44%, rising and collapsing throughout |
| +1 for a touch, shared | 4 / 73 / 75% |
| +1 for a touch, to the toucher | 37 / 98 / 99% |

`scripts/ball_readable.py` trains the same network on direction-to-ball labels
(98% held-out, three seeds), and fits a linear probe on trained policies'
features (63–82%).  The network can read the ball; nothing paid it to.  Strict
potential shaping cannot change an action's true advantage, which fits the team
potential doing nothing and the per-agent potential never holding.

## 3. Annealed touch reward in full training (`plots/touch_reward.png`)

`TOUCH_REWARD=1`, `TOUCH_REWARD_ANNEAL_END=0.8` on trial 17's settings and seeds
(`/scratch/fyy2003/experiments/football-touch-reward-20261101`): +1 to an agent
that gains the ball from a loose ball or the other team, once per agent per
episode, linear to 0 at 80% of training.  Fixed benchmark goals (3 seeds, 256
episodes per cell), touch / trial 17:

| Difficulty | Fixed defender | Easy bot |
|---|---|---|
| start | 0.78 / 0.81 | 0.49 / 0.42 |
| 0.25 | 0.41 / 0.45 | 0.27 / 0.29 |
| 0.5 | 0.24 / 0.22 | 0.12 / 0.10 |
| 1.0 | 0.11 / 0.07 | 0.04 / 0.02 |

Seeds 0 and 2 still fetch after the reward is gone (recoveries 0.10 → 1.12 and
0.30 → 0.89 per episode; moved-ball test 13% → 32% and 12% → 20%); seed 1, whose
trial 17 counterpart already fetched, does not change.  Goals are a tie on the
easier scenes and a small gain on the hardest.

## 4. Why the ADR ranges stop (`scripts/adr_stuck.py`, `scripts/entropy8.py`)

The logged `adr/entropy` of runs built after the `opponent` setting was added
averages in that setting's zero width (log 0.001 = −6.9) unless the snapshot
pool is on, so compare runs with `entropy8.py`.  Over the eight scene settings
the touch run (−0.21) is as wide as trial 17 (−0.35).  Six settings reach
69–100% of their room; `ball_lateral` (0–3%) and `ball_distance` (9–31%) do
not.  Their edge tallies sit at 0.19–0.20 and 0.28–0.30 success: lateral tallies
fall to the 0.2 shrink bar about half the time and reach the 0.4 grow bar 2% of
the time.
