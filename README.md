# Puffer Football

Puffer Football is a high-throughput, headless, multi-agent fork of
[Google Research Football](https://github.com/google-research/football) for
self-play with [PufferLib](https://github.com/PufferAI/PufferLib). It keeps the
original game and adds a vectorized 22-agent environment, training on
automatically randomized scenes (ADR), policy evaluation, and Torch/Slurm
jobs.

## Setup with UV (recommended)

The tested Python version is 3.10. On Ubuntu/Debian, install the native build
dependencies first:

```shell
sudo apt-get update
sudo apt-get install -y git cmake build-essential pkg-config \
  libgl1-mesa-dev libegl1-mesa-dev libglu1-mesa-dev \
  libsdl2-dev libsdl2-image-dev libsdl2-ttf-dev libsdl2-gfx-dev \
  libboost-all-dev
```

Then install the project into a repo-local UV environment:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/llama887/puffer-football.git
cd puffer-football

uv python install 3.10
uv venv --python 3.10
source .venv/bin/activate

# Install valid dependencies and this editable package with UV first.
uv pip install 'pip<24' 'setuptools==65.5.0' 'wheel==0.38.4' \
  'numpy<2' pygame opencv-python psutil absl-py \
  'gymnasium>=0.29.1' 'pufferlib>=3.0,<3.1'
CMAKE_ARGS='-DCMAKE_POLICY_VERSION_MINIMUM=3.5' \
  uv pip install --no-deps --no-build-isolation -e .

# gym 0.21 has invalid legacy metadata that UV intentionally rejects, so it
# must be installed last and is the only dependency installed through pip.
python -m pip install --no-build-isolation 'gym==0.21.0'
```

The last command compiles the C++ game engine and may take several minutes.
Verify the installation with:

```shell
python -m gfootball.env.puffer_env_test
python -m gfootball.examples.benchmark_fast_mode --steps=500 --repeats=3
```

### Torch HPC

On NYU Torch, the setup script creates a repo-local UV `.venv` that inherits
the already validated `football-fast` CUDA/PufferLib environment. This avoids
duplicating the large Torch/CUDA stack under the scratch quota. UV owns the
venv, and the setup script links this checkout into it as editable source:

```shell
cd /scratch/$USER/repos/football
bash scripts/setup_uv_hpc.sh
sbatch sbatch/test_fast_env.sbatch
```

Set `TOOLCHAIN_PREFIX=/path/to/environment` if the validated environment is
somewhere other than `/scratch/$USER/.conda/envs/football-fast`.

Future evaluation and training jobs use this `.venv` automatically:

```shell
sbatch sbatch/evaluate_policy.sbatch /path/to/checkpoint.pt
sbatch sbatch/train_regularized.sbatch
```

## About the upstream environment

The base environment is an RL environment built on the open-source Gameplay
Football game. It was created by the Google Brain team for research purposes.

Useful links:

* [Run in Colab](https://colab.research.google.com/github/google-research/football/blob/master/gfootball/colabs/gfootball_example_from_prebuild.ipynb) - start training in less that 2 minutes.
* [Google Research Football Paper](https://arxiv.org/abs/1907.11180)
* [GoogleAI blog post](https://ai.googleblog.com/2019/06/introducing-google-research-football.html)
* [Google Research Football on Cloud](https://towardsdatascience.com/reproducing-google-research-football-rl-results-ac75cf17190e)
* [GRF Kaggle competition](https://www.kaggle.com/c/google-football) - take part in the competition playing games against others, win prizes and become the GRF Champion!


We'd like to thank Bastiaan Konings Schuiling, who authored and open-sourced the original version of this game.


## Quick Start

### In colab

Open our example [Colab](https://colab.research.google.com/github/google-research/football/blob/master/gfootball/colabs/gfootball_example_from_prebuild.ipynb), that will allow you to start training your model in less than 2 minutes.

This method doesn't support game rendering on screen - if you want to see the game running, please use the method below.

### Using Docker

This is the recommended way for Linux-based systems to avoid incompatible package versions.
Instructions are available [here](gfootball/doc/docker.md).

### On your computer

#### 1. Install required packages
#### Linux
```shell
sudo apt-get install git cmake build-essential libgl1-mesa-dev libsdl2-dev \
libsdl2-image-dev libsdl2-ttf-dev libsdl2-gfx-dev libboost-all-dev \
libdirectfb-dev libst-dev mesa-utils xvfb x11vnc python3-pip

python3 -m pip install --upgrade pip setuptools psutil wheel
```

#### macOS
First install [brew](https://brew.sh/). It should automatically install Command Line Tools.
Next install required packages:

```shell
brew install git python3 cmake sdl2 sdl2_image sdl2_ttf sdl2_gfx boost boost-python3

python3 -m pip install --upgrade pip setuptools psutil wheel
```


#### Windows
Install [Git](https://git-scm.com/download/win) and [Python 3](https://www.python.org/downloads/).
Update pip in the Command Line (here and for the **next steps** type `python` instead of `python3`)
```commandline
python -m pip install --upgrade pip setuptools psutil wheel
```


#### 2. Install GFootball
#### Option a. From PyPi package (recommended)
```shell
python3 -m pip install gfootball
```

#### Option b. Installing from sources using GitHub repository 
(On Windows you have to install additional tools and set an environment variable, see 
[Compiling Engine](gfootball/doc/compile_engine.md#windows) for detailed instructions.)

```shell
git clone https://github.com/google-research/football.git
cd football
```

Optionally you can use [virtual environment](https://docs.python.org/3/tutorial/venv.html):

```shell
python3 -m venv football-env
source football-env/bin/activate
```

Next, build the game engine and install dependencies:

```shell
python3 -m pip install .
```
This command can run for a couple of minutes, as it compiles the C++ environment in the background.
If you face any problems, first check [Compiling Engine](gfootball/doc/compile_engine.md) documentation and search GitHub issues.


#### 3. Time to play!
```shell
python3 -m gfootball.play_game --action_set=full
```
Make sure to check out the [keyboard mappings](#keyboard-mappings).
To quit the game press Ctrl+C in the terminal.

### Fast headless self-play with PufferLib

Install the optional interface and create a CPU-vectorized environment:

```shell
python3 -m pip install -e '.[pufferlib]'
```

```python
from gfootball.env.puffer_env import make_vector_env

env = make_vector_env(num_envs=8, num_workers=8)
```

Each match exposes all 22 players as Puffer agents with four stacked 115-float
observations and the default 19-action set. Every episode is an automatic
domain randomization (ADR) scene, `gfootball/scenarios/11_vs_11_adr.py`: eight
settings drawn from ranges the trainer grows and shrinks (see
[ADR](#automatic-domain-randomization-adr)); without them the env plays the
start scene, a carrier at the ball 0.1 from the goal line with one blocker in
front. Headless fast mode preserves the original ten physics phases while
skipping trace, video, dump, animated officials, redundant Python copies, and
unused bot tactics. The ADR scenes also disable movement magnetism,
automatic pass/shot aiming and power, and automatic standing interference.
Stock scenarios and rendered evaluation keep the original features.

#### Training on Torch

`sbatch/train_selfplay.sbatch` runs recurrent shared-policy PPO self-play on
ADR scenes.  It asks for 48 CPUs and one GPU of any type (Torch allows 48
CPUs per L40S-class GPU, only 32 per H100) and runs `CPUs - 2` environment
workers (46).  Its defaults are the entity-observation transformer with the
September 29 tuning study's trial-3 settings, which every run since October 2
has used.  Submit it as an array to train one seed per task; single-seed
results on this task are inside the seed noise:

```shell
cd /scratch/$USER/repos/football
sbatch --array=0-2 --account=<account> \
  --export=ALL,TOTAL_TIMESTEPS=5000000000,SEED_BASE=20261002 \
  sbatch/train_selfplay.sbatch
```

Queue times differ a lot between Slurm accounts.  `--test-only` prints an
estimated start without submitting, so check each account you can use first:

```shell
for A in <account> <account> ...; do
  sbatch --test-only --account=$A --cpus-per-task=48 --gres=gpu:1 \
    --time=24:00:00 --wrap=true 2>&1 | tail -1
done
```

`sbatch/smoke_train.sbatch` trains seven epochs on CPUs only, with an
evaluation every three, to check the whole loop end to end.

The policy loss is Eq. 6 of Sokota, Vinitsky et al., "Scalable Decision
Making for Games of Imperfect Information" (arXiv 2511.07312): PPO's clipped
surrogate plus `PAST_KL_COEF` (0.1) x KL(pi || pi_data), pi_data being the
policy that collected the rollout (every stored step keeps the distribution
its action was sampled from), plus alpha_t x KL(pi || uniform) with alpha_t
= `UNIFORM_KL_BASE_COEF` (0.05) / t^`UNIFORM_KL_POWER` (0.3), t the number of
training epochs so far.  KL(pi || uniform) is log(19) minus the entropy, so
it is an annealed entropy bonus, and `ENT_COEF` (a constant one on top) is 0
by default.  Each KL, and `uniform_kl_coef` (alpha_t), is logged.

Every setting is an environment variable passed with `--export=ALL,...`.
The throughput-related ones (defaults in brackets):

| Variable | Meaning |
|---|---|
| `ENVS_PER_WORKER` [1] | matches stepped by each worker process |
| `GRAPH_UPDATE` [1] | capture one whole-rollout PPO step (forward, loss, backward, clip, Adam) as a CUDA graph per rollout and replay it `UPDATE_EPOCHS` times |
| `GRAPH_ACTOR` [1] | replay the acting forward and sampling as one CUDA graph (when the trainer acts for the matches) |
| `OVERLAP_COLLECTION` [1] | keep the environments stepping while the update runs (data at most one update stale; the stored log-prob keeps PPO's ratio exact) |
| `COMPILE` [0] | `torch.compile` the BPTT forward; redundant with the graphed update |
| `GPU_FILLER` [1] | keep reported GPU utilization up with a single-block spin kernel on a side stream |
| `ACTING_LAG` [0.6] | share of an epoch's steps that the policy before the current one played (0 to below 1), by matches that act for themselves |

##### What runs where

| Part | With a GPU (default) | `--device cpu` |
|---|---|---|
| Matches | CPU | CPU |
| Choosing actions | CPU, in each match's own process | same |
| PPO gradients and Adam | GPU, hand-written kernels in one CUDA graph | CPU, `entity_trainer.cpp` |

Matches choose their own actions (`--worker-actors`,
`gfootball/env/match_actors.py`) so that none waits for a round trip to the
GPU at every step.  This needs the entity transformer of width 64, factored
actions and a CPU with AMX; otherwise the trainer acts for all matches on its
device, as with `--no-worker-actors`.  Training without a GPU needs AMX too;
PyTorch takes 11 to 18 times as long for the same update.  Give every
trainer cores of its own: two of its threads on one core halve its speed.

Trained samples per second with the entity transformer, LSTM 256, 2 update
epochs of 4 minibatches and 20% probes:

| Setup | Before | Now |
|---|---|---|
| One trainer, one L40S + 48 CPUs | 58k | 955k |
| Four trainers sharing one L40S + 48 CPUs, total | 93k | 939k |
| One trainer, 24 CPUs, no GPU | 3.4k-3.7k | about 150k |

The GPU rows are `scripts/perf/bench_train.sh`; the CPU row is real runs.
They use an engine built with `scripts/perf/build_engine.sh` for AVX-512 and
from a profile of played matches (`SNAPSHOT`); the plain CMake build runs on
any x86-64 CPU and is slower.

##### What keeps it correct and fast

Rules are checks here, not comments: `scripts/checks/comments.py` fails on a
comment in the fast trainer's files, and on more comment lines than there are
now in any other file.

| What must stay true | What checks it |
|---|---|
| No match acts with half-written weights | `scripts/checks/model/Weights.tla` |
| An epoch is one segment of every match, as old as `--acting-lag` says, and nothing overwrites it while it is read | `Segments.tla`, `match_actors_test.py`, `ppo_kernels_test.py` |
| The CPU trainer's threads do every job once and never sleep through one | `Meeting.tla`, `Schedule.tla` |
| Hand-written networks and gradients are PyTorch's | `ppo_kernels_test.py` (GPU), `cpu_ppo_test.py`, `match_actors_test.py` |
| The engine's shortcuts choose what the full calculation chooses | an engine built with `-DGFOOTBALL_CHECK=ON` does both and stops where they differ |
| Nothing waits for the GPU, allocates or sleeps where it runs all the time | `scripts/checks/hot_paths.py` |
| The hand-written networks stay well ahead of PyTorch | `scripts/checks/speed_budget.py` |

`bash scripts/checks/run.sh` runs the lints and the models in about a minute
(it needs g++, Java 11 and Python 3) and so does every pull request.  The
tests, the checking engine and the speed budget need the engine, an AMX CPU or
a GPU, so they are run by hand.

The older measurements below are of simple115 with the MLP, for which the
trainer still acts.

Steady-state trained samples per second, one L40S + 48 CPUs, simple115 with
the MLP (`--benchmark-epochs`, evaluation excluded; measured before ADR, on
the old level-0 scenes):

| Workers x matches per worker | Trained samples/s | Peak memory |
|---|---|---|
| 46 x 1 (default) | 121k-126k | 6 GB |
| 46 x 2 | 130k | 12 GB |
| 46 x 4 | 127k | 17 GB |
| 46 x 8 | 109k | 28 GB |
| 92 x 1 | 99k | 10 GB |
| 46 x 16 | 98k | 50 GB |
| before the graphed update and overlap, 46 x 1 | 65k | 9 GB |

With whole-rollout steps (the update graph captured once per layout
capacity and replayed), 46 x 1 trains 121k-124k samples/s at 7, 16 or 32
`UPDATE_EPOCHS` alike: the update overlaps collection completely, so more
optimizer steps per rollout cost no throughput.  `OBSERVATION=entities` with
the MLP runs at the same speed.  `NETWORK=transformer` is update-bound: 85k
samples/s at 7 update epochs, 39k at 16 (one whole-rollout step is ~47 ms
of attention in bfloat16 against ~260 ms to collect a rollout).

More matches than CPUs gains at most a few percent, because collection
(~275k steps/s) already outruns the update, and a bigger batch grows the
update with it; more worker processes than CPUs is slower.  More matches also
means a bigger batch and more optimizer steps per epoch, which changes
learning, not just speed.

Every optimizer step trains on the whole rollout (one 32-step segment per
agent, ~0.6 GB on the GPU at 46 matches), so there is no minibatch size:
`UPDATE_EPOCHS` is the number of optimizer steps per rollout.  The LSTM runs
each training window as one packed cuDNN call: segments are cut at episode
ends into pieces that each start from zero memory, exactly as the actor saw
them.

With `ANNEAL_LR=1` the learning rate anneals on a cosine over training
progress (agent steps done / `TOTAL_TIMESTEPS`), reaching exactly zero at the
end; the default keeps it constant.  It lives in a GPU tensor updated in
place, so the graphed update follows it.

#### Observation and network

`OBSERVATION=entities` (the default) replaces egocentric simple115v2 with
per-entity rows (`gfootball/env/entity_observation.py`) in a normalized
egocentric frame: the ball and all 22 players as offsets and distances from
the agent, velocities, who has the ball, keepers, offside positions and
tiredness, plus offsets from the agent to both goals and both touchlines, its
held sticky buttons (direction, sprint, dribble), the game mode and the steps
left before the episode times out.  No feature is an absolute pitch position;
axes stay aligned with the pitch (+x toward the attacked goal) because the
movement actions are pitch directions.
`NETWORK=transformer` (the default; needs `OBSERVATION=entities`)
replaces the MLP trunk with two self-attention layers over the player, ball
and context tokens, masked to present players and independent of player
order; the LSTM and heads are unchanged.  No actions are masked: the engine
buffers a kick press for up to 20 steps and it steers the player to the ball
meanwhile, so no kick is provably a no-op from the observation.

#### Reward shaping

`BALL_POTENTIAL=k` adds potential-based reward shaping on the ball's progress:
every step pays `gamma * Phi(s') - Phi(s)` with `Phi = k * (1 - d)`, where `d`
is the ball's distance to the centre of the goal that side attacks (x in
[-1, 1], y converted to the same physical units), and `Phi = 0` in the
absorbing state.  On the centre line this is `k * x`; off it, carrying the
ball in from the wing pays, where an x-only potential paid a straight run
wide of the posts as much as one between them.  The other team gets exactly
`-Phi`, so shaping is zero-sum like the score, and by Ng, Harada and Russell (1999,
Theorem 1) it leaves the optimal policy unchanged.  The trainer's `--gamma`
is used for the whole potential difference; it must match PPO's discount for
that guarantee.  Rewards are stored unclipped: clipping to [-1, 1] would cut
the terminal refund of the potential and break the cancellation.  Thus the
**discounted** sum of shaping rewards is exactly `-Phi(initial_state)`
regardless of trajectory or outcome.  This preserves the underlying
discounted objective; it does not guarantee PPO convergence or faster
learning.  Evaluation never uses shaping.

`PLAYER_POTENTIAL=k` additionally shapes the distance of the closest teammate
to the ball (including the goalkeeper, ignoring absent players), in pitch
half-length units with the engine's x/y scales accounted for.  Unlike the
ball term it is not zero-sum.  It defaults to zero.  See
[Ng, Harada and Russell (1999)](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf).
`PLAYER_POTENTIAL_FADE_SPEED=v` fades the player term to zero as the ball's
speed reaches `v` (ball-direction units: a dribbled ball stays under about
0.27, a struck one is about 1), so a kick costs no potential.

#### Automatic domain randomization (ADR)

Training scenes come from automatic domain randomization (OpenAI, "Solving
Rubik's Cube with a Robot Hand", 2019, Section 5; `gfootball/adr.py`).  Eight
scene settings each get a range that starts at the start scene, a single
value for every setting except the ball's lateral position, which starts at
+-0.08, wider than the posts (+-0.044), so the carrier has to angle in from
the first episode.  The settings are ball
distance from the goal line, ball lateral position, goal-side blockers, fetch
distance to a still ball, the defence's head start in the race for it,
attackers ahead of the ball, how far the formations are from packed around
the ball (0) toward real match formations (1), and the share of players
already holding a direction.  Every training episode draws each setting
uniformly from its range, so easy scenes stay in the mix.  Every episode
ends as soon as the ball goes out of play: with the magnet off the engine
never completes a set piece for agent-controlled players, so a goal kick,
corner or throw-in would otherwise freeze the match until the timeout.

`KICK_HOLD_STEPS=k` makes one kick press count as `k` held steps.  The engine
sets a kick's power from how long its button is held (100 ms per env step)
and an agent's press lasts one step, so a single press gives a shot power of
about 0.15 of full; trained policies almost never press twice in a row, so
their kicks are weak.  With `k` > 1 the same button is pressed for the agent
on the next `k - 1` steps whatever it chooses (its direction is sticky, so
the aim holds); 5, the most before the engine fires a held kick by itself,
gives about 0.63.  The evaluation pools, `scripts/attack_vs_defence.py
--kick-hold` and the trace script use the same rule
(`gfootball/env/kick_hold.py`).  Forcing every kick to wait `k` steps cost
more than it gained against trained defenders (2026-10-21, `pr3-hold`), so
`POWER_KICKS=1` instead adds four actions after the 19 default ones
(`power_long_pass`, `power_high_pass`, `power_short_pass`, `power_shot`, 23
actions in all): each presses its kick for 5 held steps (full power) while
the default kicks stay quick single presses, so the policy chooses.  The
engine only ever receives the 19 default actions, snapshots load with their
own action head, and the scoring scripts handle either.  `WIDE_PRACTICE_FRACTION=f` draws that share
of training (non-probe) episodes' `ball_lateral` over ±1.6 one-kick reaches
(`adr.WIDE_PRACTICE_REACHES`), so balls one kick cannot score from are
practised whatever the lateral range; infos mark them `wide_practice`.

`DIRECTIONS=16` adds a movement direction between every two of the default
eight (`right_top_right`, `top_top_right`, ... 22.5° apart; 27 actions, 31
with power kicks), and a kick goes along the held direction, so kicks can
aim 16 ways too.  The stock engine does not have them: build an engine with
the eight extra cases in `game_env.cpp` and `ai.cpp` and point `ENGINE_DIR`
at the directory holding that `gfootball_engine`, which the launcher puts
ahead of the repo's on `PYTHONPATH` (the env refuses `directions=16`
otherwise).  The entity observation keeps its size: an in-between direction
shows as 0.5 on each of the two default directions it lies between.

`DIRECTIONS=32`, `48` or `64` (with `FACTORED_ACTIONS=1`) put more
directions between those 16 (11.25°, 7.5° or 5.625° apart), so kicks can be
aimed between them. With 16, a shot from 15–20 m can only go at the
centre of the goal (where the keeper stands) or outside a post. The extra
directions have no engine action of their own: the engine needs
`game_direction_angle` (`game_env.cpp`: action 1000 + k holds the direction
k/5760 of a turn), and the env presses them by angle
(`kick_hold.angle_code`, `puffer_env.press_engine_directions`). With the
magnet off a shot flies along the held direction exactly
(`AI_GetShotDirection` with no auto-direction), so the angle is the aim.
They show on the sticky buttons as their share of the two default
directions they lie between. With `DIRECTION_HARMONICS` the head adds the
order-16 term to the Fourier series. That term picks a direction within
each 22.5° sector, while the low orders keep the direction choice smooth.

`LATERAL_SCALING=reach` couples the lateral position to the distance.  With
the magnet off a kick goes along the pressed direction (straight or a ~37°
diagonal), so one kick scores from |y| up to about `0.044 + 0.49 * distance`
(`adr.one_kick_reach`): a lateral edge that is easy 0.3 from the goal line
is out of reach 0.1 from it, and probes at that edge, which draw the
distance at random, mix the two.  Under `reach`, a training scene's
`ball_lateral` is its y at 0.1 from the goal line, scaled by
`one_kick_reach(distance) / one_kick_reach(0.1)` (`adr.ball_y`), so an edge
is the same share of one-kick reach at every distance.  ADR, its logged
ranges and the test difficulties are unchanged (test scenes always place
the ball at `ball_lateral` itself, so scores compare across runs); the bot
checks on training's ranges place it as training does.  The default,
`absolute`, puts the ball at `ball_lateral`.

`ADR_PROBE_FRACTION` (0.2) of episodes are probes: one setting is pinned at
one edge of its range, and the attack plays against the probe defence, whose
rows are hidden from training.  Every `ADR_BUFFER_SIZE` (64) probes at an
edge make a tally, and `ADR_RULE` decides whether the edge moves one step:

- `relative` (the default): each tally is compared with the edge's
  reference tally (one-sided two-proportion z-test at `ADR_SIGNIFICANCE`,
  0.05): the first tally at its position, kept until the edge moves.  A
  fixed reference lets slow, steady gains add up; against the previous
  tally (runs on 2026-10-28) they were too small to show from one tally to
  the next, and the ranges stayed far narrower than the absolute rule's.  A significant gain of at least `ADR_MIN_IMPROVEMENT` (0.15) moves
  the edge outward; a smaller or insignificant gain leaves it; a
  significant decline moves it inward (and so, with `ADR_PATIENCE` above 0,
  do that many tallies in a row without a significant gain; 0, the
  default, keeps a flat edge where it is).  After a move the next tally is
  the new reference, so a harder new edge is not judged against the easier
  old one; a decision the edge cannot act on (at a limit or the start
  range) makes that tally the reference.  An edge grows when the policy is
  clearly getting better at it, whatever its success rate, instead of
  waiting for a fixed bar that other settings may keep it under.  A bot
  raise clears the reference tallies.  (With patience 4, runs on 2026-10-27
  pulled almost every range back to the start scene: gains between
  consecutive 64-probe tallies are rarely significant, so edges kept
  shrinking.)
- `absolute`: a success rate of at least `ADR_HIGH_THRESHOLD` (0.6) moves
  the edge outward, at most `ADR_LOW_THRESHOLD` (0.3) inward.

Either way an edge never moves inside its start range or past its limits.
The ADR log line also reports each edge's last tally (`adr/<setting>/<low|
high>_rate`) and its count of tallies without a significant gain
(`..._stale`).

The probe defence matters.  With `ADR_PROBE_DEFENCE=random` (uniform random
defenders, which score the same as defenders standing still), the October 4
runs pushed every defensive setting to its limit by epoch ~12k of 154k:
against random defenders, five blockers cost the attack nothing (0.61 with 0
or 5) and real formations even look easier.  Against a trained defence the
same edges separate (formation 0.55 vs 0.34, head start 0.56 vs 0.25).

The default, `ADR_PROBE_DEFENCE=bot`, has the engine's built-in AI defend the
probes, starting at the easy bot (difficulty 0.05; `adr.BOT_LADDER` climbs
0.05, 0.2, ..., 0.95).  The engine's AI only defends for a team with no
agents (players handed to it with the `builtin_ai` action walk to the
halfway line when the magnet is off), so each env worker plays probes in a
second engine where agents control the left team only and the left team
always attacks.  The bot's difficulty is set on the defending team only:
the engine also scales every player's stats on a team by its difficulty
(x(0.3 + 0.7 d)), agents included, so the attack keeps the default 1.0.
A bot that no longer costs the attack goals is a bad check,
so every `BOT_CHECK_INTERVAL` epochs (1000, a multiple of
`EVALUATION_INTERVAL`) the learner attacks the bot and idle defenders on
the ranges the run has reached, `BOT_CHECK_EPISODES` (128) each on the same
scenes.  The bot's bite is `1 - goals vs bot / goals vs idle`; after
`BOT_TOOTHLESS_CHECKS` (2) checks in a row below `BOT_SATURATION_BITE`
(0.2), the next bot takes over and the probe tallies gathered against the
old one are dropped.  Checks with under `BOT_MINIMUM_IDLE_RATE` (0.15) goals
against idle defenders are skipped as too noisy.  The bot never gets easier
again.  Every evaluation also scores the current bot at each test
difficulty (`vs_bot/difficulty_<d>/success_rate`, with `bot/difficulty`).

`ADR_PROBE_DEFENCE=self` grows a policy probe defence with the run instead:
the learner's starting weights are saved to
`<run>/checkpoints/adr_probe_defence.pt` and, every
`ADR_PROBE_REFRESH_INTERVAL` epochs (1000, a multiple of
`EVALUATION_INTERVAL`), the learner attacks it and its own defence on the
evaluation scenes.  Once the learner scores at least
`ADR_PROBE_REFRESH_MARGIN` (0.1) more against the probe defence, the learner's
current weights replace it (copies are kept as
`adr_probe_defence_epoch<N>.pt`); the env workers reload it at their next
probe.  `ADR_PROBE_DEFENCE` can also be a policy file, copied to the same
place and refreshed the same way; `FROZEN_DEFENCE_HORIZON` sets the memory
window such a defence trained by another run used (0: whole episodes).
`random` and `idle` are never refreshed: they stay random and idle for the
whole run.  Evaluation pools always have the left team attack, as the bot's
engine must, so every defence is scored on the same scenes.

The launcher's PPO defaults predate the 2026-10-18 Optuna study.  Every run
since 2026-10-21 used the study's best trial (17); its settings and each later
experiment's changes are in `sbatch/configs/` (see its README).

`ADR_START_FULL=ball_lateral` starts the named settings at their full valid
range (ball_lateral ±0.36) instead of their start range, so the policy meets
balls across the whole width from the first episode.  Such an edge can only
move inward, no further than its start range; under the relative rule that
takes a significant decline from its first tally.  Test difficulties keep
the usual start ranges, so scores compare with other runs.

`TOUCH_REWARD` (off by default) pays an agent for gaining the ball from a
loose ball or the other team, at most once per agent per episode, annealed
linearly to 0 at `TOUCH_REWARD_ANNEAL_END` (0.8) of the run.  It is not
potential-based, so the last stretch trains on goals alone.  In the fetch
drill (`FETCH_REWARD`, 2026-10-30) a touch reward taught players to go to a
still ball where no reward and team potential did not; per-agent potential
rose and collapsed repeatedly.  The ADR line adds `touch/scale` and
`touch/per_episode`.  `TOUCH_REWARD_FLOOR` (0) is where the anneal settles
instead of 0, and `TOUCH_REWARD_TEAM=attack` pays the attacking team only
(default `both`).  In the 48-direction pool run (2026-11-11) possession fell
by two-thirds once the reward reached 0, and 44% of self-play test episodes
of the 4B checkpoint ended in a foul: the reward also pays defenders for
winning the ball, and a foul ends an episode at no cost.

`RESUME_STATE` carries on an earlier run from one of its saved checkpoints:
a JSON file with the checkpoint, its epoch and agent steps, the earlier
run's `opponents` directory and that epoch's `ADR` log line (see
`load_resume_state` in `train_puffer.py`).  The run restores the weights,
every ADR range, the pool snapshots saved before that epoch, and the epoch,
step and update counts that the touch and uniform-KL schedules read.  The
optimizer starts fresh, because PufferLib keeps its state only for the
latest checkpoint.  A literal `{task}` in the path becomes the array task
index.

`ADR_PROBE_DEFENCE=pool` makes the probe opponent an ADR setting instead.
The learner's starting weights are snapshot 0 of a pool in
`<run>/checkpoints/opponents/`, and every `OPPONENT_SNAPSHOT_INTERVAL` (1000)
epochs the learner's current weights are added as the next snapshot
(`opponent_<index>.pt`; the pool never loses one).  The `opponent` setting is
a range of snapshot indices, assumed to get stronger with the index.  It
starts at snapshot 0, can reach up to the newest snapshot, and moves by the
same `ADR_RULE` as every other range, judged by the probes pinned at its
edges.  Each probe draws its opponent from the range with more weight on
the newest end: with `OPPONENT_RECENCY` 3 (1 is uniform) about 70% come from
its newest third.  It is only probed once the pool holds two snapshots.
The ADR line adds `adr/opponent/low`, `.../high` and
`adr/opponent_snapshots`, and each env worker keeps the 8 snapshots it
loaded most recently.  There is no bot check or refresh with the pool.

To start the probe defence from the October 4 ADR seed-0 final
(`defences/adr_probe_defence_init.pt`, as the October 7 runs did) instead,
from the repo root:

```shell
sbatch --array=0-2 --account=<account> --job-name=football-tf-adr-probe \
  --export=ALL,TOTAL_TIMESTEPS=5000000000,SEED_BASE=20261002,ADR_PROBE_DEFENCE=$PWD/defences/adr_probe_defence_init.pt \
  sbatch/train_selfplay.sbatch
```

Every `EVALUATION_INTERVAL` (100) epochs the log prints an `ADR {json}`
line: both edges of every range (`adr/<setting>/low`, `.../high`), the ADR
entropy (mean log range width), `vs_random/difficulty_<d>/success_rate`
against uniform random defenders at each `EVALUATION_DIFFICULTIES` test
difficulty (0.25, 0.5, 1.0; `EVALUATION_EPISODES` episodes each), and on
refresh epochs `adr_probe/vs_probe`, `adr_probe/vs_self` and
`adr_probe/replaced`; with bot probes also `vs_bot/difficulty_<d>/...` and
`bot/difficulty`, and on bot-check epochs `bot/bite`, `bot/vs_bot`,
`bot/vs_idle`, `bot/toothless_checks` and `bot/raised`.  A test difficulty `d` draws every setting uniformly
from its start value out to `d` of the way to its valid limits
(`set_difficulty` in `gfootball/adr.py`): the scenes depend on `d` and the
seed alone, never on the ranges a run has reached, so the numbers compare
across runs.  A policy probe defence (`self` or a file) costs about 5% of
throughput (the transformer runs on the env workers' CPUs during probes).

Results of the October runs, against the fixed defender on the old level
5 / 9 / 14 scenes (three seeds, mean of checkpoints 140k, 147k and final):

| Run | L5 | L9 | L14 | L14 by seed |
|---|---|---|---|---|
| Level curriculum (control) | 0.70 | 0.27 | 0.26 | 0.13 / 0.08 / 0.56 |
| ADR, random probes (October 4) | 0.59 | 0.32 | 0.19 | 0.21 / 0.18 / 0.19 |

The level curriculum these were compared with has been removed; the commit
before the removal is tagged `pre-adr-only`.  The ADR policies only score
with the ball starting between the posts, and the ball's lateral range never
grew past about 0.06 (2026-10-09 analysis, outside this repo): they had
learned only to go straight, and gave the moves toward the goal centre a
probability of 1e-9 to 1e-3 (2026-10-14).  Hence the goal-centre ball
potential and the wider lateral start.

#### Scoring runs against a fixed defence

`scripts/attack_vs_defence.py` plays a checkpoint's attack against a chosen
defence on the same scenes every time, and `sbatch/attack_vs_defence.sbatch`
runs one row of a config file per array task.  Runs are scored with 128
episodes, seed 4242, against the fixed defender `defences/fixed_defender.pt`
(the September 29 simple115 MLP, seed 1, final; on Torch it was
`football-selfplay-18794847-1/checkpoints/yxu10gg8/model_153674.pt`).  For
example, at the three test difficulties, from the repo root:

```shell
FIXED=$PWD/defences/fixed_defender.pt
RUN=/scratch/fyy2003/experiments/football-selfplay-19372742-0/checkpoints/pumwbkuo
for D in 0.25 0.5 1.0; do
  echo "final_d$D $RUN/model_153663.pt $FIXED adr:difficulty:$D"
done > /scratch/$USER/configs.txt
sbatch --array=0-2 --account=<account> \
  --export=ALL,CONFIGS=/scratch/$USER/configs.txt,OUT=/scratch/$USER/scores \
  sbatch/attack_vs_defence.sbatch
```

Each task writes `OUT/<label>.json` and prints a `SUMMARY {json}` line with
the goal rate (`scored`) and how the defence played: `regained` (it won the
ball), `goal_side` (outfield defenders between the ball and their goal while
the attack has it) and `pressure` (nearest defender's distance to the ball).
The defence can also be `self`, `random` or `idle`, and the scene
`adr:start`, `adr:full` or `adr:pin:<setting>:<0|1>` (an ADR probe);
`ADR_LOG=<training log>` takes the ADR ranges from that run's last `ADR`
line.  `VIDEO=1` renders every episode to webm, which needs a GPU node for
EGL: add `--gres=gpu:1 --partition=h100_tandon,a100_tandon`.

# Contents #

* [Running training](#training-agents-to-play-GRF)
* [Playing the game](#playing-the-game)
    * [Keyboard mappings](#keyboard-mappings)
    * [Play vs built-in AI](#play-vs-built-in-AI)
    * [Play vs pre-trained agent](#play-vs-pre-trained-agent)
    * [Trained checkpoints](#trained-checkpoints)
* [Environment API](gfootball/doc/api.md)
* [Observations & Actions](gfootball/doc/observation.md)
* [Scenarios](gfootball/doc/scenarios.md)
* [Multi-agent support](gfootball/doc/multi_agent.md)
* [Running in docker](gfootball/doc/docker.md)
* [Saving replays, logs, traces](gfootball/doc/saving_replays.md)
* [Imitation Learning](gfootball/doc/imitation.md)

## Training agents to play GRF

### Run training
In order to run TF training, you need to install additional dependencies

- Update PIP, so that tensorflow 1.15 is available: `python3 -m pip install --upgrade pip setuptools wheel`
- TensorFlow: `python3 -m pip install tensorflow==1.15.*` or
  `python3 -m pip install tensorflow-gpu==1.15.*`, depending on whether you want CPU or
  GPU version;
- Sonnet and psutil: `python3 -m pip install dm-sonnet==1.* psutil`;
- OpenAI Baselines:
  `python3 -m pip install git+https://github.com/openai/baselines.git@master`.

Then:

- To run example PPO experiment on `academy_empty_goal` scenario, run
  `python3 -m gfootball.examples.run_ppo2 --level=academy_empty_goal_close`
- To run on `academy_pass_and_shoot_with_keeper` scenario, run
  `python3 -m gfootball.examples.run_ppo2 --level=academy_pass_and_shoot_with_keeper`

In order to train with nice replays being saved, run
`python3 -m gfootball.examples.run_ppo2 --dump_full_episodes=True --render=True`

In order to reproduce PPO results from the paper, please refer to:

- gfootball/examples/repro_checkpoint_easy.sh
- gfootball/examples/repro_scoring_easy.sh

## Playing the game

Please note that playing the game is implemented through an environment, so human-controlled players use the same interface as the agents.
One important implication is that there is a single action per 100 ms reported to the environment, which might cause a lag effect when playing.


### Keyboard mappings
The game defines following keyboard mapping (for the `keyboard` player type):

* `ARROW UP` - run to the top.
* `ARROW DOWN` - run to the bottom.
* `ARROW LEFT` - run to the left.
* `ARROW RIGHT` - run to the right.
* `S` - short pass in the attack mode, pressure in the defense mode.
* `A` - high pass in the attack mode, sliding in the defense mode.
* `D` - shot in the attack mode, team pressure in the defense mode.
* `W` - long pass in the attack mode, goalkeeper pressure in the defense mode.
* `Q` - switch the active player in the defense mode.
* `C` - dribble in the attack mode.
* `E` - sprint.

### Play vs built-in AI
Run `python3 -m gfootball.play_game --action_set=full`. By default, it starts
the base scenario and the left player is controlled by the keyboard. Different
types of players are supported (gamepad, external bots, agents...). For possible
options run `python3 -m gfootball.play_game -helpfull`.

### Play vs pre-trained agent

In particular, one can play against agent trained with `run_ppo2` script with
the following command (notice no action_set flag, as PPO agent uses default
action set):
`python3 -m gfootball.play_game --players "keyboard:left_players=1;ppo2_cnn:right_players=1,checkpoint=$YOUR_PATH"`

### Trained checkpoints
We provide trained PPO checkpoints for the following scenarios:

  - [11_vs_11_easy_stochastic](https://storage.googleapis.com/gfootball-public-bucket/trained_model_11_vs_11_easy_stochastic),
  - [academy_run_to_score_with_keeper](https://storage.googleapis.com/gfootball-public-bucket/trained_model_academy_run_to_score_with_keeper_v2).

In order to see the checkpoints playing, run
`python3 -m gfootball.play_game --players "ppo2_cnn:left_players=1,policy=gfootball_impala_cnn,checkpoint=$CHECKPOINT" --level=$LEVEL`,
where `$CHECKPOINT` is the path to downloaded checkpoint. Please note that the checkpoints were trained with Tensorflow 1.15 version. Using 
different Tensorflow version may result in errors. The easiest way to run these checkpoints is through provided `Dockerfile_examples` image.
See [running in docker](gfootball/doc/docker.md) for details (just override the default Docker definition with `-f Dockerfile_examples` parameter).

In order to train against a checkpoint, you can pass 'extra_players' argument to create_environment function.
For example extra_players='ppo2_cnn:right_players=1,policy=gfootball_impala_cnn,checkpoint=$CHECKPOINT'.
