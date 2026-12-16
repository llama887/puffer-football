#!/bin/bash
#SBATCH --job-name=football-selfplay
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
# Training is CPU-bound: environment throughput scales with cores, and Torch
# allows up to 48 CPUs per L40S-class GPU but only 32 per H100.  Any GPU
# type works; the trainer keeps GPU utilization up itself.
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --account=torch_pr_355_tandon_advanced
#SBATCH --mail-type=END,FAIL
# Submit from the repo root; logs land in its sbatch/logs.  Slurm mails the
# submitting user.  Override account and GPU on the command line, e.g.
# sbatch --account=... --partition=l40s_public --gres=gpu:1 ...
#SBATCH --output=sbatch/logs/%x-%j.out
#SBATCH --error=sbatch/logs/%x-%j.err

set -euo pipefail

# Paths follow whoever submits: the repo is the submit directory and runs go
# under /scratch/$USER/experiments.  Each one can be overridden.
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
# The interpreter: ENV_PREFIX when given, else the repo's own .venv, else the
# canonical checkout's.  A copied snapshot or a worktree has no .venv of its
# own: the 15 Nov resume jobs were submitted from one, defaulted to its
# missing .venv and all six died 3 s in.  A given ENV_PREFIX that has no
# bin/python is an error, never a reason to fall back.
CANONICAL_ENV_PREFIX=/scratch/$USER/repos/football/.venv
if [[ -z ${ENV_PREFIX:-} ]]; then
  for candidate in "$REPO/.venv" "$CANONICAL_ENV_PREFIX"; do
    if [[ -x $candidate/bin/python ]]; then
      ENV_PREFIX=$candidate
      break
    fi
  done
fi
if [[ -z ${ENV_PREFIX:-} || ! -x $ENV_PREFIX/bin/python ]]; then
  echo "No interpreter: ENV_PREFIX=${ENV_PREFIX:-(unset)}; neither" \
    "$REPO/.venv nor $CANONICAL_ENV_PREFIX has bin/python." \
    "Run: bash scripts/setup_uv_hpc.sh" >&2
  exit 1
fi
echo "ENV_PREFIX=$ENV_PREFIX"
TOOLCHAIN_PREFIX=${TOOLCHAIN_PREFIX:-/scratch/$USER/.conda/envs/football-fast}
EXPERIMENTS_DIR=${EXPERIMENTS_DIR:-/scratch/$USER/experiments}
if [[ -z ${PUFFER_SOCCER:-} ]]; then
  for candidate in /scratch/$USER/repos/Puffer-Soccer /scratch/$USER/Puffer-Soccer; do
    if [[ -d $candidate ]]; then
      PUFFER_SOCCER=$candidate
      break
    fi
  done
fi
PUFFER_SOCCER=${PUFFER_SOCCER:-/scratch/$USER/Puffer-Soccer}
# NUM_WORKERS env workers (one env each by default) make the PPO batch, so
# keep it at 46 (a 48-CPU node's default) when a smaller node, such as
# h100_tandon's 32-CPU limit, should run the same batch oversubscribed.
# Preflight (an argument-only CPU job) and training must also play the same
# number of matches; set it when they run with different CPU counts.
NUM_WORKERS=${NUM_WORKERS:-$((SLURM_CPUS_PER_TASK - 2))}

# Single-seed results on this task are not reliable: seeds of the same
# configuration differ as much as different configurations do.  Submit as an
# array to get one run per seed, e.g. `sbatch --array=0-2 ...`; each task
# derives its seed from SEED_BASE and keeps its own run directory.
SEED_BASE=${SEED_BASE:-20260917}
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
  SEED=${SEED:-$((SEED_BASE + SLURM_ARRAY_TASK_ID))}
  RUN_ROOT=$EXPERIMENTS_DIR/football-selfplay-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
else
  SEED=${SEED:-$SEED_BASE}
  RUN_ROOT=$EXPERIMENTS_DIR/football-selfplay-${SLURM_JOB_ID}
fi

TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-1000000000}
WANDB_GROUP=${WANDB_GROUP:-self-play-lstm-ppo}
# PPO defaults are the entities-transformer settings of the September 29
# tuning study (trial 3), which every run since October 2 has used.
LEARNING_RATE=${LEARNING_RATE:-0.000543}
# Regularization (Sokota, Vinitsky et al. 2025, arXiv 2511.07312, Eq. 6):
# PAST_KL_COEF * KL(pi || pi_data), pi_data the policy that collected the
# rollout, plus alpha_t * KL(pi || uniform) with alpha_t =
# UNIFORM_KL_BASE_COEF / t^UNIFORM_KL_POWER, t = training epochs so far.
# KL(pi || uniform) = log(actions) - entropy, so it is the entropy bonus:
# ENT_COEF adds a constant one on top and is 0 by default (0.01 kept every
# run within 10% of a uniform policy after 3000+ epochs; 0.00159 was the
# setting before the KL terms came back).
PAST_KL_COEF=${PAST_KL_COEF:-0.1}
UNIFORM_KL_BASE_COEF=${UNIFORM_KL_BASE_COEF:-0.05}
UNIFORM_KL_POWER=${UNIFORM_KL_POWER:-0.3}
UNIFORM_KL_MIN_COEF=${UNIFORM_KL_MIN_COEF:-0}
ENT_COEF=${ENT_COEF:-0}
VF_COEF=${VF_COEF:-0.428}
CLIP_COEF=${CLIP_COEF:-0.132}
GAMMA=${GAMMA:-0.995}
GAE_LAMBDA=${GAE_LAMBDA:-0.927}
# Potential-based shaping on ball progress toward the attacked goal
# (Ng, Harada & Russell 1999): F = gamma*Phi(s') - Phi(s) with
# Phi = BALL_POTENTIAL * (1 - ball distance to the attacked goal centre),
# i.e. ball x on the centre line and less off it; the
# other team gets exactly the negative, so shaping is zero-sum.  Leaves the
# optimal policy unchanged; 0 disables.  Uses GAMMA above as the discount,
# which it must: a different discount leaves a real reward proportional
# to Phi.
BALL_POTENTIAL=${BALL_POTENTIAL:-0.5}
# Distance of the nearest teammate to the ball, combined
# with the ball potential before the same discounted potential difference.
PLAYER_POTENTIAL=${PLAYER_POTENTIAL:-0}
# Fade the player potential to 0 as the observed ball speed reaches this
# (ball-direction units: dribble <~0.27, struck ball ~1), so kicking costs no
# potential; 0 keeps the plain distance potential.
PLAYER_POTENTIAL_FADE_SPEED=${PLAYER_POTENTIAL_FADE_SPEED:-0}
# POSSESSION_POTENTIAL=r: +r potential to the team owning the ball, -r to the
# other, so winning or losing the ball pays at once; 0 disables.
POSSESSION_POTENTIAL=${POSSESSION_POTENTIAL:-0}
# ADR (gfootball/adr.py): every episode draws its settings from ranges that
# grow and shrink with probe episodes.  ADR_PROBE_DEFENCE defends the probes:
# 'bot' (the default: the engine's built-in AI, starting easy; every
# BOT_CHECK_INTERVAL epochs the attack plays the bot and idle defenders on
# the current ranges, and once the bot's bite, 1 - goals vs bot / goals vs
# idle, stays below BOT_SATURATION_BITE for BOT_TOOTHLESS_CHECKS checks the
# bot gets harder), 'self' (the learner's starting weights) or a policy
# file, which the learner replaces once it scores ADR_PROBE_REFRESH_MARGIN
# more against it than against its own defence (checked every
# ADR_PROBE_REFRESH_INTERVAL epochs), 'pool' (snapshots of the learner, one
# saved every OPPONENT_SNAPSHOT_INTERVAL epochs; the ADR opponent setting is
# a range over them, drawn toward its newest end with OPPONENT_RECENCY), or
# 'random' (uniform random defenders, never replaced).  ADR_RULE decides when an edge moves after each tally of
# ADR_BUFFER_SIZE probes: 'relative' (the default) compares the tally with
# the edge's reference, its first tally since it last moved (significance
# ADR_SIGNIFICANCE): out on a gain of
# at least ADR_MIN_IMPROVEMENT, in on a significant decline (or, with
# ADR_PATIENCE above 0, after that many tallies without a significant gain);
# 'absolute' moves it when
# it crosses ADR_LOW_THRESHOLD / ADR_HIGH_THRESHOLD.
# ADR_PROBE_OPPONENT=newest (with ADR_PROBE_DEFENCE=pool): every probe is
# defended by the newest pool snapshot instead of one drawn from the ADR
# opponent range, which is then never probed; 'range' draws it.
# ADR_PROBE_OPPONENT=oldest (the default since 2026-11-26): probes of every
# other setting are defended by the oldest snapshot in the opponent range;
# the opponent setting is still probed.  Against a pool-range snapshot
# every scene edge tallied 20-40% and ball_lateral stalled at +-0.24; with
# oldest it reached the full +-0.36 without the benchmark dropping (wave 3).
# ADR_START_FULL=ball_lateral (comma-separated) starts those settings at
# their full valid range instead of their start range.
# ADR_MIRROR=ball_lateral: that setting's two edges share one probe tally and
# move together (the pitch is the same on both sides).
# LATERAL_SCALING=reach: a training scene's ball_lateral is its y at 0.1 from
# the goal line, scaled with the width one kick scores from at the ball's
# distance (gfootball/adr.py ball_y), so the lateral edge means the same
# difficulty near the goal and far from it.  'absolute' (the default): y is
# ball_lateral.
# KICK_HOLD_STEPS=k: one kick press counts as k held steps (kick power; 1 =
# the engine's single-step press, ~0.15 of full power; 5 = ~0.63;
# gfootball/env/kick_hold.py).  WIDE_PRACTICE_FRACTION=f: that share of
# training episodes draws ball_lateral over +-1.6 one-kick reaches, so balls a
# single kick cannot score from are practised; WIDE_PRACTICE_WIDTH=w (above 0)
# draws it over +-w instead (0.36: ball_lateral's whole valid range).
# MATCH_FRACTION=f plays that share of training (non-probe) episodes as a
# full self-play match from the kick-off, MATCH_STEPS (600) steps long, with
# set pieces and kick-offs after goals (adr.MATCH); infos report match_*.
# FOUL_REWARD=r: a scene ending in a foul pays the fouled team r (a penalty)
# or r * its ball potential at the spot (a free kick after the other team's
# slide), and charges the fouling team as much; 0 (default) leaves fouls free.
# PENALTY_VALUE=p pays the attack p for a penalty only (and charges the
# defence); set one of the two, not both.
# POWER_KICKS=1 adds four power-kick actions (full-power kicks) next to the
# default quick ones, 23 actions instead of 19.
POWER_KICK_ARGS=(--no-power-kicks)
if [[ ${POWER_KICKS:-0} == 1 ]]; then
  POWER_KICK_ARGS=(--power-kicks)
fi
# DIRECTIONS=16 adds a direction between every two of the default eight
# (22.5 degrees apart, 8 more actions).  The engine has to be built with
# them: ENGINE_DIR names the directory holding that gfootball_engine, put
# ahead of the repo's on PYTHONPATH.  DIRECTIONS=32, 48 or 64 (factored
# actions only) put more between those (11.25, 7.5 or 5.625 degrees apart),
# so kicks can be aimed between the 16; the engine also needs direction
# angles (game_direction_angle in game_env.cpp).
# FACTORED_ACTIONS=1 makes each action a (direction, button) pair pressed in
# one step, so kicks are aimed in the step they are made; the policy scores
# directions and buttons separately.  DIRECTION_HARMONICS=M (with it) scores
# the directions as an order-M Fourier series over their angles.
# 'oldest' is the default only with pool probes: the trainer refuses anything
# but 'range' for the other probe defences (bot, self, a policy file), which
# have no snapshot range to pick from.
if [[ ${ADR_PROBE_DEFENCE:-bot} == pool ]]; then
  ADR_PROBE_OPPONENT=${ADR_PROBE_OPPONENT:-oldest}
else
  ADR_PROBE_OPPONENT=${ADR_PROBE_OPPONENT:-range}
fi
FACTORED_ARGS=(--no-factored-actions)
if [[ ${FACTORED_ACTIONS:-0} == 1 ]]; then
  FACTORED_ARGS=(--factored-actions
                 --direction-harmonics "${DIRECTION_HARMONICS:-0}")
fi
ADR_ARGS=("${POWER_KICK_ARGS[@]}" "${FACTORED_ARGS[@]}"
          --directions "${DIRECTIONS:-8}"
          --kick-hold-steps "${KICK_HOLD_STEPS:-1}"
          --wide-practice-fraction "${WIDE_PRACTICE_FRACTION:-0}"
          --match-fraction "${MATCH_FRACTION:-0}"
          --match-steps "${MATCH_STEPS:-600}"
          --foul-reward "${FOUL_REWARD:-0}"
          --wide-practice-width "${WIDE_PRACTICE_WIDTH:-0}"
          --lateral-scaling "${LATERAL_SCALING:-absolute}"
          --adr-probe-fraction "${ADR_PROBE_FRACTION:-0.2}"
          --adr-buffer-size "${ADR_BUFFER_SIZE:-256}"
          --adr-low-threshold "${ADR_LOW_THRESHOLD:-0.3}"
          --adr-high-threshold "${ADR_HIGH_THRESHOLD:-0.6}"
          --adr-rule "${ADR_RULE:-relative}"
          --adr-high-ratio "${ADR_HIGH_RATIO:-0.85}"
          --adr-low-ratio "${ADR_LOW_RATIO:-0.50}"
          --adr-max-lead "${ADR_MAX_LEAD:-0}"
          --penalty-value "${PENALTY_VALUE:-0}"
          --fsp-defence-fraction "${FSP_DEFENCE_FRACTION:-0}"
          --fsp-defence-recency "${FSP_DEFENCE_RECENCY:-1.0}"
          --fsp-defence-min-snapshots "${FSP_DEFENCE_MIN_SNAPSHOTS:-1}"
          --adr-significance "${ADR_SIGNIFICANCE:-0.05}"
          --adr-min-improvement "${ADR_MIN_IMPROVEMENT:-0.15}"
          --adr-patience "${ADR_PATIENCE:-0}"
          --adr-start-full "${ADR_START_FULL:-}"
          --adr-mirror "${ADR_MIRROR:-}"
          --adr-probe-defence "${ADR_PROBE_DEFENCE:-bot}"
          --adr-probe-opponent "$ADR_PROBE_OPPONENT"
          --adr-probe-refresh-interval "${ADR_PROBE_REFRESH_INTERVAL:-1000}"
          --adr-probe-refresh-margin "${ADR_PROBE_REFRESH_MARGIN:-0.1}"
          --opponent-snapshot-interval "${OPPONENT_SNAPSHOT_INTERVAL:-1000}"
          --opponent-recency "${OPPONENT_RECENCY:-3}"
          --bot-check-interval "${BOT_CHECK_INTERVAL:-1000}"
          --bot-check-episodes "${BOT_CHECK_EPISODES:-128}"
          --bot-saturation-bite "${BOT_SATURATION_BITE:-0.2}"
          --bot-toothless-checks "${BOT_TOOTHLESS_CHECKS:-2}"
          --bot-minimum-idle-rate "${BOT_MINIMUM_IDLE_RATE:-0.15}")
# TOUCH_REWARD pays an agent for gaining the ball, at most once per episode,
# annealed linearly to TOUCH_REWARD_FLOOR (default 0) at
# TOUCH_REWARD_ANNEAL_END of the run; 0 is off.  TOUCH_REWARD_TEAM=attack
# pays the attacking team only (default both).
# DEAD_BALL_TOUCHES=k (with TOUCH_REWARD) pays up to k more touches per agent
# per episode, each for gaining a dead ball (loose and still for 1 s).
# KEEPER_WAITS=1 holds the defending keeper idle, its row hidden from
# training, in loose-ball races (probes too) until an outfield player first
# has the ball.  It was the default from the 2026-11-23 screens to this
# branch: the attack learned never to own the ball and to shoot past the
# frozen keeper (2026-11-28 replay: 65-77% of self-play goals of
# keeper-waits-trained policies came while it was still frozen), and its
# defences conceded more against a live keeper.  Off by default here.
KEEPER_ARGS=(--no-keeper-waits)
if [[ ${KEEPER_WAITS:-0} == 1 ]]; then
  KEEPER_ARGS=(--keeper-waits)
fi
# KEEPER_MARGIN=m (default 0.10; set it empty to turn it off): training
# scenes (probes too) count the defending keeper in the race for a loose
# ball.  The keeper stays on its goal line and plays normally; the nearest
# attacker starts at least m nearer the ball than the keeper.  Evaluation
# scenes are unchanged.
# ADR_HEAD_START_MIN=h (default 0.10; empty: off) raises
# defender_head_start's lower limit to h, so in every training race the
# attack starts at least h nearer the ball than the nearest outfield
# defender.
# 0.10 from the 2026-11-29 check (self-play of the 4.0B checkpoints on their
# own ranges, keeper live, 384 episodes per margin): the keeper reached the
# loose ball first in 19% of races without the margin, 6% at 0.05, 4% at
# 0.10 and 0.20; 0.20 turned 15% of races into a carrier at the ball, 0.10
# 2%.
KEEPER_MARGIN=${KEEPER_MARGIN-0.10}
ADR_HEAD_START_MIN=${ADR_HEAD_START_MIN-0.10}
if [[ -n $KEEPER_MARGIN ]]; then
  KEEPER_ARGS+=(--keeper-margin "$KEEPER_MARGIN")
fi
if [[ -n $ADR_HEAD_START_MIN ]]; then
  KEEPER_ARGS+=(--adr-head-start-min "$ADR_HEAD_START_MIN")
fi
TOUCH_ARGS=(--touch-reward "${TOUCH_REWARD:-0}"
            --touch-reward-anneal-end "${TOUCH_REWARD_ANNEAL_END:-0.8}"
            --dead-ball-touches "${DEAD_BALL_TOUCHES:-0}"
            --touch-reward-floor "${TOUCH_REWARD_FLOOR:-0}"
            --touch-reward-team "${TOUCH_REWARD_TEAM:-both}")
# PITCH_SCALE_LADDER=0.35:0.55:0.75:1 (colons or commas; a colon survives
# sbatch --export) trains on a pitch that grows through those sizes
# (fractions of the full-size pitch, gfootball/env/pitch.py)
# between PITCH_SCALE_START and PITCH_SCALE_END of the run (shares of
# TOTAL_TIMESTEPS, default 0 and 0.65) and then stays at the last one, which
# should be 1; evaluation is always on the full-size pitch.  Unset (the
# default): full size throughout, the env built exactly as before.  Needs an
# engine built with pitch scaling (ENGINE_DIR).
PITCH_ARGS=()
if [[ -n ${PITCH_SCALE_LADDER:-} ]]; then
  PITCH_ARGS=(--pitch-scale-ladder "$PITCH_SCALE_LADDER"
              --pitch-scale-start "${PITCH_SCALE_START:-0}"
              --pitch-scale-end "${PITCH_SCALE_END:-0.65}")
fi
# RESUME_STATE carries on an earlier run from one of its checkpoints (see
# load_resume_state in train_puffer.py); a literal {task} in it becomes the
# array task index, so one array resumes one earlier run per seed.
RESUME_ARGS=()
if [[ -n ${RESUME_STATE:-} ]]; then
  RESUME_ARGS=(--resume-state "${RESUME_STATE//\{task\}/${SLURM_ARRAY_TASK_ID:-0}}")
fi
# FETCH_REWARD plays the fetch drill instead of ADR scenes (FETCH_REWARDS in
# gfootball/env/puffer_env.py); empty trains normally.
FETCH_ARGS=()
if [[ -n ${FETCH_REWARD:-} ]]; then
  FETCH_ARGS=(--fetch-reward "$FETCH_REWARD")
fi
# Every EVALUATION_INTERVAL epochs the policy is scored against uniform random
# defenders on fixed ADR scenes at each test difficulty (every setting from
# its start value out to that share of the way to its limits); empty
# disables.
EVALUATION_INTERVAL=${EVALUATION_INTERVAL:-100}
# EVALUATION_PLAY_INTERVAL: play those matches only every that many epochs
# (a multiple of EVALUATION_INTERVAL; empty = every evaluation epoch).  The
# ADR line is still logged every EVALUATION_INTERVAL.  Training waits while
# they play (about 45 s each in the 48-direction pool runs, a fifth of a
# 600M-step screen at EVALUATION_INTERVAL=500).
EVALUATION_PLAY_INTERVAL=${EVALUATION_PLAY_INTERVAL:-0}
EVALUATION_DIFFICULTIES=${EVALUATION_DIFFICULTIES-0.25,0.5,1.0}
EVALUATION_EPISODES=${EVALUATION_EPISODES:-64}
EVALUATION_WORKERS=${EVALUATION_WORKERS:-$NUM_WORKERS}
# Optimizer passes and minibatches per rollout (UPDATE_EPOCHS * NUM_MINIBATCHES
# optimizer steps per rollout).
UPDATE_EPOCHS=${UPDATE_EPOCHS:-3}
NUM_MINIBATCHES=${NUM_MINIBATCHES:-1}
BPTT_HORIZON=${BPTT_HORIZON:-32}
HIDDEN_SIZE=${HIDDEN_SIZE:-256}
ENTITY_WIDTH=${ENTITY_WIDTH:-64}
# OBSERVATION=entities: egocentric offsets to players, ball, goals and
# touchlines, ball owner, keepers, offside, sticky buttons and steps left
# (gfootball/env/entity_observation.py);
# NETWORK=transformer runs legacy attention; NETWORK=entity runs
# EntityEncoderV2 (raw bearings, role embeddings, pooled teammate/opponent).
OBSERVATION=${OBSERVATION:-entities}
NETWORK=${NETWORK:-transformer}
FRAME_STACK=${FRAME_STACK:-1}
# Throughput.  Agent steps trained per second, one L40S, level 0:
#   main as it was (32 CPUs)                          4.8k
#   + game data in node-local memory                 17k
#   + no heartbeat, sync-free update, async envs     23k
#   + CUDA-graph update (torch.compile)              36k
#   + env speedups from wesley-speed-improvement     40k
#   + whole-step update graph + overlap (32 CPUs)    59k
#   + 48 CPUs, 46 workers, graphed actor            143k  (env steps 143k)
#   + whole-rollout steps, packed cuDNN LSTM       122k  (at 7-32 epochs)
# None of these change what PPO computes except the last, which trains on
# the whole rollout per optimizer step instead of 32-segment minibatches.
#
# Async collection takes each batch from whichever workers are ready, so an
# engine reset in one match never stalls the others.  Overlap keeps the
# environments stepping while the update runs on the GPU, acting with a copy
# of the policy synced after every update (at most one update stale; the
# stored log-prob keeps PPO's ratio exact).
OVERLAP_ARGS=(--overlap-collection)
if [[ ${OVERLAP_COLLECTION:-1} == 0 ]]; then
  OVERLAP_ARGS=(--no-overlap-collection)
fi
ENVS_PER_WORKER=${ENVS_PER_WORKER:-1}
# The acting forward replays as one CUDA graph, and so does the update: one
# whole-rollout step is captured per rollout and replayed UPDATE_EPOCHS
# times, so the main thread keeps serving the environments.  GRAPH_UPDATE=0
# and GRAPH_ACTOR=0 fall back to eager.  COMPILE=1 adds torch.compile.
GRAPH_ARGS=(--graph-update --graph-actor)
if [[ ${GRAPH_UPDATE:-1} == 0 ]]; then
  GRAPH_ARGS[0]=--no-graph-update
fi
if [[ ${GRAPH_ACTOR:-1} == 0 ]]; then
  GRAPH_ARGS[1]=--no-graph-actor
fi
COMPILE_ARGS=(--no-compile)
if [[ ${COMPILE:-0} == 1 ]]; then
  COMPILE_ARGS=(--compile --compile-mode "${COMPILE_MODE:-reduce-overhead}")
fi
LOG_INTERVAL_SECONDS=${LOG_INTERVAL_SECONDS:-5}
# Torch warns about GPU jobs below 75% utilization, which counts the time any
# kernel is running.  The trainer keeps it up itself (GPU_FILLER=1) with
# single-thread spin kernels on a side stream, which occupy one SM: 91% mean
# utilization at a 3% cost.  Filler matmuls spread over the device and slowed
# the latency-bound update (1024^2: 60k instead of 143k), and an external
# heartbeat process time-sliced the GPU and cut SPS to less than half.
GPU_FILLER_ARGS=(--gpu-filler)
if [[ ${GPU_FILLER:-1} == 0 ]]; then
  GPU_FILLER_ARGS=(--no-gpu-filler)
fi
ANNEAL_LR_ARGS=(--no-anneal-lr)
if [[ ${ANNEAL_LR:-0} == 1 ]]; then
  ANNEAL_LR_ARGS=(--anneal-lr)
fi
# FROZEN_DEFENCE_HORIZON: the memory window a snapshot probe defence trained
# by another run used (0: whole episodes); by default the same as this run's.
FROZEN_DEFENCE_ARGS=()
if [[ -n ${FROZEN_DEFENCE_HORIZON:-} ]]; then
  FROZEN_DEFENCE_ARGS=(--frozen-defence-horizon "$FROZEN_DEFENCE_HORIZON")
fi
# CARRY_LSTM_MEMORY=1 keeps recurrent memory across rollout segments (cleared
# only at episode ends) and trains each segment from the memory it started
# with, instead of restarting memory every BPTT_HORIZON steps.
MEMORY_ARGS=(--no-carry-lstm-memory)
if [[ ${CARRY_LSTM_MEMORY:-0} == 1 ]]; then
  MEMORY_ARGS=(--carry-lstm-memory)
fi

TRAIN_ARGS=(
  "${ANNEAL_LR_ARGS[@]}"
  --device cuda
  --num-workers "$NUM_WORKERS"
  --envs-per-worker "$ENVS_PER_WORKER"
  "${OVERLAP_ARGS[@]}"
  "${GRAPH_ARGS[@]}"
  "${GPU_FILLER_ARGS[@]}"
  "${COMPILE_ARGS[@]}"
  --log-interval-seconds "$LOG_INTERVAL_SECONDS"
  --frame-stack "$FRAME_STACK"
  --hidden-size "$HIDDEN_SIZE"
  --entity-width "$ENTITY_WIDTH"
  --observation "$OBSERVATION"
  --network "$NETWORK"
  --learning-rate "$LEARNING_RATE"
  --ent-coef "$ENT_COEF"
  --past-kl-coef "$PAST_KL_COEF"
  --uniform-kl-base-coef "$UNIFORM_KL_BASE_COEF"
  --uniform-kl-power "$UNIFORM_KL_POWER"
  --uniform-kl-min-coef "$UNIFORM_KL_MIN_COEF"
  --vf-coef "$VF_COEF"
  --clip-coef "$CLIP_COEF"
  --gamma "$GAMMA"
  --ball-potential "$BALL_POTENTIAL"
  --player-potential "$PLAYER_POTENTIAL"
  --player-potential-fade-speed "$PLAYER_POTENTIAL_FADE_SPEED"
  --possession-potential "$POSSESSION_POTENTIAL"
  "${ADR_ARGS[@]}"
  "${FETCH_ARGS[@]}"
  "${TOUCH_ARGS[@]}"
  "${PITCH_ARGS[@]}"
  "${KEEPER_ARGS[@]}"
  "${RESUME_ARGS[@]}"
  --evaluation-interval "$EVALUATION_INTERVAL"
  --evaluation-play-interval "$EVALUATION_PLAY_INTERVAL"
  --evaluation-difficulties "$EVALUATION_DIFFICULTIES"
  --evaluation-episodes "$EVALUATION_EPISODES"
  --evaluation-workers "$EVALUATION_WORKERS"
  --gae-lambda "$GAE_LAMBDA"
  --update-epochs "$UPDATE_EPOCHS"
  --num-minibatches "$NUM_MINIBATCHES"
  --bptt-horizon "$BPTT_HORIZON"
  "${MEMORY_ARGS[@]}"
  --seed "$SEED"
  "${FROZEN_DEFENCE_ARGS[@]}"
  --total-timesteps "$TOTAL_TIMESTEPS"
  --wandb
  --wandb-project google-football-fast-rl
  --wandb-group "$WANDB_GROUP"
  ${WANDB_TAG:+--wandb-tag "$WANDB_TAG"}
  --data-dir "$RUN_ROOT/checkpoints"
)

module purge
export PATH="$ENV_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$TOOLCHAIN_PREFIX/lib:$ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${ENGINE_DIR:+$ENGINE_DIR:}$REPO:$REPO/third_party"
export GFOOTBALL_DATA_DIR="$REPO/third_party/gfootball_engine/data"
export GFOOTBALL_FONT="$REPO/third_party/fonts/AlegreyaSansSC-ExtraBold.ttf"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Fail in seconds rather than after the queue: scripts/preflight.py checks
# the interpreter, the engine ENGINE_DIR names (a 48-direction angle press
# when DIRECTIONS > 16) and RESUME_STATE's checkpoint and opponent pool, with
# the trainer's own arguments.  PREFLIGHT=0 skips it; PREFLIGHT_ONLY=1 stops
# after it (check a launch's settings in a CPU job, e.g.
# `PREFLIGHT_ONLY=1 SLURM_CPUS_PER_TASK=8 bash sbatch/train_selfplay.sbatch`).
if [[ ${PREFLIGHT:-1} != 0 ]]; then
  "$ENV_PREFIX/bin/python" -u "$REPO/scripts/preflight.py" "${TRAIN_ARGS[@]}"
fi
if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then
  exit 0
fi

mkdir -p "$RUN_ROOT/checkpoints" "$REPO/sbatch/logs"
# Every engine reset re-reads animations, meshes and bitmaps from the data
# dir.  From /scratch that is ~280 ms per reset with multi-second stragglers
# when 30 workers reset at once; from node-local memory it is ~28 ms.
if [[ ${LOCAL_GAME_DATA:-1} == 1 ]]; then
  # WANDB_TAG keeps two trainers that share a job from sharing a copy.
  LOCAL_DATA=/dev/shm/gfootball-data-${SLURM_JOB_ID}${WANDB_TAG:+-$WANDB_TAG}
  mkdir -p "$LOCAL_DATA"
  cp -r "$GFOOTBALL_DATA_DIR/." "$LOCAL_DATA/"
  export GFOOTBALL_DATA_DIR="$LOCAL_DATA"
fi

if [ -f "$PUFFER_SOCCER/.env" ]; then
  set -a
  source "$PUFFER_SOCCER/.env"
  set +a
fi

# PufferLib looks for its bundled resources relative to the working directory.
if [[ ! -e "$REPO/resources" ]]; then
  ln -s "$TOOLCHAIN_PREFIX/lib/python3.10/site-packages/pufferlib/resources" \
    "$REPO/resources"
fi

cleanup() {
  if [[ -n ${LOCAL_DATA:-} ]]; then
    rm -rf "$LOCAL_DATA"
  fi
}
trap cleanup EXIT

nvidia-smi

cd "$RUN_ROOT"
"$ENV_PREFIX/bin/python" -u -m gfootball.examples.train_puffer "${TRAIN_ARGS[@]}"
