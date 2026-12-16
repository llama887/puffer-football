#!/bin/bash
#SBATCH --job-name=football-optuna-kl
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
# One Optuna trial per array task (scripts/tune_optuna.py).  Create the study
# once with `tune_optuna.py init --study DIR` (DIR holds a repo/ snapshot),
# then submit from DIR/repo with OPTUNA_STUDY=DIR and OPTUNA_STEPS (agent
# steps per trial, sized from a pilot run so the goal rate against the bot
# has started to flatten), e.g. --array=0-7%4 on each of several accounts.
# Size --time to the trial: ~2.8 h per 1B steps of training at ~100k
# samples/s plus ~1 min per evaluation (every 500 epochs, ~16M steps).
# Optuna runs from its own small venv (OPTUNA_PYTHON) so it never touches
# the trainer's environment, whose numpy comes from the conda toolchain.
# OPTUNA_EVALUATION_INTERVAL shortens the evaluation interval for smoke tests.
#SBATCH --output=sbatch/logs/%x-%A_%a.out
#SBATCH --error=sbatch/logs/%x-%A_%a.err
set -euo pipefail
: "${OPTUNA_STUDY:?Set OPTUNA_STUDY to the study directory}"
: "${OPTUNA_STEPS:?Set OPTUNA_STEPS to the agent steps per trial}"
# The trainer copies game data to node-local memory under this name; remove
# it even if the trainer is stopped early by the pruner.
trap 'rm -rf "/dev/shm/gfootball-data-${SLURM_JOB_ID}"' EXIT
"${OPTUNA_PYTHON:-/scratch/$USER/envs/optuna/bin/python}" -u \
  "$OPTUNA_STUDY/repo/scripts/tune_optuna.py" run --study "$OPTUNA_STUDY" \
  --steps "$OPTUNA_STEPS" \
  ${OPTUNA_EVALUATIONS:+--evaluations "$OPTUNA_EVALUATIONS"} \
  ${OPTUNA_EVALUATION_INTERVAL:+--evaluation-interval "$OPTUNA_EVALUATION_INTERVAL"}
