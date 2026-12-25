#!/bin/bash
# bench_train.sh <engine variant or dir> <tag> [extra train_puffer args...]
# The production training command (v4 race config) for a few epochs; prints
# its benchmark line.  EPOCHS, WORKERS and PROBE override the defaults.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
engine=$1 tag=$2; shift 2
source "$here/env.sh" "$engine"
out=${OUT:-$WORK/bench/train-$tag-$$}
mkdir -p "$out"; cd "$out"
[ -e "$REPO/resources" ] || ln -s "$TOOL/lib/python3.10/site-packages/pufferlib/resources" "$REPO/resources"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 500 > gpu.csv & smi=$!
python -u ${PROGRAM:--m gfootball.examples.train_puffer} \
  --num-workers "${WORKERS:-46}" --envs-per-worker 1 \
  --network entity --entity-width 64 --observation entities --frame-stack 1 --hidden-size 256 \
  --directions 48 --factored-actions --direction-harmonics 0 --no-power-kicks \
  --learning-rate 0.00035 --gamma 0.995 --gae-lambda 0.934 --clip-coef 0.13 --vf-coef 0.5 \
  --update-epochs 2 --num-minibatches 4 --bptt-horizon 32 --carry-lstm-memory \
  --past-kl-coef 0.04 --uniform-kl-base-coef 0.02 --uniform-kl-power 0.55 --uniform-kl-min-coef 0.00025 --ent-coef 0 \
  --touch-reward 0 --ball-potential 0 --player-potential 0 --penalty-value 0.75 \
  --no-keeper-waits --keeper-margin 0.10 --fsp-defence-fraction 0 \
  --adr-probe-defence pool --adr-probe-opponent oldest --adr-probe-fraction "${PROBE:-0.2}" \
  --adr-rule ratio --adr-low-threshold 0.15 --adr-high-threshold 0.50 \
  --adr-high-ratio 0.85 --adr-low-ratio 0.50 --adr-max-lead 0.35 --adr-head-start-min -0.10 \
  --pitch-scale-ladder 0.35:0.55:0.75:1 --pitch-scale-start 0 --pitch-scale-end 0.65 \
  --no-gpu-filler --overlap-collection --graph-update --graph-actor \
  --no-wandb --seed 20261215 --total-timesteps 1000000000 \
  --data-dir "$out/ckpt" --benchmark-epochs "${EPOCHS:-60}" "$@" > train.log 2>&1
kill $smi
util=$(tail -n 40 gpu.csv | awk -F, '{s+=$1; m=$2} END {printf "gpu %.0f%% mem %d MiB", s/NR, m}')
echo "TRAIN $tag $util $(grep -a trained_sps train.log | tail -1)"
grep -a -E "Error|Traceback" -A12 train.log | tail -20
