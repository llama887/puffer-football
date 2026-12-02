#!/bin/bash
#SBATCH --job-name=autopsy
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=05:00:00
# Runs every line of $CONFIGS (label | autopsy.py arguments) in turn with
# CPUs - 2 worker processes; each writes $OUT/<label>.json.
set -uo pipefail
REPO=/scratch/wz2445/puffer-football
TOOLCHAIN_PREFIX=/scratch/$USER/.conda/envs/football-fast
export PATH="$REPO/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$TOOLCHAIN_PREFIX/lib:$REPO/.venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$REPO/third_party"
LOCAL_DATA=/dev/shm/gfootball-data-${SLURM_JOB_ID}
mkdir -p "$LOCAL_DATA"; cp -r "$REPO/third_party/gfootball_engine/data/." "$LOCAL_DATA/"
export GFOOTBALL_DATA_DIR="$LOCAL_DATA"
trap 'rm -rf "$LOCAL_DATA"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$REPO"
W=$((SLURM_CPUS_PER_TASK - 2))
while IFS='|' read -r label rest; do
  label=$(echo $label); [[ -z $label || $label == \#* ]] && continue
  [[ -s $OUT/$label.json ]] && continue
  echo "== $label $(date +%T)"
  "$REPO/.venv/bin/python" analysis/selfplay-gap-20261201/scripts/autopsy.py \
    $rest --workers $W --label "$label" --output "$OUT/$label.json" 2>&1 | grep -E "SUMMARY|Error|error" | tail -3
done < "$CONFIGS"
echo ALL_DONE
