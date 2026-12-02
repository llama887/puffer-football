#!/bin/bash
#SBATCH --job-name=r5-chain
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
# Scores a round after its training jobs, without a login-node process:
#   sbatch --dependency=afterany:<training job ids> --account=<acct> \
#     "--export=ALL,ARMS=<arm ...>,OUT=<dir>,ACCT=<scoring account>" chain.sbatch
# Stage 1 picks each run's checkpoints (pick_best.py, logs
# sbatch/logs/iw-<arm>-*.out) and submits autopsy.sbatch (on cs), then
# resubmits itself after it.  Stage 2 writes $OUT/report.txt (summarize.py),
# ending in REPORT_DONE.  OUT may already hold other arms' results (controls).
set -uo pipefail
REPO=/scratch/wz2445/puffer-football
SCRIPTS=$REPO/analysis/selfplay-gap-20261201/scripts
PY=$REPO/.venv/bin/python
cd "$REPO"
if [[ ${STAGE:-pick} == report ]]; then
  {
    sacct -j "$SCORING" -X -n --format=State | sort | uniq -c
    "$PY" "$SCRIPTS/summarize.py" "$OUT"
    echo REPORT_DONE
  } > "$OUT/report.txt" 2>&1
  exit
fi
specs=()
for arm in $ARMS; do
  for log in sbatch/logs/iw-$arm-*.out; do
    specs+=("$arm=$log")
  done
done
"$PY" "$SCRIPTS/pick_best.py" "${specs[@]}" > "$OUT/configs_round.txt"
# SCORE_PARTITION (default cs, CPU only; the scoring needs no GPU) and
# SCORE_CPUS pick where autopsy.sbatch runs; h100_tandon needs --gres.
gres=()
[[ ${SCORE_PARTITION:-cs} == *tandon* ]] && gres=(--gres=gpu:1)
j=$(sbatch --parsable --account="$ACCT" --partition="${SCORE_PARTITION:-cs}" \
  "${gres[@]}" --cpus-per-task="${SCORE_CPUS:-16}" --mem=64G \
  --time=08:00:00 --job-name=r5-score \
  --output="$OUT/logs/%x-%j.out" \
  --export=ALL,CONFIGS="$OUT/configs_round.txt",OUT="$OUT" \
  "$SCRIPTS/autopsy.sbatch")
echo "scoring $j"
sbatch --dependency=afterany:"$j" --account="$SLURM_JOB_ACCOUNT" --output="$OUT/logs/%x-%j.out" \
  "--export=ALL,STAGE=report,SCORING=$j,ARMS=$ARMS,OUT=$OUT,ACCT=$ACCT" \
  "$SCRIPTS/chain.sbatch"
