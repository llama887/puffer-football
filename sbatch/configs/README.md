# Launch settings

Each `.env` file is `KEY=VALUE` lines for `sbatch/train_selfplay.sbatch`
(comments allowed); a key set again in a later file replaces the earlier
value.  `trial17.env` is the tuned base every run since
2026-10-21 started from; the others list only what an experiment changed on
top of it.

```shell
settings() { grep -hv '^#' "$@" | grep . |
  awk -F= '!($1 in v) {k[++n] = $1} {v[$1] = $0} END {for (i = 1; i <= n; i++) print v[k[i]]}' |
  paste -sd, -; }
sbatch --array=0-2 --account=<account> --mem=96G --job-name=football-touch \
  --export=ALL,$(settings sbatch/configs/trial17.env sbatch/configs/touch-reward.env) \
  sbatch/train_selfplay.sbatch
```

`optuna-kl-20261018-summary.json` is that study's summary (trial counts, the
top trials with their values and parameters, and parameter importances),
from `scripts/tune_optuna.py summarize`.  Trial 0 is the launcher's defaults.
