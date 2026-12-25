# source env.sh <engine variant or package dir>: run Python against one engine.
WORK=${WORK:-/scratch/fyy2003/experiments/pf-speed-20261221}
REPO=${REPO:-$WORK/repo}
VENV=/scratch/fyy2003/repos/football/.venv
TOOL=/scratch/fyy2003/.conda/envs/football-fast
case "$1" in /*) ENGINE=$1;; *) ENGINE=$WORK/pkg/$1;; esac
export PATH="$VENV/bin:$PATH" LD_LIBRARY_PATH="$TOOL/lib:$VENV/lib"
export PYTHONPATH="$ENGINE:$REPO:$REPO/third_party"
export GFOOTBALL_DATA_DIR=/dev/shm/gfootball-perf-$USER
if [ ! -d "$GFOOTBALL_DATA_DIR" ]; then
  mkdir -p "$GFOOTBALL_DATA_DIR"; cp -r "$REPO/third_party/gfootball_engine/data/." "$GFOOTBALL_DATA_DIR/"
fi
export GFOOTBALL_FONT="$REPO/third_party/fonts/AlegreyaSansSC-ExtraBold.ttf"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
