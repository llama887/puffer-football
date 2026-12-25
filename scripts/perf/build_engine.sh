#!/bin/bash
# Build one engine variant: build_engine.sh <variant> [cmake args...]
# MARCH is the CPU to build for; the default needs AVX-512, empty runs anywhere.
# SNAPSHOT (a policy's state_dict) builds twice: first to count what matches it
# plays spend their time on, then for that (same results, about a tenth faster).
# Source: $REPO/third_party/gfootball_engine; result: $WORK/pkg/<variant>.
set -euo pipefail
WORK=${WORK:-/scratch/fyy2003/experiments/pf-speed-20261221}
REPO=${REPO:-$WORK/repo}
VENV=/scratch/fyy2003/repos/football/.venv
TOOL=/scratch/fyy2003/.conda/envs/football-fast
variant=$1; shift
export PATH="$TOOL/bin:$VENV/bin:$PATH"
export CC="$TOOL/bin/x86_64-conda-linux-gnu-cc" CXX="$TOOL/bin/x86_64-conda-linux-gnu-c++"
export AR="$TOOL/bin/x86_64-conda-linux-gnu-gcc-ar" RANLIB="$TOOL/bin/x86_64-conda-linux-gnu-gcc-ranlib"
export CMAKE_PREFIX_PATH="$TOOL" CPATH="$TOOL/include" PKG_CONFIG_PATH="$TOOL/lib/pkgconfig"
export LD_LIBRARY_PATH="$TOOL/lib:$VENV/lib"
build=$WORK/build/$variant
if [ -n "${SNAPSHOT:-}" ]; then
  counts=$WORK/build/$variant-counts
  rm -rf "$counts"; mkdir -p "$counts"
  SNAPSHOT= "$0" "$variant-counting" -DGFOOTBALL_PGO=generate \
    -DGFOOTBALL_PGO_DIR="$counts" "$@"
  for scale in 0.35 0.6 1.0; do
    (source "$REPO/scripts/perf/env.sh" "$variant-counting"
     python "$REPO/scripts/perf/bench_actors.py" --write-counts --matches 4 \
       --seconds "${SECONDS_COUNTED:-20}" --pitch-scale $scale \
       --snapshot "$SNAPSHOT" --trained-ranges) > "$counts/play-$scale.log" 2>&1
  done
  # Compiled in another directory, the objects would look for other names.
  build=$WORK/build/$variant-counting
  set -- -DGFOOTBALL_PGO=use -DGFOOTBALL_PGO_DIR="$counts" "$@"
fi
mkdir -p "$build" "$WORK/pkg/$variant/gfootball_engine"
cd "$build"
cmake "$REPO/third_party/gfootball_engine" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_AR="$AR" -DCMAKE_RANLIB="$RANLIB" \
  -DPython_ROOT_DIR="$VENV" -DPython_FIND_VIRTUALENV=ONLY \
  -DCMAKE_NO_SYSTEM_FROM_IMPORTED=ON -DGFOOTBALL_MARCH="${MARCH-x86-64-v4}" "$@" > cmake.log 2>&1 || { tail -30 cmake.log; exit 1; }
make -j "${JOBS:-16}" > make.log 2>&1 || { grep -E "error|Error" -A6 make.log | head -60; exit 1; }
cp -f libgame.so "$WORK/pkg/$variant/gfootball_engine/_gameplayfootball.so.new"
mv -f "$WORK/pkg/$variant/gfootball_engine/_gameplayfootball.so.new" "$WORK/pkg/$variant/gfootball_engine/_gameplayfootball.so"
cp -f "$REPO/third_party/gfootball_engine/__init__.py" "$WORK/pkg/$variant/gfootball_engine/"
echo "built $variant"
