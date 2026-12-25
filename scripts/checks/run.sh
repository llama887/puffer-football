#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/checks/comments.py
python3 scripts/checks/hot_paths.py
built=$(mktemp -d); trap 'rm -rf "$built"' EXIT
${CXX:-g++} -std=c++14 -O2 -ffp-contract=off -mfma \
  -Ithird_party/gfootball_engine/src scripts/checks/engine_math.cpp \
  -o "$built/engine_math"
"$built/engine_math"
python3 scripts/checks/model/run.py
