#!/usr/bin/env bash
# Reproduce the results.
#   ./reproduce.sh          tests, every chain in DATA_DIR, the single-name stress book       (~15 min)
#   ./reproduce.sh full     also the warp / bump-range study                                  (~30 min)
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] && set -a && . ./.env && set +a
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python -m pytest -q
python data/fetch.py --verify || echo "note: reference snapshots missing or different; results will differ from results/"

python exp/01_fit_days.py
python exp/07_single_name.py --shocks
if [ "${1:-quick}" = "full" ]; then
  python exp/02_warp.py
fi
