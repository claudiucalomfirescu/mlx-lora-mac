#!/usr/bin/env bash
# One full trial for one config, one memory-guarded job at a time:
# data -> row check -> 4-step smoke run -> training -> base and adapter evaluation -> server check -> pass or fail.
# Usage, from anywhere with the venv active: scripts/run_trial.sh configs/recipe.yaml
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: scripts/run_trial.sh configs/<name>.yaml"; exit 2; }
cd "$(dirname "$0")/.."
CFG=$1
PY=${PYTHON:-python}
NAME=$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); from common import load_cfg; print(load_cfg(sys.argv[1])["name"])' "$CFG")

guarded() {   # guarded <job name> <script> [arguments]
  local job=$1; shift
  echo "== $job"
  "$PY" scripts/run_guarded.py --name "${NAME}_$job" -- "$PY" "$@" || {
    local rc=$?
    echo "STOP: $job ended with code $rc. Last lines of outputs/logs/${NAME}_$job.log:"
    tail -n 5 "outputs/logs/${NAME}_$job.log" 2>/dev/null || true
    exit $rc
  }
}

guarded data scripts/make_data.py "$CFG"
"$PY" scripts/check_rows.py "$CFG"
guarded smoke scripts/train.py "$CFG" --smoke
guarded train scripts/train.py "$CFG"
RUN=$(ls -d outputs/runs/[0-9]*-[0-9]*_"$NAME" | tail -n 1)
guarded eval_base scripts/evaluate.py "$CFG" --tag "${NAME}_base"
guarded eval_tuned scripts/evaluate.py "$CFG" --tag "${NAME}_tuned" --adapter "$RUN/adapters"
guarded serve scripts/server_check.py "$CFG" --adapter "$RUN/adapters" --ref "${NAME}_tuned" --base "${NAME}_base"
echo "adapter: $RUN/adapters"
"$PY" scripts/summarize.py "$NAME"
