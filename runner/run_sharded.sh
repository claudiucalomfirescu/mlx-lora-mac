#!/usr/bin/env bash
# Run a sharded job to the end under the memory watchdog, restarting it when it asks for that.
#   caffeinate -is runner/run_sharded.sh runner/toy.yaml           # Ctrl-C stops it; the same command resumes it
#   runner/run_sharded.sh runner/toy.yaml --max-shards 3           # extra arguments go to shard_runner.py
# Environment: PYTHON (default python), MIN_AVAIL_GB (default 12.5: free memory needed at the start, about the job's peak
# + 3.5 GB), BLOCK_ON (regex of other GPU jobs to wait for), RETRY_S (default 300: wait after a crash).
# Every attempt has its own log and guard record in outputs/logs/. The exit code is that of the last attempt.
set -u
[ $# -ge 1 ] || { echo "usage: runner/run_sharded.sh CONFIG [shard_runner arguments]"; exit 2; }
cd "$(dirname "$0")/.." || exit 2
child=
trap '[ -z "$child" ] || { kill "$child" 2>/dev/null; wait "$child"; }; exit 130' INT TERM    # the watchdog stops the job
CFG=$1; shift
PY=${PYTHON:-python}
NAME=$(basename "$CFG" .yaml)
CONTROL=$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get("control_file") or "")' "$CFG") || exit 30
mkdir -p outputs/logs
failures=0
while true; do
  while [ -n "$CONTROL" ] && grep -q '^pause' "$CONTROL" 2>/dev/null; do sleep 60; done
  attempt=${NAME}_$(date +%Y%m%dT%H%M%S)
  "$PY" scripts/run_guarded.py --name "$attempt" --min-avail-gb "${MIN_AVAIL_GB:-12.5}" \
      ${CONTROL:+--control-file "$CONTROL"} ${BLOCK_ON:+--block-on "$BLOCK_ON"} -- "$PY" runner/shard_runner.py "$CFG" "$@" &
  child=$!; wait $child; rc=$?; child=
  echo "$(date +%FT%T) $attempt rc=$rc" | tee -a "outputs/logs/${NAME}_chain.log"
  case $rc in
    0)     exit 0 ;;
    11|12) failures=0; sleep 1 ;;              # shard limit or memory growth: a fresh process goes on
    10)    failures=0; sleep 5 ;;              # paused, or a competing job is running
    3)     sleep 120 ;;                        # refused by the watchdog: too little memory, or another job
    2|20|30) tail -n 3 "outputs/logs/$attempt.log"; exit $rc ;;
    *)     failures=$((failures + 1)); tail -n 5 "outputs/logs/$attempt.log"
           [ $failures -lt 6 ] || { echo "6 failures in a row: stopping"; exit $rc; }
           sleep "${RETRY_S:-300}" ;;
  esac
done
