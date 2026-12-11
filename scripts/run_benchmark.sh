#!/usr/bin/env bash
# A sweep over suites and tasks of a benchmark on one seed, one episode after another.
#   bash scripts/run_benchmark.sh <benchmark> <seed> [suite ...]
#     benchmark  libero | pro | plus
#     suite ...  suites to run (default: every suite of the benchmark)
#   TASKS="0 1 2 ..."   task indices to run in each suite (default: 0..9, every task of a LIBERO / LIBERO-Pro suite)
#   MODE / RUN as in scripts/run_episode.sh.
# Finished or claimed episodes are skipped, so the same command can be started a second time to run two episodes in parallel.
set -uo pipefail
BENCH="${1:?benchmark: libero | pro | plus}"; SEED="${2:?seed}"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export MODE="${MODE:-planner}"; export RUN="${RUN:-${BENCH}_${MODE}}"
case "$BENCH" in
  libero|plus) SUITES="libero_spatial libero_object libero_goal libero_10" ;;
  pro)         SUITES="libero_spatial_task libero_spatial_swap libero_object_task libero_object_swap libero_goal_task libero_goal_swap libero_10_task libero_10_swap" ;;
  *) echo "unknown benchmark '$BENCH' (libero | pro | plus)" >&2; exit 2 ;;
esac
[ $# -gt 0 ] && SUITES="$*"
TASKS="${TASKS:-0 1 2 3 4 5 6 7 8 9}"
mkdir -p "runs/$RUN"; LOG="runs/$RUN/progress.log"

for suite in $SUITES; do for task in $TASKS; do
  [ -d "runs/$RUN/${suite}_t${task}_s$SEED" ] && continue
  mkdir "runs/$RUN/.claim_${suite}_t${task}_s$SEED" 2>/dev/null || continue
  echo "$(date '+%F %T') start $suite t$task" >> "$LOG"
  bash scripts/run_episode.sh "$BENCH" "$suite" "$task" "$SEED"
  echo "$(date '+%F %T') done  $suite t$task rc=$?" >> "$LOG"
done; done
python3 scripts/summarize.py "runs/$RUN"
