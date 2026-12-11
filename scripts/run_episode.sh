#!/usr/bin/env bash
# One episode.
#   bash scripts/run_episode.sh <benchmark> <suite> <task> <seed> [extra rpent flags]
#     benchmark  libero | pro | plus
#     suite      libero:  libero_spatial | libero_object | libero_goal | libero_10
#                pro:     libero_{spatial,object,goal,10}_{task,swap}
#                plus:    libero_spatial | libero_object | libero_goal | libero_10
#     task       task index in the suite
#   MODE=planner (default)   LLM planner + action chunks
#   MODE=no_planner          SAM3 text grounding + action chunks, zero LLM requests
#   RUN=<name>               output goes to runs/<name>/<suite>_t<task>_s<seed>/ (default: <benchmark>_<mode>)
# Settings are read from chunkact.env in the repository root (copy configs/env.example).
set -euo pipefail
BENCH="${1:?benchmark: libero | pro | plus}"; SUITE="${2:?suite}"; TASK="${3:?task}"; SEED="${4:?seed}"; shift 4
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/chunkact.env" ] || { echo "missing $ROOT/chunkact.env (copy configs/env.example)" >&2; exit 2; }
set -a; . "$ROOT/chunkact.env"; set +a
PY="${PYTHON:-$ROOT/.venv/bin/python}"
MODE="${MODE:-planner}"; RUN="${RUN:-${BENCH}_${MODE}}"
VLA_ENDPOINT="${VLA_ENDPOINT:-http://127.0.0.1:43011}"; SAM3_ENDPOINT="${SAM3_ENDPOINT:-http://127.0.0.1:43012}"

case "$BENCH" in
  libero) LTYPE=standard; PKG=libero ;;
  pro)    LTYPE=pro;  PKG=liberopro; export LIBERO_TYPE=pro ;;
  plus)   LTYPE=plus; PKG=liberoplus; export LIBERO_TYPE=plus
          export PYTHONPATH="$ROOT/deps/LIBERO-plus${PYTHONPATH:+:$PYTHONPATH}" ;;
  *) echo "unknown benchmark '$BENCH' (libero | pro | plus)" >&2; exit 2 ;;
esac

# LIBERO reads its asset / BDDL / init-state locations from $LIBERO_CONFIG_PATH/config.yaml; written once per benchmark.
CFG="$ROOT/.libero_config/$BENCH"
if [ ! -f "$CFG/config.yaml" ]; then
  mkdir -p "$CFG"
  if [ "$BENCH" = plus ]; then
    B="$ROOT/deps/LIBERO-plus/liberoplus/liberoplus"; A="$ROOT/deps/liberoplus_assets"
  else
    B="$("$PY" -c "import importlib.util as u, os; print(os.path.join(list(u.find_spec('$PKG').submodule_search_locations)[0], '$PKG'))")"; A="$B/assets"
  fi
  printf 'assets: %s\nbddl_files: %s\nbenchmark_root: %s\ndatasets: %s\ninit_states: %s\n' \
    "$A" "$B/bddl_files" "$B" "$B/../datasets" "$B/init_files" > "$CFG/config.yaml"
fi
export LIBERO_CONFIG_PATH="$CFG" CHUNKACT_RPENT_DIR=rpent MUJOCO_GL="${MUJOCO_GL:-egl}"

OUT="$ROOT/runs/$RUN/${SUITE}_t${TASK}_s${SEED}"
if [ -e "$OUT" ]; then mv "$OUT" "${OUT}.prev_$(date +%Y%m%d_%H%M%S)"; fi
mkdir -p "$OUT"

case "$MODE" in
  planner)
    : "${CODEX_MODEL:?set CODEX_MODEL in chunkact.env}"
    export CHUNKACT_MEMORY=none          # memory-free test time: nothing from memory reaches the planner
    ENTRY="$ROOT/chunkact/planner.py" ;;
  no_planner)
    CODEX_MODEL="${CODEX_MODEL:-none}"          # required by the CLI, never contacted
    ENTRY="$ROOT/chunkact/no_planner.py" ;;
  *) echo "unknown MODE '$MODE' (planner | no_planner)" >&2; exit 2 ;;
esac
echo "$CODEX_MODEL" > "$OUT/model.txt"; echo "${REASONING_EFFORT:-default}" > "$OUT/reasoning.txt"
echo "run=$RUN benchmark=$BENCH suite=$SUITE task=$TASK seed=$SEED mode=$MODE model=$CODEX_MODEL out=$OUT"

cd "$ROOT/configs/empty_workdir"                # the planner's shell starts in a directory with no guides or memory
exec "$PY" "$ENTRY" --memory-profile local --memory-dir "$ROOT/configs/empty_memory/libero" \
  --robot libero --libero-type "$LTYPE" \
  --suite "$SUITE" --task "$TASK" --seed "$SEED" \
  --planner codex --model "$CODEX_MODEL" ${REASONING_EFFORT:+--reasoning-effort "$REASONING_EFFORT"} \
  ${MAX_TURNS:+--max-turns "$MAX_TURNS"} ${PLANNER_TIMEOUT_S:+--planner-timeout-s "$PLANNER_TIMEOUT_S"} \
  --vla-endpoint "$VLA_ENDPOINT" --sam3-endpoint "$SAM3_ENDPOINT" \
  --output-dir "$OUT" "$@" > "$OUT/console.log" 2>&1
