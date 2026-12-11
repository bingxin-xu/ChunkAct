#!/usr/bin/env bash
# Start the pi0.5 VLA server and the SAM3 server that every episode talks to (about 17 GB of GPU memory together).
#   bash scripts/start_services.sh <gpu index>
# Ports 43011 (VLA) and 43012 (SAM3); pids and logs in logs/.  Stop with: kill $(cat logs/vla.pid) $(cat logs/sam3.pid)
set -euo pipefail
GPU="${1:?gpu index}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/chunkact.env" ] || { echo "missing $ROOT/chunkact.env (copy configs/env.example)" >&2; exit 2; }
set -a; . "$ROOT/chunkact.env"; set +a
: "${PI05_CHECKPOINT_PATH:?set PI05_CHECKPOINT_PATH in chunkact.env}" "${SAM3_CHECKPOINT_PATH:?set SAM3_CHECKPOINT_PATH in chunkact.env}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
mkdir -p "$ROOT/logs"; cd "$ROOT/rpent"
nohup "$PY" -m rpent.robots.components.pi05_vla_server --embodiment libero --cuda-device "$GPU" \
  --transport http --host 127.0.0.1 --port 43011 > "$ROOT/logs/vla_server.log" 2>&1 &
echo $! > "$ROOT/logs/vla.pid"
nohup "$PY" -m rpent.robots.components.sam3_server --cuda-device "$GPU" \
  --transport http --host 127.0.0.1 --port 43012 > "$ROOT/logs/sam3_server.log" 2>&1 &
echo $! > "$ROOT/logs/sam3.pid"
echo "started VLA $(cat "$ROOT/logs/vla.pid") on :43011 and SAM3 $(cat "$ROOT/logs/sam3.pid") on :43012 (ready after about two minutes)"
