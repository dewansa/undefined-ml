#!/usr/bin/env bash
# Entry point for every Runpod pod in this project. The pod's start command is:
#   git clone -b <branch> https://github.com/dewansa/undefined-ml /root/code && bash /root/code/scripts/pod_job.sh
# The JOB environment variable picks what to run. Everything a human (or Claude) needs to
# read later is written under /workspace/public, which is served read-only over HTTP on
# port 8000 (the Runpod proxy URL https://<pod-id>-8000.proxy.runpod.net/).
set -uo pipefail
: "${JOB:?set JOB to prep, gpu_smoke, full or ladder}"
export PGN=${PGN:-/workspace/raw/lichess_2026-10_prefix.pgn.zst}
PUB=/workspace/public
mkdir -p "$PUB" /workspace/raw /workspace/data /workspace/runs
cd /root/code
(cd "$PUB" && nohup python3 -m http.server 8000 > /dev/null 2>&1 &)
(while true; do { date -u; git -C /root/code rev-parse HEAD; nproc; free -g | head -2;
   nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null;
   ls -l /workspace/raw /workspace/data/* 2>/dev/null | head -30; df -h /workspace | tail -1; } > "$PUB/pod_status_${JOB}.txt" 2>&1; sleep 20; done &)

export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || pip install -q uv > "$PUB/setup_${JOB}.log" 2>&1
EXTRA=cpu; command -v nvidia-smi > /dev/null && EXTRA=cu128
# Keep the virtualenv and uv cache on the network volume so pod restarts are fast.
export UV_PROJECT_ENVIRONMENT=/workspace/venv-$EXTRA UV_CACHE_DIR=/workspace/uv-cache UV_LINK_MODE=copy
uv sync --extra "$EXTRA" >> "$PUB/setup_${JOB}.log" 2>&1
echo "setup done extra=$EXTRA" >> "$PUB/setup_${JOB}.log"

LOG="$PUB/${JOB}.log"
echo "JOB=$JOB start $(date -u) sha=$(git rev-parse HEAD)" > "$LOG"
case "$JOB" in
  prep)
    bash scripts/jobs/download.sh >> "$LOG" 2>&1 || { echo "download failed" >> "$LOG"; sleep infinity; }
    rm -rf /workspace/data/full /workspace/data/partial
    uv run python -m chessgpt.prepare_data --pgn "$PGN" --out /workspace/data/full \
      --snapshot-at "${SNAPSHOT_AT:-2000000}" --snapshot-dir /workspace/data/partial \
      --workers "$(( $(nproc) - 1 ))" --max-games "${MAX_GAMES:-10000000}" >> "$LOG" 2>&1
    cp /workspace/data/full/stats.json "$PUB/data_stats.json"
    ;;
  *)
    bash "scripts/jobs/${JOB}.sh" >> "$LOG" 2>&1
    ;;
esac
echo "JOB=$JOB exit=$? end $(date -u)" >> "$LOG"
sleep infinity
