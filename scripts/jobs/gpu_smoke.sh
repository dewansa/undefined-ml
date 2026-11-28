#!/usr/bin/env bash
# GPU smoke test + learning-rate sweeps, all in one pod session (the API key cannot exec,
# so the pod runs this script on start and serves results from /workspace/public).
set -uo pipefail
PUB=/workspace/public; R=/workspace/runs; mkdir -p "$R"
nvidia-smi > "$PUB/nvidia_smi.txt" 2>&1
until [ -f /workspace/data/full/stats.json ]; do echo "waiting for data $(date -u)" > "$PUB/gpu_waiting.txt"; sleep 15; done
rm -f "$PUB/gpu_waiting.txt"
uv run pytest -q > "$PUB/pytest_gpu.txt" 2>&1; echo "pytest exit=$?" >> "$PUB/pytest_gpu.txt"
export_run() { mkdir -p "$PUB/runs/$1"; cp "$R/$1"/{scalars.jsonl,status.json,samples.txt} "$PUB/runs/$1/" 2>/dev/null; cp "$R/$1/train.log" "$PUB/runs/$1/" 2>/dev/null; }

# 1. Throughput + compile check + checkpoint/resume on the full config.
N=smoke_full
rm -rf "$R/$N"
uv run chessgpt-train --config configs/full.toml --out "$R/$N" --set train.max_steps=300 \
  --set train.warmup_steps=50 --set train.eval_interval=150 --set train.eval_games=300 \
  --set train.stop_after_steps=150 > "$R/$N.part1.log" 2>&1
uv run chessgpt-train --config configs/full.toml --out "$R/$N" --set train.max_steps=300 \
  --set train.warmup_steps=50 --set train.eval_interval=150 --set train.eval_games=300 \
  > "$R/$N.part2.log" 2>&1
mkdir -p "$R/$N"; cat "$R/$N.part1.log" "$R/$N.part2.log" > "$R/$N/train.log"; export_run $N
echo "smoke done" > "$PUB/stage_smoke_done"

# 2. LR sweep on the small model.
for LR in 5e-4 1e-3 2e-3 4e-3 8e-3; do
  N=sweep_small_lr$LR; rm -rf "$R/$N"; mkdir -p "$R/$N"
  uv run chessgpt-train --config configs/small.toml --out "$R/$N" --set train.lr=$LR --set train.max_steps=1000 > "$R/$N/train.log" 2>&1
  export_run $N
done
echo "small sweep done" > "$PUB/stage_small_sweep_done"

# 3. Short LR sweep on the full model (same steps, compiled).
for LR in 3e-4 6e-4 1.2e-3; do
  N=sweep_full_lr$LR; rm -rf "$R/$N"; mkdir -p "$R/$N"
  uv run chessgpt-train --config configs/full.toml --out "$R/$N" --set train.lr=$LR \
    --set train.max_steps=500 --set train.warmup_steps=100 --set train.eval_interval=500 \
    --set train.eval_games=300 --set train.ckpt_interval=100000 > "$R/$N/train.log" 2>&1
  export_run $N
done
echo "full sweep done" > "$PUB/stage_full_sweep_done"

# 4. Choose LR and length from the measurements, then start the full run right away
#    (no idle GPU). The full run resumes from its checkpoint if the pod is restarted.
if [ "${AUTO_FULL:-1}" = "1" ]; then
  export TRAIN_ARGS="$(uv run python scripts/plan_full_run.py)"
  echo "full run args: $TRAIN_ARGS" >> "$PUB/plan_args.txt"
  bash scripts/jobs/full.sh
fi
