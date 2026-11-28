#!/usr/bin/env bash
# The whole GPU session in one script (the API key cannot exec into pods, so the pod runs
# this on start and serves results from /workspace/public):
#   smoke test -> small LR sweep -> full-model LR sweep -> plan -> full run -> Elo ladder.
# Each finished stage leaves a marker in /workspace/runs/stages/, so a restarted pod
# skips what is already done instead of redoing (and re-billing) it.
set -uo pipefail
PUB=/workspace/public; R=/workspace/runs; S=$R/stages; mkdir -p "$R" "$S"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi > "$PUB/nvidia_smi.txt" 2>&1
# Train from local RAM, not the network volume (thousands of small random reads per step).
# Smoke test and sweeps use an early 2M-game snapshot; the full run waits for all data.
wait_data() {  # $1 = partial | full
  until [ -f "/workspace/data/$1/stats.json" ]; do echo "waiting for $1 data $(date -u)" > "$PUB/gpu_waiting.txt"; sleep 15; done
  rm -f "$PUB/gpu_waiting.txt"
  if [ ! -f "/dev/shm/$1/stats.json" ]; then
    mkdir -p "/dev/shm/$1" && cp "/workspace/data/$1"/{games.npy,moves.bin} "/dev/shm/$1/" && cp "/workspace/data/$1/stats.json" "/dev/shm/$1/"
  fi
  cp "/workspace/data/$1/stats.json" "$PUB/data_stats_$1.json"
  DATA="--set data.path=\"/dev/shm/$1\""
}
wait_data partial
uv run pytest -q > "$PUB/pytest_gpu.txt" 2>&1; echo "pytest exit=$?" >> "$PUB/pytest_gpu.txt"
export_run() { mkdir -p "$PUB/runs/$1"; cp "$R/$1"/{scalars.jsonl,status.json,samples.txt,train.log} "$PUB/runs/$1/" 2>/dev/null; }
fail() { echo "FAILED: $1 $(date -u)" > "$PUB/FAILED"; exit 1; }
train() { eval uv run chessgpt-train "$@" $DATA; }

# 1. Smoke test of the full config: throughput, memory, compile, stop at 150 and resume.
N=smoke_full
if [ ! -f "$S/$N" ]; then
  rm -rf "$R/$N"; mkdir -p "$R/$N"
  ARGS="--config configs/full.toml --out $R/$N --set train.max_steps=300 --set train.warmup_steps=50 --set train.eval_interval=150 --set train.eval_games=300"
  train $ARGS --set train.stop_after_steps=150 > "$R/$N/train.log" 2>&1 || { export_run $N; fail "smoke part 1"; }
  train $ARGS >> "$R/$N/train.log" 2>&1 || { export_run $N; fail "smoke part 2 (resume)"; }
  grep -q "resumed from step 150" "$R/$N/train.log" || fail "smoke: resume not detected"
  export_run $N; touch "$S/$N"
fi

# 2. LR sweep on the small model. (A failed sweep still gets its marker; the planner
#    simply ignores runs without a final validation loss.)
for LR in 5e-4 1e-3 2e-3 4e-3 8e-3; do
  N=sweep_small_lr$LR; [ -f "$S/$N" ] && continue
  rm -rf "$R/$N"; mkdir -p "$R/$N"
  train --config configs/small.toml --out "$R/$N" --set train.lr=$LR --set train.max_steps=1000 > "$R/$N/train.log" 2>&1
  export_run $N; touch "$S/$N"
done

# 3. Short LR sweep on the full model.
for LR in 3e-4 6e-4 1.2e-3; do
  N=sweep_full_lr$LR; [ -f "$S/$N" ] && continue
  rm -rf "$R/$N"; mkdir -p "$R/$N"
  train --config configs/full.toml --out "$R/$N" --set train.lr=$LR --set train.max_steps=500 \
    --set train.warmup_steps=100 --set train.eval_interval=500 --set train.eval_games=300 \
    --set train.ckpt_interval=100000 > "$R/$N/train.log" 2>&1
  export_run $N; touch "$S/$N"
done

# 4. Plan once (saved, so a restart resumes with the same schedule), then the full run.
wait_data full
if [ ! -f "$R/full/args.txt" ]; then
  mkdir -p "$R/full"
  uv run python scripts/plan_full_run.py "$R" > "$R/full/args.txt" 2> "$PUB/plan_stderr.txt" || fail "planner"
fi
cp "$R/plan.json" "$PUB/plan.json"; cp "$R/full/args.txt" "$PUB/plan_args.txt"
if [ ! -f "$S/full" ]; then
  export TRAIN_ARGS="$(cat "$R/full/args.txt") $DATA"
  bash scripts/jobs/full.sh || fail "full run"
  touch "$S/full"
fi

rm -f "$PUB/FAILED"
# 5. Elo ladder on this pod (model on the GPU, Stockfish on the CPUs), then we are done.
export CKPT="$R/full/final.pt" WORKERS=${WORKERS:-12} DEVICE=cuda
if [ ! -f "$S/ladder" ]; then
  NAME=ladder LEVELS=1500,1320,1700,1900 COND=2000 GAMES=100 bash scripts/jobs/ladder.sh || fail "ladder"
  touch "$S/ladder"
fi
if [ ! -f "$S/cond" ]; then
  NAME=cond LEVELS=1500 COND=1200,1500,1800,2100,2400 GAMES=${COND_GAMES:-80} bash scripts/jobs/ladder.sh || fail "cond ladder"
  touch "$S/cond"
fi
echo "all done $(date -u)" > "$PUB/ALL_DONE"
