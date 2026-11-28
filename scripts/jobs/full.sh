#!/usr/bin/env bash
# The full training run. Resumes automatically from /workspace/runs/$RUN/ckpt.pt if present.
set -uo pipefail
PUB=/workspace/public; R=/workspace/runs; RUN=${RUN:-full}; mkdir -p "$R/$RUN" "$PUB/runs/$RUN"
nvidia-smi > "$PUB/nvidia_smi.txt" 2>&1
( while true; do cp "$R/$RUN"/{scalars.jsonl,status.json,samples.txt} "$PUB/runs/$RUN/" 2>/dev/null
    tail -200 "$R/$RUN/train.log" > "$PUB/runs/$RUN/train_tail.log" 2>/dev/null; sleep 30; done ) &
uv run chessgpt-train --config configs/full.toml --out "$R/$RUN" ${TRAIN_ARGS:-} >> "$R/$RUN/train.log" 2>&1
echo "train exit=$?" >> "$R/$RUN/train.log"
cp "$R/$RUN"/{scalars.jsonl,status.json,samples.txt,train.log} "$PUB/runs/$RUN/"
# Small fp16 copy of the final weights for the live demo (served for download).
uv run python scripts/export_checkpoint.py "$R/$RUN/final.pt" "$PUB/chessgpt_${RUN}_fp16.pt" >> "$R/$RUN/train.log" 2>&1
echo "full done" > "$PUB/stage_full_done"
