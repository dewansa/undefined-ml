#!/usr/bin/env bash
# The full training run. Resumes automatically from /workspace/runs/$RUN/ckpt.pt if present.
# TRAIN_ARGS holds the planned overrides (lr, steps); gpu_smoke.sh saves them in args.txt.
set -uo pipefail
PUB=/workspace/public; R=/workspace/runs; RUN=${RUN:-full}; mkdir -p "$R/$RUN" "$PUB/runs/$RUN"
( while true; do cp "$R/$RUN"/{scalars.jsonl,status.json,samples.txt} "$PUB/runs/$RUN/" 2>/dev/null
    tail -200 "$R/$RUN/train.log" > "$PUB/runs/$RUN/train_tail.log" 2>/dev/null; sleep 30; done ) &
LOOP=$!
ok=0
for attempt in 1 2 3; do  # retry from the last checkpoint after a crash
  eval uv run chessgpt-train --config configs/full.toml --out "$R/$RUN" ${TRAIN_ARGS:-} >> "$R/$RUN/train.log" 2>&1
  code=$?; echo "train attempt $attempt exit=$code $(date -u)" >> "$R/$RUN/train.log"
  [ $code -eq 0 ] && { ok=1; break; }
done
kill $LOOP 2>/dev/null
cp "$R/$RUN"/{scalars.jsonl,status.json,samples.txt,train.log} "$PUB/runs/$RUN/"
[ $ok -eq 1 ] || exit 1
# fp16 copy of the final weights for the live demo (served for download), plus snapshots
uv run python scripts/export_checkpoint.py "$R/$RUN/final.pt" "$PUB/chessgpt_${RUN}_fp16.pt" >> "$R/$RUN/train.log" 2>&1
