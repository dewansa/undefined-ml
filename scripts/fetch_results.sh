#!/usr/bin/env bash
# Copy the small exported files a pod serves (https://<pod>-8000.proxy.runpod.net/) into runs/.
# Usage: scripts/fetch_results.sh <pod-id>
set -uo pipefail
B="https://$1-8000.proxy.runpod.net"
get() { curl -sf --max-time 120 "$B/$1" -o "/tmp/fetch.$$" && mkdir -p "$(dirname "$2")" && mv "/tmp/fetch.$$" "$2"; rm -f "/tmp/fetch.$$"; }
get data_stats.json runs/data/data_stats_2026-10.json
get plan.json runs/full/plan.json
get plan_args.txt runs/full/plan_args.txt
get stockfish_version.txt runs/ladder/stockfish_version.txt
get nvidia_smi.txt runs/smoke_full/nvidia_smi.txt
get pytest_gpu.txt runs/smoke_full/pytest_gpu.txt
for run in smoke_full sweep_small_lr5e-4 sweep_small_lr1e-3 sweep_small_lr2e-3 sweep_small_lr4e-3 sweep_small_lr8e-3 \
           sweep_full_lr3e-4 sweep_full_lr6e-4 sweep_full_lr1.2e-3 full; do
  for f in scalars.jsonl status.json samples.txt train.log train_tail.log; do get "runs/$run/$f" "runs/$run/$f"; done
done
for n in ladder cond; do for ext in json log pgn; do get "ladder/$n.$ext" "runs/ladder/$n.$ext"; done; done
ls runs/*/ 2>/dev/null | head -50
