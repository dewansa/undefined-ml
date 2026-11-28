# Runs and spend

**How spend is tracked.** The Runpod API key cannot read billing data (HTTP 403 on
`get-balance` and `list-billing`), so spend here is the pod's hourly price, as returned by
the API's `cost` field, times its uptime between the create/start and stop/terminate
timestamps from the API. These are estimates of what Runpod bills; the owner can confirm
in the Runpod console under Billing.

## Resources

| Resource | Id | Type | Price (API `cost`) | Data center | Created (UTC) | Stopped/terminated (UTC) |
|---|---|---|---|---|---|---|
| Network volume `chessgpt-stage1` | `pdamjqxolm` | 60 GB, HIGH_PERFORMANCE | not returned by the API; standard Runpod rate is on the order of $0.01/h for 60 GB (estimate) | US-CA-2 | 09:38 | deleted 20:26 (verified: list-network-volumes empty) |
| CPU pod `chessgpt-dataprep` | `n9i1kgsx702ge3` | cpu3c, 16 vCPU, 32 GB | $0.48/h | US-CA-2 | 09:38:48 | stopped 10:47:50, terminated 12:16 |
| GPU pod `chessgpt-h100` | `u0g8b6u0i1780c` | 1× H100 80GB HBM3 (SXM), 16 vCPU | $4.39/h | US-CA-2 | 09:54:37 | terminated 12:16:05 |
| CPU pod `chessgpt-fileserver` | `2lsbx6lyfxq2mn` | cpu3c, 2 vCPU; serves `/workspace/public` so the owner can download the checkpoint | $0.06/h | US-CA-2 | 15:43:18 | terminated 19:30:3x (verified: list-pods empty) |

## Runs

| Run | Git SHA | Config | Data | Hardware | Duration | Est. cost | Final metrics | Charts |
|---|---|---|---|---|---|---|---|---|
| `dev-cpu` | a59a974 (pre-commit working tree, fixed 32 games/batch) | `configs/dev.toml`, 1,500 steps, lr 2e-3, 32 games/step | 2013-01, 86,178 train games | 4 cloud-container CPU cores | ~4 min | $0 | val loss 4.22, top-1 18.6%, legal 61.9% (ply 0–9: 99.1%) | [loss](figures/dev_loss.png), [accuracy](figures/dev_accuracy.png), [legal by ply](figures/dev_legal_by_ply.png) |
| `prep` (partial snapshot) | d32aa07 | `prepare_data`, 15 workers | 2026-10 first 6 GB → first 2,000,002 kept of 3,232,402 read | CPU pod cpu3c 16 vCPU | 337 s for 2M games | (in prep row below) | 136.2M moves, median 63 plies, p99.9 208, median avg Elo 1592 | [stats](../runs/data/data_stats_2026-10_partial2M.json) |
| `smoke_full` | 8d5fbec | `configs/full.toml`, 300 steps (stop at 150, resume), warmup 50, lr 6e-4 | 2M-game snapshot | 1× H100 SXM | 1.6 min training + 2× ~70 s compile | ~$0.4 | 470K real tok/s (560K padded), 38.1 GB peak, 77.8K real tokens/step, padding 24%; val loss 7.72 → 3.50, legal 0.3% → 80.1%; resume detected | [log](../runs/smoke_full/train.log) |

| `prep` (full) | d32aa07 | `prepare_data`, 15 workers, `--max-games 10000000` | 2026-10 first 6 GB: 16,051,970 read → 10,000,129 kept (5,804,022 bullet, 108,871 short, 90,376 unrated, 35,572 termination) | CPU pod cpu3c 16 vCPU | 1,756 s (29 min) | CPU pod total 69 min ≈ $0.55 (incl. download, restarts) | 681.3M moves; 9,950,524 train / 49,605 val games | [stats](../runs/data/data_stats_2026-10.json) |
| `sweep_small_lr{5e-4,1e-3,2e-3,4e-3,8e-3}` | d32aa07 | `configs/small.toml` (8×256, 6.6M), 1,000 steps, 49K-token batches, warmup 100 | 2M-game snapshot | 1× H100 SXM | ~1.5 min each | ≈ $0.6 total | val loss 3.051 / 2.717 / **2.545** / 2.560 / 3.183; legal 86.0 / 89.1 / 90.7 / 90.7 / 81.1% | [lr sweep](figures/lr_sweep.png) |
| `sweep_full_lr{3e-4,6e-4,1.2e-3}` | d32aa07 | `configs/full.toml` (16×512, 52.4M), 500 steps, warmup 100 | 2M-game snapshot | 1× H100 SXM | ~3 min each incl. compile | ≈ $0.7 total | val loss 3.052 / 2.715 / **2.598**; legal 87.0 / 89.8 / 90.6% | [lr sweep](figures/lr_sweep.png) |

**Plan chosen automatically** (`runs/full/plan.json`): lr = √(6e-4 × 1.2e-3) = **8.49e-4** (the top
of the grid won, so the rule took the geometric mean of the top two), **40,067 steps**
(0.171 s/step at a steady 455,857 tokens/s; 120 min budget − 6 min overhead), warmup 1,000.
That is ≈ 3.1B training tokens ≈ 4.6 epochs over 681M moves.

| `full` | 8d5fbec (pod clone) | `configs/full.toml` + plan: lr 8.49e-4, 40,067 steps, warmup 1,000, cosine to 10%, 96K-token batches, bf16, compiled | 2026-10, 9,950,524 train games (all ratings), 1,000 val games for evals | 1× H100 SXM, data in /dev/shm | 79.8 min training (10:47–12:07 UTC) | ≈ $5.9 | **val loss 1.499, top-1 52.1% (52.4% from ply 10), legal 99.7%** (99.8% at 120+ plies); 3.08B tokens (4.5 epochs); 678–708K tok/s; 38.1 GB; grad norm ≈ 0.15–0.2, no spikes after step 1.2K | [loss](figures/full_loss.png), [accuracy](figures/full_accuracy.png), [legal by ply](figures/full_legal_by_ply.png), [throughput](figures/full_throughput.png) |
| `ladder` | 65a4dc6 | Stockfish 17.1 official binary, UCI_LimitStrength, UCI_Elo 1320/1500/1700/1900, 0.1 s/move, 1 thread, 16 MB hash; model Elo token 2000, argmax over legal moves; 50 distinct 4-ply book openings × both colors | — | H100 pod: model on GPU, 12 workers | 181 s | (in ladder H100 time) | **vs 1500: 50-10-40 = 55.0% (Stage 1 criterion met)**; vs 1320 76.5%, vs 1700 45.5%, vs 1900 31.0%; MLE rating 1623 (95% CI 1583–1663) over 400 games | [ladder](figures/elo_ladder.png), [json](../runs/ladder/ladder.json), [pgn](../runs/ladder/ladder.pgn) |
| `cond` | 65a4dc6 | vs UCI_Elo 1500, 80 games per token, tokens 1200/1500/1800/2100/2400, same 40 openings × both colors | — | same | 175 s | (same) | scores 48.8 / 57.5 / 55.6 / 57.5 / 62.5% (±~11 pp each) | [chart](figures/strength_vs_conditioned_elo.png), [json](../runs/ladder/cond.json) |

Checkpoints and TensorBoard files were on the network volume `pdamjqxolm` (not in git); the volume
was deleted at 20:26 UTC, so only the fp16 export survives, as the `stage1-model` GitHub release asset:
`/workspace/runs/full/{ckpt.pt,final.pt,snapshot_010016.pt,snapshot_020033.pt,snapshot_030050.pt,tb/}`,
`/workspace/public/chessgpt_full_fp16.pt` (107 MB, sha256 `5100dc53…5d4945`), data in `/workspace/data/{full,partial}`.

## Spend tally

| As of (UTC) | Item | Hours | $ |
|---|---|---|---|
| 12:16 | CPU pod (09:38:48–10:47:50 running) | 1.15 | 0.55 |
| 12:16 | H100 pod (09:54:37–12:16:05): 31 min waiting for data, 21 min smoke + sweeps, 80 min full run + export, 9 min ladders and one restart | 2.36 | 10.35 |
| 20:26 | Network volume, 60 GB (09:38–20:26, estimate) | 10.8 | ≈ 0.11 |
| 19:30 | CPU file-server pod (15:43:18–19:30:3x) for the checkpoint download | 3.79 | 0.23 |
| | **Total (estimate, budget $30)** | | **≈ $11.24** |

Nothing on Runpod bills any more: list-pods, list-network-volumes, list-global-volumes,
list-endpoints, list-queued-pods and list-clusters all returned none at 20:26 UTC, after the
network volume was deleted. The fp32 checkpoints (`final.pt`, `ckpt.pt` with optimizer state,
snapshots), TensorBoard files and processed data went with it; resuming or retraining Stage 1
means re-running data prep and training.
