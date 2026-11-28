# Runs and spend

**How spend is tracked.** The Runpod API key cannot read billing data (HTTP 403 on
`get-balance` and `list-billing`), so spend here is the pod's hourly price, as returned by
the API's `cost` field, times its uptime between the create/start and stop/terminate
timestamps from the API. These are estimates of what Runpod bills; the owner can confirm
in the Runpod console under Billing.

## Resources

| Resource | Id | Type | Price (API `cost`) | Data center | Created (UTC) | Stopped/terminated (UTC) |
|---|---|---|---|---|---|---|
| Network volume `chessgpt-stage1` | `pdamjqxolm` | 60 GB, HIGH_PERFORMANCE | not returned by the API; standard Runpod rate is on the order of $0.01/h for 60 GB (estimate) | US-CA-2 | 09:38 | kept (holds data, checkpoints) |
| CPU pod `chessgpt-dataprep` | `n9i1kgsx702ge3` | cpu3c, 16 vCPU, 32 GB | $0.48/h | US-CA-2 | 09:38:48 | — |
| GPU pod `chessgpt-h100` | `u0g8b6u0i1780c` | 1× H100 80GB HBM3 (SXM), 16 vCPU | $4.39/h | US-CA-2 | 09:54:37 | — |

## Runs

| Run | Git SHA | Config | Data | Hardware | Duration | Est. cost | Final metrics | Charts |
|---|---|---|---|---|---|---|---|---|
| `dev-cpu` | 70f4599 | `configs/dev.toml`, 1,500 steps, lr 2e-3, 32 games/step | 2013-01, 86,178 train games | 4 cloud-container CPU cores | ~4 min | $0 | val loss 4.22, top-1 18.6%, legal 61.9% (ply 0–9: 99.1%) | [loss](figures/dev_loss.png), [accuracy](figures/dev_accuracy.png), [legal by ply](figures/dev_legal_by_ply.png) |

(Rows for data prep, smoke test, sweeps, full run and ladder are added as they finish.)

## Spend tally

| As of (UTC) | Item | Hours | $ |
|---|---|---|---|
| | | | |
