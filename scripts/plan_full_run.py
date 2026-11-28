"""Pick the full run's learning rate and length from the sweeps (runs on the pod).

* Learning rate: the full-model sweep value with the lowest validation loss (ties within
  0.01 go to the smaller LR). Short sweeps favour high LRs, so if the winner is the top of
  the grid we take the geometric mean of the top two values, and we never go above 1e-3.
* Steps: steady-state seconds per step = real tokens per step / median tokens per second
  (second half of the smoke run, after compilation), with a fixed allowance for compile,
  periodic evals and checkpoints, so the run fits into FULL_MINUTES.

Prints the `--set` overrides for train.py and writes plan.json next to the runs.
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/runs")
minutes = float(os.environ.get("FULL_MINUTES", "120"))
overhead_min = float(os.environ.get("OVERHEAD_MINUTES", "6"))


def rows(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "scalars.jsonl").read_text().splitlines()]


sweep = []
for d in sorted(runs.glob("sweep_full_lr*")):
    val = [r["val/loss"] for r in rows(d) if "val/loss" in r]
    if len(val) >= 2 and math.isfinite(val[-1]):  # an eval at step 0 and one at the end
        sweep.append({"lr": float(d.name.removeprefix("sweep_full_lr")), "val_loss": val[-1]})
sweep.sort(key=lambda r: r["lr"])
lrs = [r["lr"] for r in sweep]
if sweep:
    best = min(r["val_loss"] for r in sweep)
    lr = min(r["lr"] for r in sweep if r["val_loss"] <= best + 0.01)
    if lr == lrs[-1] and len(lrs) >= 2:
        lr = math.sqrt(lrs[-1] * lrs[-2])
    lr = min(lr, 1e-3)
else:
    lr = 6e-4
    print("WARNING: no usable sweep results, falling back to lr=6e-4", file=sys.stderr)

smoke = runs / "smoke_full"
r = rows(smoke)
tps = [x["perf/tokens_per_s"] for x in r if "perf/tokens_per_s" in x]
steady = statistics.median(tps[len(tps) // 2 :])
status = json.loads((smoke / "status.json").read_text())
real_tokens_per_step = status["tokens_seen"] / status["step"]
sec_per_step = real_tokens_per_step / steady
steps = int((minutes - overhead_min) * 60 / sec_per_step)
plan = {
    "lr": lr,
    "max_steps": steps,
    "warmup_steps": min(1000, steps // 20),
    "minutes_budget": minutes,
    "overhead_minutes": overhead_min,
    "sec_per_step": sec_per_step,
    "steady_tokens_per_s": steady,
    "real_tokens_per_step": real_tokens_per_step,
    "sweep": sweep,
}
(runs / "plan.json").write_text(json.dumps(plan, indent=1))
print(
    f"--set train.lr={lr:.6g} --set train.max_steps={steps} --set train.warmup_steps={plan['warmup_steps']}"
)
