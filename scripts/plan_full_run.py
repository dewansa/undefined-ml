"""Pick the full run's learning rate and length from the sweeps (runs on the pod).

* learning rate: the full-model sweep value with the lowest validation loss
  (ties within 0.01 go to the smaller LR: safer for a 30x longer run);
* steps: as many as fit into FULL_MINUTES, using the measured seconds per step.

Prints the `--set` overrides for train.py and writes them to /workspace/public/plan.json.
"""

import json
import os
import sys
from pathlib import Path

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/runs")
minutes = float(os.environ.get("FULL_MINUTES", "110"))
results = []
for d in sorted(runs.glob("sweep_full_lr*")):
    lr = float(d.name.removeprefix("sweep_full_lr"))
    rows = [json.loads(line) for line in (d / "scalars.jsonl").read_text().splitlines()]
    val = [r["val/loss"] for r in rows if "val/loss" in r]
    status = json.loads((d / "status.json").read_text())
    if val:
        results.append(
            {"lr": lr, "val_loss": val[-1], "sec_per_step": status["elapsed_min"] * 60 / status["step"]}
        )
results.sort(key=lambda r: r["lr"])
best = min(r["val_loss"] for r in results)
lr = min(r["lr"] for r in results if r["val_loss"] <= best + 0.01)
sec_per_step = max(r["sec_per_step"] for r in results)  # conservative: includes compile and eval
steps = int(minutes * 60 / sec_per_step * 0.93)  # leave room for periodic evals and checkpoints
plan = {
    "lr": lr,
    "max_steps": steps,
    "minutes_budget": minutes,
    "sec_per_step": sec_per_step,
    "sweep": results,
}
Path("/workspace/public/plan.json").write_text(json.dumps(plan, indent=1))
print(f"--set train.lr={lr} --set train.max_steps={steps} --set train.warmup_steps={min(1000, steps // 20)}")
