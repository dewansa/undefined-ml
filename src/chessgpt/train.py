"""Training loop: AdamW + warmup/cosine schedule, bf16, checkpoints, TensorBoard.

Usage::

    uv run chessgpt-train --config configs/dev.toml
    uv run chessgpt-train --config configs/full.toml --set train.lr=6e-4 --out runs/x

Everything a run needs to continue after a crash is in the checkpoint: model weights,
optimizer state, step, where we are in the data (epoch, batch) and the random state.
If ``<out>/ckpt.pt`` exists, training resumes from it automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from chessgpt.data import IGNORE, BatchPlan, DataConfig, GameStore, padding_fraction
from chessgpt.evaluate import EvalSet, evaluate, sample_game
from chessgpt.model import GPT, GPTConfig
from chessgpt.vocab import Vocab


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    min_lr_ratio: float = 0.1  # cosine decays to lr * min_lr_ratio
    warmup_steps: int = 100
    max_steps: int = 1000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 1337
    log_interval: int = 10
    eval_interval: int = 200
    eval_games: int = 200
    ckpt_interval: int = 500
    compile: bool = False
    snapshot_fracs: tuple[float, ...] = (0.25, 0.5, 0.75)  # keep weights at these points of the run
    stop_after_steps: int = 0  # >0: exit early at this step (for testing resume)


@dataclass(frozen=True)
class RunConfig:
    model: dict[str, Any] = field(default_factory=dict)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str, overrides: list[str]) -> RunConfig:
    """Read a TOML config, then apply 'section.key=value' overrides from the command line."""
    raw = tomllib.loads(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        try:  # numbers, booleans, quoted strings ...
            parsed = tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:  # ... and bare strings such as a path
            parsed = value
        raw.setdefault(section, {})[name] = parsed
    data = DataConfig(**raw.get("data", {}))
    train = TrainConfig(**raw.get("train", {}))
    return RunConfig(model=raw.get("model", {}), data=data, train=train)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_ratio * lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def make_optimizer(model: GPT, cfg: TrainConfig, device: str) -> torch.optim.AdamW:
    """Weight decay on the block matrices only: not on norm gains (1-D) and not on the
    (tied) embedding, which would shrink the vectors of rare moves such as promotions."""
    emb = model.embed.weight
    decay = [p for p in model.parameters() if p.dim() >= 2 and p is not emb]
    no_decay = [p for p in model.parameters() if p.dim() < 2 or p is emb]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=device == "cuda")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    def __init__(self, cfg: RunConfig, out: Path, device: str) -> None:
        self.cfg, self.out, self.device = cfg, out, device
        out.mkdir(parents=True, exist_ok=True)
        seed_everything(cfg.train.seed)
        self.vocab = Vocab()
        self.model_cfg = GPTConfig(vocab_size=self.vocab.size, **cfg.model)
        assert cfg.data.max_plies + 4 <= self.model_cfg.max_seq_len, "max_plies too long for max_seq_len"
        self.model = GPT(self.model_cfg).to(device)
        self.opt = make_optimizer(self.model, cfg.train, device)
        self.store = GameStore(cfg.data.path)
        self.train_idx = self.store.select("train", cfg.data.min_rating)
        self.eval_set = EvalSet.build(
            self.store, cfg.train.eval_games, cfg.data.max_plies, cfg.data.min_rating
        )
        self.step, self.epoch, self.batch_in_epoch, self.tokens_seen = 0, 0, 0, 0
        self.forward = torch.compile(self.model) if cfg.train.compile else self.model
        self.ckpt_path = out / "ckpt.pt"
        if self.ckpt_path.exists():
            self.load_checkpoint()
        self.snapshot_steps = {int(f * cfg.train.max_steps) for f in cfg.train.snapshot_fracs}
        self.tb = SummaryWriter(str(out / "tb"))
        self.scalars = (out / "scalars.jsonl").open("a")

    # --- checkpointing -------------------------------------------------------------------
    def save_checkpoint(self, path: Path | None = None) -> None:
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "model_config": asdict(self.model_cfg),
            "run_config": {
                "model": self.cfg.model,
                "data": asdict(self.cfg.data),
                "train": asdict(self.cfg.train),
            },
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "tokens_seen": self.tokens_seen,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
        }
        path = path or self.ckpt_path
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)  # atomic: a crash mid-save never corrupts the checkpoint

    def load_checkpoint(self) -> None:
        state = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.step, self.epoch = state["step"], state["epoch"]
        saved = state["run_config"]["train"]
        for key in ("lr", "max_steps", "warmup_steps"):
            if saved[key] != getattr(self.cfg.train, key):
                print(
                    f"WARNING: resuming with train.{key}={getattr(self.cfg.train, key)} "
                    f"but the checkpoint was trained with {saved[key]}"
                )
        self.batch_in_epoch, self.tokens_seen = state["batch_in_epoch"], state["tokens_seen"]
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        print(f"resumed from step {self.step} (epoch {self.epoch}, batch {self.batch_in_epoch})")

    # --- data ------------------------------------------------------------------------------
    def batches(self):
        """Yields batches forever, starting exactly where the checkpoint left off."""
        while True:
            plan = BatchPlan(self.store, self.train_idx, self.cfg.data, self.cfg.train.seed, self.epoch)
            loader = torch.utils.data.DataLoader(
                plan,
                batch_size=None,
                sampler=range(self.batch_in_epoch, len(plan)),
                num_workers=min(6, os.cpu_count() or 1) if self.device == "cuda" else 0,
                pin_memory=self.device == "cuda",
                prefetch_factor=4 if self.device == "cuda" else None,
                persistent_workers=False,
                # fork: workers share the memory-mapped data instead of receiving a copy
                multiprocessing_context="fork" if self.device == "cuda" else None,
            )
            for inputs, targets in loader:
                self.batch_in_epoch += 1
                yield inputs, targets
            self.epoch += 1
            self.batch_in_epoch = 0

    # --- logging ---------------------------------------------------------------------------
    def log(self, metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            self.tb.add_scalar(k, v, self.step)
        self.scalars.write(json.dumps({"step": self.step, **metrics}) + "\n")
        self.scalars.flush()

    def write_status(self, metrics: dict[str, float], start_time: float, start_step: int) -> None:
        done = self.step - start_step
        elapsed = time.time() - start_time
        eta = elapsed / max(done, 1) * (self.cfg.train.max_steps - self.step)
        status = {
            "step": self.step,
            "max_steps": self.cfg.train.max_steps,
            "epoch": self.epoch,
            "tokens_seen": self.tokens_seen,
            "elapsed_min": elapsed / 60,
            "eta_min": eta / 60,
            "time": time.strftime("%H:%M:%S", time.gmtime()),
            **metrics,
        }
        (self.out / "status.json").write_text(json.dumps(status, indent=1))

    # --- the loop --------------------------------------------------------------------------
    def train(self) -> None:
        tc = self.cfg.train
        print(f"model: {self.model.num_params() / 1e6:.2f}M params, {self.model_cfg}")
        print(f"train games: {len(self.train_idx):,}  eval games: {len(self.eval_set.sequences)}")
        self.model.train()
        batches = self.batches()
        start_time, start_step = time.time(), self.step
        window_t, window_tokens, window_real = time.time(), 0, 0
        last: dict[str, float] = {}
        while self.step < tc.max_steps:
            if self.step % tc.eval_interval == 0:
                self.run_eval()
            lr = lr_at(self.step, tc)
            for group in self.opt.param_groups:
                group["lr"] = lr
            inputs, targets = next(batches)
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = self.forward(inputs)
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            self.opt.step()
            self.step += 1
            real = int((targets != IGNORE).sum())
            self.tokens_seen += real
            window_tokens += inputs.numel()
            window_real += real
            if self.step % tc.log_interval == 0:
                loss_v = loss.item()
                if not math.isfinite(loss_v):
                    raise RuntimeError(f"non-finite loss at step {self.step}")
                dt = time.time() - window_t
                last = {
                    "train/loss": loss_v,
                    "train/lr": lr,
                    "train/grad_norm": float(grad_norm),
                    "perf/tokens_per_s": window_real / dt,
                    "perf/padded_tokens_per_s": window_tokens / dt,
                    "perf/padding_fraction": padding_fraction(inputs),
                    "perf/gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9
                    if self.device == "cuda"
                    else 0.0,
                }
                self.log(last)
                self.write_status(last, start_time, start_step)
                print(
                    f"step {self.step} loss {loss_v:.4f} lr {lr:.2e} gnorm {float(grad_norm):.2f} "
                    f"tok/s {window_real / dt:,.0f}",
                    flush=True,
                )
                window_t, window_tokens, window_real = time.time(), 0, 0
            if self.step % tc.ckpt_interval == 0:
                self.save_checkpoint()
            if self.step in self.snapshot_steps:  # weights only, for later comparison
                torch.save(
                    {
                        "model": self.model.state_dict(),
                        "model_config": asdict(self.model_cfg),
                        "step": self.step,
                    },
                    self.out / f"snapshot_{self.step:06d}.pt",
                )
            if tc.stop_after_steps and self.step >= tc.stop_after_steps:
                self.save_checkpoint()
                print(f"stopping early at step {self.step} (stop_after_steps)")
                return
        self.run_eval()
        self.save_checkpoint()
        self.save_checkpoint(self.out / "final.pt")
        self.write_status(last, start_time, start_step)
        print("done")

    def run_eval(self) -> None:
        metrics = evaluate(self.model, self.eval_set, self.device)
        self.log(metrics)
        games = [sample_game(self.model, self.device, elo=e) for e in (1500, 2200)]
        self.tb.add_text("samples", "\n\n".join(games), self.step)
        with (self.out / "samples.txt").open("a") as fh:
            fh.write(f"step {self.step}\n" + "\n".join(games) + "\n\n")
        print(
            f"eval step {self.step}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", action="append", default=[], help="override, e.g. train.lr=3e-4")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    Trainer(cfg, args.out, args.device).train()


if __name__ == "__main__":
    main()
