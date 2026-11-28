"""Collect the numbers the lecture deck shows and inject them into the deck HTML.

Reads only small exported files under runs/ (and an optional checkpoint for the
next-move demo), writes docs/lecture/chessgpt_lecture.html.

    uv run python scripts/build_deck_data.py --checkpoint runs/full/chessgpt_full_fp16.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TEMPLATE = ROOT / "docs/lecture/deck_template.html"
OUT = ROOT / "docs/lecture/chessgpt_lecture.html"

# A real-looking game used for the tokenizer and next-move demos (Italian Game).
DEMO_GAME = "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8 b1d2 a7a6 c4b3 c5a7 h2h3 h7h6"


def read_scalars(run: str, keys: list[str], every: int = 1) -> dict[str, list[list[float]]]:
    path = RUNS / run / "scalars.jsonl"
    out: dict[str, list[list[float]]] = {k: [] for k in keys}
    if not path.exists():
        return out
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for i, r in enumerate(rows):
        for k in keys:
            if k in r and (i % every == 0 or not k.startswith("train/")):
                out[k].append([r["step"], round(float(r[k]), 5)])
    return out


def legal_by_ply(run: str) -> list[dict[str, object]]:
    path = RUNS / run / "scalars.jsonl"
    if not path.exists():
        return []
    snaps = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        buckets = {k.split("/", 1)[1]: v for k, v in r.items() if k.startswith("legal_by_ply/")}
        if buckets:
            snaps.append({"step": r["step"], "buckets": buckets})
    return snaps


def sweep(prefix: str) -> list[dict[str, float]]:
    out = []
    for d in sorted(RUNS.glob(f"{prefix}*")):
        if not (d / "scalars.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (d / "scalars.jsonl").read_text().splitlines()]
        val = [r for r in rows if "val/loss" in r]
        train = [r["train/loss"] for r in rows if "train/loss" in r]
        if val:
            out.append(
                {
                    "lr": float(d.name.removeprefix(prefix)),
                    "val_loss": val[-1]["val/loss"],
                    "top1": val[-1]["val/top1"],
                    "legal": val[-1]["val/legal_rate"],
                    "train_loss_last": float(np.mean(train[-4:])) if train else None,
                }
            )
    return sorted(out, key=lambda r: r["lr"])


def next_move_demo(checkpoint: str | None) -> list[dict[str, object]]:
    if not checkpoint or not Path(checkpoint).exists():
        return []
    import torch

    from chessgpt.play import load_model

    model, vocab = load_model(checkpoint)
    moves = DEMO_GAME.split()
    board = chess.Board()
    ids = [vocab.bos_id, vocab.white_elo_id(2000), vocab.black_elo_id(2000)]
    steps = []
    with torch.no_grad():
        for ply in range(len(moves) + 1):
            logits = model(torch.tensor([ids]))[0, -1]
            probs = torch.softmax(logits.float(), -1)
            top = torch.topk(probs, 8)
            legal = {m.uci() for m in board.legal_moves}
            steps.append(
                {
                    "ply": ply,
                    "top": [
                        [vocab.tokens[int(i)], round(float(p), 4), vocab.tokens[int(i)] in legal]
                        for p, i in zip(top.values, top.indices, strict=True)
                    ],
                    "legal_mass": round(float(sum(probs[vocab.token_to_id[m]] for m in legal)), 4),
                }
            )
            if ply < len(moves):
                board.push_uci(moves[ply])
                ids.append(vocab.token_to_id[moves[ply]])
    return steps


def samples(run: str) -> list[dict[str, object]]:
    """Self-play samples written at each evaluation: [{step, games: [text, ...]}]."""
    path = RUNS / run / "samples.txt"
    if not path.exists():
        return []
    out: list[dict[str, object]] = []
    for block in path.read_text().strip().split("\n\n"):
        lines = block.strip().splitlines()
        if lines and lines[0].startswith("step "):
            out.append({"step": int(lines[0].split()[1]), "games": [g.strip() for g in lines[1:]]})
    return out


def load_json(path: Path) -> object:
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--full-run", default="full")
    args = p.parse_args()
    dev_keys = ["train/loss", "val/loss", "val/top1", "val/legal_rate"]
    full_keys = [
        *dev_keys,
        "train/lr",
        "train/grad_norm",
        "perf/tokens_per_s",
        "perf/gpu_mem_gb",
        "perf/padding_fraction",
    ]
    dev_lengths = (
        np.load(ROOT / "data/dev/games.npy")["length"] if (ROOT / "data/dev/games.npy").exists() else None
    )
    data = {
        "demo_game": DEMO_GAME.split(),
        "next_move": next_move_demo(args.checkpoint),
        "data_stats_dev": load_json(RUNS / "dev-cpu/data_stats_2013-01.json"),
        "data_stats_full": load_json(RUNS / "data/data_stats_2026-10.json"),
        "dev_lengths_sample": dev_lengths[
            np.random.default_rng(0).permutation(len(dev_lengths))[:3000]
        ].tolist()
        if dev_lengths is not None
        else [],
        "dev": read_scalars("dev-cpu", dev_keys),
        "dev_legal_by_ply": legal_by_ply("dev-cpu"),
        "sweep_small": sweep("sweep_small_lr"),
        "sweep_full": sweep("sweep_full_lr"),
        "sweep_small_curves": {
            d.name: read_scalars(d.name, ["train/loss"])["train/loss"]
            for d in sorted(RUNS.glob("sweep_small_lr*"))
        },
        "sweep_full_curves": {
            d.name: read_scalars(d.name, ["train/loss"])["train/loss"]
            for d in sorted(RUNS.glob("sweep_full_lr*"))
        },
        "smoke": {
            "scalars": read_scalars("smoke_full", full_keys),
            "status": load_json(RUNS / "smoke_full/status.json"),
        },
        "plan": load_json(RUNS / "full/plan.json"),
        "full": read_scalars(args.full_run, full_keys, every=2),
        "full_status": load_json(RUNS / args.full_run / "status.json"),
        "full_legal_by_ply": legal_by_ply(args.full_run),
        "samples": samples(args.full_run) or samples("smoke_full"),
        "ladder": load_json(RUNS / "ladder/ladder.json"),
        "ladder_cond": load_json(RUNS / "ladder/cond.json"),
        "costs": load_json(RUNS / "costs.json"),
    }
    html = TEMPLATE.read_text()
    marker_start, marker_end = "/*DATA*/", "/*END*/"
    a, b = html.index(marker_start) + len(marker_start), html.index(marker_end)
    OUT.write_text(html[:a] + json.dumps(data, separators=(",", ":")) + html[b:])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
