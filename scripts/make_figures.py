"""Regenerate docs/figures/*.png from the exported scalars in runs/ (no checkpoints needed)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
RUNS, FIG = ROOT / "runs", ROOT / "docs/figures"
GREEN, BLUE, GOLD, RED, GREY = "#1f7a55", "#2f5f9e", "#a87a12", "#c2410c", "#8a958f"


def scalars(run: str) -> list[dict]:
    p = RUNS / run / "scalars.jsonl"
    if not p.exists():
        return []
    last: dict[tuple[int, str], dict] = {}
    for line in p.read_text().splitlines():  # after a resume, keep the last value per step
        r = json.loads(line)
        last[(r["step"], ",".join(sorted(r)))] = r
    return sorted(last.values(), key=lambda r: r["step"])


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    pts = [(r["step"], r[key]) for r in rows if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def save(fig: Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("wrote", FIG / name)


def loss_curves(run: str, name: str, title: str) -> None:
    rows = scalars(run)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*series(rows, "train/loss"), color=GREY, lw=0.8, label="train")
    ax.plot(*series(rows, "val/loss"), "o-", color=GREEN, label="validation")
    ax.set(xlabel="step", ylabel="cross-entropy (nats)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, name)


def accuracy(run: str, name: str, title: str) -> None:
    rows = scalars(run)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, color, label in [
        ("val/legal_rate", GREEN, "legal rate (no mask)"),
        ("val/top1", BLUE, "top-1 = human move"),
        ("val/top1_ply10plus", GOLD, "top-1, ply ≥ 10"),
    ]:
        x, y = series(rows, key)
        if x:
            ax.plot(x, y, "o-", color=color, label=label)
    ax.set(xlabel="step", ylabel="rate", ylim=(0, 1), title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, name)


def legal_by_ply(run: str, name: str, title: str) -> None:
    snaps = [r for r in scalars(run) if any(k.startswith("legal_by_ply/") for k in r)]
    if not snaps:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    pick = sorted({0, 1, len(snaps) // 4, len(snaps) // 2, len(snaps) - 1})
    cmap = plt.get_cmap("viridis")
    for j, i in enumerate(pick):
        r = snaps[i]
        keys = [k for k in r if k.startswith("legal_by_ply/")]
        ax.plot(
            [k.split("/")[1] for k in keys],
            [r[k] for k in keys],
            "o-",
            color=cmap(j / max(1, len(pick) - 1)),
            label=f"step {r['step']}",
        )
    ax.set(xlabel="ply bucket", ylabel="legal rate of top move", ylim=(0, 1.02), title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, name)


def lr_sweep() -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    any_ = False
    for prefix, color, label in [
        ("sweep_small_lr", BLUE, "8×256, 1,000 steps"),
        ("sweep_full_lr", GREEN, "16×512, 500 steps"),
    ]:
        pts = []
        for d in sorted(RUNS.glob(prefix + "*")):
            _, y = series(scalars(d.name), "val/loss")
            if y:
                pts.append((float(d.name.removeprefix(prefix)), y[-1]))
        if pts:
            any_ = True
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=color, label=label)
    if not any_:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ticks = sorted(
        {
            p
            for prefix in ("sweep_small_lr", "sweep_full_lr")
            for p in (float(d.name.removeprefix(prefix)) for d in RUNS.glob(prefix + "*"))
        }
    )
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks], rotation=30)
    ax.minorticks_off()
    ax.set(xlabel="peak learning rate", ylabel="final validation loss", title="Learning-rate sweeps")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "lr_sweep.png")


def throughput(run: str, name: str) -> None:
    rows = scalars(run)
    x, y = series(rows, "perf/tokens_per_s")
    if not x:
        return
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(x, [v / 1e3 for v in y], color=GREEN)
    ax.set(xlabel="step", ylabel="real tokens/s (thousands)", title=f"Throughput ({run})", ylim=(0, None))
    ax.grid(alpha=0.3)
    save(fig, name)


def ladder() -> None:
    p = RUNS / "ladder/ladder.json"
    if not p.exists():
        return
    L = json.loads(p.read_text())
    rows = sorted(L["per_level"], key=lambda r: r["stockfish_elo"])
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [r["stockfish_elo"] for r in rows]
    ys = [r["score"] for r in rows]
    err = [1.96 * (r["score"] * (1 - r["score"]) / r["games"]) ** 0.5 for r in rows]
    ax.errorbar(xs, ys, yerr=err, fmt="o-", color=GREEN, capsize=4)
    ax.axhline(0.5, color=GREY, ls="--")
    fit = next(iter(L["mle_fit_by_cond_elo"].values()), None)
    t = "Score vs Stockfish UCI_Elo"
    if fit:
        t += f"  (MLE rating {fit['elo']:.0f}, 95% CI {fit['ci95'][0]:.0f}–{fit['ci95'][1]:.0f})"
    ax.set(xlabel="Stockfish UCI_Elo", ylabel="ChessGPT score", ylim=(0, 1), title=t)
    ax.grid(alpha=0.3)
    save(fig, "elo_ladder.png")


def cond() -> None:
    p = RUNS / "ladder/cond.json"
    if not p.exists():
        return
    rows = sorted(json.loads(p.read_text())["per_level"], key=lambda r: r["cond_elo"])
    fig, ax = plt.subplots(figsize=(7, 4))
    err = [1.96 * (r["score"] * (1 - r["score"]) / r["games"]) ** 0.5 for r in rows]
    ax.errorbar(
        [r["cond_elo"] for r in rows], [r["score"] for r in rows], yerr=err, fmt="o-", color=GREEN, capsize=4
    )
    ax.axhline(0.5, color=GREY, ls="--")
    ax.set(
        xlabel="Elo token given to the model",
        ylabel=f"score vs Stockfish {rows[0]['stockfish_elo']}",
        ylim=(0, 1),
        title="Strength vs conditioned Elo",
    )
    ax.grid(alpha=0.3)
    save(fig, "strength_vs_conditioned_elo.png")


def main() -> None:
    loss_curves("dev-cpu", "dev_loss.png", "Dev run (CPU, 1.1M params)")
    accuracy("dev-cpu", "dev_accuracy.png", "Dev run: legal rate and top-1")
    legal_by_ply("dev-cpu", "dev_legal_by_ply.png", "Dev run: legal rate by ply")
    lr_sweep()
    throughput("smoke_full", "smoke_throughput.png")
    loss_curves("full", "full_loss.png", "Full run (52M params)")
    accuracy("full", "full_accuracy.png", "Full run: legal rate and top-1")
    legal_by_ply("full", "full_legal_by_ply.png", "Full run: legal rate by ply at several checkpoints")
    throughput("full", "full_throughput.png")
    ladder()
    cond()


if __name__ == "__main__":
    main()
