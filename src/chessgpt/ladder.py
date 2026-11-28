"""Measure playing strength: matches against Stockfish at several UCI_Elo levels.

Setup (also recorded in each results file):

* Opponent: an official Stockfish release with ``UCI_LimitStrength=true`` and
  ``UCI_Elo=<level>``, 1 thread, fixed time per move.
* Our player: legal-move masking + argmax (always the most likely legal move).
* Openings: a fixed "book" of short openings (the first 4 plies), sampled once from the
  model itself at temperature 1. Each opening is played twice, once with each color, and
  the same book is used at every Stockfish level and every Elo token, so comparisons are
  paired. Without a book, argmax would replay the same game over and over.
* Games still running at the ply limit are draws.

Rating estimate: assume the Elo model  P(win) = 1 / (1 + 10^((R_opp - R)/400)), where a
draw counts as half a win, and find the single rating R that best explains *all* games
(maximum likelihood). The 95% interval comes from the curvature of the likelihood.
Note: Stockfish's UCI_Elo scale is not the same as Lichess or FIDE ratings.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import torch

from chessgpt.play import ModelPlayer, load_model


@dataclass(frozen=True)
class MatchConfig:
    checkpoint: str
    stockfish: str
    movetime: float = 0.1  # seconds per Stockfish move
    opening_plies: int = 4  # length of each book opening
    max_plies: int = 250  # adjudicate as a draw after this many plies
    cond_elo: int = 2000  # Elo token given to the model (both players)
    device: str = "cpu"  # where the model runs; Stockfish always runs on the CPU


@dataclass(frozen=True)
class GameResult:
    level: int
    cond_elo: int
    model_white: bool
    score: float  # from the model's point of view: 1 win, 0.5 draw, 0 loss
    plies: int
    termination: str
    pgn: str


_player: ModelPlayer | None = None
_engine: chess.engine.SimpleEngine | None = None


def _init_worker(cfg: MatchConfig) -> None:
    global _player, _engine
    torch.set_num_threads(1)
    model, vocab = load_model(cfg.checkpoint, cfg.device)
    _player = ModelPlayer(model, vocab)
    _engine = chess.engine.SimpleEngine.popen_uci(cfg.stockfish)
    _engine.configure({"Threads": 1, "Hash": 16})


def make_opening_book(cfg: MatchConfig, n: int, seed: int = 2026) -> list[list[str]]:
    """n distinct short openings, sampled from the model at temperature 1 (fixed seed)."""
    model, vocab = load_model(cfg.checkpoint, "cpu")
    player = ModelPlayer(model, vocab, cfg.cond_elo, cfg.cond_elo)
    torch.manual_seed(seed)
    book: list[list[str]] = []
    for _ in range(50 * n):
        if len(book) == n:
            break
        board = chess.Board()
        for _ in range(cfg.opening_plies):
            board.push(player.choose(board, temperature=1.0))
        line = [m.uci() for m in board.move_stack]
        if line not in book:
            book.append(line)
    return book


def play_one(args: tuple[MatchConfig, int, int, int, list[str]]) -> GameResult:
    cfg, level, cond_elo, game_index, opening = args
    assert _player is not None and _engine is not None
    _player.white_elo = _player.black_elo = cond_elo
    _engine.configure({"UCI_LimitStrength": True, "UCI_Elo": level})
    model_white = game_index % 2 == 0  # games 2k and 2k+1 share an opening, colors swapped
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)
    game_id = object()  # a new id makes python-chess send `ucinewgame` (fresh hash table)
    while not board.is_game_over(claim_draw=True) and board.ply() < cfg.max_plies:
        if board.turn == (chess.WHITE if model_white else chess.BLACK):
            move = _player.choose(board, temperature=0.0)
        else:
            move = _engine.play(board, chess.engine.Limit(time=cfg.movetime), game=game_id).move
            assert move is not None
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        score = 0.5
    else:
        score = 1.0 if outcome.winner == model_white else 0.0
    termination = outcome.termination.name if outcome else "ply_limit"
    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = "ChessGPT" if model_white else f"Stockfish UCI_Elo={level}"
    game.headers["Black"] = f"Stockfish UCI_Elo={level}" if model_white else "ChessGPT"
    game.headers["Result"] = {1.0: "1-0", 0.0: "0-1"}.get(score if model_white else 1 - score, "1/2-1/2")
    return GameResult(level, cond_elo, model_white, score, board.ply(), termination, str(game))


def elo_from_score(score: float, n: int) -> tuple[float, float, float]:
    """Elo difference implied by a score, with a rough 95% interval (normal approximation)."""
    s = min(max(score, 0.5 / n), 1 - 0.5 / n)  # avoid infinities at 0% / 100%
    se = math.sqrt(s * (1 - s) / n)

    def diff(x: float) -> float:
        x = min(max(x, 1e-4), 1 - 1e-4)
        return -400 * math.log10(1 / x - 1)

    return diff(s), diff(s - 1.96 * se), diff(s + 1.96 * se)


def fit_rating(results: list[tuple[int, float]]) -> tuple[float, float]:
    """Maximum-likelihood rating from (opponent rating, score) pairs; returns (R, 95% half-width)."""
    r = 1500.0
    k = math.log(10) / 400
    hess = -1.0
    for _ in range(100):  # Newton's method on the log-likelihood
        grad, hess = 0.0, 0.0
        for opp, s in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            grad += k * (s - p)
            hess -= k * k * p * (1 - p)
        step = -grad / hess
        r += max(-200.0, min(200.0, step))
        if abs(step) < 1e-3:
            break
    # -hess is the Fisher information; 1.96 / sqrt(information) is the 95% half-width.
    return r, 1.96 / math.sqrt(-hess)


def summarize(games: list[GameResult]) -> dict[str, object]:
    by_key: dict[tuple[int, int], list[GameResult]] = {}
    for g in games:
        by_key.setdefault((g.level, g.cond_elo), []).append(g)
    rows = []
    for (level, cond), gs in sorted(by_key.items()):
        n = len(gs)
        score = sum(g.score for g in gs) / n
        d, lo, hi = elo_from_score(score, n)
        rows.append(
            {
                "stockfish_elo": level,
                "cond_elo": cond,
                "games": n,
                "wins": sum(g.score == 1 for g in gs),
                "draws": sum(g.score == 0.5 for g in gs),
                "losses": sum(g.score == 0 for g in gs),
                "score": score,
                "elo_estimate": level + d,
                "elo_ci95": [level + lo, level + hi],
                "avg_plies": sum(g.plies for g in gs) / n,
                # how games ended, e.g. CHECKMATE, THREEFOLD_REPETITION, STALEMATE, ply_limit
                "terminations": {
                    t: sum(g.termination == t for g in gs) for t in sorted({g.termination for g in gs})
                },
            }
        )
    fits = {}
    for cond in sorted({g.cond_elo for g in games}):
        pairs = [(g.level, g.score) for g in games if g.cond_elo == cond]
        if 0 < sum(s for _, s in pairs) < len(pairs):  # all wins or all losses: no finite fit
            r, half = fit_rating(pairs)
            fits[str(cond)] = {"elo": r, "ci95": [r - half, r + half], "games": len(pairs)}
    return {"per_level": rows, "mle_fit_by_cond_elo": fits}


def run(cfg: MatchConfig, schedule: list[tuple[int, int, int]], workers: int, out: Path) -> dict[str, object]:
    """schedule: list of (stockfish level, conditioning elo, number of games)."""
    book = make_opening_book(cfg, max((n + 1) // 2 for _, _, n in schedule))
    jobs = [(cfg, lvl, cond, i, book[i // 2]) for lvl, cond, n in schedule for i in range(n)]
    t0 = time.time()
    games: list[GameResult] = []
    out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> dict[str, object]:  # rewritten every 20 games, so a crash loses little
        result = {
            "method": {
                **asdict(cfg),
                "workers": workers,
                "seconds": time.time() - t0,
                "games_planned": len(jobs),
                "opening_book": book,
                "stockfish_options": "UCI_LimitStrength=true, UCI_Elo=<level>, Threads=1, Hash=16",
            },
            **summarize(games),
        }
        out.write_text(json.dumps(result, indent=1))
        out.with_suffix(".pgn").write_text("\n\n".join(g.pgn for g in games))
        return result

    with Pool(max(1, workers), initializer=_init_worker, initargs=(cfg,)) as pool:
        for g in pool.imap_unordered(play_one, jobs, chunksize=1):
            games.append(g)
            if len(games) % 20 == 0:
                print(f"{len(games)}/{len(jobs)} games, {time.time() - t0:.0f}s", flush=True)
                save()
    return save()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stockfish", required=True)
    p.add_argument("--levels", default="1320,1500,1700,1900")
    p.add_argument("--cond-elos", default="2000", help="Elo tokens to condition on")
    p.add_argument("--games", type=int, default=100, help="games per (level, cond elo)")
    p.add_argument("--movetime", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu", help="cuda: model on the GPU (workers share it)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = MatchConfig(args.checkpoint, args.stockfish, movetime=args.movetime, device=args.device)
    schedule = [
        (int(lvl), int(c), args.games) for c in args.cond_elos.split(",") for lvl in args.levels.split(",")
    ]
    result = run(cfg, schedule, args.workers, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "method"}, indent=1))


if __name__ == "__main__":
    main()
