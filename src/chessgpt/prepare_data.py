"""Turn a Lichess PGN dump into a compact, memory-mapped training set.

Output directory layout::

    moves.bin    all games' moves back to back, as uint16 move indices (0..1967)
    games.npy    one row per game: where its moves start, how many, both ratings, split
    stats.json   how many games survived each filtering step, plus distributions

Usage::

    uv run chessgpt-prepare --pgn lichess_2013-01.pgn.zst --out data/dev --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from chessgpt.pgn import (
    FilterConfig,
    ParsedGame,
    RawGame,
    header_reject_reason,
    iter_pgn_text,
    iter_raw_games,
    parse_game,
)
from chessgpt.vocab import Vocab

GAME_DTYPE = np.dtype(
    [
        ("offset", np.int64),  # index of the first move in moves.bin
        ("length", np.int32),  # number of moves (plies)
        ("white_elo", np.int16),
        ("black_elo", np.int16),
        ("duration", np.int32),  # base + 40 * increment, seconds
        ("is_val", np.bool_),
    ]
)

VAL_PER_MILLE = 5  # 0.5% of games go to validation, chosen by hashing the game URL


def is_validation_game(site: str) -> bool:
    """Split by *game*, deterministically: the same game always lands in the same split."""
    return zlib.crc32(site.encode()) % 1000 < VAL_PER_MILLE


_WORKER_CFG = FilterConfig()


def _parse_chunk(chunk: list[tuple[dict[str, str], str]]) -> list[ParsedGame | str]:
    return [parse_game(RawGame(h, m), _WORKER_CFG) for h, m in chunk]


def _chunks(
    games: Iterator[RawGame], cfg: FilterConfig, counts: Counter[str], size: int
) -> Iterator[list[tuple[dict[str, str], str]]]:
    """Apply the cheap header filters here, and hand only survivors to the workers."""
    chunk: list[tuple[dict[str, str], str]] = []
    for g in games:
        counts["read"] += 1
        reason = header_reject_reason(g.headers, cfg)
        if reason is not None:
            counts[f"drop_{reason}"] += 1
            continue
        chunk.append((g.headers, g.movetext))
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def prepare(
    pgn_path: str,
    out_dir: Path,
    workers: int,
    max_games: int | None,
    chunk_size: int = 1000,
    snapshot_at: int | None = None,
    snapshot_dir: Path | None = None,
) -> dict[str, object]:
    """Convert and filter. Optionally write an early, smaller copy of the dataset
    (``snapshot_dir``) after ``snapshot_at`` kept games, so training experiments can
    start while the rest is still being processed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab()
    cfg = FilterConfig()
    counts: Counter[str] = Counter()
    rows: list[tuple[int, int, int, int, int, bool]] = []
    offset = 0
    t0 = time.time()
    with (out_dir / "moves.bin").open("wb") as moves_file, Pool(workers) as pool:
        chunks = _chunks(iter_raw_games(iter_pgn_text(pgn_path)), cfg, counts, chunk_size)
        for results in pool.imap(_parse_chunk, chunks):
            for res in results:
                if isinstance(res, str):
                    counts[f"drop_{res}"] += 1
                    continue
                ids = np.array([vocab.move_index(m) for m in res.moves], dtype=np.uint16)
                moves_file.write(ids.tobytes())
                rows.append(
                    (
                        offset,
                        len(ids),
                        res.white_elo,
                        res.black_elo,
                        res.duration_seconds,
                        is_validation_game(res.site),
                    )
                )
                offset += len(ids)
                counts["kept"] += 1
            if len(rows) and len(rows) % 200_000 < chunk_size:
                rate = counts["read"] / (time.time() - t0)
                print(f"kept {len(rows):,} / read {counts['read']:,} ({rate:,.0f} games/s)")
            if (
                snapshot_at
                and snapshot_dir
                and len(rows) >= snapshot_at
                and not (snapshot_dir / "stats.json").exists()
            ):
                moves_file.flush()
                write_snapshot(out_dir, snapshot_dir, rows, offset, counts, time.time() - t0, pgn_path, cfg)
            if max_games is not None and len(rows) >= max_games:
                pool.terminate()
                break

    games = np.array(rows, dtype=GAME_DTYPE)
    np.save(out_dir / "games.npy", games)
    stats = summarize(games, counts, time.time() - t0, pgn_path, cfg)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def write_snapshot(
    out_dir: Path,
    snap: Path,
    rows: list[tuple[int, int, int, int, int, bool]],
    n_moves: int,
    counts: Counter[str],
    seconds: float,
    source: str,
    cfg: FilterConfig,
) -> None:
    snap.mkdir(parents=True, exist_ok=True)
    moves = np.fromfile(out_dir / "moves.bin", dtype=np.uint16, count=n_moves)
    moves.tofile(snap / "moves.bin")
    games = np.array(rows, dtype=GAME_DTYPE)
    np.save(snap / "games.npy", games)
    stats = summarize(games, counts, seconds, source, cfg)
    (snap / "stats.json").write_text(json.dumps(stats, indent=2))  # written last: "ready"
    print(f"snapshot with {len(rows):,} games written to {snap}", flush=True)


def summarize(
    games: np.ndarray, counts: Counter[str], seconds: float, source: str, cfg: FilterConfig
) -> dict[str, object]:
    """Numbers for docs/DECISIONS.md: filter funnel, game lengths and rating distribution."""
    lengths = games["length"]
    avg_elo = (games["white_elo"].astype(np.int32) + games["black_elo"]) // 2
    pct = [50, 90, 95, 99, 99.9]
    return {
        "source": source,
        "filter_config": asdict(cfg),
        "seconds": round(seconds, 1),
        "funnel": dict(counts),
        "games_kept": len(games),
        "games_val": int(games["is_val"].sum()),
        "total_moves": int(lengths.sum()),
        "length_percentiles": {str(p): float(np.percentile(lengths, p)) for p in pct},
        "length_mean": float(lengths.mean()),
        "avg_elo_percentiles": {str(p): float(np.percentile(avg_elo, p)) for p in [1, 10, 50, 90, 99]},
        "avg_elo_histogram_100": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(avg_elo // 100 * 100, return_counts=True), strict=True)
        },
        "duration_histogram": {
            "blitz_180_479": int(((games["duration"] >= 180) & (games["duration"] < 480)).sum()),
            "rapid_480_1499": int(((games["duration"] >= 480) & (games["duration"] < 1500)).sum()),
            "classical_1500+": int((games["duration"] >= 1500).sum()),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pgn", required=True, help=".pgn or .pgn.zst file (may be a truncated download)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-games", type=int, default=None, help="stop after keeping this many games")
    p.add_argument("--snapshot-at", type=int, default=None, help="also write an early copy after N games")
    p.add_argument("--snapshot-dir", type=Path, default=None)
    args = p.parse_args()
    stats = prepare(
        args.pgn,
        args.out,
        args.workers,
        args.max_games,
        snapshot_at=args.snapshot_at,
        snapshot_dir=args.snapshot_dir,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
