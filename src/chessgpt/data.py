"""Training data: memory-mapped games -> padded batches with a loss mask.

One game becomes one sequence::

    position:  0      1       2       3     4    ...  n+2   n+3
    token:     <bos>  <W:..>  <B:..>  m1    m2   ...  mn    <eos>

The model reads tokens 0..n+2 and predicts tokens 1..n+3. We do **not** train it to
predict the two Elo markers: they are *given* information (who is playing), not something
to guess. Padding is not trained on either. Masked targets get the value -100, which
``F.cross_entropy(..., ignore_index=-100)`` skips.

Batching ("bucket by length"): games vary from 10 to 250+ moves. If we pad every game to
the longest one, most of the batch is padding. Instead we take a large random pool of
games, sort it by length, cut it into batches of similar-length games, and shuffle the
batches. Little padding, still random.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from chessgpt.vocab import Vocab

IGNORE = -100
NUM_PREFIX = 3  # <bos> <W> <B>


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/dev"
    max_plies: int = 252  # 3 prefix + 252 moves + <eos> = 256 tokens
    min_rating: int = 0  # keep a game only if *both* players are at least this strong
    games_per_batch: int = 64
    pool_batches: int = 50  # sort-by-length pools of 50 batches
    pad_multiple: int = 16  # pad lengths to a multiple of 16 (fewer distinct shapes)


class GameStore:
    """Read-only view of a prepared dataset directory (see prepare_data.py)."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        self.games = np.load(path / "games.npy")
        self.moves = np.memmap(path / "moves.bin", dtype=np.uint16, mode="r")

    def select(self, split: str, min_rating: int = 0) -> np.ndarray:
        """Indices of games in the split ('train' or 'val') passing the rating filter."""
        g = self.games
        keep = g["is_val"] == (split == "val")
        keep &= np.minimum(g["white_elo"], g["black_elo"]) >= min_rating
        return np.flatnonzero(keep)

    def game_moves(self, i: int) -> np.ndarray:
        row = self.games[i]
        return np.asarray(self.moves[row["offset"] : row["offset"] + row["length"]])


def game_to_tokens(
    vocab: Vocab, moves: np.ndarray, white_elo: int, black_elo: int, max_plies: int
) -> np.ndarray:
    """<bos> <W> <B> moves[:max_plies] (+ <eos> only if the game was not truncated)."""
    truncated = len(moves) > max_plies
    moves = moves[:max_plies].astype(np.int64) + vocab.first_move_id
    prefix = [vocab.bos_id, vocab.white_elo_id(white_elo), vocab.black_elo_id(black_elo)]
    suffix = [] if truncated else [vocab.eos_id]
    return np.concatenate([prefix, moves, suffix]).astype(np.int64)


def collate(sequences: list[np.ndarray], pad_id: int, pad_multiple: int = 1) -> tuple[Tensor, Tensor]:
    """Right-pad to a common length; return (inputs, targets) with masked targets = -100."""
    longest = max(len(s) for s in sequences) - 1  # inputs are one shorter than sequences
    T = -(-longest // pad_multiple) * pad_multiple
    inputs = torch.full((len(sequences), T), pad_id, dtype=torch.long)
    targets = torch.full((len(sequences), T), IGNORE, dtype=torch.long)
    for row, seq in enumerate(sequences):
        s = torch.from_numpy(seq)
        n = len(seq) - 1
        inputs[row, :n] = s[:-1]
        targets[row, :n] = s[1:]
        # targets[0] is <W> and targets[1] is <B>: given, not predicted.
        targets[row, : NUM_PREFIX - 1] = IGNORE
    return inputs, targets


class BatchPlan(torch.utils.data.Dataset[tuple[Tensor, Tensor]]):
    """A deterministic, resumable order of batches for one epoch.

    Epoch e uses its own random permutation (seed + e); batch b of that epoch is fully
    determined by (seed, e, b). To resume, we only need to store (epoch, batch index).
    """

    def __init__(self, store: GameStore, indices: np.ndarray, cfg: DataConfig, seed: int, epoch: int):
        self.store, self.cfg = store, cfg
        rng = np.random.default_rng(seed + epoch)
        order = indices[rng.permutation(len(indices))]
        lengths = np.minimum(store.games["length"][order], cfg.max_plies)
        B = cfg.games_per_batch
        pool = B * cfg.pool_batches
        batches: list[np.ndarray] = []
        for start in range(0, len(order) - B + 1, pool):
            chunk = order[start : start + pool]
            chunk = chunk[np.argsort(lengths[start : start + pool], kind="stable")]
            batches.extend(chunk[i : i + B] for i in range(0, len(chunk) - B + 1, B))
        self.batches = [batches[i] for i in rng.permutation(len(batches))]

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, b: int) -> tuple[Tensor, Tensor]:
        vocab = Vocab()
        games = self.store.games
        seqs = [
            game_to_tokens(
                vocab,
                self.store.game_moves(int(i)),
                int(games["white_elo"][i]),
                int(games["black_elo"][i]),
                self.cfg.max_plies,
            )
            for i in self.batches[b]
        ]
        return collate(seqs, vocab.pad_id, self.cfg.pad_multiple)


def padding_fraction(inputs: Tensor, pad_id: int = 0) -> float:
    """Share of input positions that are padding (wasted compute)."""
    return float((inputs == pad_id).float().mean())
