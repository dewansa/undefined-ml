"""The token vocabulary: one token per chess move, plus a few special tokens.

A game becomes a sequence like::

    <bos> <W:1800-1899> <B:1700-1799> e2e4 e7e5 g1f3 ... <eos>

Moves are written in UCI notation (``from-square`` + ``to-square`` + optional promotion
piece), e.g. ``g1f3``, ``e1g1`` (castling is written as the king's move) or ``e7e8q``.

Instead of collecting moves from data, we *enumerate every geometrically possible move*:
a piece can only ever move like a queen (lines and diagonals) or like a knight.
So the move vocabulary is

* every (from, to) pair reachable by a queen-shaped or knight-shaped jump, plus
* pawn promotions: from the 7th to the 8th rank (or 2nd to 1st for Black), straight or
  diagonally, to one of q/r/b/n.

That gives 1792 + 176 = 1968 move tokens, and *any* legal move in any game is in the
vocabulary by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

FILES = "abcdefgh"
RANKS = "12345678"
PROMOTION_PIECES = "qrbn"

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"

# Knight jumps and queen directions as (file delta, rank delta).
KNIGHT_JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
QUEEN_DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def square_name(file: int, rank: int) -> str:
    """(0, 0) -> 'a1', (7, 7) -> 'h8'."""
    return FILES[file] + RANKS[rank]


def enumerate_moves() -> list[str]:
    """All UCI move strings that can ever be legal, in a fixed, deterministic order."""
    moves: list[str] = []
    for f in range(8):
        for r in range(8):
            src = square_name(f, r)
            targets: list[tuple[int, int]] = []
            for df, dr in QUEEN_DIRECTIONS:  # slide 1..7 squares in each direction
                for dist in range(1, 8):
                    nf, nr = f + df * dist, r + dr * dist
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        targets.append((nf, nr))
            for df, dr in KNIGHT_JUMPS:
                nf, nr = f + df, r + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    targets.append((nf, nr))
            moves.extend(src + square_name(nf, nr) for nf, nr in sorted(targets))
    # Promotions: White pawns go from rank 7 to 8, Black pawns from rank 2 to 1.
    for from_rank, to_rank in [(6, 7), (1, 0)]:
        for f in range(8):
            for df in (-1, 0, 1):  # capture left, push straight, capture right
                nf = f + df
                if 0 <= nf < 8:
                    for piece in PROMOTION_PIECES:
                        moves.append(square_name(f, from_rank) + square_name(nf, to_rank) + piece)
    return moves


@dataclass(frozen=True)
class EloBuckets:
    """Maps a rating to a bucket index using fixed edges.

    With ``edges = [1000, 1100, ..., 2500]`` the buckets are
    ``<1000, 1000-1099, ..., 2400-2499, >=2500``  (len(edges) + 1 buckets).
    """

    edges: tuple[int, ...] = tuple(range(1000, 2501, 100))

    @property
    def num_buckets(self) -> int:
        return len(self.edges) + 1

    def bucket(self, rating: int) -> int:
        for i, edge in enumerate(self.edges):
            if rating < edge:
                return i
        return len(self.edges)

    def label(self, index: int) -> str:
        if index == 0:
            return f"<{self.edges[0]}"
        if index == len(self.edges):
            return f">={self.edges[-1]}"
        return f"{self.edges[index - 1]}-{self.edges[index] - 1}"


@dataclass(frozen=True)
class Vocab:
    """Token <-> id mapping. Layout: [<pad>, <bos>, <eos>, white Elo, black Elo, moves...]."""

    elo: EloBuckets = field(default_factory=EloBuckets)

    @cached_property
    def tokens(self) -> list[str]:
        white = [f"<W:{self.elo.label(i)}>" for i in range(self.elo.num_buckets)]
        black = [f"<B:{self.elo.label(i)}>" for i in range(self.elo.num_buckets)]
        return [PAD, BOS, EOS, *white, *black, *enumerate_moves()]

    @cached_property
    def token_to_id(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tokens)}

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def white_elo_offset(self) -> int:
        return 3

    @property
    def black_elo_offset(self) -> int:
        return 3 + self.elo.num_buckets

    @property
    def first_move_id(self) -> int:
        return 3 + 2 * self.elo.num_buckets

    @property
    def num_moves(self) -> int:
        return self.size - self.first_move_id

    def white_elo_id(self, rating: int) -> int:
        return self.white_elo_offset + self.elo.bucket(rating)

    def black_elo_id(self, rating: int) -> int:
        return self.black_elo_offset + self.elo.bucket(rating)

    def is_move_id(self, token_id: int) -> bool:
        return token_id >= self.first_move_id

    # --- moves -------------------------------------------------------------------------
    # Moves are stored on disk *relative to first_move_id* (0..1967), so the stored data
    # does not change if we later change the Elo bucket scheme.

    def move_index(self, uci: str) -> int:
        """'e2e4' -> index in 0..num_moves-1 (raises KeyError for impossible moves)."""
        return self.token_to_id[uci] - self.first_move_id

    def move_uci(self, index: int) -> str:
        return self.tokens[index + self.first_move_id]

    def encode_game(self, moves: list[str], white_elo: int, black_elo: int) -> list[int]:
        """Full training sequence: <bos> <W> <B> moves... <eos>."""
        ids = [self.bos_id, self.white_elo_id(white_elo), self.black_elo_id(black_elo)]
        ids += [self.token_to_id[m] for m in moves]
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        return [self.tokens[i] for i in ids]
