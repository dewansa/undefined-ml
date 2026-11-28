"""Tokenizer and PGN-to-UCI tests."""

from __future__ import annotations

import random

import chess

from chessgpt.pgn import FilterConfig, RawGame, parse_game, san_to_uci, san_tokens
from chessgpt.vocab import EloBuckets, Vocab, enumerate_moves

# The "Opera game" (Morphy, 1858), with Lichess-style clock comments sprinkled in.
OPERA_MOVETEXT = (
    "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 "
    "5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 "
    "12. O-O-O Rd8 13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+! Nxb8 17. Rd8# 1-0"
)


def test_move_vocabulary_size() -> None:
    moves = enumerate_moves()
    assert len(moves) == 1968  # 1456 queen-shaped + 336 knight-shaped + 176 promotions
    assert len(set(moves)) == len(moves)
    assert sum(len(m) == 5 for m in moves) == 176


def test_vocab_layout() -> None:
    v = Vocab()
    assert v.tokens[:3] == ["<pad>", "<bos>", "<eos>"]
    assert v.num_moves == 1968
    assert v.size == 3 + 2 * EloBuckets().num_buckets + 1968
    assert v.move_uci(v.move_index("e2e4")) == "e2e4"


def test_every_legal_move_in_random_games_round_trips() -> None:
    """Play random legal games; every move must exist in the vocabulary and round-trip."""
    v = Vocab()
    rng = random.Random(0)
    for _ in range(200):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            for move in board.legal_moves:  # check *all* legal moves, not only the one played
                assert v.move_uci(v.move_index(move.uci())) == move.uci()
            board.push(rng.choice(list(board.legal_moves)))


def test_castling_and_promotion_tokens_exist() -> None:
    v = Vocab()
    for uci in ["e1g1", "e1c1", "e8g8", "e8c8", "a7a8q", "h2g1n", "b7c8r"]:
        v.move_index(uci)


def test_elo_buckets() -> None:
    b = EloBuckets()
    assert b.bucket(500) == 0 and b.label(0) == "<1000"
    assert b.bucket(1000) == 1 and b.label(1) == "1000-1099"
    assert b.bucket(1599) == 6
    assert b.bucket(3000) == b.num_buckets - 1 and b.label(b.num_buckets - 1) == ">=2500"


def test_encode_game_has_markers() -> None:
    v = Vocab()
    ids = v.encode_game(["e2e4", "e7e5"], 1850, 1720)
    assert v.decode(ids) == ["<bos>", "<W:1800-1899>", "<B:1700-1799>", "e2e4", "e7e5", "<eos>"]


def test_san_tokens_strip_comments_and_numbers() -> None:
    assert san_tokens("1. e4 { [%clk 0:03:00] } 1... e5 2. Nf3?! Nc6 1-0") == [
        "e4",
        "e5",
        "Nf3",
        "Nc6",
    ]


def test_opera_game_conversion() -> None:
    uci = san_to_uci(san_tokens(OPERA_MOVETEXT))
    assert uci[:4] == ["e2e4", "e7e5", "g1f3", "d7d6"]
    assert "e1c1" in uci  # 12. O-O-O is the king move e1c1
    assert uci[-1] == "d1d8"  # 17. Rd8#
    assert len(uci) == 33


def test_parse_game_filters() -> None:
    headers = {
        "Event": "Rated Blitz game",
        "Site": "https://lichess.org/abc",
        "WhiteElo": "1500",
        "BlackElo": "1600",
        "TimeControl": "180+0",
        "Termination": "Normal",
    }
    cfg = FilterConfig()
    game = parse_game(RawGame(headers, OPERA_MOVETEXT), cfg)
    assert not isinstance(game, str) and game.white_elo == 1500
    assert parse_game(RawGame({**headers, "TimeControl": "60+0"}, OPERA_MOVETEXT), cfg) == (
        "bullet_or_unknown_time_control"
    )
    assert parse_game(RawGame({**headers, "Termination": "Abandoned"}, OPERA_MOVETEXT), cfg) == (
        "termination"
    )
    assert parse_game(RawGame(headers, "1. e4 e5 2. Nf3 1-0"), cfg) == "too_short"
    assert parse_game(RawGame(headers, "1. e4 e5 2. Ke3 Nc6 3. a3 a6 4. b3 b6 5. c3 c6 1-0"), cfg) == (
        "illegal_or_unparseable"
    )
