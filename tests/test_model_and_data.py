"""Model, batching, masking, legal-move and overfitting tests."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from chessgpt.data import IGNORE, BatchPlan, DataConfig, GameStore, collate, game_to_tokens, padding_fraction
from chessgpt.model import GPT, GPTConfig, apply_rope, rope_cache
from chessgpt.play import ModelPlayer, legal_move_mask
from chessgpt.prepare_data import GAME_DTYPE
from chessgpt.train import TrainConfig, load_config, lr_at
from chessgpt.vocab import Vocab

VOCAB = Vocab()


def tiny_model() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=VOCAB.size, n_layer=2, n_head=2, d_model=32, max_seq_len=64))


# --- data and masks ---------------------------------------------------------------------


def test_game_to_tokens_and_truncation() -> None:
    moves = np.array([VOCAB.move_index(m) for m in ["e2e4", "e7e5", "g1f3"]], dtype=np.uint16)
    seq = game_to_tokens(VOCAB, moves, 1500, 2100, max_plies=10)
    assert VOCAB.decode(list(seq)) == [
        "<bos>",
        "<W:1500-1599>",
        "<B:2100-2199>",
        "e2e4",
        "e7e5",
        "g1f3",
        "<eos>",
    ]
    cut = game_to_tokens(VOCAB, moves, 1500, 2100, max_plies=2)
    assert VOCAB.decode(list(cut))[-1] == "e7e5"  # truncated games get no <eos>


def test_collate_shifts_and_masks_markers_and_padding() -> None:
    a = np.array([1, 10, 30, 100, 101, 2])  # bos W B m m eos
    b = np.array([1, 10, 30, 100, 2])
    inputs, targets = collate([a, b], pad_id=0, pad_multiple=8)
    assert inputs.shape == targets.shape == (2, 8)
    assert inputs[0, :5].tolist() == [1, 10, 30, 100, 101]
    # target i is input i+1; Elo markers (targets 0 and 1) and padding are ignored
    assert targets[0].tolist() == [IGNORE, IGNORE, 100, 101, 2, IGNORE, IGNORE, IGNORE]
    assert targets[1].tolist() == [IGNORE, IGNORE, 100, 2, IGNORE, IGNORE, IGNORE, IGNORE]
    assert inputs[1, 4:].tolist() == [0, 0, 0, 0]
    assert padding_fraction(inputs) == pytest.approx(7 / 16)


def make_store(tmp_path: Path, lengths: list[int]) -> GameStore:
    moves = np.concatenate([np.arange(n, dtype=np.uint16) % 100 for n in lengths])
    moves.tofile(tmp_path / "moves.bin")
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    rows = [
        (int(o), n, 1500, 1600, 300, i % 10 == 0)
        for i, (o, n) in enumerate(zip(offsets, lengths, strict=True))
    ]
    np.save(tmp_path / "games.npy", np.array(rows, dtype=GAME_DTYPE))
    (tmp_path / "stats.json").write_text(json.dumps({}))
    return GameStore(tmp_path)


def test_batch_plan_groups_similar_lengths_and_is_deterministic(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    store = make_store(tmp_path, list(rng.integers(10, 200, size=2000)))
    idx = store.select("train")
    assert not store.games["is_val"][idx].any()
    cfg = DataConfig(tokens_per_batch=2048, pool_games=400, max_plies=250)
    plan = BatchPlan(store, idx, cfg, seed=1, epoch=0)
    again = BatchPlan(store, idx, cfg, seed=1, epoch=0)
    assert all((x == y).all() for x, y in zip(plan.batches, again.batches, strict=True))
    seen = np.concatenate(plan.batches)
    assert len(np.unique(seen)) == len(seen) == len(idx)  # every game exactly once per epoch
    for b in range(len(plan)):  # the token budget is never exceeded
        assert plan[b][0].numel() <= cfg.tokens_per_batch
    bucketed = np.mean([padding_fraction(plan[i][0]) for i in range(len(plan))])
    lengths = store.games["length"][idx]
    random_pad = 1 - lengths.mean() / lengths.max()  # roughly what unsorted batches waste
    assert bucketed < 0.5 * random_pad


def test_split_is_by_game(tmp_path: Path) -> None:
    store = make_store(tmp_path, [20] * 100)
    train, val = set(store.select("train")), set(store.select("val"))
    assert train.isdisjoint(val) and len(train) + len(val) == 100


# --- model --------------------------------------------------------------------------------


def test_output_shape_and_param_tying() -> None:
    model = tiny_model()
    logits = model(torch.randint(0, VOCAB.size, (3, 17)))
    assert logits.shape == (3, 17, VOCAB.size)
    assert model.lm_head.weight is model.embed.weight


def test_causal_mask_future_tokens_do_not_change_past_logits() -> None:
    model = tiny_model().eval()
    x = torch.randint(0, VOCAB.size, (1, 20))
    y = x.clone()
    y[0, 12:] = torch.randint(0, VOCAB.size, (8,))
    with torch.no_grad():
        a, b = model(x), model(y)
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-5)
    assert not torch.allclose(a[0, 12:], b[0, 12:], atol=1e-3)


def test_rope_is_a_rotation_and_depends_on_relative_position() -> None:
    D = 16
    cos, sin = rope_cache(64, D, 10_000.0)
    q, k = torch.randn(D), torch.randn(D)

    def at(v: torch.Tensor, pos: int) -> torch.Tensor:
        x = torch.zeros(1, 1, pos + 1, D)
        x[0, 0, pos] = v
        return apply_rope(x, cos, sin)[0, 0, pos]

    assert torch.allclose(at(q, 5).norm(), q.norm(), atol=1e-5)  # rotations keep length
    assert torch.allclose(at(q, 0), q)  # position 0 = no rotation
    # score depends only on the distance: (3, 1) and (10, 8) are both 2 apart
    s1 = at(q, 3) @ at(k, 1)
    s2 = at(q, 10) @ at(k, 8)
    assert torch.allclose(s1, s2, atol=1e-4)


def test_lr_schedule() -> None:
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, max_steps=110, min_lr_ratio=0.1)
    assert lr_at(0, cfg) == pytest.approx(1e-4)
    assert lr_at(9, cfg) == pytest.approx(1e-3)
    assert lr_at(60, cfg) == pytest.approx(0.55e-3)
    assert lr_at(110, cfg) == pytest.approx(1e-4)


# --- play ---------------------------------------------------------------------------------


def test_legal_mask_matches_python_chess() -> None:
    board = chess.Board("r3k2r/pPpp1ppp/8/8/8/8/PPPP1PPP/R3K2R w KQkq - 0 1")
    mask = legal_move_mask(board, VOCAB)
    legal = {VOCAB.token_to_id[m.uci()] for m in board.legal_moves}
    assert set(torch.nonzero(mask).flatten().tolist()) == legal
    assert mask[VOCAB.token_to_id["b7a8q"]] and mask[VOCAB.token_to_id["e1g1"]]


def test_model_player_always_plays_legal_moves() -> None:
    player = ModelPlayer(tiny_model().eval(), VOCAB)  # untrained: legality comes from the mask
    board = chess.Board()
    for _ in range(30):
        if board.is_game_over():
            break
        move = player.choose(board)
        assert move in board.legal_moves
        board.push(move)


# --- learning -----------------------------------------------------------------------------


def test_tiny_model_memorizes_a_handful_of_games() -> None:
    rng = np.random.default_rng(0)
    games = []
    for i in range(4):
        board, moves = chess.Board(), []
        for _ in range(20):
            legal = list(board.legal_moves)
            m = legal[int(rng.integers(len(legal)))]
            moves.append(VOCAB.move_index(m.uci()))
            board.push(m)
        # different Elo markers let the model tell the games apart from the first token on
        games.append(game_to_tokens(VOCAB, np.array(moves), 1000 + 300 * i, 1500, 100))
    inputs, targets = collate(games, VOCAB.pad_id)
    model = tiny_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss = torch.tensor(float("inf"))
    for _ in range(300):
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_config_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "c.toml"
    cfg_file.write_text("[model]\nn_layer = 2\n[train]\nlr = 1e-3\n")
    cfg = load_config(
        str(cfg_file), ["train.lr=3e-4", "data.path=/dev/shm/x", "data.min_rating=1200", "train.compile=true"]
    )
    assert cfg.train.lr == 3e-4 and cfg.data.path == "/dev/shm/x" and cfg.data.min_rating == 1200
    assert cfg.train.compile is True and cfg.model == {"n_layer": 2}


def test_ladder_summary_and_rating_fit() -> None:
    from chessgpt.ladder import GameResult, elo_from_score, fit_rating, summarize

    d, lo, hi = elo_from_score(0.5, 100)
    assert abs(d) < 1e-9 and lo < 0 < hi  # 50% score = equal strength
    assert abs(elo_from_score(0.76, 100)[0] - 200) < 5  # 76% is about +200
    r, half = fit_rating([(1500, 1.0), (1500, 0.0)] * 50)
    assert abs(r - 1500) < 1 and 50 < half < 150
    games = [
        GameResult(1500, 2000, i % 2 == 0, s, 80, t, "")
        for i, (s, t) in enumerate(
            [(1.0, "CHECKMATE"), (0.5, "THREEFOLD_REPETITION"), (0.0, "CHECKMATE"), (0.5, "ply_limit")]
        )
    ]
    row = summarize(games)["per_level"][0]  # type: ignore[index]
    assert row["wins"] == 1 and row["draws"] == 2 and row["score"] == 0.5
    assert row["terminations"] == {"CHECKMATE": 2, "THREEFOLD_REPETITION": 1, "ply_limit": 1}
