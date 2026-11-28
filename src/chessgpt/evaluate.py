"""Health metrics on a fixed set of held-out games.

For every position in every held-out game we ask the model for its top move *without*
legal-move masking and record:

* **loss**: cross-entropy of the move the human actually played,
* **top-1 accuracy**: did the model's top move equal the human's move?
* **legal rate**: was the model's top move even legal?  This is the clearest sign that
  the model has rebuilt the board in its head: nobody told it the rules.

Legal rate is broken down by game phase (ply buckets), because late positions are harder:
the model has to track a longer history to know where the pieces are.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chessgpt.data import NUM_PREFIX, GameStore, collate, game_to_tokens
from chessgpt.model import GPT
from chessgpt.vocab import Vocab

PLY_BUCKETS = [(0, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 1000)]


def bucket_name(lo: int, hi: int) -> str:
    return f"{lo}-{hi - 1}" if hi < 1000 else f"{lo}+"


@dataclass
class EvalSet:
    """Held-out games, already tokenized, plus the legal-move set at every ply."""

    sequences: list[np.ndarray]
    legal: list[list[set[int]]]  # legal[g][ply] = token ids legal before move `ply`

    @classmethod
    def build(cls, store: GameStore, n_games: int, max_plies: int, min_rating: int = 0) -> EvalSet:
        vocab = Vocab()
        val = store.select("val", min_rating)
        idx = np.sort(np.random.default_rng(0).permutation(val)[:n_games])  # fixed random sample
        seqs, legal = [], []
        for i in idx:
            moves = store.game_moves(int(i))[:max_plies]
            row = store.games[i]
            seqs.append(game_to_tokens(vocab, moves, int(row["white_elo"]), int(row["black_elo"]), max_plies))
            board, sets = chess.Board(), []
            for m in moves:
                sets.append({vocab.token_to_id[x.uci()] for x in board.legal_moves})
                board.push(chess.Move.from_uci(vocab.move_uci(int(m))))
            legal.append(sets)
        return cls(seqs, legal)


@torch.no_grad()
def evaluate(model: GPT, eval_set: EvalSet, device: str, batch_size: int = 64) -> dict[str, float]:
    vocab = Vocab()
    model.eval()
    total_loss, n_targets = 0.0, 0
    correct, legal_ok, n_moves = 0, 0, 0
    correct10, n10 = 0, 0  # top-1 from ply 10 on (skips the memorized opening, as Maia does)
    by_bucket = {b: [0, 0] for b in PLY_BUCKETS}  # [legal, total]
    for start in range(0, len(eval_set.sequences), batch_size):
        seqs = eval_set.sequences[start : start + batch_size]
        inputs, targets = collate(seqs, vocab.pad_id)
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(inputs)
        loss = F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
        )
        total_loss += float(loss)
        n_targets += int((targets != -100).sum())
        top = logits.argmax(-1).cpu().numpy()
        tgt = targets.cpu().numpy()
        for row, legal_sets in enumerate(eval_set.legal[start : start + batch_size]):
            for ply, legal in enumerate(legal_sets):
                # inputs are <bos> <W> <B> m1 m2 ...: the input at position 2 (<B>) predicts the
                # first move, so position NUM_PREFIX - 1 + ply predicts move number ply + 1
                # (ply counts from 0 here).
                pos = NUM_PREFIX - 1 + ply
                pred = int(top[row, pos])
                is_legal = pred in legal
                hit = pred == int(tgt[row, pos])
                correct += hit
                if ply >= 10:
                    correct10 += hit
                    n10 += 1
                legal_ok += is_legal
                n_moves += 1
                for b in PLY_BUCKETS:
                    if b[0] <= ply < b[1]:
                        by_bucket[b][0] += is_legal
                        by_bucket[b][1] += 1
    model.train()
    out = {
        "val/loss": total_loss / max(n_targets, 1),
        "val/top1": correct / max(n_moves, 1),
        "val/top1_ply10plus": correct10 / max(n10, 1),
        "val/legal_rate": legal_ok / max(n_moves, 1),
    }
    for b, (ok, n) in by_bucket.items():
        if n:
            out[f"legal_by_ply/{bucket_name(*b)}"] = ok / n
    return out


@torch.no_grad()
def sample_game(
    model: GPT, device: str, elo: int = 2000, max_plies: int = 120, temperature: float = 1.0
) -> str:
    """Let the model play both sides *without* legal masking, until it errs or the game ends.

    Shows students what the raw model "believes": a good model plays long legal games.
    """
    vocab = Vocab()
    model.eval()
    ids = [vocab.bos_id, vocab.white_elo_id(elo), vocab.black_elo_id(elo)]
    board = chess.Board()
    note = "reached ply limit"
    for _ in range(max_plies):
        logits = model(torch.tensor([ids], device=device))[0, -1].float()
        probs = torch.softmax(logits / temperature, dim=-1)
        tok = int(torch.multinomial(probs, 1))
        if tok == vocab.eos_id:
            note = f"model ended the game (<eos>); board says: {board.outcome()}"
            break
        if not vocab.is_move_id(tok):
            note = f"model produced a non-move token {vocab.tokens[tok]}"
            break
        move = chess.Move.from_uci(vocab.tokens[tok])
        if move not in board.legal_moves:
            note = f"illegal move {move.uci()} at ply {board.ply()}"
            break
        board.push(move)
        ids.append(tok)
        if board.is_game_over():
            note = f"game over: {board.result()}"
            break
    model.train()
    return f"{' '.join(m.uci() for m in board.move_stack)}  [{len(board.move_stack)} plies; {note}]"
