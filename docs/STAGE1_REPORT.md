# Stage 1 report: a chess GPT from move strings

**Result: Stage 1 succeeded.** A 52M-parameter transformer trained only on human Lichess
games, written as move strings, scored **55% (50 wins, 10 draws, 40 losses) against
Stockfish 17.1 at `UCI_Elo=1500` over 100 games**. It always plays its most likely legal
move: no search and no engine labels.

All numbers below come from files under `runs/`. Costs are estimates (price × uptime;
see [RUNS.md](RUNS.md)).

## What was built

| Part | What it does | Where |
|---|---|---|
| Tokenizer | one token per UCI move; 1,968 moves enumerated from queen and knight geometry plus promotions; 34 Elo-marker tokens | `src/chessgpt/vocab.py` |
| Data pipeline | streams a Lichess `.pgn.zst`; filters bullet, abandoned and short games; replays SAN → UCI in parallel; writes a memory-mapped array; splits train/val by game | `pgn.py`, `prepare_data.py` |
| Batching | length-bucketed batches with a fixed token budget; Elo markers and padding are masked out of the loss | `data.py` |
| Model | decoder-only transformer: pre-norm RMSNorm, SwiGLU, RoPE, causal SDPA, no biases, no dropout, tied embeddings; 16 × 512, 52.4M parameters | `model.py` |
| Training | AdamW, warmup + cosine, bf16, torch.compile; complete checkpoints with automatic resume; TensorBoard; `status.json` | `train.py` |
| Evaluation | validation loss, top-1 vs the human move, legal rate of the unmasked top move by ply bucket, self-play samples | `evaluate.py` |
| Play | legal-move masking + argmax; terminal and web board | `play.py` |
| Elo ladder | Stockfish matches with a paired opening book; per-level Elo with CIs; maximum-likelihood rating | `ladder.py` |
| Pod jobs | run without shell access: smoke test → sweeps → automatic plan → full run → ladder, restartable stage by stage | `scripts/pod_job.sh`, `scripts/jobs/` |
| Lecture deck | 36 interactive slides with real data from these runs | `docs/lecture/chessgpt_lecture.html` |

There are 22 unit tests (tokenizer round trip, PGN conversion, masks, batching, causal
mask, RoPE, legal masking, overfitting 4 games, config overrides, ladder math). ruff,
pyright and pytest run before commits.

## Results

### Training (full run)

| | Value |
|---|---|
| Data | 10.0M games from the first 6 GB of Lichess 2026-10 (16.1M read; 36% dropped as bullet), 681M moves |
| Model | 16 layers × 512 wide, 8 heads, 52.4M parameters |
| Schedule | 40,067 steps, LR 8.49e-4 (picked by the sweep rule), 96K-token batches, 3.08B tokens ≈ 4.5 epochs |
| Time | 79.8 min on one H100 SXM, 678–708K real tokens/s, 38 GB memory |
| Final validation loss | **1.499** nats (guessing: ln 2005 = 7.6) |
| Top-1 = human move | **52.1%** (52.4% from ply 10 on; Maia reports 51–53% with one model per rating band) |
| Legal rate of the unmasked top move | **99.7%** (100% in plies 0–9, 99.5% in plies 80–119, 99.8% at 120+) |
| Overfitting | none through 67% of the run (val − train ≈ 0 to +0.015; ML reviews at 30% and 67%). In the last 1K steps (4th–5th pass over the data) train loss averaged 1.466 vs val 1.499: a gap of +0.033, the first sign of overfitting, and val loss had nearly plateaued (1.502 → 1.499 over the last 3K steps) |

![loss](figures/full_loss.png)
![accuracy](figures/full_accuracy.png)
![legal rate by ply](figures/full_legal_by_ply.png)

### Learning-rate sweeps

![lr sweep](figures/lr_sweep.png)

- **Small model (8 × 256, 1,000 steps):** a clean U-shape over learning rate, with the
  optimum at 2e-3 (validation loss 2.545). 8e-3 is clearly too high (3.183).
- **Full model (16 × 512, 500 steps):** still improving at the top of the grid, 1.2e-3
  (2.598).
- **Choice:** the rule fixed in advance backs off to the geometric mean of the top two,
  **8.5e-4**. This matches the width-scaling estimate, 2e-3 × 256/512 = 1e-3.

### Playing strength (Elo ladder)

**Method:**
- **Opponent:** Stockfish 17.1, official binary, with `UCI_LimitStrength`, 0.1 s per
  move, 1 thread and a 16 MB hash.
- **Model:** Elo token 2000, always plays its most likely legal move.
- **Openings:** 50 distinct 4-ply openings, sampled once from the model. Each is played
  with both colors, and the same book is used at every level.
- **Draws:** a game still running at 250 plies is a draw.

| Stockfish UCI_Elo | Games | W–D–L | Score | Elo implied (95% CI) |
|---|---|---|---|---|
| 1320 | 100 | 72–9–19 | 76.5% | 1525 (1452–1619) |
| **1500** | **100** | **50–10–40** | **55.0%** | **1535 (1467–1606)** |
| 1700 | 100 | 34–23–43 | 45.5% | 1669 (1598–1737) |
| 1900 | 100 | 23–16–61 | 31.0% | 1761 (1679–1830) |

- **One rating for all 400 games** (maximum likelihood, Fisher-information CI):
  **1623 (95% CI 1583–1663)** on Stockfish's UCI_Elo scale.
- **Caveat 1, the rating rises with the opponent's level.** The implied rating is about
  1530 against the two weakest levels and about 1760 against 1900. So one number fits
  imperfectly, and we treat the direct test (55% against 1500) as the headline.
- **Caveat 2, the scale.** UCI_Elo is calibrated at longer time controls, not at 0.1 s per
  move. Stockfish-ladder, Lichess and FIDE ratings are not comparable.

**How games ended:** mostly checkmate (77–91% per level). Threefold repetition rises
from 5% (vs 1320) to 22% (vs 1700). There were a few stalemates, and no game reached the
250-ply limit.

![elo ladder](figures/elo_ladder.png)

### Strength against the Elo token

80 games per token against UCI_Elo 1500, with the same 40 openings × both colors for every
token:

| Elo token | 1200 | 1500 | 1800 | 2100 | 2400 |
|---|---|---|---|---|---|
| Score | 48.8% | 57.5% | 55.6% | 57.5% | 62.5% |

- From the lowest token to the highest the score rises by 14 percentage points, which is
  consistent with "ask for a stronger player, get one".
- Each point is only accurate to about ±11 percentage points, so the trend is suggestive,
  not established.

![strength vs token](figures/strength_vs_conditioned_elo.png)

### Things the model learned that nobody programmed

- **Rules.** 99.7% of its unmasked top moves are legal, including deep into endgames.
- **Opening theory.** Argmax self-play follows the Sveshnikov Sicilian main line for about
  10 moves.
- **Resigning.** Unmasked self-play games end with `<eos>` in positions that are not
  checkmate, as human games do.
- **An attention head that tracks pieces.** Layer 10, head 8 puts on average 50% of its
  attention on the move that last landed on the square the next move starts from
  (measured on one demo game).

## Total cost

**≈ $11.24 of the $30 budget** (estimate from price × uptime; billing data was not
readable with this API key):

| Item | $ |
|---|---|
| CPU pod (download, preprocessing) | 0.55 |
| H100 waiting for data | 2.27 |
| H100 smoke test and sweeps | 1.54 |
| H100 full run | 5.88 |
| H100 ladders | 0.66 |
| Network volume (10.8 h) | ≈ 0.11 |
| CPU pod serving the checkpoint download (3.8 h) | 0.23 |

All Runpod resources, including the network volume with the data and fp32 checkpoints, were
deleted afterwards; the fp16 weights live on as the `stage1-model` GitHub release asset.

## Lessons learned (details in [LESSONS.md](LESSONS.md))

1. **Cheap tests first.** A 1M-parameter CPU run already showed the whole story: openings
   are learned first, endgames last.
2. **Plan memory for the largest batch, not the average one.** Two independent reviewers
   caught an out-of-memory design before the GPU ran.
3. **Verify downloads.** HTTP error pages were nearly saved as data.
4. **Measure throughput on the real data.** The plan underestimated it by a third.
5. **Make everything restartable.** Pods were restarted six times without losing work.
6. **Report direct tests and per-level scores, not just one fitted rating.**

## Recommended next steps toward Stage 2

1. **Use the leftover budget for more data first.** The run used a fifth of one month and
   repeated it 4.5 times. By the end the train/val gap had opened to +0.03 and validation
   loss had nearly stopped improving. Data, not compute, is now the limit, and Lichess has
   ~90M games a month.
2. **Run a bigger ladder** (200+ games per level) and a longer Stockfish time control,
   closer to its calibration. That would shrink the CIs and explain why the implied rating
   rises with the opponent's level.
3. **Probe the hidden states** for the board (Karvonen 2024) to test the "it tracks the
   board" claim directly.
4. **With the owner's approval (out of Stage 1 scope):** engine-labeled targets, a value
   head, or a shallow search on top of the policy.
