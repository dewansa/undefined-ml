# Design decisions

Each entry: the decision, the evidence or prior work behind it, and what would change it.
"RW" refers to [RELATED_WORK.md](RELATED_WORK.md). Measured numbers come from files under
`runs/`; estimates are marked as such.

## Context and constraints (2026-11-28)

- The lecture is at 09:00 PST on the same day the work started (01:30 PST), so the whole
  stage, including the full run and the Elo ladder, had to fit in about 6 hours of wall clock.
  The owner ranked priorities as: **code and teaching material first**, then results.
- Budget: $30 of Runpod in total.
- The Runpod API key **cannot run commands inside pods** (`exec-pod` returns 403) and
  **cannot read billing** (403). Consequences:
  - Every pod runs a job script from this public repo as its start command
    (`scripts/pod_job.sh`) and serves `/workspace/public` read-only over HTTP. Results come
    back by reading that over the Runpod proxy.
  - Spend is tracked as hourly price × uptime, from the pods' own `cost` field and
    timestamps, not from billing data (see RUNS.md).
- The owner pre-approved the full run within limits: healthy smoke test, no blocking
  reviewer findings, projected spend under $30 with margin. The GPU job therefore chains
  smoke test → sweeps → automatic plan → full run → ladder without waiting at a go/no-go gate.

## Tokenization

- **One token per UCI move, with the vocabulary enumerated from geometry**: queen-shaped
  plus knight-shaped from→to pairs, plus promotions. That gives 1,792 + 176 = 1,968 move
  tokens. Adding 3 specials and 34 Elo markers gives a vocabulary of **2,005**.
  - Why: every legal move is in the vocabulary by construction, with no "unknown move"
    token, and the whole thing fits on one slide.
  - Toshniwal et al. used square-level tokens and Karvonen used characters (RW). Move
    tokens make sequences 2–5× shorter, so the same compute covers more games.
  - Tested: every legal move in 200 random games round-trips.
- **Moves are stored on disk relative to the first move token** (0..1967), so the Elo
  bucket scheme can change without reprocessing the data.

## Elo markers

- Format: `<bos> <W:bucket> <B:bucket> moves… <eos>`.
- **100-point buckets from <1000 to ≥2500** (17 per color).
  - Maia-2 used 100-point buckets clamped at <1000 and ≥2000 (RW).
  - Lichess 2026 ratings reach well above 2000 (median ≈ 1,600 in the dev month, and
    higher in 2026, see `runs/data/`), so we extend the top end to 2500.
- **Separate White and Black tokens**, so the token itself says who is who.
- **Markers are masked out of the loss.** They are conditioning information, not something
  to predict. Tested in `test_collate_shifts_and_masks_markers_and_padding`.
- **No rating filter; condition instead.**
  - Transcendence (Zhang et al. 2024, RW): argmax decoding of models trained on low-rated
    data beat the data, and the gain came from diversity. Their 1500-capped model did not
    improve.
  - A rating filter would also shrink the data we can prepare in the time available.
  - The ML reviewer agreed: "keep all ratings with conditioning".
- **At play time both markers get the same token** (default 2000). We also measure
  strength as a function of this token.

## Data

- Source: Lichess standard rated games, **2026-10** for the full run, **2013-01** for local
  development.
- Only the **first 6 GB of the 30 GB monthly dump** was used: a prefix of a `.zst` stream is
  still readable. That is about 10M games after filtering (estimate before processing).
  - Why: preprocessing time. SAN→UCI replay runs at ~950 games/s per core (measured on the
    dev month), and the prep pod has 15 worker cores.
  - Downloads use 5 parallel range requests. The first attempt with 8 parallel requests
    got 3 error replies that a buggy script concatenated into the file. The script now
    uses `curl --fail`, resumes each part to its exact size, and includes a repair step.
    See LESSONS.md.
- Filters, measured on 2013-01 (`runs/dev-cpu/data_stats_2013-01.json`):

  | Filter | Rule | Why |
  |---|---|---|
  | Bullet | drop if base + 40 × increment < 180 s (Lichess's own definition) | time-pressure noise, as in Maia |
  | Termination | keep `Normal` and `Time forfeit`; drop `Abandoned`, `Rules infraction`, `Unterminated` | |
  | Short games | drop if < 10 plies | |
  | Rating | none | see above |

- **Maximum length 252 plies** (3 prefix tokens + 252 moves + `<eos>` = 256). On the dev
  month the 99.9th percentile is 216 plies. Longer games are truncated and get no `<eos>`.
- **Train/val split by game**: crc32 of the game URL, 0.5% goes to validation.
  Deterministic, and positions from one game never cross. The reviewer confirmed there is
  no leakage.
- **Storage**: `moves.bin` (uint16, all games back to back) plus `games.npy` (offset, length,
  ratings, duration, split), memory-mapped at training time and copied to `/dev/shm` on the
  GPU pod (reviewer finding: avoid random small reads from the network volume).

## Batching

- **Length bucketing with a token budget.** Shuffle, take pools of 20,000 games, sort each
  pool by length, fill each batch up to a fixed number of tokens (rows × padded length),
  then shuffle the batches.
  - The first version used a fixed number of games per batch (1,536). **Both reviewers
    found** that the last batch of each sorted pool would then be 1536 × 256 tokens, about
    100–190 GB of activations: a certain out-of-memory crash on an 80 GB H100, once every
    50 steps. The fixed token budget keeps memory and work per step constant.
- Measured padding: about 15% with bucketing on the dev month; 24% on the 2026-10 data in the
  GPU smoke test, where the 96K budget makes batches of short games very wide. Random
  batches waste about 60% (deck simulation on real game lengths). Most of the remaining padding comes from rounding lengths up to a multiple of 16,
  which keeps the number of distinct shapes small for `torch.compile`.
- Right padding plus causal attention means no attention mask is needed: real tokens never
  attend to later padding, and padded targets are ignored.

## Model

- **Decoder-only transformer with pre-norm RMSNorm, SwiGLU (hidden 8/3·C, rounded to 64),
  RoPE (base 10,000, interleaved pairs), causal SDPA, no biases, no dropout and tied
  embeddings.** This is the LLaMA recipe (RW). The README has the GPT-2 comparison.
- **Tied embeddings: kept.** They save 1M parameters, and the reviewers raised no
  objection. Not ablated, for lack of time.
- **Full model 16 layers × 512 wide, 8 heads (head dim 64), about 52M parameters.**
  - This is the same shape as Karvonen's and Zhang's chess models (RW), and deep-and-thin
    is the MobileLLM finding.
  - The ML reviewer judged 51–52M right for this budget: the run is limited by data, not
    compute, so a smaller model would only repeat more epochs. Karvonen found 16 layers
    clearly stronger than 8.
- **Small model for sweeps: 8 × 256** (about 6.6M parameters). **Dev model: 4 × 128**
  (1.1M parameters).
- QK-norm and z-loss (Wortsman et al., RW) were not added. They are levers if the run is
  unstable; none was needed (see RUNS.md).

## Training hyperparameters

- **AdamW, β = (0.9, 0.95), weight decay 0.1, grad clip 1.0, bf16 autocast**: the recipe
  both closest papers used (RW).
- **No weight decay on the tied embedding or the norm gains.** The ML reviewer pointed out
  that decaying the embedding shrinks rare moves such as promotions.
- **Batch 96K tokens per step including padding; measured 77.8K real tokens per step**
  in the smoke test (23.35M tokens in 300 steps).
  - Prior work used 100–125K tokens per step. We chose slightly less to leave memory
    headroom without activation checkpointing.
- **LR schedule**: linear warmup (min(1000, 5% of steps)), cosine decay to 10%.
- **Learning rate chosen by two sweeps**, with the rule fixed before seeing results
  (`scripts/plan_full_run.py`):
  - The small model is swept over {5e-4, 1e-3, 2e-3, 4e-3, 8e-3} for 1,000 steps.
  - The full model is swept over {3e-4, 6e-4, 1.2e-3} for 500 steps.
  - Pick the full-model LR with the lowest validation loss; ties within 0.01 go to the
    smaller LR.
  - Short sweeps favour high LRs (ML reviewer), so if the winner is the top of the grid
    we take the geometric mean of the top two values, and we never exceed 1e-3.
- **Length of the full run**: as many steps as fit into 120 minutes.
  - Seconds per step come from steady-state throughput in the smoke test, after
    compilation, plus a 6-minute allowance for compilation, evaluation and checkpoints.
  - The first planner measured elapsed time over 500 steps including compile and took the
    worst sweep. The ML reviewer estimated this would have used only about 55% of the
    budget.
- **Token budget vs Chinchilla**: about 20 tokens per parameter would be about 1B tokens.
  The run sees several billion (see RUNS.md), more than Chinchilla-optimal. That is the
  right side to err on: we care about the strength of a small model at inference time,
  not about training-compute efficiency.
- **Multiple epochs.** 10M games is roughly 0.8B tokens, so the run makes several passes.
  Up to about 4 epochs behaves almost like fresh data (Muennighoff et al. 2023, via the
  reviewer). We watch the train/val gap; snapshots at 25/50/75% let us fall back.

### What the sweeps showed (measured)

- **Small model (8×256):** a clean U-shape in validation loss over learning rate: 3.05 at
  5e-4, 2.72 at 1e-3, **2.55 at 2e-3**, 2.56 at 4e-3, 3.18 at 8e-3.
- **Full model (16×512):** still improving at the top of its grid: 3.05, 2.71, **2.60** at
  3e-4, 6e-4, 1.2e-3.
- **Cross-check:** the common width-scaling rule (LR ∝ 1/width) maps the small optimum to
  2e-3 × 256/512 = 1e-3. That agrees with the rule's pick of 8.5e-4.
- **Choice:** 8.5e-4 sits just below the short-sweep optimum, as intended for a run 80×
  longer.

## Evaluation

- Held-out metrics on a **fixed random sample** of validation games (1,000 in the full run;
  the first version took the first N games in file order, which the reviewer flagged):
  - validation loss;
  - top-1 agreement with the human move, overall and from ply 10 on (Maia skips the first
    10 plies);
  - legal rate of the unmasked top token, by ply bucket.
- **Elo ladder**:
  - Opponent: Stockfish 17.1 official release, `UCI_LimitStrength=true`, `UCI_Elo` ∈
    {1320, 1500, 1700, 1900}, 0.1 s per move, 1 thread, 16 MB hash, `ucinewgame` before
    every game.
  - 100 games per level, colors alternating, conditioning token 2000.
  - Opening variety: a fixed book of distinct 4-ply openings, sampled once from the
    model at T = 1 with a fixed seed. Each opening is played once with each color, and the
    same book is used for every level and Elo token (paired comparison). After the book,
    the model always plays argmax over legal moves.
  - A game still running at 250 plies is a draw.
  - Rating: Elo from the score at each level, plus a maximum-likelihood fit to all games
    with a Fisher-information 95% interval.
  - Prior setups we compare against (RW): Karvonen used Stockfish level 0 at 0.1 s per move
    over 1,000 games; Zhang used Stockfish levels 1/3/5 at 100 ms, rated with Glicko-2.
  - **Caveat (ML reviewer):** UCI_Elo is calibrated at a longer time control. At 0.1 s per
    move Stockfish may play weaker than its label, which would flatter our model. Stockfish
    ladder ratings are not Lichess or FIDE ratings.
- **Strength vs conditioning token**: 60 games against UCI_Elo 1500 for each of the
  tokens 1200, 1600, 2000, 2400 and 2600.

## Reviewer findings and what we did

| # | Reviewer | Severity | Finding | Decision |
|---|---|---|---|---|
| 1 | code + ML | critical/high | Fixed games-per-batch → 1536 × 256 batches would run out of memory | **Fixed**: token-budget batching (96K), test asserts the budget is never exceeded |
| 2 | ML | high | Planner would use only ~55% of the time budget | **Fixed**: steady-state throughput from the smoke test + fixed overhead |
| 3 | ML | high | No rollback or crash recovery | **Fixed**: snapshots at 25/50/75%, 3 automatic retries from the last checkpoint, failure flag file |
| 4 | code | major | A restarted pod would redo all stages and forget the plan | **Fixed**: stage marker files; plan saved to `runs/full/args.txt` and reused; warning if a resume uses a different schedule |
| 5 | ML | medium | Short sweeps favour the highest LR | **Fixed**: rule takes the geometric mean when the top LR wins, capped at 1e-3 |
| 6 | ML | medium | Random reads from the network volume could starve the data loader | **Fixed**: data copied to `/dev/shm` |
| 7 | ML | medium | The ladder recomputes the whole game on CPU each move: slow | **Fixed**: model on the GPU in ladder workers; Stockfish on the CPUs |
| 8 | code | major | memmap would be pickled into each worker under spawn/forkserver | **Fixed**: DataLoader uses the `fork` context |
| 9 | code | major | `PGN` unset would stop pod_job.sh under `set -u` | Accepted risk: PGN is always set for the prep job |
| 10 | code | major | `nproc` can report host cores, giving too many ladder workers | **Fixed**: explicit `WORKERS` (12 on a 16-vCPU pod) |
| 11 | code | minor | Stockfish hash carried over between games | **Fixed**: per-game `game=` id sends `ucinewgame` |
| 12 | code | minor | No partial ladder results on a crash | **Fixed**: results rewritten every 20 games |
| 13 | ML | low | Weight decay on tied embedding | **Fixed** |
| 14 | ML | low | Eval sample was the first N games in file order | **Fixed**: fixed random sample; added top-1 from ply 10 |
| 15 | code | minor | The play prefix drops `<bos>` and the Elo tokens after 256 tokens | Accepted: the ladder stops at 250 plies; noted for live games |
| 16 | code | minor | Duplicate log lines after resume | Accepted: plotting keeps the last value per step |
| 17 | code | minor | LR is chosen on the same validation set that is reported | Accepted and disclosed; the Elo ladder is the independent measure |
| 18 | code | minor | Counter race in prepare_data (feeder thread) | Accepted: affects only funnel counts by a few games |
| 19 | ML | medium | 5–14 epochs over 10M games | Partly addressed: watch train/val gap; more data is the first lever for Stage 2 |
| 20 | code | — | Readability: magic offsets `pos = ply + 2` | **Fixed**: written as `NUM_PREFIX - 1 + ply`, with a comment |
| 21 | ML (30% check) | medium | Run will finish in ~86 of 120 min: real throughput ≈ 690K tok/s vs 456K planned. The smoke test had 24% padding and compile dips, the full data 15% | **Left as is**: changing max_steps mid-run would distort the cosine schedule, and finishing early helps the deadline. Planner lesson recorded |
| 22 | ML (30% check) | low | Top-1 gains flattening (+0.6, +0.3, +0.1 pp per 1K steps) while LR is still 85% of peak | Expected; the cosine decay should add 1–2 pp. No action |
| 23 | ML (30% check) | none | No overfitting: val − train ≈ 0 (e.g. 11K: 1.646 vs 1.654); nothing at the epoch boundary (~8.7K) | Let it finish. Roll-back thresholds adopted: val − train > +0.03 twice, or val rising twice while LR > 3e-4 |
| 24 | ML (30% check) | risk | Model emits `<eos>` mid-game ("resigns") | Already handled: play and ladder mask the output to legal moves only, which excludes `<eos>` |
| 25 | slides (beginner audience) | high | Attention never explained, but used throughout; jargon before definitions | **Fixed**: new slides "Words we'll use", "Attention, intuitively" (real attention weights from the checkpoint), "One block = look around, then think"; causal-mask slide moved right after attention |
| 26 | slides | high | Self-play slide showed ✗ on every game, even when the model ended the game itself | **Fixed**: ✗ only for illegal moves; endings explained in plain words |
| 27 | slides | high | Stated LR rule did not match the pick (8.5e-4 is not a swept value) | **Fixed**: caption states the geometric-mean back-off rule |
| 28 | slides | medium | Batch numbers inconsistent (1,536 games / 110K / 96K / 78K) and 51M vs 52M params | **Fixed**: 96K token slots ≈ 78K real moves; 52M everywhere |
| 29 | slides | medium | Recipe, RoPE, SwiGLU, modern-block slides too dense / math-heavy | **Fixed**: plain-language rewrites, formulas demoted to small print; modern block is now a short reference table |
| 30 | slides | medium | No Elo explanation before the ladder | **Fixed**: interactive "Elo in one slide" (gap → expected score, games → uncertainty) |
| 31 | slides | low | Closing claim "learned the board" overclaims without probing | **Fixed**: "strongly suggests it tracks the board"; probing listed as the test |
| 32 | slides | low | Flow: demo after lessons; part numbering inconsistent | **Fixed**: reordered (demo after results), parts renumbered 1–10 |
| 33 | owner request | — | Links to online materials | **Done**: 56 links in `docs/lecture/links.json`, each fetched and checked by a subagent; shown under each slide and on a reading-list slide |
| 34 | ML (67% check) | none | No rollback threshold hit: val − train (1000-step window) −0.004 in epoch 1, +0.007 in epoch 2, +0.005 at 27K; projected about +0.02 at the end | Let it finish; snapshot 30050 kept as fallback |
| 35 | ML (67% check) | medium | Elo-token sweep underpowered and unpaired (seed depended on the token) | **Fixed** (after the final code review pointed out that seeding alone only pairs the first move): a fixed book of distinct 4-ply openings sampled once from the model; each opening played twice with colors swapped; the same book at every level and token. 80 games per token |
| 36 | ML (67% check) | low | The 2600 token falls in the sparse ≥2500 bucket | **Fixed**: tokens 1200/1500/1800/2100/2400 |
| 37 | ML (67% check) | low | Separate repetition draws from ply-limit draws | **Fixed**: per-level termination counts in the ladder results; unit test added |
| 38 | code (final) | medium | Same-square or second-piece clicks broke the web board (InvalidMoveError, no response) | **Fixed** and tested in a browser: deselect, reselect, then move |
| 39 | code (final) | medium | `PGN` unset would stop the prep job; README didn't list pod settings | **Fixed**: default `PGN`, `JOB` required; README "pod settings" block |
| 40 | code (final) | low | Empty-batch guard, dead condition in the rating fit, comments contradicting code (m0/m1 numbering, 51M, "moves" vs plies, "model thinking" status) | **Fixed** |
| 41 | code (final) | low | Readability: minified web page in play.py; `eval` quoting in gpu_smoke.sh | Accepted for Stage 1, noted for clean-up |
| 42 | self-check (end of run) | low | Val − train reached +0.033 in the final 1K steps; val loss nearly plateaued | Final weights still have the lowest val loss (1.4991), so they are used. Recorded as the main reason to add data in Stage 2 |
