# Stage 1: Train a small chess GPT from scratch (target ~1500 Elo)

## Context

I'm preparing a university lecture on training a small LLM from scratch. The demo trains a GPT on Lichess games written as UCI move sequences, then plays it against Stockfish. The model never sees a board. It only reads move strings like `e2e4 e7e5 g1f3`, so any chess ability it has, it had to work out from the moves alone.

**Stage 1 goal:** a model trained only on human moves, played by masking to legal moves and taking the single most likely move, reaching about **1500 Elo** on a Stockfish strength ladder. Engine-labeled targets, value heads, search and "thinking" tokens are **out of scope**. Don't add them unless I approve.

**Guiding principle: start simple and keep it educational.** Every component should be something I can explain on a slide. Start with the plainest version of each part: a vanilla GPT, a simple tokenizer, a simple data pipeline. Add complexity only when measurements show it's needed, and write down why. Readable beats clever. Code comments and docstrings should be written for students.

## Baseline design (start here)

**Tokenization**
- One token per move in UCI notation (`g1f3`, `e7e8q`, castling as king moves such as `e1g1`).
- Build the vocabulary programmatically: every from-to pair reachable by a queen or knight move, plus promotions. That's about 1,968 moves.
- Add the special tokens `<pad>`, `<bos>` and `<eos>`.
- Write a test that every move in a sample of real games maps to a token and back.
- A training example is `<bos> m1 m2 ... mN <eos>`, one game per example, truncated to a maximum of 256 tokens.

**Model:** a vanilla GPT-2 / nanoGPT-style decoder in one readable `model.py` (about 200 lines):
- Learned absolute position embeddings
- Pre-LayerNorm
- GELU MLP with 4× expansion
- Causal multi-head attention through `torch.nn.functional.scaled_dot_product_attention`
- Input and output embeddings tied
- No dropout

**Model sizes:**

| Config | Layers × width × heads | Parameters | Where it runs |
|---|---|---|---|
| `tiny` | 4 × 128 × 4 | small | CPU, for development and tests |
| `small` | 8 × 256 × 4 | about 6M | GPU smoke test |
| `full` | 16 × 512 × 8 | about 50M | Full run. Deep and narrow is deliberate: the model has to reconstruct the board from the move history, which needs depth |

**Data**
- Source: the Lichess open database (CC0), standard rated monthly dumps, `lichess_db_standard_rated_YYYY-MM.pgn.zst`.
- Use one recent month for the full run.
- For local development, use a small early month such as 2013-01, which has about 120k games.
- Keep a game only if:
  - both players are rated 1800 or higher
  - the base time is 180 seconds or more (no bullet)
  - Termination is not "Abandoned" or "Rules infraction"
  - it has at least 10 plies
- Convert SAN to UCI with `python-chess`, in parallel across processes.
- Store the tokenized games as a flat `uint16` memory-mapped array plus an offsets array.
- Hold out a validation split by game, not by position.
- Record how many games were kept at each filtering step.

**Batching:** sort games into length buckets and pad each batch only to its longest game. Mask padding out of the loss. This is simple to explain ("we group games of similar length") and avoids most padding waste.

**Training**
- Cross-entropy on next-move prediction.
- AdamW: betas (0.9, 0.95), weight decay 0.1, peak learning rate about 6e-4 to 1e-3, linear warmup, cosine decay to 10%.
- Gradient clipping at 1.0, bf16 autocast, `torch.compile`.
- About 0.5M tokens per batch, using gradient accumulation if needed.
- One pass over the data.
- Settings in dataclasses loaded from TOML files under `configs/`.

**Playing:** at each move, take the model's logits, mask them to the legal moves from `python-chess`, and play the single most likely move. Allow optional low-temperature sampling, used only for opening variety in evaluation.

## Evaluation

**During training**, on a fixed set of held-out positions:
- Validation loss
- Top-1 accuracy against the move the human actually played
- **Legal rate of the top move without masking**, overall and by game phase (plies 1–20, 21–40, 41–80, 81 and later)
- A few self-play sample games written to TensorBoard as text

**Elo ladder**
- Opponent: an official Stockfish release binary, pinned, with its version recorded, using `UCI_LimitStrength` and `UCI_Elo` at levels such as 1320, 1500, 1700 and 1900.
- Use a fixed move time per move and record it.
- At least 100 games per level, half as white and half as black.
- Get opening variety from a fixed set of varied starting positions, or by sampling the first 2–4 plies at low temperature. Without it, the deterministic top-move player replays the same game over and over.
- Score a game as a draw at 300 plies.
- Report the score, the estimated Elo with a confidence interval, and how the estimate was computed.
- Note in the write-up that Stockfish-ladder, Lichess and FIDE ratings aren't directly comparable.

**Stage 1 succeeds** when the model scores 50% or more against `UCI_Elo=1500` over 100+ games, or the estimated Elo is at least 1500 with its confidence interval reported.

## If the baseline falls short

Try improvements one at a time, simplest first, and measure each against the baseline:
1. Better data: a higher rating cutoff, longer time controls, or more games.
2. Train longer, or use a bigger model.
3. Elo conditioning tokens: `<bos> <W-elo-bucket> <B-elo-bucket>`, set to high ratings at play time.
4. Modern blocks: RMSNorm, SwiGLU, RoPE.

Record each change and its effect in the lessons-learned file.

## Engineering requirements

- Use **uv** for everything: `pyproject.toml`, `uv.lock`, `uv run ...`. Python 3.12+.
  - Configure the PyTorch CUDA wheel index in `pyproject.toml` so the same project installs on the Runpod pod.
  - Dependencies: `torch`, `numpy`, `chess`, `zstandard`, `tensorboard`, `matplotlib`, `tqdm`.
  - Dev dependencies: `ruff`, `pyright` (or `mypy`), `pytest`.
- Write modern, idiomatic Python: type hints everywhere, dataclasses, `pathlib`, small functions, no global state, `src/` layout (for example `src/chessgpt/`).
- Before **every** commit, these must pass: `uv run ruff check`, `uv run ruff format --check`, the type checker and `uv run pytest`. Enable a sensible ruff rule set (at least `E, F, I, UP, B, SIM, RUF`).
- Tests to cover:
  - tokenizer round trip and vocabulary size
  - PGN-to-UCI conversion on known games
  - dataset batching and padding masks
  - model output shapes and the causal mask (changing a future token must not change earlier logits)
  - legal masking
  - an overfit test: a tiny model memorizes a handful of games
- **Commit in small, logical steps** with clear messages, and push to the working branch you were given. Never commit data, checkpoints or secrets; `.gitignore` them.
- Write a `README.md` that explains the pipeline end to end and how to reproduce each step, in language suited to a lecture.

## Independent reviews with fresh-context subagents

To stay safe, periodically launch **fresh-context subagents** (they don't share your conversation) to critique the work. Give each one a self-contained brief:
- the goal
- the files and logs to read
- specific questions
- a request for findings ranked by severity

Reviewers report only. They don't edit code. You decide what to act on, and you record each finding and your decision (accepted or rejected, and why) in `docs/DECISIONS.md`.

**Code reviews:**
- after scaffolding, the tokenizer and the data pipeline
- after the model and training loop
- before the full run
- at the end

Ask about bugs, data leakage, off-by-one errors in targets and masks, and whether students can follow the code.

**ML reviews:**
- after reviewing the design and before writing the training code
- after the smoke runs (curves, throughput, the cost estimate)
- at regular points during the full run (about every 25% of training)
- on the final results

Give reviewers the exported scalars and charts. Ask whether training looks healthy, whether the hyperparameters are sensible, what risks they see, and what to change.

## Scale up gradually: test small before the full run

1. **Local CPU (this container):** unit tests, overfitting a single batch, and the `tiny` config for a few hundred steps on the 2013-01 sample. The loss must fall clearly and the legal rate must rise.
2. **GPU smoke test on Runpod:** the `small` config, then a short run of the `full` config, on the **same GPU type as the full run**, for about 10–20 minutes. Check:
   - the whole pipeline works on the pod
   - throughput in tokens per second
   - GPU memory and utilization
   - checkpoint save and **resume**
   - TensorBoard logging
   - the evaluation hooks
   - getting artifacts back into the repo

   Extrapolate the full run's time and cost from the measured throughput.
3. **Go/no-go:** show me the smoke-test evidence, the full-run plan (config, data size, expected time and cost) and the reviewers' verdict. **Wait for my explicit go-ahead** before starting the full run.
4. **Full run.**

## Runpod

- My Runpod account is connected through the Runpod MCP tools. Load the Runpod skills or guides (start with `runpod-mcp`) before the first Runpod call and follow them.
- Check the account balance before creating anything billable. State the hourly price before creating any pod.
- Use on-demand GPUs for the full run, not interruptible ones.
- Download and preprocess the Lichess data **on Runpod**, not here. Use a CPU pod if that's cheaper. Keep the data and checkpoints on a **network volume** so they survive pod restarts. Make sure the pod's datacenter has the GPU type you need.
- Work out early, during the smoke test, how code reaches the pod and how artifacts come back. The MCP tools may not do file transfer. Small text artifacts (scalar exports as CSV or JSON, logs, metrics) can be read back through command output and committed. Regenerate the charts locally from those exports. If you're blocked, ask me, for example to run `runpodctl`.
- **Never leave a GPU pod idle.** Stop or delete pods you created as soon as they aren't needed, and keep a running tally of spend in `docs/RUNS.md`.

## Monitoring the full run

- Make training resumable, and checkpoint to the network volume every N minutes and at the end. Make the checkpointed state complete: model, optimizer, scheduler, data position and random seeds.
- Log to TensorBoard:
  - training and validation loss
  - learning rate
  - gradient norm
  - tokens per second
  - GPU memory
  - top-1 accuracy
  - legal rate by game phase
  - sample games
- Also write a small status file (step, losses, throughput, ETA) that's cheap to read at a check-in.
- Check in at sensible intervals. Use scheduled wake-ups or check-ins if you have them; don't busy-wait. At each check-in, compare against expectations and act on problems: divergence, loss spikes, NaN values, throughput drops, a stalled legal rate. Stopping a broken run early is cheaper than finishing it.
- After the run, run the Elo ladder. Then **stop or delete the GPU resources**.

## Deliverables to keep in the repo

- `docs/RUNS.md`: one entry per run with the git SHA, config, data size, GPU, duration, cost, final metrics and a link to its charts.
- `docs/LESSONS.md`: lessons learned, including what broke, what surprised you, and what you'd tell students. Keep it updated throughout, not just at the end.
- `docs/DECISIONS.md`: design decisions and reviewer findings, with what you did about each.
- `docs/figures/`: the important charts, regenerated from the exported scalars:
  - loss curves
  - legal rate against ply, at several checkpoints
  - top-1 accuracy
  - throughput
  - the Elo ladder results
- `runs/<run-name>/`: the exported scalars (CSV or JSON), the training log text, and the eval results JSON. Small files only. The full TensorBoard event files and checkpoints stay on the network volume; record their paths.
- A short `docs/STAGE1_REPORT.md` at the end:
  - what was built
  - the results, with charts
  - Elo and how it was measured
  - total cost
  - lessons learned
  - recommended next steps toward Stage 2

## Working style

- Make a short plan first, with milestones that map to commits, and keep it updated as you go.
- Report estimates as estimates. Report measurements together with how they were measured. Never claim a result without the log or eval output that shows it.
- If something is ambiguous, or a decision would noticeably increase cost or complexity, ask me.
