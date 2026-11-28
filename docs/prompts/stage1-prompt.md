# Stage 1: Train a small chess GPT from scratch (target ~1500 Elo)

## Context

I'm preparing a university lecture on training a small LLM from scratch. The demo trains a GPT on Lichess games written as UCI move sequences, then plays it against Stockfish. The model never sees a board. It only reads move strings like `e2e4 e7e5 g1f3`, so any chess ability it has, it had to work out from the moves alone.

**Stage 1 goal:** a model trained only on human moves, played by masking to legal moves and taking the single most likely move, reaching about **1500 Elo** on a Stockfish strength ladder.

**Out of scope unless I approve:** engine-labeled training targets, value heads, search at play time, and "thinking" tokens.

**Guiding principle: start simple and keep it educational.** Every component should be something I can explain on a slide. Readable beats clever. Code comments and docstrings should be written for students. Add complexity only when measurements show it's needed, and record why.

**Be evidence-driven, not prescriptive.** This prompt deliberately doesn't fix hyperparameters. Choose them from the prior work below, small-scale experiments and your own measurements. Record every choice and its justification in `docs/DECISIONS.md`.

## Prior work to read first

These titles and details are from memory, so **verify each reference** (abstract, venue, code link) before relying on it, and correct anything that's wrong.

As your first milestone, have a fresh-context subagent read these and write `docs/RELATED_WORK.md`. It should cover:
- what each paper did
- the model sizes, data, tokenization and training setups they reported
- the hyperparameters they used, where stated
- their results
- what's directly useful for us

Use it as your starting point for design choices.

**Chess language models trained on move sequences** (closest to this project):
- Toshniwal et al., 2022, *Chess as a Testbed for Language Model State Tracking* (AAAI). Trains GPT-2-style models on **UCI move sequences** and probes how well they track the board. Very close to our setup.
- Karvonen, 2024, *Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models*. nanoGPT-style models (8 and 16 layers, 512 wide) trained on Lichess PGN strings, about 1500 Elo against Stockfish, with linear probes for board state and player skill. Code and data are on GitHub (adamkarvonen: `chess_llm_interpretability`, `nanogpt` chess fork, `chess_gpt_eval`). The best single reference for training details and the Stockfish evaluation setup.
- Zhang et al., 2024, *Transcendence: Generative Models Can Outperform the Experts That Train Them* (NeurIPS). Chess transformers trained on low-rated games beat the strongest players in their own data when they play the most likely move or sample with low temperature. Relevant to how we decode at play time.

**Modeling human play and rating conditioning:**
- McIlroy-Young et al., 2020, *Aligning Superhuman AI with Human Behavior: Chess as a Model System* (KDD), the Maia models. They predict human moves within rating bands.
- Tang et al., 2024, *Maia-2: A Unified Model for Human-AI Alignment in Chess* (NeurIPS). Conditions a single model on player skill. Relevant to our Elo marker design.

**World models in sequence models** (background for the lecture story):
- Li et al., 2023, *Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task* (ICLR), Othello-GPT.
- Nanda, Lee & Wattenberg, 2023, *Emergent Linear Representations in World Models of Self-Supervised Sequence Models*.

**Stronger chess transformers** (context for later stages, not Stage 1):
- Ruoss et al., 2024, *Amortized Planning with Large-Scale Transformers: A Case Study on Chess* (NeurIPS; the preprint was titled *Grandmaster-Level Chess Without Search*). Code: `google-deepmind/searchless_chess`.
- Schultz et al., 2024, *Mastering Board Games by External and Internal Planning with Language Models*.

**Architecture and training:**
- Karpathy, nanoGPT and nanochat. Readable reference implementations.
- Touvron et al., 2023, *LLaMA*. The "modern block" recipe: pre-norm RMSNorm, SwiGLU and RoPE.
- Zhang & Sennrich, 2019, *Root Mean Square Layer Normalization*.
- Shazeer, 2020, *GLU Variants Improve Transformer*.
- Su et al., 2021, *RoFormer* (RoPE).
- Liu et al., 2024, *MobileLLM*. At small scale, deep-and-thin models beat wide-and-shallow ones for the same parameter count.
- Wortsman et al., 2023, *Small-Scale Proxies for Large-Scale Transformer Training Instabilities*. Learning-rate sensitivity sweeps at small scale, QK-norm and z-loss. Useful for choosing hyperparameters cheaply.
- Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* (Chinchilla). How to balance data against model size. Note that chess data is effectively unlimited.
- Optional reading: Keller Jordan's modded-nanogpt speedrun and the Muon optimizer. A fast-training reference. Don't adopt anything from it for the baseline without evidence that it's worth the extra complexity.

## Baseline design

**Tokenization**
- One token per move in UCI notation (`g1f3`, `e7e8q`, castling as king moves such as `e1g1`).
- Build the move vocabulary programmatically (queen- and knight-shaped from-to pairs plus promotions) and test it on real games: every move round-trips, and the vocabulary size is what you expect.
- Special tokens: `<pad>`, `<bos>`, `<eos>`, plus the **Elo marker tokens** below.

**Elo markers** (part of the baseline)
- Each game starts with `<bos> <white-elo-bucket> <black-elo-bucket>`, then the moves, then `<eos>`.
- Choose the bucket scheme from the data's rating distribution and Maia-2-style prior work.
- Mask the Elo marker tokens out of the loss.
- At play time, condition the model on high ratings. Measure how strength changes with the rating you condition on. This gives a nice lecture chart.
- With rating conditioning, you can train on a wider range of ratings than with a hard rating filter. Decide the data filter based on the evidence.

**Model:** a modern decoder-only transformer in one readable `model.py`:
- Pre-norm **RMSNorm**
- **SwiGLU** MLP
- **RoPE**
- Causal multi-head attention through `torch.nn.functional.scaled_dot_product_attention`
- No bias terms
- No dropout, because the data is effectively unlimited. Revisit only if you see overfitting.
- Tied input and output embeddings as a reasonable default. Confirm or reject the choice.

Write a short section in the README showing how each modern block differs from GPT-2. That's a slide for me. Have a few configs, from a CPU-sized development model to the full-run model.

Prior work suggests the full model should be deep and fairly narrow, with tens of millions of parameters. The reasoning: the model has to reconstruct the board from the move history, which needs depth. Treat that as a hypothesis. Choose the final size from the literature, small-scale experiments and the throughput measured in the smoke test.

**Data**
- Source: the Lichess open database (CC0), standard rated monthly dumps.
- Use a small early month (such as 2013-01) for local development and a recent month for the full run.
- Things to consider when filtering:
  - the rating range, which interacts with the Elo markers
  - time control (bullet games are noisy)
  - abandoned games and rules infractions
  - very short games
  - the maximum length in plies (choose it from the game-length distribution)
- Record how many games survive each filtering step.
- Convert SAN to UCI with `python-chess`, in parallel.
- Store the tokenized games as a compact memory-mapped array plus offsets.
- Split train and validation **by game**, not by position.

**Batching:** start simple and explainable. For example, group games of similar length and pad within each batch, masking padding out of the loss. Measure how much compute padding wastes. If you pack several games into one sequence, make sure attention can't cross from one game into another.

**Training hyperparameters** (optimizer, learning rate and schedule, batch size, number of tokens, precision):
- Base the initial values on the prior work. Karvonen's chess runs and nanoGPT-scale defaults are the closest analogs.
- Refine them with **small-scale sweeps**, at least a learning-rate sweep on a small model (see Wortsman et al.).
- Choose the training-token budget from compute and data considerations.
- Record what you tried and why you chose what you did.

**Playing:** mask the logits to the legal moves from `python-chess` and play the most likely move. Allow optional low-temperature sampling, used only for opening variety in evaluation.

## Evaluation

**During training**, on a fixed set of held-out positions:
- Validation loss
- Top-1 accuracy against the move the human actually played
- **Legal rate of the top move without masking**, overall and by game phase, in ply buckets
- A few self-play sample games written to TensorBoard as text

**Elo ladder:**
- Opponent: an official Stockfish release binary, pinned, with its version recorded, using `UCI_LimitStrength` and `UCI_Elo` at several levels around the target.
- Use fixed, recorded time settings.
- Enough games per level for a useful confidence interval (100+), alternating colors.
- Get opening variety from a set of varied starting positions or low-temperature sampling of the first few plies. Without it, the deterministic top-move player replays the same game.
- Adjudicate very long games.
- Use standard tooling where it helps: `cutechess-cli` or `fastchess` to run the matches, and Ordo or BayesElo for ratings. Karvonen's `chess_gpt_eval` shows one setup.
- Report the score, the Elo estimate with a confidence interval, and the method.
- Note that Stockfish-ladder, Lichess and FIDE ratings aren't directly comparable.
- Also evaluate strength against the Elo you condition on.

**Stage 1 succeeds** when the model scores 50% or more against `UCI_Elo=1500` over 100+ games, or the estimated Elo is at least 1500 with its confidence interval reported.

## If the baseline falls short

Diagnose before changing anything: is the model undertrained, too small, held back by data quality, or held back by hyperparameters? Use the curves and the reviewers. Then try improvements one at a time, cheapest first, and measure each against the baseline. Likely levers:
- data quality and quantity
- the rating conditioning setup
- training length
- model size and shape
- hyperparameters

Record each change and its effect in `docs/LESSONS.md`. Ask me before going beyond Stage 1's scope.

## Engineering requirements

- Use **uv** for everything: `pyproject.toml`, `uv.lock`, `uv run ...`. Python 3.12+.
  - Configure the PyTorch CUDA wheel index so the same project installs on the Runpod pod.
  - Dev tooling: `ruff`, `pyright` (or `mypy`) and `pytest`.
- Write modern, idiomatic Python: type hints, dataclasses, `pathlib`, small functions, no global state, `src/` layout (for example `src/chessgpt/`). Keep configs in version-controlled files under `configs/`.
- Before **every** commit, these must pass: `ruff check`, `ruff format --check`, the type checker and `pytest`. Enable a sensible ruff rule set (at least `E, F, I, UP, B, SIM, RUF`).
- Tests to cover:
  - tokenizer round trip and vocabulary
  - PGN-to-UCI conversion on known games
  - Elo markers and the loss masking of markers and padding
  - batching
  - model output shapes and the causal mask (changing a future token must not change earlier logits)
  - RoPE correctness
  - legal masking
  - an overfit test: a tiny model memorizes a handful of games
- **Commit in small, logical steps** with clear messages, and push to the working branch you were given. Never commit data, checkpoints or secrets.
- Write a `README.md` that explains the pipeline end to end and how to reproduce each step, in language suited to a lecture.

## Independent reviews with fresh-context subagents

Periodically launch **fresh-context subagents** (they don't share your conversation) to critique the work. Give each one a self-contained brief:
- the goal
- the files and logs to read
- specific questions
- a request for findings ranked by severity

Reviewers report only. They don't edit code. You decide what to act on, and you record each finding and your decision in `docs/DECISIONS.md`.

**Literature review:** first, as described above.

**Code reviews:**
- after the tokenizer and data pipeline
- after the model and training loop
- before the full run
- at the end

Ask about bugs, data leakage, off-by-one errors in targets and masks, and whether students can follow the code.

**ML reviews:**
- of the design and hyperparameter plan, compared against `RELATED_WORK.md`
- after the sweeps and smoke runs
- at regular points during the full run (about every 25% of training)
- on the final results

Give reviewers the exported scalars and charts. Ask whether training looks healthy, whether the choices are justified, what risks they see, and what to change.

## Scale up gradually: test small before the full run

1. **Local CPU (this container):** unit tests, overfitting a single batch, and a short run of the smallest config on the small development month. The loss must fall clearly and the legal rate must rise.
2. **Small-scale experiments:** learning-rate sweeps and other cheap ablations needed to justify the choices, on a small GPU or CPU as appropriate.
3. **GPU smoke test on Runpod:** a short run of the full config on the **same GPU type as the full run**. Check:
   - the whole pipeline works on the pod
   - throughput
   - GPU memory and utilization
   - checkpoint save and **resume**
   - TensorBoard logging
   - the evaluation hooks
   - getting artifacts back into the repo

   Extrapolate the full run's time and cost from what you measured.
4. **Go/no-go:** show me the evidence, the full-run plan (config, data size, expected time and cost), spend so far against the $30 budget, and the reviewers' verdict. **Wait for my explicit go-ahead.**
5. **Full run**, then the Elo ladder.

## Runpod

- **Hard budget: $30 total Runpod spend for all of Stage 1.** That covers data preprocessing, sweeps, smoke tests, the full run, evaluation and storage.
  - Plan the whole stage to fit, with a safety margin.
  - Choose GPU types and run lengths with the budget in mind.
  - Track actual spend from Runpod's billing data, not only your own estimates.
  - Never start anything that could push total spend past $30. If the goal looks unreachable within the budget, stop and tell me, with options.
- My Runpod account is connected through the Runpod MCP tools. Load the Runpod skills or guides (start with `runpod-mcp`) before the first Runpod call and follow them.
- Check the balance before creating anything billable. State the hourly price before creating any pod.
- Use on-demand GPUs for the full run, not interruptible ones.
- Download and preprocess the Lichess data **on Runpod**, not here. Use a CPU pod if that's cheaper. Keep the data and checkpoints on a **network volume**, in a datacenter that has the GPU type you need.
- Work out early, during the smoke test, how code reaches the pod and how artifacts come back. The MCP tools may not do file transfer. Small text artifacts (scalar exports, logs, metrics) can be read back through command output and committed. Regenerate the charts locally from those exports. If you're blocked, ask me, for example to run `runpodctl`.
- **Never leave a GPU pod idle.** Stop or delete pods you created as soon as they aren't needed, and keep a running tally of spend in `docs/RUNS.md`.

## Monitoring the full run

- Make training resumable, and checkpoint to the network volume periodically and at the end. Make the checkpointed state complete: model, optimizer, scheduler, data position and random seeds.
- Log to TensorBoard:
  - training and validation loss
  - learning rate
  - gradient norm
  - throughput
  - GPU memory
  - top-1 accuracy
  - legal rate by game phase
  - sample games
- Also write a small status file (step, losses, throughput, ETA) that's cheap to read at a check-in.
- Check in at sensible intervals. Use scheduled wake-ups or check-ins if you have them; don't busy-wait. At each check-in, compare against expectations and act on problems: divergence, loss spikes, NaN values, throughput drops, a stalled legal rate. Stopping a broken run early is cheaper than finishing it.
- After the run and the evaluation, **stop or delete the GPU resources**.

## Deliverables to keep in the repo

- `docs/RELATED_WORK.md`: the verified prior-work summary.
- `docs/RUNS.md`: one entry per run (including sweeps and smoke tests) with the git SHA, config, data size, GPU, duration, cost, final metrics and links to its charts.
- `docs/LESSONS.md`: lessons learned, including what broke, what surprised you, and what you'd tell students. Keep it updated throughout.
- `docs/DECISIONS.md`: design and hyperparameter decisions and reviewer findings, with the evidence and what you did about each.
- `docs/figures/`: the important charts, regenerated from the exported scalars:
  - loss curves
  - the learning-rate sweep
  - legal rate against ply, at several checkpoints
  - top-1 accuracy
  - throughput
  - the Elo ladder
  - strength against the conditioned Elo
- `runs/<run-name>/`: the exported scalars, the training log text, and the eval results. Small files only. The full TensorBoard event files and checkpoints stay on the network volume; record their paths.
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
