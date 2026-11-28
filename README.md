# ChessGPT: a transformer that learns chess from move strings

This repo trains a small GPT from scratch on Lichess games written as UCI move sequences
(`e2e4 e7e5 g1f3 …`), then plays it against Stockfish. The model never sees a board. Any
chess knowledge it has, including the rules and where the pieces are, it worked out from
the moves alone.

It is the code behind a lecture on training a language model from scratch, so the code is
written to be read: small files, comments aimed at students, and every design choice
justified in [`docs/DECISIONS.md`](docs/DECISIONS.md).

| | |
|---|---|
| Lecture deck (interactive) | [`docs/lecture/chessgpt_lecture.html`](docs/lecture/chessgpt_lecture.html), open it in a browser |
| Results | [`docs/STAGE1_REPORT.md`](docs/STAGE1_REPORT.md) |
| Every run, its cost and metrics | [`docs/RUNS.md`](docs/RUNS.md) |
| Prior work, verified | [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) |
| What went wrong and what we learned | [`docs/LESSONS.md`](docs/LESSONS.md) |

## The pipeline in one picture

```
Lichess dump (.pgn.zst)
  │  prepare_data.py: filter (no bullet, no abandoned games, ≥10 plies),
  │                   replay SAN → UCI with python-chess, in parallel
  ▼
moves.bin (uint16 move ids) + games.npy (offset, length, ratings, train/val)
  │  data.py: <bos> <W:elo> <B:elo> moves… <eos>, length-bucketed batches,
  │           loss mask hides the Elo markers and padding
  ▼
model.py: decoder-only transformer (RMSNorm, SwiGLU, RoPE, tied embeddings)
  │  train.py: AdamW + warmup/cosine, bf16, checkpoints, TensorBoard, status.json
  ▼
checkpoint
  │  play.py: mask logits to legal moves, take the most likely one
  ▼
ladder.py: matches vs Stockfish UCI_Elo levels → Elo estimate with confidence interval
```

## Quick start (laptop, CPU)

```bash
uv sync --extra cpu                      # Python 3.12+, installs CPU PyTorch
./scripts/check.sh                       # ruff, ruff format, pyright, pytest

# A small development month (≈17 MB) → a 1M-parameter model in a few minutes
curl -O https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
uv run chessgpt-prepare --pgn lichess_db_standard_rated_2013-01.pgn.zst --out data/dev --workers 4
uv run chessgpt-train --config configs/dev.toml --out runs/dev
uv run tensorboard --logdir runs/dev/tb
```

## Play against the trained model

```bash
uv sync --extra cpu
# put the trained weights (chessgpt_full_fp16.pt, 107 MB, fp16) in the repo folder, see below
uv run chessgpt-play --checkpoint chessgpt_full_fp16.pt --web      # browser board at localhost:8765
uv run chessgpt-play --checkpoint chessgpt_full_fp16.pt --color black   # terminal
```

Where to get `chessgpt_full_fp16.pt`: it is not in git (checkpoints never are). The training
session delivered it as a file, and it is on the Runpod network volume at
`/workspace/public/chessgpt_full_fp16.pt` (sha256 `5100dc5332510cbdf75b0295c41ffecff57c0735edcec4b772a18f9be55d4945`).
To publish it for students, attach it to a GitHub release, e.g.
`gh release create stage1-model chessgpt_full_fp16.pt --title "Stage 1 model"`.

The web board shows the model's top candidate moves and their probabilities after each
move. `--elo 1500` changes the rating token the model is conditioned on.

## Reproducing the full run on Runpod

The Runpod API key used here could create pods but not run commands inside them. So each
pod runs [`scripts/pod_job.sh`](scripts/pod_job.sh) as its start command. It clones this
repo, installs with `uv sync --extra cu128` (or `cpu`), and runs the job named in `$JOB`.
Results are written to `/workspace/public` on the network volume, which every pod serves
read-only on port 8000.

| Step | Pod | `JOB` | Script |
|---|---|---|---|
| Download 6 GB of 2026-10 and preprocess | CPU, 16 vCPU | `prep` | `scripts/jobs/download.sh` + `chessgpt-prepare` |
| Smoke test → LR sweeps → plan → full run → Elo ladder | 1× H100 SXM | `gpu_smoke` | `scripts/jobs/gpu_smoke.sh` |

Pod settings used (Runpod, data center US-CA-2):

```text
image:    runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
volume:   one network volume (60 GB) mounted at /workspace on every pod (data, runs, checkpoints)
ports:    8000/http          (read results at https://<pod-id>-8000.proxy.runpod.net/)
command:  bash -c "git clone -b <branch> https://github.com/dewansa/undefined-ml /root/code && bash /root/code/scripts/pod_job.sh; sleep infinity"
prep pod: cpu3c, 16 vCPU;  env JOB=prep PGN=/workspace/raw/lichess_2026-10_first6GB.pgn.zst BYTES=6000000000 PARTS=5 MAX_GAMES=10000000
GPU pod:  1x H100 SXM;     env JOB=gpu_smoke FULL_MINUTES=120   (waits for /workspace/data/partial, then /workspace/data/full)
```

The GPU job leaves a marker file after each stage, so a restarted pod continues where it
stopped, and training resumes from its last checkpoint. Configs live in `configs/`, and
command-line overrides use `--set section.key=value`.

## Modern block vs GPT-2

| | GPT-2 (2019) | This model (the LLaMA recipe) | Why it helps |
|---|---|---|---|
| Normalization | LayerNorm: subtract mean, divide by std, scale + bias | **RMSNorm**: divide by root-mean-square, scale | Cheaper, works as well; re-centering is not needed |
| Where | pre-norm `x + f(norm(x))` | pre-norm, same | Clean residual path, so gradients reach early layers |
| MLP | `W2 · gelu(W1 x)`, hidden 4C | **SwiGLU** `W_down · (silu(W_gate x) ⊙ W_up x)`, hidden 8/3·C | A learned gate per hidden unit; better at equal parameter count |
| Positions | learned absolute position vectors added to the input | **RoPE**: rotate each query/key pair by an angle ∝ position | Attention depends on relative distance, with no extra parameters |
| Biases | in every linear layer and norm | **none** | Unneeded with normalization |
| Dropout | 0.1 | **none** | Data is effectively unlimited |
| Attention | explicit `softmax(QKᵀ/√d)V` | `F.scaled_dot_product_attention(is_causal=True)` | Same math, fused FlashAttention kernel |
| Output layer | tied to the input embedding | tied (kept) | 1M fewer parameters; one table to read and write moves |

All of it is in [`src/chessgpt/model.py`](src/chessgpt/model.py), about 150 lines.

## Configs

| Config | Layers × width | Params | Use |
|---|---|---|---|
| `configs/dev.toml` | 4 × 128 | 1.1M | laptop CPU, minutes |
| `configs/small.toml` | 8 × 256 | 6.6M | learning-rate sweeps |
| `configs/full.toml` | 16 × 512 | 52M | the full run (one H100, ~2 h) |

## Tests

`uv run pytest` covers:
- the tokenizer round trip and vocabulary size;
- SAN→UCI conversion on a known game;
- Elo markers and loss masking;
- batching (token budget, every game once per epoch, little padding);
- model shapes and causal masking;
- RoPE;
- legal-move masking;
- a tiny model memorizing four games.

## Layout

```
src/chessgpt/   vocab.py  pgn.py  prepare_data.py  data.py  model.py  train.py  evaluate.py  play.py  ladder.py
configs/        dev.toml  small.toml  full.toml
scripts/        check.sh  pod_job.sh  jobs/*.sh  plan_full_run.py  export_checkpoint.py  build_deck_data.py  make_figures.py
runs/           small exported scalars, logs and eval results for every run (no checkpoints)
docs/           DECISIONS, RUNS, LESSONS, RELATED_WORK, STAGE1_REPORT, figures/, lecture/
```

Data, checkpoints and TensorBoard event files stay on the Runpod network volume
(`/workspace/data`, `/workspace/runs`) and are never committed.
