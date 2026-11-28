# Related Work

Literature summary for our project: a small decoder-only chess GPT trained from scratch on Lichess games written as UCI move sequences (one token per move), with Elo-bucket marker tokens at the start of each game. It plays against a Stockfish `UCI_LimitStrength`/`UCI_Elo` ladder using legal-move logit masking and argmax. The target is about 1500 Elo, with a budget of about 1.5-2 H100-hours.

**How it was verified (2026-11-28).** Every entry was checked against its arXiv abstract page. For the chess papers we also read the full text (arXiv HTML, or the PDF converted to text) and the relevant GitHub READMEs and configs. Each entry has a "Verified" line that says what was checked. **Corrections** to the reference list we were given are marked in bold. Some numbers are our own arithmetic rather than figures from the paper; these are labelled *(derived)*.

---

## 1. Closest prior work: language models trained on chess move sequences

### 1.1 Toshniwal, Wiseman, Livescu & Gimpel (2022). *Chess as a Testbed for Language Model State Tracking.* AAAI 2022.

- **Verified: yes.** Checked: arXiv:2102.13249 abstract page (AAAI 2022 extended version, v2, May 2022), the full PDF text, and the README of `github.com/shtoshni/learning-chess-blindfolded`. **Correction/notes:** v1 of the paper was titled *"Learning Chess Blindfolded: Evaluating Language Models on State Tracking"*, and the repo README still cites that title. The data is **Millionbase, not Lichess**. The tokenization is **one token per square, not one per move** (see below).
- **What it did.** Trained a GPT-2-architecture model from scratch on UCI move sequences. It then probed whether the model tracks board state, using cloze tasks that ask it to predict the starting square of a given piece type and the ending square of a given piece.
- **Data.** Millionbase has about 2.9M games. After removing duplicates and games with fewer than 10 or more than 150 moves, about 2.5M remain. The training sets are Train-S (15K games), Train-M (50K) and Train-L (200K), with 15K dev and 15K test games. The README also mentions a 500K-game training set.
- **Tokenization.** UCI notation with a regex tokenizer. **Each square is a token**, so `e2e4` becomes two tokens, `e2` and `e4`. The vocabulary has 77 types: 64 squares, 6 piece types, 4 promotion pieces, and BOS/EOS/PAD. A move-delimiter token was tried and dropped because removing it "did not degrade performance". "RAP" (randomly annotated piece type) inserts the piece-type token before a move with probability p during training only. p=15% was best for Train-L and 25% for S/M.
- **Model and training.** GPT-2 small: 12 layers, 12 heads, d=768, context 512. Adam with lr 5e-4, L2 weight decay 0.01, linear warmup over the first 10% of training then linear decay, batch size 60 games, up to 10 epochs with early stopping, mixed precision.
- **Results.** Legal ending-square prediction is above 97% for Train-L. Starting-square tracking reaches 100% with UCI+RAP on Train-L, but only 91.3% on Train-S. Accuracy on the exact ending square of the move played in the game is about 52-57% for Train-L, against 19.6% for a random legal choice. Approximate-attention models (Reformer, Performer) and restricted attention windows do much worse, so the full game history matters. Canonical per-move perplexity on Train-L is 7.7 (UCI) and 7.4 (UCI+RAP).
- **What's directly useful for us.**
  - It confirms that a GPT trained only on UCI sequences learns legal moves and board state, provided there is enough data. 200K games was the low end, and we will have far more.
  - It gives a context-length heuristic: a 512-token window covered games of up to 150 moves at 2 tokens per move. With 1 token per move, a 256-512 token window covers nearly all games.
  - Our 1-token-per-move vocabulary is a deliberate deviation. It makes sequences 2x shorter but leaves no square-level sharing between moves. RAP-style auxiliary piece tokens are a cheap optional ablation.

### 1.2 Karvonen (2024). *Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models.* COLM 2024.

- **Verified: yes.** Checked: arXiv:2403.15498 abstract page (v2, 14 Jul 2024, "Accepted to the 2024 Conference on Language Modeling"), the full HTML text including Table 5 and Appendix E, the blog post *"Chess-GPT's Internal World Model"* (adamkarvonen.github.io, 2024-01-03), the READMEs of `chess_llm_interpretability`, `chess_gpt_eval` and the `nanoGPT` fork, the actual training config `adamkarvonen/nanoGPT/config/train_shakespeare_char.py`, and the HF dataset card `adamkarvonen/chess_games`. **Correction:** the input is **character-level PGN strings, not UCI or one token per move**. The "~1500 Elo" figure comes from the blog, not the paper (see below).
- **What it did.** Extended the Othello-GPT probing approach to chess. Trained nanoGPT on real Lichess games, then found linear probes for board state and player skill, and showed that both can be edited by intervention.
- **Data.** `lichess_6gb`: 16,492,151 Lichess games (from June 2016 and May 2017), about 6.5B characters, with **no Elo or time-control filtering**. Most games are between roughly 1550 and 1900 Elo, and the paper gives a mean of 1690. Variants on HF include `lichess_gt_18k` (White rated above 1800), a set of Stockfish-vs-Stockfish games, and `lichess_200k_elo_bins` (up to 200K games per 100-Elo bin).
- **Tokenization and format.** A 32-character vocabulary. Games are PGN move text such as `;1.e4 e5 2.Nf3 ...`, stored as 1024-character blocks, each starting with `;`. Training used `block_size = 1023`, which is about 92 turns.
- **Model.** Standard GPT (nanoGPT), d_model 512, 8 heads, dropout 0. The 8-layer model has about 25M parameters and the 16-layer model about 50M. **Inconsistency:** the blog calls the 50M model "8 layers"; the paper's Table 5 says the 16-layer model is 50M.
- **Hyperparameters (paper Table 5 = config file).** AdamW with betas (0.9, 0.95) and weight decay 0.1. Cosine LR schedule from 3e-4 down to 3e-5, 2000 warmup iterations, batch size 100 sequences of 1023 tokens (about 102K tokens per step *(derived)*), 600,000 iterations, `compile=True`. That is about 61B characters seen, which matches the blog's "60 billion input characters" and is roughly 9 epochs *(derived)*. Compute: the 25M model took 72 h on 1x RTX 3090, and the 50M model 38 h on 4x RTX 3090.
- **How strength was measured.**
  - The opponent was Stockfish 16 at **skill level 0** with **0.1 s per move**, on a 2023 M1 Mac according to the chess_gpt_eval README.
  - Games were scored 1 / 0.5 / 0. Games still unfinished at 90 turns (180 plies) were adjudicated by Stockfish: a lead above 100 centipawns counted as a win, anything else as a draw.
  - Results came from **1,000 games**. The blog first said 100 and was corrected.
  - To anchor level 0 at 0.1 s, the author played level 0 against itself at 0.1 s versus 0.1, 1.0 and 10.0 s per move, 1,000 games each, and got 51%, 45% and 45%. He concluded that search time barely matters at level 0 and took **about 1300 Elo** as its strength. Stockfish's own estimate for level 0 is 1320 at 120 s.
  - Model win rates against level 0 were 46% (8-layer) and 64% (16-layer) in the paper's main figure. Over 5,000 games they were 49.6% (8-layer) and 69.6% (16-layer).
  - In chess_gpt_eval, a model gets 5 illegal-move attempts before it is forced to resign.
- **On the "~1500 Elo" claim.** The blog says the 50M model played "at 1300 Elo ... within one day" and that a longer run "reached 1500 Elo". **No formula for turning results into Elo is given anywhere.** With the standard logistic Elo formula, a 64-70% score against a 1300 opponent works out to about 1400-1450 *(derived)*. Treat "1500" as approximate and unverified.
- **Other results.** Legal-move rate is 99.6% (8-layer) and 99.8% (16-layer). Linear probes recover board state with 99.1-99.6% per-square accuracy, peaking around layer 6 of 8 and layer 12 of 16. A skill probe separates games under 1550 from games over 2050 with 88.6-90.5% accuracy. Adding a skill vector raised the win rate from 20 random opening moves by up to 2.6x.
- **What's directly useful for us.**
  - **A proven hyperparameter recipe at our model scale:** 8-16 layers, d=512, AdamW 3e-4 → 3e-5 cosine, 2000 warmup steps, betas (0.9, 0.95), wd 0.1, about 100K tokens per batch, dropout 0. A run of about 25-50M parameters reached roughly 1300-1450 against SF level 0. Our 1-token-per-move format packs about 5x more game into each token: 6.5B characters over 16.5M games is about 394 characters per game *(derived)*.
  - **The evaluation protocol is worth copying:** score 1/0.5/0, cap game length and adjudicate by centipawns, play 1,000 games, and calibrate the Stockfish anchor. We should say explicitly how we convert scores to Elo, because Karvonen does not.
  - The model already infers player skill from the moves alone. Our explicit Elo tokens make that conditioning direct, and a probe or ablation of the bucket token is a cheap analysis to add.

### 1.3 Zhang, Zhu, Saphra, Kleiman, Edelman, Tambe, Kakade & Malach (2024). *Transcendence: Generative Models Can Outperform the Experts That Train Them.* NeurIPS 2024.

- **Verified: yes.** Checked: arXiv:2406.11741 (v4, 12 Oct 2024; the arXiv page lists no venue), the NeurIPS 2024 poster page (neurips.cc/virtual/2024/poster/94284), and the full HTML text with its hyperparameter table. Code, models and data are at `transcendence.eddie.win`. We did not inspect that site.
- **What it did.** Trained "ChessFormer" models on human Lichess games with the maximum player rating capped at 1000, 1300 or 1500. It showed that **low-temperature sampling** can make a model play better than every player in its training data. The paper gives a theoretical explanation, majority voting over denoised experts, and argues this requires diverse data.
- **Data.** Lichess, January to October 2023, about 1B games in total, filtered so that both players are at or below the rating cap. No rating tokens are used; the model sees only moves and the game result.
- **Tokenization.** Character-level PGN with a 32-symbol vocabulary, the same scheme as Karvonen. Example: `1.e4 e5 2.Nf3 ... 1/2-1/2`.
- **Model and training.** 16 layers, 8 heads, d=512, ReLU, dropout 0, about 50M parameters (the text garbles this as "5050M"). AdamW with betas (0.9, 0.95), wd 0.1, gradient clip 1.0. Peak LR 3e-4 with cosine decay to 3e-5, 2000 warmup iterations and 400K decay iterations. Batch of **125K tokens**, 100K gradient steps, bf16, one H100 80GB, **6-12 hours per model**. That totals about 12.5B characters, or roughly 2.5B move-equivalents *(derived)*. **The context length is not stated.**
- **How strength was measured.** Opponents were Stockfish 16.1 at **levels 1, 3 and 5 with a 100 ms limit**. The levels were calibrated by playing Lichess Maia bots, giving 1552 ± 45, 1842 ± 45 and 2142 ± 59 for levels 1, 3 and 5. Each model played 100 games per level (300 in total), and its rating was computed with **Glicko-2** and reported as R ± 2·RD. A model that failed to produce a legal move in 5 samples lost the game.
- **Results.** At temperature τ = 0.001, ChessFormer-1000 and ChessFormer-1300 reach **about 1500 Glicko-2**. The text also gives "~1450" for the 1000 model, which is inconsistent. **ChessFormer-1500 does not transcend.** The authors attribute this to lower action diversity, measured by normalized entropy, in the 1500-capped data. Table 1 shows that top-k accuracy rises as temperature falls: top-1 accuracy is 22.6%, 25.1% and 29.6% at τ = 1.0, 0.75 and 0.001. We did not confirm whether "accuracy" here is measured against the human move or Stockfish's best move.
- **What's directly useful for us.**
  - **This is the strongest support for our argmax decoding.** At about 50M parameters, a GPT trained on human Lichess games and decoded at near-zero temperature played at roughly 1500 against calibrated Stockfish levels, with **6-12 H100-hours** of training. Our 1.5-2 H100-hours is a 3-8x smaller budget, though our tokens carry about 5x more game each.
  - If we filter data by rating, keep it diverse. Capping at 1500 hurt transcendence. A sensible rule is to include all ratings and use the Elo token to condition, rather than throwing data away.
  - Their measurement protocol is reusable: fixed time per move, multiple Stockfish levels calibrated externally, 100 games per level, and Glicko-2 with ±2·RD error bars. We should report error bars the same way.

---

## 2. Human-move prediction and skill conditioning: Maia

### 2.1 McIlroy-Young, Sen, Kleinberg & Anderson (2020). *Aligning Superhuman AI with Human Behavior: Chess as a Model System.* KDD 2020.

- **Verified: yes.** Checked: arXiv:2006.01855 (v3, Jul 2020; KDD '20, DOI 10.1145/3394486.3403219), the full PDF text including the appendix configuration table, and the code link given in the paper, `github.com/CSSLab/maia-chess`.
- **What it did.** Trained one AlphaZero/Leela-style residual CNN per 100-point rating band to predict the move a human at that level actually plays. There is no tree search, because search hurt human-move prediction.
- **Data and filters.** Lichess games from January 2016 to November 2019, with December 2019 held out for testing. Games are binned into **100-point bands**, for example 1200-1299, and a game is kept only if **both players are in the same band**. There are 9 bands covering 1100-1900. **Bullet and HyperBullet games are excluded**, as are **moves made after either player had less than 30 s left**. Each band gets 12M training games and 120K validation games. Test sets have 10,000 games per band, the **first 10 plies are discarded**, and that leaves about 500K positions per band.
- **Model and training.** 6 residual blocks with 64 channels (SE blocks), policy and value heads, batch 1024, 400K steps. Learning rate 0.1 burn-in, then 0.01, dropped 10x at steps 200K and 360K. The appendix table names the optimizer "ADAM". Moves are sampled from games with probability 1/32 and fed through a 250K-position shuffle buffer.
- **Results (move-matching top-1).** **Peak accuracy is just over 52%.** Each Maia peaks on the band it was trained on: 50.8% at 1100-1200 up to 52.9% at 1900. The worst cross-band case, Maia-1900 tested on 1100 players, is 46%, which equals the best Stockfish or Leela configuration on any band. Stockfish and Leela score roughly 35-46%.
- **What's directly useful for us.**
  - **Use about 50-53% top-1 as the human-move ceiling**, measured with Maia's protocol: skip the first 10 plies and drop moves made with under 30 s on the clock. We should compute our accuracy the same way so the numbers are comparable.
  - The filters are standard practice: drop bullet and hyperbullet, drop time-scramble moves (needs clock data), and use 100-point bands.

### 2.2 Tang, Jiao, McIlroy-Young, Kleinberg, Sen & Anderson (2024). *Maia-2: A Unified Model for Human-AI Alignment in Chess.* NeurIPS 2024.

- **Verified: yes.** Checked: arXiv:2409.20553 (v2, Oct 2024, "Accepted at NeurIPS 2024") and the full HTML text. Code: `github.com/CSSLab/maia2`.
- **What it did.** Replaced Maia's nine per-band models with **one model conditioned on both players' skill**, so that predicted moves change coherently as skill changes.
- **How skill conditioning works.** It uses **categorical rating buckets with learned embeddings**, not a raw rating number. The buckets are **(0, 1000], (1000, 1100], ..., (1900, 2000], (2000, ∞)**: 100 points wide, with open-ended ends, 12 buckets *(derived from the listed endpoints)*. A shared embedding table with d_s = 128 is looked up separately for the active player and the opponent. The two embeddings are concatenated (256-d) and added to the attention queries through a learned projection; this is the "skill-aware attention". In the architecture, a 12-block ResNet with 256 channels feeds 2 attention blocks with 16 heads, d_h = 64 and d_att = 1024. The model has policy, value and auxiliary heads (legal moves and move attributes) and 23.3M parameters in total.
- **Data.** **Lichess Rapid games only**, January 2013 to November 2023, excluding December 2019. The first 10 plies and moves with under 30 s left are dropped, and skill pairs are balanced. That gives 169M games and 9.15B positions. A Maia-1-sized subset has 21.3M games.
- **Training.** Initial LR 1e-4, weight decay 1e-5, batch 8,192 positions, about 13 days on 2x A100. The optimizer and schedule are not stated in the parts we read.
- **Results (top-1 on the Maia test set).** Maia-2 averages **53.25%** (51.72 / 54.15 / 53.87 for the Skilled / Advanced / Master groups). The best Maia-1 model (1500) averages 51.39%. Stockfish and Leela average about 38-44%. Removing skill-aware attention costs about 1 point (52.74 → 51.75 on the subset). Changing the active player's skill rating changes the predicted move in up to 22% of positions; changing the opponent's changes it in up to 6%.
- **What's directly useful for us.**
  - **This directly validates our Elo-bucket token design.** 100-point categorical buckets with clamped ends (≤1000, ≥2000), embedded and shared between players, are what the state of the art uses. It conditions on **both** players' ratings, so we should emit **two tokens per game, one for White's bucket and one for Black's**, rather than a single game-level token.
  - Expect conditioning to have a modest effect on accuracy, about 1-2 points, while making a real difference in which moves are played. At play time, setting the Elo token to a high bucket is our cheapest strength lever.

---

## 3. World-model interpretability (context only)

### 3.1 Li, Hopkins, Bau, Viégas, Pfister & Wattenberg (2023). *Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task.* ICLR 2023 (oral).
- **Verified: yes** (arXiv:2210.13382 abstract page, which lists ICLR 2023 oral). **Correction:** the official title is the one above; "Othello-GPT" is the informal name. An 8-layer GPT trained on Othello move sequences develops an internal board representation. Probes recover it (nonlinear MLP probes in the original paper), and editing it changes the model's predictions. **Useful for us:** it motivates an optional board-state probe on our checkpoints, reusing Karvonen's code.

### 3.2 Nanda, Lee & Wattenberg (2023). *Emergent Linear Representations in World Models of Self-Supervised Sequence Models.*
- **Verified: partially.** The arXiv:2309.00941 page lists **no venue**. We believe it appeared at the BlackboxNLP 2023 workshop but did not confirm this. The paper shows that the Othello board is linearly decodable in a "mine vs. theirs" frame relative to the player to move. **Useful for us:** if we probe, use the side-to-move-relative frame.

---

## 4. Large-scale chess transformers (context only)

### 4.1 Ruoss et al. (2024). *Amortized Planning with Large-Scale Transformers: A Case Study on Chess.* NeurIPS 2024.
- **Verified: yes.** Checked: arXiv:2402.04494 (v2 title as above), the NeurIPS 2024 proceedings page, and `github.com/google-deepmind/searchless_chess`. **Note:** v1 (Feb 2024) was titled *"Grandmaster-Level Chess Without Search"*; we know this from memory, and the arXiv page we read does not show the v1 title. Transformers of up to 270M parameters were trained on ChessBench (10M games, 15B Stockfish-16-annotated data points) to predict action values. The best model reaches a Lichess blitz Elo of 2895 without search. **Useful for us:** it is the upper bound for "transformer, no search" chess. It is supervised by engine labels, not by human imitation, so it is not directly comparable with our results.

### 4.2 Schultz et al. (2024). *Mastering Board Games by External and Internal Planning with Language Models.*
- **Verified: yes** (arXiv:2412.12119, v3 May 2025, 16 authors from Google DeepMind; the arXiv page lists no venue). It covers MCTS guided by an LLM (external search) and generation of linearized search trees in context (internal search) for chess, Chess960, Connect Four and Hex, and claims grandmaster-level chess. **Useful for us:** context only, because search is outside our scope.

---

## 5. Architecture and training references

| Reference | Verified | Key takeaway for us |
|---|---|---|
| Karpathy, **nanoGPT** (github.com/karpathy/nanoGPT) | yes. `train.py` and `config/train_shakespeare_char.py` read from GitHub | GPT-2 124M defaults: lr 6e-4 → 6e-5 cosine, 2000 warmup, betas (0.9, 0.95), wd 0.1, clip 1.0, about 0.5M tokens per step (12 × 1024 × 40). The "baby" char model (6 layers, 6 heads, d=384, about 10M params) uses lr 1e-3, beta2 0.99, 100 warmup steps and batch 64 × 256; the comment says small networks "can afford to go a bit higher". |
| Karpathy, **nanochat** (github.com/karpathy/nanochat, announced Oct 2025) | partially (README only) | Single-node full-stack LLM harness. Optimizer is **Muon + AdamW**. Width, heads and LR are derived automatically from a single `--depth` knob. The README did not show the architecture details we expected (RoPE, QK-norm, ReLU², untied embeddings), so check the code before citing them. |
| Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971 | yes (abstract page; arXiv lists no venue) | The source of our block design: pre-norm RMSNorm, SwiGLU, RoPE, no biases. |
| Zhang & Sennrich (2019), *Root Mean Square Layer Normalization*, NeurIPS 2019, arXiv:1910.07467 | yes | RMSNorm. |
| Shazeer (2020), *GLU Variants Improve Transformer*, arXiv:2002.05202 | yes (preprint, no venue) | SwiGLU. Use a hidden size of about (8/3)·d to keep parameters matched with a 4·d MLP. |
| Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864 | yes (arXiv lists no venue; we believe it was later published in *Neurocomputing* 2024, unverified) | RoPE. |
| Liu et al. (2024), *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases*, ICML 2024, arXiv:2402.14905 | yes. Code at facebookresearch/MobileLLM | At sub-billion scale, **deep-and-thin beats wide-and-shallow**. Embedding sharing (tied embeddings) and GQA also help. Their 125M model uses about 30 layers at d≈576; the layer count is from memory and was not rechecked. |
| Wortsman et al. (2024), *Small-scale proxies for large-scale Transformer training instabilities*, ICLR 2024 (oral), arXiv:2309.14322 | yes (abstract, HTML full text, ICLR pages) | Small models also diverge at high LR. **qk-layernorm** (per head) and **z-loss with coefficient 1e-4** sharply reduce LR sensitivity. Longer warmup helps. Independent (LR-decoupled) weight decay of 1e-4 also helps. Default AdamW ε=1e-8 can be too large at scale. Baseline: AdamW (0.9, 0.95), clip 1.0, 5K warmup over 100K steps, cosine to 1e-5, batch 256 × 512 tokens, models from 2.4M to 4.8B params. |
| Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla), arXiv:2203.15556 | yes (arXiv lists no venue; we believe NeurIPS 2022, not confirmed) | Scale parameters and tokens together. The popular "~20 tokens per parameter" rule comes from the paper body, not the abstract. At 30M params that is about 0.6B tokens, far below what our budget allows (see §6), so we will be over-trained relative to Chinchilla, which is fine for a small inference-time model. |
| Jordan et al., **modded-nanogpt** (github.com/KellerJordan/modded-nanogpt) | yes (README) | Speedrun repo for GPT-2-124M to 3.28 FineWeb val loss on 8xH100. It uses the Muon optimizer, RoPE, QK-norm, ReLU², an untied head, logit softcap and FP8. These are useful optional speed-ups; the README gives no Muon LR. |

---

## 6. Synthesis: recommended starting points for our baseline

Sources are in brackets. Items marked **(our estimate)** are not taken from any paper.

**Model shape.**
- **8-16 layers, d_model 384-512, head dimension 64** (so 6-8 heads), about 20-50M non-embedding parameters [Karvonen: 8L/16L × 512, 25M/50M; Zhang: 16L × 512, ~50M; Toshniwal: 12L × 768].
- Per MobileLLM, for a fixed parameter count lean deeper rather than wider: for example **12L × 448-512** before 6L × 768.
- The move vocabulary is about 1.9-2K tokens (all from-to pairs plus promotions) plus special tokens, so tied embeddings cost under 1M parameters at d=512 **(our estimate; count exactly in code)**.
- **Context length: 256 tokens** covers about 95%+ of games at one token per move, and **512 covers essentially all** [Toshniwal: games ≤150 moves fit in 512 square tokens; Karvonen: 1023 characters ≈ 92 turns]. Truncate or split longer games.

**Optimizer and schedule (AdamW at 10-50M params).**
- **Peak LR: start at 6e-4 and sweep {3e-4, 6e-4, 1e-3, 2e-3}.** The 25-50M chess GPTs used 3e-4 [Karvonen; Zhang], GPT-2-124M uses 6e-4 [nanoGPT], and the 10M baby GPT 1e-3 [nanoGPT]. Higher LRs are safer with **QK-norm plus z-loss at 1e-4** [Wortsman]. RMSNorm, no bias and tied embeddings follow LLaMA/MobileLLM.
- **Betas (0.9, 0.95)**, **eps 1e-8**, **weight decay 0.1** on matrices only (not on norms or embeddings), **grad clip 1.0** [Karvonen; Zhang; nanoGPT; Wortsman].
- **Warmup: about 2-5% of steps (Karvonen and Zhang used 2000 steps), then cosine (or linear) decay to 10% of peak** [Karvonen 3e-4 → 3e-5; Zhang the same; nanoGPT]. Trapezoidal (warmup-stable-decay) schedules are a reasonable alternative but were not used in the cited chess work.
- **Batch: about 100K-250K tokens per step** [Karvonen ~102K; Zhang 125K]. On one H100, use about 256-512 sequences of 512 tokens, or the equivalent with gradient accumulation.
- dropout 0, bf16, `torch.compile` [Karvonen; Zhang].

**Token budget (our estimate).** In a 1.5-2 h H100 budget a 30M model can plausibly process about 3-8B move tokens, assuming a realistic 0.5-1.5M tokens/s. That is 5-15x Chinchilla. For comparison, Karvonen saw about 61B characters (≈12B move-equivalents at ~5 characters per ply) and Zhang about 12.5B characters (≈2.5B move-equivalents). **Matching Zhang's data exposure is achievable; matching Karvonen's is not.** At about 80 plies per game, 3-8B tokens is about 40-100M game passes, so pull at least 20-50M games from Lichess, enough to train on each game about once.

**Data filters.**
- Drop **Bullet and HyperBullet** [Maia]. Maia-2 used **Rapid only**, but that cuts the data a lot. **Recommended: Blitz + Rapid + Classical.**
- If clocks are parsed, optionally drop moves after a player has **under 30 s left** [Maia; Maia-2]. This matters more for evaluation than for training.
- **Do not set a rating cap**, and use at most a mild floor (for example both players ≥ 800-1000) **(our estimate)**. Data diversity drives low-temperature "transcendence", and capping at 1500 removed it [Zhang]. Karvonen used no filter at all. Rated games only, drop games with fewer than about 10 plies [Toshniwal], drop abandoned or timeout games (optional).

**Elo bucket scheme.**
- Use **100-point categorical buckets, clamped at ≤1000 and ≥2000 (12 buckets)** [Maia-2], or 200-point buckets if data per bucket is thin.
- Use **separate White-Elo and Black-Elo tokens** at the start of each game, sharing one embedding table [Maia-2 conditions on both players with a shared embedding].
- At play time, try setting our own side's token to the highest bucket (for example 2000+). Expect strength to vary with it [Karvonen's skill-vector intervention; Maia-2's 22% decision change].

**Expected move-prediction accuracy.**
- Human-move top-1: **Maia ~51-53%** at its 100-point band, with the first 10 plies and moves under 30 s excluded. **Maia-2 averages 53.25%.** Stockfish and Leela score 38-46% [Maia; Maia-2].
- A good sequence model at our scale should land around **45-52%** on the same protocol **(our estimate)**. Toshniwal's exact-ending-square accuracy (about 52-57%) is not comparable, because it is conditioned on the piece being given. Zhang's 22-30% top-1 is not directly comparable either, because its metric definition is unconfirmed.
- The legal-move rate before masking should be **≥99.5%** [Karvonen 99.6-99.8%]. Log it, even though masking guarantees legal play.

**Measuring Elo against Stockfish.**
- **Karvonen:** Stockfish 16 *skill level 0* at 0.1 s per move, anchored at about 1300 by self-play calibration (SF's own estimate is 1320). 1,000 games scored 1/0.5/0, with a 90-turn cap and centipawn adjudication (>100 cp counts as a win). Win rates were 46-70%. The Elo conversion is **not stated**; ~1400-1450 is our logistic-formula estimate against his "~1500" blog claim.
- **Zhang:** Stockfish 16.1 *levels 1/3/5* at 100 ms, calibrated against Lichess Maia bots at 1552/1842/2142. 100 games per level, **Glicko-2**, reported as R ± 2RD.
- **Our recommended protocol:**
  - Use a `UCI_LimitStrength` + `UCI_Elo` ladder, for example 1320 (the minimum in recent Stockfish versions, from memory, unverified here), 1400, 1500, 1600, 1800.
  - Play **≥200 games per rung with colours alternated**, at a fixed short time or node limit per move. Our model is argmax with no search, so its time does not matter.
  - Fit a single Elo by maximum likelihood over all rungs, or by Glicko-2 / BayesElo, and **report 95% CIs**.
  - Use a randomized or book-opening set to avoid duplicate games under argmax determinism. This matters because both sides can be deterministic.
  - Note that `UCI_Elo` is calibrated by Stockfish against an engine-rating scale (CCRL-like) at a specific time control, not against Lichess humans. Check the Stockfish docs for the current calibration. As a result, our "1500" is not directly comparable to Zhang's Maia-bot-calibrated levels or Karvonen's level-0 anchor; say this in the report.

**Could not verify / open items.**
- How Karvonen derived the "1500" figure.
- Zhang's context length and the definition of its top-1 metric.
- The Maia-2 optimizer and schedule.
- Nanda et al.'s venue.
- RoFormer's and Chinchilla's journal or conference venues.
- nanochat's exact architecture flags.
- The MobileLLM 125M layer count.
- Stockfish's current `UCI_Elo` range and calibration.
