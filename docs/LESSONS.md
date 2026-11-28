# Lessons learned

Kept up to date during the run. Each entry: what happened, why, and what to tell students.

## Infrastructure

1. **Check what your credentials can actually do, before you plan around them.**
   - Our Runpod key could create pods but not run commands in them, and could not read
     billing.
   - Fix: make each pod run a job script from the repo at start-up, serve its outputs
     read-only over HTTP, and track spend as price × uptime.
   - *For students:* a training job should be launchable as one non-interactive command
     with everything in files. If it can't run without your hands on a terminal, it can't
     run while you sleep.

2. **A download script that doesn't check HTTP status will happily save error pages as
   data.**
   - 3 of 8 parallel range requests to the Lichess server were refused, and `curl` without
     `--fail` wrote the 162-byte error body into the part file. The script then
     concatenated it into the 4 GB archive, so the decompressor would have stopped at the
     first error and silently given us only a fifth of the data.
   - Caught by looking at part-file sizes in the status page. Fixed with `--fail`, per-part
     size checks and resume, and fewer parallel connections.
   - *For students:* verify sizes and checksums of anything you download. "No error
     message" is not "correct".

3. **Restarting a container kills the job, but not the files it was writing.**
   - Our first fix arrived seconds after the buggy script had already merged the bad
     file. We needed a repair step (truncate to the last known-good byte) rather than a
     simple re-run.

4. **Installing a CUDA PyTorch into a network volume is slow the first time (minutes), but
   it makes every pod restart fast afterwards.**
   - Worth it when you expect restarts, and we restarted pods several times.

## Engineering

5. **Ask a fresh pair of eyes, early.**
   - Two independent AI reviewers, given only the files, both found the same critical bug
     before a single GPU step ran: batches with a fixed number of games would have needed
     100+ GB of activations whenever the batch contained long games.
   - Batching by token budget fixed it.
   - *For students:* memory scales with batch × sequence length, so plan for the
     *largest* batch, not the average one.

6. **Plan with steady-state throughput, not wall-clock averages that include compilation.**
   - The first version of our planner would have used only about half of the GPU time we
     had paid for.

7. **Make long jobs restartable at every level.**
   - Training checkpoints hold the model, optimizer, step, position in the data and RNG
     state.
   - The pipeline leaves marker files per stage, and the chosen hyperparameters are saved,
     so a restart neither redoes work nor silently changes the schedule.

8. **Pre-commit checks only help if a failure stops the commit.**
   - Once we piped `check.sh` into `tail` and chained `git commit` with `&&`. The pipeline's
     exit status was `tail`'s, so a commit with a type error went in (ccd56af, fixed in the
     next commit).
   - *For students:* `set -o pipefail`, or don't pipe the gate.

9. **The first GPU minute found a bug that no local test did.**
   - The job script passed `--set data.path="/dev/shm/partial"` through `eval`, which
     stripped the quotes. The config parser then rejected the bare path, and the smoke
     test died at start-up while the H100 billed.
   - Fixed by accepting bare strings, with a unit test. The exact shell invocation was
     then rehearsed locally before the restart.
   - *For students:* run the exact launch command on a tiny config locally, not just the
     Python entry point.

## Modelling

10. **A 1M-parameter model on a laptop CPU learns a lot in 3 minutes.**
   - In 1,500 steps it went from 0% to 62% legal top moves and 19% agreement with the human
     move.
   - It learns openings first: 99% legal in the first 10 plies versus 32–41% after
     ply 60 (`runs/dev-cpu`). That ordering is the lecture's story in miniature.
   - Its self-play samples already contain real opening theory, such as a Sicilian with
     g6 (an Accelerated Dragon setup), before it can track a full game.

11. **Smoke-test throughput underestimated the full run by a third.**
    - The smoke test ran 300 steps on a 2M-game snapshot: 456K tokens/s at 24% padding,
      with two compile pauses.
    - The full run settled at about 690K tokens/s at 15% padding, so the planned 40K steps
      take about 86 minutes, not 114.
    - *For students:* measure throughput over a longer window, on the same data, before
      fixing a schedule. Or define the schedule by wall-clock time, not steps.

12. **The model learned to resign.**
    - Unmasked self-play games end with `<eos>` in positions that are not checkmate, because
      most human games end by resignation or timeout.
    - The legal-move mask makes this harmless at play time, but it is a nice example of a
      language model learning the *distribution of the data*, not the rules of chess.

(More entries will be added from the full run and the ladder.)
