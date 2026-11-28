#!/usr/bin/env bash
# Download the first $BYTES bytes of a Lichess monthly dump with parallel range requests.
# A prefix of a .zst stream is still readable: we simply stop at the last complete game.
set -euo pipefail
URL=${URL:-https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst}
OUT=${PGN:-/workspace/raw/lichess_2026-10_prefix.pgn.zst}
BYTES=${BYTES:-6000000000}
PARTS=${PARTS:-8}
if [ -f "$OUT.done" ]; then echo "already downloaded"; exit 0; fi
HAVE=0; [ -f "$OUT" ] && HAVE=$(stat -c %s "$OUT")
echo "have $HAVE bytes, want $BYTES in $PARTS parallel parts"
STEP=$(( (BYTES - HAVE + PARTS - 1) / PARTS ))
pids=()
for i in $(seq 0 $((PARTS - 1))); do
  START=$(( HAVE + i * STEP )); END=$(( START + STEP - 1 )); [ $END -ge $BYTES ] && END=$((BYTES - 1))
  curl -sS --retry 5 -r "$START-$END" -o "$OUT.part$i" "$URL" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
touch "$OUT"
for i in $(seq 0 $((PARTS - 1))); do cat "$OUT.part$i" >> "$OUT"; rm "$OUT.part$i"; done
ls -l "$OUT"; touch "$OUT.done"
