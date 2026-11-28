#!/usr/bin/env bash
# Download the first $BYTES bytes of a Lichess monthly dump with parallel range requests.
# A prefix of a .zst stream is still readable: we simply stop at the last complete game.
# Each part is resumed until it has exactly the expected size (the server sometimes
# answers a parallel request with an error; --fail stops that error page being saved).
set -uo pipefail
URL=${URL:-https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst}
OUT=${PGN:-/workspace/raw/lichess_2026-10_prefix.pgn.zst}
BYTES=${BYTES:-6000000000}
PARTS=${PARTS:-8}
# Repair: an earlier buggy run marked an incomplete file as done. Cut it back to the
# last known-good prefix and download the rest again.
if [ -f "$OUT.done" ] && [ "$(stat -c %s "$OUT")" -ne "$BYTES" ] && [ -n "${REPAIR_TRUNCATE:-}" ]; then
  echo "repair: truncating $OUT to $REPAIR_TRUNCATE"; truncate -s "$REPAIR_TRUNCATE" "$OUT"; rm -f "$OUT.done" "$OUT".part*
fi
if [ -f "$OUT.done" ]; then echo "already downloaded"; exit 0; fi
HAVE=0; [ -f "$OUT" ] && HAVE=$(stat -c %s "$OUT")
echo "have $HAVE bytes, want $BYTES in $PARTS parallel parts"
STEP=$(( (BYTES - HAVE + PARTS - 1) / PARTS ))

fetch_part() {  # resume part $1 until complete
  local i=$1 start end want got f
  start=$(( HAVE + i * STEP )); end=$(( start + STEP - 1 )); [ $end -ge $BYTES ] && end=$((BYTES - 1))
  want=$(( end - start + 1 )); f="$OUT.part$i"
  for attempt in $(seq 1 60); do
    got=0; [ -f "$f" ] && got=$(stat -c %s "$f")
    if [ "$got" -gt "$want" ] || [ "$got" -lt 65536 ]; then rm -f "$f"; got=0; fi  # tiny file = saved error page
    [ "$got" -eq "$want" ] && { echo "part $i ok ($want bytes)"; return 0; }
    # --speed-limit/--speed-time: give up on a stalled connection after 15 s and reconnect
    curl -sS --fail --speed-limit 300000 --speed-time 15 -r "$(( start + got ))-$end" "$URL" >> "$f" || sleep 2
  done
  echo "part $i FAILED"; return 1
}

pids=()
for i in $(seq 0 $((PARTS - 1))); do fetch_part "$i" & pids+=($!); sleep 1; done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok -eq 1 ] || { echo "download failed"; exit 1; }
touch "$OUT"
for i in $(seq 0 $((PARTS - 1))); do cat "$OUT.part$i" >> "$OUT" && rm "$OUT.part$i"; done
ls -l "$OUT"; touch "$OUT.done"
