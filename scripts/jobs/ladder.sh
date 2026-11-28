#!/usr/bin/env bash
# Elo ladder vs Stockfish. Needs CKPT; optional NAME, LEVELS, COND, GAMES, WORKERS, DEVICE.
set -uo pipefail
PUB=/workspace/public; SF_DIR=/workspace/stockfish; mkdir -p "$PUB/ladder" "$SF_DIR"
LOG="$PUB/ladder/setup.log"
SF="$SF_DIR/stockfish/stockfish-ubuntu-x86-64-avx2"  # official Stockfish 17.1 release binary
URL=https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-avx2.tar
for attempt in 1 2 3; do
  [ -x "$SF" ] && break
  echo "download attempt $attempt $(date -u)" >> "$LOG"
  curl -sSL --fail --retry 3 -o "$SF_DIR/sf.tar" "$URL" >> "$LOG" 2>&1 && tar xf "$SF_DIR/sf.tar" -C "$SF_DIR" >> "$LOG" 2>&1
  ls -la "$SF_DIR" "$SF_DIR/stockfish" >> "$LOG" 2>&1
  sleep 5
done
if [ ! -x "$SF" ]; then  # fallback: Ubuntu's packaged Stockfish (version recorded below)
  echo "official binary unavailable, falling back to apt" >> "$LOG"
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq stockfish) >> "$LOG" 2>&1
  SF=$(command -v stockfish || ls /usr/games/stockfish 2>/dev/null)
fi
[ -n "$SF" ] && [ -x "$SF" ] || { echo "no stockfish" >> "$LOG"; exit 1; }
echo "using $SF" >> "$LOG"
echo "uci" | "$SF" | head -1 > "$PUB/stockfish_version.txt"
uv run chessgpt-ladder --checkpoint "$CKPT" --stockfish "$SF" --levels "${LEVELS:-1500,1320,1700,1900}" \
  --cond-elos "${COND:-2000}" --games "${GAMES:-100}" --workers "${WORKERS:-8}" --device "${DEVICE:-cpu}" \
  --out "$PUB/ladder/${NAME:-ladder}.json" > "$PUB/ladder/${NAME:-ladder}.log" 2>&1
