#!/usr/bin/env bash
# Elo ladder vs Stockfish. Needs CKPT; optional NAME, LEVELS, COND, GAMES, WORKERS, DEVICE.
set -uo pipefail
PUB=/workspace/public; SF_DIR=/workspace/stockfish; mkdir -p "$PUB/ladder" "$SF_DIR"
SF="$SF_DIR/stockfish/stockfish-ubuntu-x86-64-avx2"  # official Stockfish 17.1 release binary
if [ ! -x "$SF" ]; then
  curl -sSL --fail -o "$SF_DIR/sf.tar" \
    https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-avx2.tar || exit 1
  tar xf "$SF_DIR/sf.tar" -C "$SF_DIR" || exit 1
fi
echo "uci" | "$SF" | head -1 > "$PUB/stockfish_version.txt"
uv run chessgpt-ladder --checkpoint "$CKPT" --stockfish "$SF" --levels "${LEVELS:-1500,1320,1700,1900}" \
  --cond-elos "${COND:-2000}" --games "${GAMES:-100}" --workers "${WORKERS:-8}" --device "${DEVICE:-cpu}" \
  --out "$PUB/ladder/${NAME:-ladder}.json" > "$PUB/ladder/${NAME:-ladder}.log" 2>&1
