#!/usr/bin/env bash
# Elo ladder vs Stockfish (CPU only). Needs $CKPT.
set -uo pipefail
PUB=/workspace/public; SF_DIR=/workspace/stockfish
if [ ! -x "$SF_DIR/stockfish" ]; then
  mkdir -p "$SF_DIR" && cd "$SF_DIR"
  curl -sSL -o sf.tar https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-avx2.tar
  tar xf sf.tar && cp stockfish/stockfish-ubuntu-x86-64-avx2 "$SF_DIR/stockfish" && cd /root/code
fi
echo "uci" | "$SF_DIR/stockfish" | head -3 > "$PUB/stockfish_version.txt"
W=$(( $(nproc) - 1 ))
uv run chessgpt-ladder --checkpoint "$CKPT" --stockfish "$SF_DIR/stockfish" --levels "${LEVELS:-1320,1500,1700,1900}" \
  --cond-elos "${COND:-2000}" --games "${GAMES:-100}" --workers "$W" --out "$PUB/ladder/${NAME:-ladder}.json"
echo "ladder done" > "$PUB/stage_ladder_${NAME:-ladder}_done"
