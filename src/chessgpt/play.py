"""Playing chess with the model: legal-move masking + "take the most likely move".

The model outputs a score (logit) for every token in the vocabulary, including illegal
moves and special tokens. To play, we

1. build the input  <bos> <W:elo> <B:elo> move1 move2 ...  from the game so far,
2. take the logits for the *next* token,
3. set every token that is not a legal move in this position to -infinity
   (python-chess tells us the legal moves), and
4. play the argmax (or sample with a temperature; the Elo ladder samples the first few
   plies of its opening book at temperature 1 for variety).

Run ``uv run chessgpt-play`` to play the released model in the terminal, or add ``--web``
for a clickable board in the browser (CPU is plenty fast). Without ``--checkpoint`` the
released weights are downloaded once from GitHub and cached; ``--checkpoint model.pt``
plays one of your own checkpoints instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import chess
import chess.svg
import torch
from torch import Tensor

from chessgpt.model import GPT, GPTConfig
from chessgpt.vocab import Vocab


def legal_move_mask(board: chess.Board, vocab: Vocab) -> Tensor:
    """Boolean vector over the vocabulary: True exactly for this position's legal moves."""
    mask = torch.zeros(vocab.size, dtype=torch.bool)
    for move in board.legal_moves:
        mask[vocab.token_to_id[move.uci()]] = True
    return mask


# The trained Stage 1 model, attached to a GitHub release (see README).
RELEASE_URL = "https://github.com/dewansa/undefined-ml/releases/download/stage1-model/chessgpt_full_fp16.pt"
RELEASE_SHA256 = "5100dc5332510cbdf75b0295c41ffecff57c0735edcec4b772a18f9be55d4945"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_release_checkpoint() -> Path:
    """Download the released checkpoint once (107 MB) and return its cached path.

    The file is checked against a fixed sha256, so a truncated or altered download is
    never loaded.
    """
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "chessgpt"
    path = cache / Path(RELEASE_URL).name
    if path.exists() and _sha256(path) == RELEASE_SHA256:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"downloading the trained model to {path}")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 1e6:5.0f} / {total / 1e6:.0f} MB", end="", file=sys.stderr)

    urllib.request.urlretrieve(RELEASE_URL, tmp, reporthook=progress)
    print(file=sys.stderr)
    if _sha256(tmp) != RELEASE_SHA256:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {RELEASE_URL}; try again")
    tmp.replace(path)
    return path


def load_model(checkpoint: str | Path, device: str = "cpu", weights_only: bool = False) -> tuple[GPT, Vocab]:
    # Full training checkpoints also hold Python/numpy RNG state, which needs
    # weights_only=False. Exported checkpoints (like the released one) are plain tensors, so
    # files from the internet are loaded with weights_only=True: no arbitrary unpickling.
    ckpt = torch.load(checkpoint, map_location=device, weights_only=weights_only)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, Vocab()


@dataclass
class ModelPlayer:
    model: GPT
    vocab: Vocab
    white_elo: int = 2000  # the ratings we *tell* the model the players have
    black_elo: int = 2000
    temperature: float = 0.0  # 0 = always the most likely legal move

    def prefix(self, board: chess.Board) -> list[int]:
        v = self.vocab
        ids = [v.bos_id, v.white_elo_id(self.white_elo), v.black_elo_id(self.black_elo)]
        return ids + [v.token_to_id[m.uci()] for m in board.move_stack]

    @torch.no_grad()
    def move_probabilities(self, board: chess.Board) -> Tensor:
        """Probability over the vocabulary for the next move, restricted to legal moves."""
        device = next(self.model.parameters()).device
        ids = self.prefix(board)[-self.model.cfg.max_seq_len :]
        logits = self.model(torch.tensor([ids], device=device))[0, -1].float().cpu()
        logits[~legal_move_mask(board, self.vocab)] = float("-inf")
        return torch.softmax(logits, dim=-1)

    def choose(self, board: chess.Board, temperature: float | None = None) -> chess.Move:
        t = self.temperature if temperature is None else temperature
        probs = self.move_probabilities(board)
        if t <= 0:
            idx = int(probs.argmax())
        else:
            p = probs.pow(1.0 / t)
            idx = int(torch.multinomial(p / p.sum(), 1))
        return chess.Move.from_uci(self.vocab.tokens[idx])

    def top_moves(self, board: chess.Board, k: int = 5) -> list[tuple[str, float]]:
        probs = self.move_probabilities(board)
        top = torch.topk(probs, k=min(k, board.legal_moves.count()))
        return [
            (board.san(chess.Move.from_uci(self.vocab.tokens[int(i)])), float(p))
            for p, i in zip(top.values, top.indices, strict=True)
        ]


# --- terminal play ---------------------------------------------------------------------


def play_terminal(player: ModelPlayer, human_color: chess.Color) -> None:
    board = chess.Board()
    while not board.is_game_over():
        print(board.unicode(invert_color=True, borders=True), "\n")
        if board.turn == human_color:
            text = input("your move (SAN like Nf3 or UCI like g1f3, 'quit'): ").strip()
            if text == "quit":
                return
            try:
                move = board.parse_san(text)
            except ValueError:
                try:
                    move = chess.Move.from_uci(text)
                    if move not in board.legal_moves:
                        raise ValueError
                except ValueError:
                    print("illegal move, try again")
                    continue
        else:
            top = ", ".join(f"{san} {p:.0%}" for san, p in player.top_moves(board))
            move = player.choose(board)
            print(f"model plays {board.san(move)}   (its top choices: {top})")
        board.push(move)
    print(board.unicode(invert_color=True, borders=True))
    print("game over:", board.result(), board.outcome())


# --- web play --------------------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ChessGPT live</title>
<style>body{font-family:system-ui;margin:24px;background:#111;color:#eee;display:flex;gap:32px}
#board svg{width:min(80vh,90vw);height:auto;cursor:pointer}#board svg *{pointer-events:none}#board svg rect.square{pointer-events:all}button,select{font-size:16px;margin:4px}
#info{max-width:420px}table{border-collapse:collapse}td{padding:2px 8px}.bar{background:#4a8;height:10px}
</style></head><body><div id="board"></div><div id="info"><h2>ChessGPT</h2>
<p>Click a piece, then a square. The model only ever saw move strings &mdash; never a board.</p>
<p>You play: <select id="color"><option value="w">White</option><option value="b">Black</option></select>
Model Elo token: <select id="elo"></select> <button onclick="newGame()">New game</button>
<button onclick="undo()">Undo</button></p><p id="status"></p><h3>Model's view of this position</h3>
<table id="probs"></table><p id="moves" style="font-family:monospace"></p></div>
<script>
let sel=null;
const eloSel=document.getElementById('elo');
for(const e of [1000,1200,1400,1600,1800,2000,2200,2400,2600]){const o=document.createElement('option');o.value=e;o.text=e;if(e==2000)o.selected=true;eloSel.appendChild(o);}
async function call(path,body){const r=await fetch(path,{method:'POST',body:JSON.stringify(body||{})});return r.json();}
function render(s){document.getElementById('board').innerHTML=s.svg;document.getElementById('status').textContent=s.status;
 document.getElementById('moves').textContent=s.uci.join(' ');
 document.getElementById('probs').innerHTML=s.top.map(([m,p])=>`<tr><td>${m}</td><td>${(p*100).toFixed(1)}%</td><td><div class="bar" style="width:${p*200}px"></div></td></tr>`).join('');
 document.querySelectorAll('#board svg .square').forEach(el=>{el.onclick=()=>click(el)});}
async function click(el){const sq=[...el.classList].find(c=>/^[a-h][1-8]$/.test(c));if(!sq)return;
 if(!sel||sq===sel){sel=(sq===sel)?null:sq;render(await call('/select',{square:sel}));}else{const m=sel+sq;const r=await call('/move',{uci:m});sel=r.selected||null;render(r);}}
async function newGame(){sel=null;render(await call('/new',{color:document.getElementById('color').value,elo:+eloSel.value}));}
async function undo(){sel=null;render(await call('/undo'));}
newGame();
</script></body></html>"""


class WebGame:
    def __init__(self, player: ModelPlayer) -> None:
        self.player = player
        self.board = chess.Board()
        self.human = chess.WHITE

    def state(self, selected: str | None = None) -> dict[str, object]:
        fill: dict[chess.Square, str] = {}
        if selected:
            sq = chess.parse_square(selected)
            fill[sq] = "#ffd70080"
            for m in self.board.legal_moves:
                if m.from_square == sq:
                    fill[m.to_square] = "#4a884480"
        last = self.board.peek() if self.board.move_stack else None
        svg = chess.svg.board(
            self.board, flipped=self.human == chess.BLACK, lastmove=last, fill=fill, size=560
        )
        status = "game over: " + self.board.result() if self.board.is_game_over() else "your move"
        top = [] if self.board.is_game_over() else self.player.top_moves(self.board, 8)
        return {
            "svg": svg,
            "status": status,
            "top": top,
            "uci": [m.uci() for m in self.board.move_stack],
            "selected": selected,
        }

    def model_reply(self) -> None:
        if not self.board.is_game_over() and self.board.turn != self.human:
            self.board.push(self.player.choose(self.board))

    def handle(self, path: str, body: dict[str, object]) -> dict[str, object]:
        if path == "/new":
            self.board = chess.Board()
            self.human = chess.WHITE if body.get("color", "w") == "w" else chess.BLACK
            elo = int(str(body.get("elo", 2000)))
            self.player.white_elo = self.player.black_elo = elo
            self.model_reply()
        elif path == "/select":
            square = body.get("square")
            return self.state(str(square) if square else None)
        elif path == "/move":
            uci = str(body["uci"])
            try:
                move = chess.Move.from_uci(uci)
                if move not in self.board.legal_moves:  # auto-queen promotions
                    move = chess.Move.from_uci(uci + "q")
            except ValueError:  # e.g. "e2e2"
                return self.state()
            target = self.board.piece_at(chess.parse_square(uci[2:4]))
            if move not in self.board.legal_moves and target and target.color == self.human:
                return self.state(uci[2:4])  # clicked another own piece: select it instead
            if move in self.board.legal_moves and self.board.turn == self.human:
                self.board.push(move)
                self.model_reply()
        elif path == "/undo":
            for _ in range(2):
                if self.board.move_stack:
                    self.board.pop()
            self.model_reply()
        return self.state()


def serve_web(player: ModelPlayer, port: int) -> None:
    game = WebGame(player)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._send(PAGE.encode(), "text/html")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            self._send(json.dumps(game.handle(self.path, body)).encode(), "application/json")

        def _send(self, data: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    print(f"open http://localhost:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description="Play against a ChessGPT checkpoint.")
    p.add_argument(
        "--checkpoint",
        help="a local .pt file; default: download the released model (107 MB, cached)",
    )
    p.add_argument("--elo", type=int, default=2000, help="rating token given to both players")
    p.add_argument("--color", choices=["white", "black"], default="white", help="your color")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--web", action="store_true", help="serve a clickable board on localhost")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.checkpoint:
        model, vocab = load_model(args.checkpoint)
    else:
        model, vocab = load_model(download_release_checkpoint(), weights_only=True)
    player = ModelPlayer(model, vocab, args.elo, args.elo, args.temperature)
    if args.web:
        serve_web(player, args.port)
    else:
        play_terminal(player, chess.WHITE if args.color == "white" else chess.BLACK)


if __name__ == "__main__":
    main()
