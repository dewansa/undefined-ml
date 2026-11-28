"""Reading Lichess PGN dumps: split into games, filter, and convert SAN moves to UCI.

A Lichess game in the dump looks like::

    [Event "Rated Blitz game"]
    [White "alice"] ...
    [WhiteElo "1834"]
    [TimeControl "180+2"]
    [Termination "Normal"]

    1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 ... 1-0

The moves are in SAN ("Nf3", "exd5", "O-O"). The model wants UCI ("g1f3", "e4d5",
"e1g1"), and converting needs the board position, so we replay each game with
python-chess. That's the slow part, so ``prepare_data.py`` runs it in parallel.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from dataclasses import dataclass

import chess
import zstandard

HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
COMMENT_RE = re.compile(r"\{[^}]*\}")  # { [%clk 0:03:00] } and friends
MOVE_NUMBER_RE = re.compile(r"^\d+\.(\.\.)?$")  # "12." or "12..."
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


@dataclass(frozen=True)
class RawGame:
    """One game as text: its header tags and its movetext (still SAN)."""

    headers: dict[str, str]
    movetext: str


@dataclass(frozen=True)
class FilterConfig:
    """Which games to keep. See docs/DECISIONS.md for why each rule exists."""

    min_base_seconds_plus_40_increments: int = 180  # drops bullet (Lichess: < 180 s)
    allowed_terminations: tuple[str, ...] = ("Normal", "Time forfeit")
    min_plies: int = 10
    min_rating: int = 0  # applied at training time instead; keep everything here


def iter_pgn_text(path: str) -> Iterator[str]:
    """Yield lines of a .pgn or .pgn.zst file (streaming; works on truncated .zst files)."""
    if path.endswith(".zst"):
        with open(path, "rb") as fh:  # noqa: PTH123 - binary stream for zstd
            reader = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            try:
                yield from text
            except zstandard.ZstdError:
                return  # a truncated download ends mid-frame; everything before is fine
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:  # noqa: PTH123
            yield from fh


def iter_raw_games(lines: Iterator[str]) -> Iterator[RawGame]:
    """Group lines into games: a block of [Tag "value"] lines, a blank line, movetext."""
    headers: dict[str, str] = {}
    movetext: list[str] = []
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            if movetext:  # a new header after movetext means a new game began
                yield RawGame(headers, " ".join(movetext))
                headers, movetext = {}, []
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line:
            movetext.append(line)
    if movetext:
        yield RawGame(headers, " ".join(movetext))


def estimated_duration_seconds(time_control: str) -> int | None:
    """Lichess's own rule: base + 40 * increment. '180+2' -> 260. '-' (correspondence) -> None."""
    if "+" not in time_control:
        return None
    base, inc = time_control.split("+", 1)
    try:
        return int(base) + 40 * int(inc)
    except ValueError:
        return None


def header_reject_reason(headers: dict[str, str], cfg: FilterConfig) -> str | None:
    """Cheap checks that only need the headers. Returns why a game is dropped, or None."""
    if "Rated" not in headers.get("Event", ""):
        return "not_rated"
    duration = estimated_duration_seconds(headers.get("TimeControl", "-"))
    if duration is None or duration < cfg.min_base_seconds_plus_40_increments:
        return "bullet_or_unknown_time_control"
    if headers.get("Termination", "") not in cfg.allowed_terminations:
        return "termination"  # Abandoned, Rules infraction, Unterminated
    try:
        white, black = int(headers["WhiteElo"]), int(headers["BlackElo"])
    except (KeyError, ValueError):
        return "missing_rating"
    if min(white, black) < cfg.min_rating:
        return "rating"
    return None


def san_tokens(movetext: str) -> list[str]:
    """'1. e4 { [%clk ..] } 1... e5 2. Nf3?! 1-0' -> ['e4', 'e5', 'Nf3']."""
    text = COMMENT_RE.sub(" ", movetext)
    out: list[str] = []
    for tok in text.split():
        if MOVE_NUMBER_RE.match(tok) or tok in RESULTS or tok.startswith("$"):
            continue
        if tok[0].isdigit() and "." in tok:  # "1.e4" written without a space
            tok = tok.split(".")[-1]
            if not tok:
                continue
        out.append(tok.rstrip("!?"))
    return out


def san_to_uci(sans: list[str]) -> list[str]:
    """Replay the game on a board and write each move in UCI. Raises ValueError if illegal."""
    board = chess.Board()
    uci: list[str] = []
    for san in sans:
        move = board.parse_san(san)
        uci.append(move.uci())
        board.push(move)
    return uci


@dataclass(frozen=True)
class ParsedGame:
    moves: list[str]  # UCI
    white_elo: int
    black_elo: int
    duration_seconds: int
    site: str  # lichess URL, used to split train/val by game


def parse_game(game: RawGame, cfg: FilterConfig) -> ParsedGame | str:
    """Filter and convert one game. Returns a ParsedGame or the reason it was dropped."""
    reason = header_reject_reason(game.headers, cfg)
    if reason is not None:
        return reason
    sans = san_tokens(game.movetext)
    if len(sans) < cfg.min_plies:
        return "too_short"
    try:
        moves = san_to_uci(sans)
    except ValueError:
        return "illegal_or_unparseable"
    h = game.headers
    return ParsedGame(
        moves=moves,
        white_elo=int(h["WhiteElo"]),
        black_elo=int(h["BlackElo"]),
        duration_seconds=estimated_duration_seconds(h["TimeControl"]) or 0,
        site=h.get("Site", ""),
    )
