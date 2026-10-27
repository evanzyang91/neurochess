#!/usr/bin/env python3
"""Convert Lichess PGN dumps (.pgn or .pgn.zst) into training shards.

Policy target: the move played. Value target: the game result, blended with
the Stockfish evaluation when the game carries [%eval] annotations.

Games are filtered on headers *before* the moves are parsed, so skipping the
bulk of a monthly dump is cheap.

    python scripts/prepare_pgn.py lichess_db_standard_rated_2026-09.pgn.zst \
        --out data/games --min-elo 2200 --min-base 180
"""
from __future__ import annotations

import argparse
import io
import random
import re
import sys
import time
from pathlib import Path

import chess
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.data import ShardWriter  # noqa: E402
from neurochess.encoding import cp_to_winprob, encode_board, move_to_index  # noqa: E402

HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def open_text(path: str):
    if path == "-":
        return sys.stdin
    if path.endswith(".zst"):
        import zstandard
        fh = open(path, "rb")
        reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def iter_games(handle):
    """Yield (headers dict, movetext) without parsing the moves."""
    headers: dict[str, str] = {}
    moves: list[str] = []
    in_moves = False
    for line in handle:
        if line.startswith("["):
            if in_moves:
                yield headers, "".join(moves)
                headers, moves, in_moves = {}, [], False
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            in_moves = True
            moves.append(line)
    if headers and moves:
        yield headers, "".join(moves)


def keep(h: dict[str, str], args) -> bool:
    if h.get("Result") not in RESULTS:
        return False
    if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
        return False
    if h.get("Termination", "Normal") not in args.terminations:
        return False
    try:
        if min(int(h["WhiteElo"]), int(h["BlackElo"])) < args.min_elo:
            return False
        base = int(h.get("TimeControl", "0+0").split("+")[0])
    except (KeyError, ValueError):
        return False
    if base < args.min_base:
        return False
    if args.no_bots and ("BOT" in (h.get("WhiteTitle"), h.get("BlackTitle"))):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="games")
    ap.add_argument("--min-elo", type=int, default=2200, help="both players at least this rating")
    ap.add_argument("--min-base", type=int, default=180, help="minimum base time in seconds")
    ap.add_argument("--terminations", nargs="+", default=["Normal"],
                    help='add "Time forfeit" to keep flagged games (noisier value targets)')
    ap.add_argument("--no-bots", action="store_true")
    ap.add_argument("--require-eval", action="store_true", help="only games with [%%eval] annotations")
    ap.add_argument("--eval-weight", type=float, default=0.7,
                    help="weight of the Stockfish eval vs the game result in the value target")
    ap.add_argument("--sample", type=float, default=1.0, help="keep each position with this probability")
    ap.add_argument("--min-ply", type=int, default=0)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=1 << 19)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    writer = ShardWriter(args.out, args.prefix, k=1, shard_size=args.shard_size)
    seen = kept = 0
    t0 = time.time()
    for path in args.inputs:
        for headers, movetext in iter_games(open_text(path)):
            seen += 1
            if seen % 200_000 == 0:
                print(f"{seen:,} games seen, {kept:,} kept, {writer.total:,} positions "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if not keep(headers, args):
                continue
            has_eval = "%eval" in movetext
            if args.require_eval and not has_eval:
                continue
            game = chess.pgn.read_game(io.StringIO(movetext))
            if game is None or game.errors:
                continue
            white_score = RESULTS[headers["Result"]]
            node = game
            board = game.board()
            ply = 0
            while node.variations:
                nxt = node.variations[0]
                move = nxt.move
                if ply >= args.min_ply and (args.sample >= 1.0 or rng.random() < args.sample):
                    outcome = white_score if board.turn else 1.0 - white_score
                    value = outcome
                    if has_eval and ply > 0:
                        ev = node.eval()
                        if ev is not None:
                            pov = ev.pov(board.turn)
                            if pov.is_mate():
                                wp = 1.0 if pov.mate() > 0 else 0.0
                            else:
                                wp = cp_to_winprob(pov.score())
                            value = args.eval_weight * wp + (1.0 - args.eval_weight) * outcome
                    tokens, meta = encode_board(board)
                    writer.add(tokens, meta, [move_to_index(move, board.turn)], [1.0], value)
                board.push(move)
                node = nxt
                ply += 1
            kept += 1
            if args.max_games and kept >= args.max_games:
                break
        if args.max_games and kept >= args.max_games:
            break
    writer.close()
    print(f"done: {seen:,} games seen, {kept:,} kept, {writer.total:,} positions -> {args.out}")


if __name__ == "__main__":
    main()
