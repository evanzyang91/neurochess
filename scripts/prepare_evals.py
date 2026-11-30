#!/usr/bin/env python3
"""Convert the Lichess evaluation database into training shards.

Source: https://database.lichess.org/#evals (lichess_db_eval.jsonl.zst), one
JSON object per position with Stockfish multi-PV evaluations.

Policy target: soft distribution over the PV first moves, weighted by how
close each one is to the best in win probability. Value target: win
probability of the best line for the side to move.

    python scripts/prepare_evals.py lichess_db_eval.jsonl.zst --out data/evals

Pass "-" to read from stdin (compressed or not), which lets you take the
first N positions without storing the whole download:
    curl -sL https://database.lichess.org/lichess_db_eval.jsonl.zst \\
        | python scripts/prepare_evals.py - --out data/evals --max-positions 30000000

--max-pieces keeps only simplified positions, for targeted fine-tuning:
    ... | python scripts/prepare_evals.py - --out data/endgames --max-pieces 6

Use --num-workers/--worker to split the file across processes:
    for i in 0 1 2 3; do python scripts/prepare_evals.py f.zst --out data/evals \
        --num-workers 4 --worker $i & done
"""
from __future__ import annotations

import argparse
import io
import math
import sys
import time
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.data import ShardWriter  # noqa: E402
from neurochess.encoding import cp_to_winprob, encode_board, move_to_index  # noqa: E402

try:
    import orjson
    loads = orjson.loads
except ImportError:  # pragma: no cover
    import json
    loads = json.loads


def _zstd_text(raw):
    # The Lichess dumps are many zstd frames back to back, with skippable
    # frames in between, so the reader must not stop at the first frame end.
    import zstandard
    reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(raw, read_across_frames=True)
    return io.TextIOWrapper(reader, encoding="utf-8")


def open_lines(path: str):
    if path == "-":
        raw = sys.stdin.buffer
        # JSON lines start with "{"; anything else is the compressed stream piped from curl.
        if raw.peek(1)[:1] != b"{":
            return _zstd_text(raw)
        return io.TextIOWrapper(raw, encoding="utf-8")
    if path.endswith(".zst"):
        return _zstd_text(open(path, "rb"))
    return open(path, encoding="utf-8")


def quick_piece_count(line: str) -> int | None:
    """Knights, bishops, rooks and queens on the board, read straight from the
    FEN text so that filtered-out lines never need a JSON parse."""
    i = line.find('"fen"')
    if i < 0:
        return None
    i = line.find('"', i + 5) + 1  # opening quote of the value, whatever the spacing
    j = line.find(" ", i)
    return sum(line.count(c, i, j) for c in "nbrqNBRQ")


def record_to_example(rec: dict, min_depth: int, temperature: float, white_pov: bool, max_k: int):
    """Returns (board, [policy indices], [probs], value) or None."""
    evals = rec.get("evals") or []
    best = None
    for ev in evals:
        if ev.get("pvs") and (best is None or (ev.get("depth", 0), len(ev["pvs"])) >
                              (best.get("depth", 0), len(best["pvs"]))):
            best = ev
    if best is None or best.get("depth", 0) < min_depth:
        return None
    try:
        board = chess.Board(rec["fen"] + " 0 1")
    except ValueError:
        return None

    idxs: list[int] = []
    wps: list[float] = []
    for pv in best["pvs"][:max_k]:
        line = pv.get("line")
        if not line:
            continue
        try:
            # Lines are in UCI_Chess960 notation (castling = king takes rook);
            # parse_uci normalises that for a standard board.
            move = board.parse_uci(line.split(" ", 1)[0])
        except ValueError:
            continue
        if "mate" in pv:
            wp = 1.0 if pv["mate"] > 0 else 0.0
        elif "cp" in pv:
            wp = cp_to_winprob(pv["cp"])
        else:
            continue
        if white_pov and not board.turn:
            wp = 1.0 - wp
        idx = move_to_index(move, board.turn)
        if idx not in idxs:
            idxs.append(idx)
            wps.append(wp)
    if not idxs:
        return None
    top = max(wps)
    weights = [math.exp((wp - top) / temperature) for wp in wps]
    total = sum(weights)
    order = sorted(range(len(idxs)), key=lambda i: -weights[i])
    return board, [idxs[i] for i in order], [weights[i] / total for i in order], top


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="evals")
    ap.add_argument("--min-depth", type=int, default=18)
    ap.add_argument("--temperature", type=float, default=0.02,
                    help="win-probability temperature for the soft policy target")
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--stm-pov", action="store_true",
                    help="treat scores as side-to-move relative (default: White's point of view, "
                         "as Lichess stores them). Check with --sanity on a few lines if unsure.")
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--skip-lines", type=int, default=0,
                    help="ignore this many lines at the start of the file (already used by an earlier run)")
    ap.add_argument("--min-pieces", type=int, default=-1,
                    help="keep only positions with at least this many knights, bishops, rooks and queens")
    ap.add_argument("--max-pieces", type=int, default=-1,
                    help="keep only positions with at most this many knights, bishops, rooks and "
                         "queens in total (6 matches the analysis script's endgame phase)")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=1 << 19)
    ap.add_argument("--sanity", type=int, default=0, help="print N decoded examples and exit")
    args = ap.parse_args()

    prefix = args.prefix if args.num_workers == 1 else f"{args.prefix}-w{args.worker}"
    writer = None if args.sanity else ShardWriter(args.out, prefix, k=args.max_k, shard_size=args.shard_size)
    t0 = time.time()
    n = 0
    for lineno, line in enumerate(open_lines(args.input)):
        if lineno < args.skip_lines or lineno % args.num_workers != args.worker:
            continue
        if args.max_pieces >= 0 or args.min_pieces >= 0:
            count = quick_piece_count(line)
            if count is None or count < args.min_pieces or (0 <= args.max_pieces < count):
                continue
        ex = record_to_example(loads(line), args.min_depth, args.temperature, not args.stm_pov, args.max_k)
        if ex is None:
            continue
        board, idxs, probs, value = ex
        if args.sanity:
            print(board.fen(), "| stm value %.3f |" % value, list(zip(idxs, [round(p, 3) for p in probs])))
            n += 1
            if n >= args.sanity:
                return
            continue
        tokens, meta = encode_board(board)
        writer.add(tokens, meta, idxs, probs, value)
        n += 1
        if n % 1_000_000 == 0:
            print(f"{n:,} positions from {lineno + 1:,} lines ({time.time() - t0:.0f}s)", flush=True)
        if args.max_positions and n >= args.max_positions:
            break
    if writer:
        writer.close()
        print(f"done: {n:,} positions -> {args.out}")


if __name__ == "__main__":
    main()
