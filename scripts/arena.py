#!/usr/bin/env python3
"""Play matches to measure strength.

Against Stockfish with a capped rating (gives an absolute estimate):
    python scripts/arena.py --weights runs/base/best.pt \
        --opponent /usr/bin/stockfish --opponent-elo 2200 --games 100 --movetime 1.0

Against another checkpoint (did this training run help?):
    python scripts/arena.py --weights new.pt --opponent-weights old.pt --games 200 --nodes 400

Stockfish's UCI_Elo scale is anchored to engine rating lists at long time
controls, so treat the number as a consistent yardstick, not as a Lichess
rating. The only way to get a Lichess rating is to play rated games there.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.evaluator import Evaluator  # noqa: E402
from neurochess.mcts import MCTS, SearchConfig  # noqa: E402

# Short, balanced opening stems so games do not repeat.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5", "e2e4 e7e5 g1f3 b8c6 f1c4", "e2e4 c7c5 g1f3 d7d6 d2d4",
    "e2e4 c7c5 g1f3 b8c6 d2d4", "e2e4 e7e6 d2d4 d7d5 b1c3", "e2e4 c7c6 d2d4 d7d5 b1c3",
    "d2d4 d7d5 c2c4 e7e6 b1c3", "d2d4 d7d5 c2c4 c7c6 g1f3", "d2d4 g8f6 c2c4 g7g6 b1c3",
    "d2d4 g8f6 c2c4 e7e6 g1f3", "c2c4 e7e5 b1c3 g8f6 g1f3", "g1f3 d7d5 g2g3 g8f6 f1g2",
    "e2e4 e7e5 g1f3 g8f6 f3e5", "e2e4 d7d6 d2d4 g8f6 b1c3", "d2d4 g8f6 c1g5 e7e6 e2e4",
    "e2e4 c7c5 b1c3 b8c6 g2g3",
]


class NetPlayer:
    def __init__(self, weights: str, device: str, nodes: int | None, movetime: float | None, batch: int):
        self.mcts = MCTS(Evaluator.from_checkpoint(weights, device or None), SearchConfig(batch_size=batch))
        self.nodes, self.movetime = nodes, movetime

    def new_game(self) -> None:
        self.mcts.reset()

    def play(self, board: chess.Board) -> chess.Move:
        return self.mcts.search(board, nodes=self.nodes, movetime=self.movetime).move

    def close(self) -> None:
        pass


class UciPlayer:
    def __init__(self, path: str, elo: int | None, movetime: float, threads: int = 1):
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        opts: dict = {"Threads": threads}
        if elo:
            opts.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
        self.engine.configure(opts)
        self.limit = chess.engine.Limit(time=movetime)

    def new_game(self) -> None:
        pass

    def play(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, self.limit).move

    def close(self) -> None:
        self.engine.quit()


def elo_from_score(score: float, n: int) -> tuple[float, float]:
    """Elo difference and an approximate 95% half-width."""
    s = min(max(score, 0.5 / n), 1 - 0.5 / n)
    elo = -400 * math.log10(1 / s - 1)
    se = math.sqrt(s * (1 - s) / n)
    lo = -400 * math.log10(1 / max(s - 1.96 * se, 1e-3) - 1)
    hi = -400 * math.log10(1 / min(s + 1.96 * se, 1 - 1e-3) - 1)
    return elo, (hi - lo) / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--opponent", default="", help="path to a UCI engine such as Stockfish")
    ap.add_argument("--opponent-elo", type=int, default=0, help="UCI_Elo cap for the opponent")
    ap.add_argument("--opponent-weights", default="", help="another neurochess checkpoint")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=0, help="simulations per move for our side")
    ap.add_argument("--movetime", type=float, default=1.0, help="seconds per move (both sides)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--pgn", default="", help="append games to this PGN file")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    nodes = args.nodes or None
    movetime = None if nodes else args.movetime
    ours = NetPlayer(args.weights, args.device, nodes, movetime, args.batch_size)
    if args.opponent_weights:
        theirs = NetPlayer(args.opponent_weights, args.device, nodes, movetime, args.batch_size)
        their_name = Path(args.opponent_weights).stem
    elif args.opponent:
        theirs = UciPlayer(args.opponent, args.opponent_elo or None, args.movetime)
        their_name = f"{Path(args.opponent).name}" + (f"@{args.opponent_elo}" if args.opponent_elo else "")
    else:
        ap.error("give --opponent or --opponent-weights")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(OPENINGS))
    w = d = l = 0
    try:
        for g in range(args.games):
            # each opening is played twice, once with each colour
            opening = OPENINGS[order[(g // 2) % len(OPENINGS)]]
            we_are_white = g % 2 == 0
            board = chess.Board()
            for uci in opening.split():
                board.push_uci(uci)
            ours.new_game()
            theirs.new_game()
            while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                player = ours if board.turn == we_are_white else theirs
                board.push(player.play(board))
            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                d += 1
            elif outcome.winner == we_are_white:
                w += 1
            else:
                l += 1
            n = w + d + l
            elo, margin = elo_from_score((w + 0.5 * d) / n, n)
            print(f"game {n}: +{w} ={d} -{l}  score {(w + 0.5 * d) / n:.3f}  "
                  f"elo diff {elo:+.0f} +/- {margin:.0f}", flush=True)
            if args.pgn:
                game = chess.pgn.Game.from_board(board)
                game.headers["White"] = "neurochess" if we_are_white else their_name
                game.headers["Black"] = their_name if we_are_white else "neurochess"
                game.headers["Result"] = board.result(claim_draw=True)
                with open(args.pgn, "a") as f:
                    print(game, file=f, end="\n\n")
    finally:
        ours.close()
        theirs.close()

    n = w + d + l
    if n:
        elo, margin = elo_from_score((w + 0.5 * d) / n, n)
        print(f"\nvs {their_name}: +{w} ={d} -{l} over {n} games, elo diff {elo:+.0f} +/- {margin:.0f}")
        if args.opponent_elo:
            print(f"estimated rating on Stockfish's UCI_Elo scale: {args.opponent_elo + elo:.0f}")


if __name__ == "__main__":
    main()
