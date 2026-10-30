#!/usr/bin/env python3
"""Generate a small PGN of weak-but-not-random games, to smoke-test the
pipeline without downloading anything. The "player" grabs material greedily
with some noise; a network trained on this learns to capture, nothing more.

    python scripts/make_toy_pgn.py --games 300 --out data/toy.pgn
"""
from __future__ import annotations

import argparse
import random

import chess
import chess.pgn

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def pick(board: chess.Board, rng: random.Random) -> chess.Move:
    best, best_score = None, -1e9
    for move in board.legal_moves:
        score = rng.random() * 0.9
        victim = board.piece_type_at(move.to_square)
        if victim:
            score += VALUE[victim]
        if move.promotion:
            score += VALUE[move.promotion]
        board.push(move)
        if board.is_checkmate():
            score += 100
        elif board.is_attacked_by(board.turn, move.to_square):
            score -= VALUE[board.piece_type_at(move.to_square)] * 0.9
        board.pop()
        if score > best_score:
            best, best_score = move, score
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--out", default="data/toy.pgn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    with open(args.out, "w") as f:
        for g in range(args.games):
            board = chess.Board()
            while not board.is_game_over(claim_draw=True) and board.ply() < 160:
                board.push(pick(board, rng))
            result = board.result(claim_draw=True)
            if result == "*":
                balance = sum(VALUE[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
                result = "1-0" if balance > 2 else "0-1" if balance < -2 else "1/2-1/2"
            game = chess.pgn.Game.from_board(board)
            game.headers.update({"Event": "Toy", "Site": f"toy/{g}", "Result": result, "WhiteElo": "2500",
                                 "BlackElo": "2500", "TimeControl": "600+0", "Termination": "Normal"})
            print(game, file=f, end="\n\n")


if __name__ == "__main__":
    main()
