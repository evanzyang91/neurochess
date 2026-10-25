"""Board and move encoding.

Everything is expressed from the side to move's point of view: when Black is
to move the board is flipped vertically (square ^ 56) and colours are swapped,
so the network only ever sees "my pieces moving up the board".

Position
    tokens : uint8[64]  piece code per square
             0 empty, 1-6 own P N B R Q K, 7-12 opponent P N B R Q K
    meta   : uint8[3]   [castling bits, en-passant square (64 = none),
                         halfmove clock (capped at 255)]
             castling bits: 1 own O-O, 2 own O-O-O, 4 opp O-O, 8 opp O-O-O

Policy (4288 logits)
    0..4095     from_square * 64 + to_square. A pawn reaching the last rank
                through one of these indices promotes to a queen.
    4096..4287  under-promotions:
                4096 + (from_file * 8 + to_file) * 3 + {0: N, 1: B, 2: R}
"""
from __future__ import annotations

import math

import chess
import numpy as np

NUM_PIECE_CODES = 13
NO_EP = 64
NUM_FROM_TO = 64 * 64
NUM_UNDERPROMO = 8 * 8 * 3
POLICY_SIZE = NUM_FROM_TO + NUM_UNDERPROMO
META_SIZE = 3

# Lichess' centipawn -> win probability curve (https://lichess.org/page/accuracy)
_WP_K = 0.00368208


def cp_to_winprob(cp: float) -> float:
    """Expected score in [0, 1] for the side the centipawn score refers to."""
    return 1.0 / (1.0 + math.exp(-_WP_K * cp))


def winprob_to_cp(wp: float) -> int:
    wp = min(max(wp, 1e-4), 1.0 - 1e-4)
    return int(round(-math.log(1.0 / wp - 1.0) / _WP_K))


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    f, t = move.from_square, move.to_square
    if not turn:
        f ^= 56
        t ^= 56
    p = move.promotion
    if p is not None and p != chess.QUEEN:
        return NUM_FROM_TO + ((f & 7) * 8 + (t & 7)) * 3 + (p - chess.KNIGHT)
    return f * 64 + t


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of :func:`move_to_index`. Needs the board to recognise queen
    promotions, which share an index with ordinary pawn moves."""
    flip = 0 if board.turn else 56
    if index >= NUM_FROM_TO:
        rest, piece = divmod(index - NUM_FROM_TO, 3)
        from_file, to_file = divmod(rest, 8)
        f = (48 + from_file) ^ flip
        t = (56 + to_file) ^ flip
        return chess.Move(f, t, promotion=chess.KNIGHT + piece)
    f, t = divmod(index, 64)
    f ^= flip
    t ^= flip
    promotion = None
    if board.piece_type_at(f) == chess.PAWN and chess.square_rank(t) in (0, 7):
        promotion = chess.QUEEN
    return chess.Move(f, t, promotion=promotion)


def legal_move_indices(board: chess.Board, moves: list[chess.Move]) -> np.ndarray:
    turn = board.turn
    return np.fromiter((move_to_index(m, turn) for m in moves), dtype=np.int64, count=len(moves))


def encode_board(board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
    """Encode a position as (tokens uint8[64], meta uint8[3])."""
    turn = board.turn
    flip = 0 if turn else 56
    tokens = np.zeros(64, dtype=np.uint8)

    own = board.occupied_co[turn]
    for piece_type, bb in (
        (1, board.pawns),
        (2, board.knights),
        (3, board.bishops),
        (4, board.rooks),
        (5, board.queens),
        (6, board.kings),
    ):
        mine = bb & own
        theirs = bb & ~own
        while mine:
            lsb = mine & -mine
            tokens[(lsb.bit_length() - 1) ^ flip] = piece_type
            mine ^= lsb
        while theirs:
            lsb = theirs & -theirs
            tokens[(lsb.bit_length() - 1) ^ flip] = piece_type + 6
            theirs ^= lsb

    cr = board.castling_rights
    if turn:
        ok, oq, tk, tq = chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8
    else:
        ok, oq, tk, tq = chess.BB_H8, chess.BB_A8, chess.BB_H1, chess.BB_A1
    castling = (1 if cr & ok else 0) | (2 if cr & oq else 0) | (4 if cr & tk else 0) | (8 if cr & tq else 0)

    # Only flag en passant when one of our pawns could actually capture, so
    # the encoding does not depend on which FEN convention produced the board.
    ep = NO_EP
    ep_sq = board.ep_square
    if ep_sq is not None and chess.BB_PAWN_ATTACKS[not turn][ep_sq] & board.pawns & own:
        ep = ep_sq ^ flip

    meta = np.array([castling, ep, min(board.halfmove_clock, 255)], dtype=np.uint8)
    return tokens, meta
