"""Self-play data generation for reinforcement fine-tuning.

After supervised pre-training, the network can keep improving on its own
games: search is a policy-improvement operator, so visit counts are better
policy targets than the raw network output.

Uses playout-cap randomisation (KataGo): most moves get a cheap search and
are only played, a random quarter get a full search with root noise and are
recorded for training. This buys many more finished games (value targets) per
unit of compute without diluting the policy targets.

    python -m neurochess.selfplay --weights runs/base/best.pt --out data/selfplay/gen1 --games 500
"""
from __future__ import annotations

import argparse
import time

import chess
import numpy as np

from .data import ShardWriter
from .encoding import encode_board, legal_move_indices
from .evaluator import Evaluator
from .mcts import MCTS, SearchConfig, select_move


def play_game(mcts: MCTS, rng: np.random.Generator, full_nodes: int, fast_nodes: int,
              full_prob: float, temp_plies: int, max_plies: int, top_k: int):
    """Returns (examples, white_score, plies). Each example is
    (tokens, meta, policy_idx, policy_p, root_value01, turn)."""
    board = chess.Board()
    mcts.reset()
    examples = []
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        full = rng.random() < full_prob
        result = mcts.search(board, nodes=full_nodes if full else fast_nodes, add_noise=full)
        if full and result.visits.sum() > 0:
            p = result.policy()
            order = np.argsort(-p)[:top_k]
            order = order[p[order] > 0]
            idx = legal_move_indices(board, [result.moves[i] for i in order])
            tokens, meta = encode_board(board)
            examples.append((tokens, meta, idx, p[order] / p[order].sum(), (result.q + 1) / 2, board.turn))
        temperature = 1.0 if board.ply() < temp_plies else 0.0
        board.push(select_move(result, temperature, rng))
        if full:
            # noise was mixed into this root's priors; do not carry it over
            mcts.reset()
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        white_score = 0.5
    else:
        white_score = 1.0 if outcome.winner else 0.0
    return examples, white_score, board.ply()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--full-nodes", type=int, default=400)
    ap.add_argument("--fast-nodes", type=int, default=64)
    ap.add_argument("--full-prob", type=float, default=0.25)
    ap.add_argument("--temp-plies", type=int, default=24)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--outcome-weight", type=float, default=0.5,
                    help="value target = w * game result + (1 - w) * search value")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    evaluator = Evaluator.from_checkpoint(args.weights, args.device or None)
    cfg = SearchConfig(batch_size=args.batch_size, dirichlet_eps=0.25, smart_pruning=False)
    mcts = MCTS(evaluator, cfg, rng)
    writer = ShardWriter(args.out, args.prefix or f"selfplay-s{args.seed}", k=args.top_k, shard_size=1 << 16)
    t0 = time.time()
    results = {1.0: 0, 0.5: 0, 0.0: 0}
    for g in range(args.games):
        examples, white_score, plies = play_game(
            mcts, rng, args.full_nodes, args.fast_nodes, args.full_prob,
            args.temp_plies, args.max_plies, args.top_k)
        results[white_score] += 1
        for tokens, meta, idx, p, root_value, turn in examples:
            outcome = white_score if turn else 1.0 - white_score
            value = args.outcome_weight * outcome + (1 - args.outcome_weight) * root_value
            writer.add(tokens, meta, idx, p, value)
        print(f"game {g + 1}/{args.games}: {plies} plies, white score {white_score}, "
              f"{writer.total} positions, {time.time() - t0:.0f}s", flush=True)
    writer.close()
    print(f"W/D/L for white: {results[1.0]}/{results[0.5]}/{results[0.0]}")


if __name__ == "__main__":
    main()
