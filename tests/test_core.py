import random

import chess
import numpy as np
import pytest
import torch

from neurochess.data import ShardDataset, ShardWriter
from neurochess.encoding import (POLICY_SIZE, cp_to_winprob, encode_board, index_to_move,
                                 legal_move_indices, move_to_index, winprob_to_cp)
from neurochess.evaluator import Evaluator, UniformEvaluator
from neurochess.mcts import MCTS, SearchConfig
from neurochess.model import PRESETS, ChessNet, hl_gauss_targets, policy_loss, value_loss
from neurochess.timeman import allocate


def random_positions(n_games=30, seed=0):
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            yield board
            board.push(rng.choice(list(board.legal_moves)))


def test_move_index_roundtrip_and_uniqueness():
    promos = 0
    for board in random_positions():
        moves = list(board.legal_moves)
        idx = legal_move_indices(board, moves)
        assert len(set(idx.tolist())) == len(moves)
        assert idx.min() >= 0 and idx.max() < POLICY_SIZE
        for m, i in zip(moves, idx):
            assert index_to_move(int(i), board) == m
            promos += m.promotion is not None
    # promotions need a dedicated position to be sure they are covered
    board = chess.Board("1n2k3/P1P5/8/8/8/8/5p1p/K5R1 w - - 0 1")
    for b in (board, board.mirror()):
        moves = list(b.legal_moves)
        assert any(m.promotion == chess.KNIGHT for m in moves)
        idx = legal_move_indices(b, moves)
        assert len(set(idx.tolist())) == len(moves)
        for m, i in zip(moves, idx):
            assert index_to_move(int(i), b) == m


def test_encoding_is_colour_symmetric():
    for board in random_positions(10, seed=1):
        t1, m1 = encode_board(board)
        t2, m2 = encode_board(board.mirror())
        assert np.array_equal(t1, t2) and np.array_equal(m1, m2)
        mirrored = board.mirror()
        a = sorted(legal_move_indices(board, list(board.legal_moves)).tolist())
        b = sorted(legal_move_indices(mirrored, list(mirrored.legal_moves)).tolist())
        assert a == b


def test_encoding_details():
    board = chess.Board()
    tokens, meta = encode_board(board)
    assert tokens[chess.E1] == 6 and tokens[chess.E8] == 12 and tokens[chess.A2] == 1
    assert meta.tolist() == [15, 64, 0]
    # en passant only when capturable
    board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    assert encode_board(board)[1][1] == chess.E3 ^ 56
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert encode_board(board)[1][1] == 64
    assert abs(cp_to_winprob(0) - 0.5) < 1e-9
    assert abs(winprob_to_cp(cp_to_winprob(150)) - 150) <= 1


def test_model_shapes_and_losses():
    model = ChessNet(PRESETS["tiny"])
    boards = [b.copy() for b, _ in zip(random_positions(2, seed=2), range(8))]
    enc = [encode_board(b) for b in boards]
    tokens = torch.from_numpy(np.stack([e[0] for e in enc]))
    meta = torch.from_numpy(np.stack([e[1] for e in enc]))
    policy, value = model(tokens, meta)
    assert policy.shape == (8, POLICY_SIZE) and value.shape == (8, model.cfg.value_bins)
    ev = model.expected_value(value)
    assert ((ev > 0) & (ev < 1)).all()

    t = hl_gauss_targets(torch.tensor([0.0, 0.5, 1.0, 0.3]), 64)
    assert torch.allclose(t.sum(1), torch.ones(4), atol=1e-5)
    centers = (torch.arange(64) + 0.5) / 64
    assert abs(float((t[3] * centers).sum()) - 0.3) < 0.01

    idx = torch.tensor([[5, -1], [7, 9]] * 4)
    prob = torch.tensor([[1.0, 0.0], [0.5, 0.5]] * 4)
    loss = policy_loss(policy, idx, prob) + value_loss(value, torch.rand(8))
    loss.backward()
    assert torch.isfinite(loss)


def test_shards_roundtrip(tmp_path):
    w = ShardWriter(str(tmp_path), "t", k=2, shard_size=64)
    n = 0
    for board in random_positions(2, seed=3):
        tokens, meta = encode_board(board)
        w.add(tokens, meta, [n % 4000], [1.0], 0.25)
        n += 1
    w.close()
    ds = ShardDataset(str(tmp_path), batch_size=16, k=4, loop=False, shuffle=False)
    seen = 0
    for batch in ds:
        assert batch["pol_idx"].shape[1] == 4
        assert (batch["pol_idx"][:, 1:] == -1).all()
        assert torch.allclose(batch["value"], torch.full_like(batch["value"], 0.25))
        seen += len(batch["value"])
    assert seen == n


def uct(nodes_batch=8):
    return MCTS(UniformEvaluator(), SearchConfig(batch_size=nodes_batch), np.random.default_rng(0))


def test_mcts_finds_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    result = uct().search(board, nodes=400)
    assert result.move == chess.Move.from_uci("a1a8")
    assert board.fen() == "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"  # caller's board untouched


def test_mcts_avoids_mate_in_one_and_finds_mate_in_two():
    # Black must deal with Qxf7#
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    result = uct().search(board, nodes=3000)
    board.push(result.move)
    after = board.copy()
    mates = []
    for m in after.legal_moves:
        after.push(m)
        mates.append(after.is_checkmate())
        after.pop()
    assert not any(mates)

    # rook ladder, mate in two: 1.Rb7 Kg8 2.Ra8# (or 1.Ra7 and 2.Rb8#)
    board = chess.Board("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")
    result = uct().search(board, nodes=6000)
    assert result.move.uci() in ("b1b7", "a2a7")
    assert result.q > 0.5


def test_mcts_tree_reuse_and_visit_accounting():
    mcts = uct()
    board = chess.Board()
    r1 = mcts.search(board, nodes=200)
    assert r1.nodes == 200 and int(r1.visits.sum()) == 200
    child_visits = int(r1.visits[r1.moves.index(r1.move)])
    board.push(r1.move)
    reply = next(iter(board.legal_moves))
    board.push(reply)
    r2 = mcts.search(board, nodes=50)
    assert r2.nodes == 50
    assert r2.visits.sum() >= 50
    assert child_visits > 0
    # no virtual loss left behind
    stack = [mcts.root]
    while stack:
        node = stack.pop()
        if node.moves is None:
            continue
        assert (node.VL == 0).all()
        stack += [c for c in node.children if c is not None]


def test_mcts_with_network_and_time_limit():
    evaluator = Evaluator(ChessNet(PRESETS["tiny"]), "cpu")
    mcts = MCTS(evaluator, SearchConfig(batch_size=8))
    result = mcts.search(chess.Board(), movetime=0.3)
    assert result.move in chess.Board().legal_moves
    assert result.nodes > 0 and result.elapsed < 2.0
    assert -1.0 <= result.q <= 1.0


def test_repetition_is_a_draw_in_search():
    board = chess.Board("6k1/8/8/8/8/8/8/R5K1 w - - 0 1")
    for uci in ["a1a2", "g8h8", "a2a1", "h8g8"]:
        board.push_uci(uci)
    mcts = uct()
    mcts.search(board, nodes=100)
    root = mcts.root
    # Ra2 recreates a position already seen in the game: scored as a draw
    repeat = root.children[root.moves.index(chess.Move.from_uci("a1a2"))]
    assert repeat is not None and repeat.terminal == 0.0
    fresh = root.children[root.moves.index(chess.Move.from_uci("a1a3"))]
    assert fresh is not None and fresh.terminal is None


def test_time_allocation():
    assert 5 < allocate(600, 0, ply=0) < 20
    assert allocate(600, 0, ply=40) > allocate(600, 0, ply=0)
    assert allocate(5, 0, ply=100) <= 1.0
    assert allocate(0.1, 0, ply=100) >= 0.02
    assert allocate(60, 5, ply=60) > 4
