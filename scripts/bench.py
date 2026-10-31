#!/usr/bin/env python3
"""Measure training and search speed on this machine, with random weights.

    python scripts/bench.py --preset small

Use the numbers to pick a preset and to budget a training run:
positions per day = train pos/s * 86,400.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.encoding import POLICY_SIZE  # noqa: E402
from neurochess.evaluator import Evaluator  # noqa: E402
from neurochess.mcts import MCTS, SearchConfig  # noqa: E402
from neurochess.model import PRESETS, ChessNet, autocast, default_device, policy_loss, value_loss  # noqa: E402


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--search-seconds", type=float, default=5.0)
    args = ap.parse_args()

    device = torch.device(args.device)
    model = ChessNet(PRESETS[args.preset]).to(device)
    print(f"torch {torch.__version__}  device={device}  preset={args.preset}  "
          f"{model.num_parameters() / 1e6:.1f}M params")

    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b = args.batch_size
    tokens = torch.randint(0, 13, (b, 64), dtype=torch.uint8, device=device)
    meta = torch.zeros((b, 3), dtype=torch.uint8, device=device)
    meta[:, 1] = 64
    idx = torch.randint(0, POLICY_SIZE, (b, 1), device=device)
    prob = torch.ones((b, 1), device=device)
    value = torch.rand(b, device=device)
    model.train()
    for step in range(args.steps + 3):
        if step == 3:  # skip warm-up
            sync(device)
            t0 = time.perf_counter()
        with autocast(device, amp):
            policy, v = model(tokens, meta)
            loss = policy_loss(policy, idx, prob) + value_loss(v, value)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sync(device)
    rate = args.steps * b / (time.perf_counter() - t0)
    print(f"train : {rate:,.0f} positions/s at batch {b}  ->  {rate * 86400 / 1e6:,.0f}M positions/day")

    mcts = MCTS(Evaluator(model, device), SearchConfig(batch_size=32, smart_pruning=False))
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    mcts.search(board, nodes=64)
    mcts.reset()
    result = mcts.search(board, movetime=args.search_seconds)
    sims = result.nodes / result.elapsed
    print(f"search: {sims:,.0f} simulations/s  ->  about {sims * 13:,.0f} per move at 10+0")


if __name__ == "__main__":
    main()
