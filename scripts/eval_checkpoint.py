#!/usr/bin/env python3
"""Score a checkpoint on held-out shards: top-move accuracy and value error.

    python scripts/eval_checkpoint.py --weights runs/small/last.pt --data data/val data/val_end

Each --data path is reported separately, so two checkpoints can be compared
on general positions and on a targeted set.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.data import make_loader  # noqa: E402
from neurochess.model import default_device, load_model  # noqa: E402
from neurochess.train import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--batches", type=int, default=100, help="batches per data path")
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()

    device = torch.device(args.device)
    for weights in args.weights:
        model = load_model(weights, device)
        for path in args.data:
            loader = make_loader(path, args.batch_size, workers=0, loop=False, shuffle=False)
            ev = evaluate(model, loader, device, None, 1.0, args.batches)
            print(f"{weights:<28} {path:<16} top-move {100 * ev['acc']:.1f}%  policy loss {ev['policy']:.4f}  "
                  f"value error {100 * ev['v_mae']:.1f} pts", flush=True)


if __name__ == "__main__":
    main()
