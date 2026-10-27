"""Supervised training loop.

    python -m neurochess.train --data data/evals data/games --val data/val \
        --preset base --batch-size 1024 --steps 400000 --out runs/base
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import torch

from .data import make_loader
from .model import PRESETS, ChessNet, ModelConfig, policy_loss, save_checkpoint, value_loss


def lr_at(step: int, base: float, warmup: int, total: int, floor: float = 0.02) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach(), 1.0 - decay)


def compute_losses(model: ChessNet, batch: dict, value_weight: float):
    policy, value = model(batch["tokens"], batch["meta"])
    lp = policy_loss(policy, batch["pol_idx"], batch["pol_p"])
    lv = value_loss(value, batch["value"])
    with torch.no_grad():
        acc = (policy.argmax(dim=1) == batch["pol_idx"][:, 0]).float().mean()
        v_err = (model.expected_value(value) - batch["value"]).abs().mean()
    return lp + value_weight * lv, {"policy": lp.item(), "value": lv.item(),
                                    "acc": acc.item(), "v_mae": v_err.item()}


@torch.no_grad()
def evaluate(model: ChessNet, loader, device, amp_dtype, value_weight: float, max_batches: int) -> dict:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, stats = compute_losses(model, batch, value_weight)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="shard directories or globs")
    ap.add_argument("--val", nargs="*", default=[], help="held-out shards")
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--resume", default="", help="checkpoint to continue from")
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from (weights only)")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999, help="0 disables the EMA copy")
    ap.add_argument("--policy-k", type=int, default=8)
    ap.add_argument("--clock-dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mix", type=int, default=4, help="shards held in memory per worker")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    step = 0
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["model_cfg"])
    elif args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["model_cfg"])
    else:
        cfg = copy.deepcopy(PRESETS[args.preset])
    model = ChessNet(cfg)
    if ckpt is not None:
        model.load_state_dict(ckpt["ema"] if args.init and ckpt.get("ema") else ckpt["model"])
    model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False) if args.ema > 0 else None
    if args.resume and ema is not None and ckpt.get("ema"):
        ema.load_state_dict(ckpt["ema"])

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), fused=device.type == "cuda",
    )
    if args.resume:
        opt.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]

    train_model = torch.compile(model) if args.compile else model
    loader = make_loader(args.data, args.batch_size, k=args.policy_k, workers=args.workers,
                         mix=args.mix, clock_dropout=args.clock_dropout, seed=args.seed + step)
    val_loader = None
    if args.val:
        val_loader = make_loader(args.val, args.batch_size, k=args.policy_k, workers=0,
                                 loop=False, shuffle=False)

    print(f"model: {args.preset if not ckpt else 'from checkpoint'}  "
          f"{model.num_parameters() / 1e6:.1f}M params  device={device}  amp={amp_dtype}")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log = open(os.path.join(args.out, "log.csv"), "a")
    if log.tell() == 0:
        log.write("step,split,policy,value,acc,v_mae,lr\n")

    def save(name: str) -> None:
        save_checkpoint(os.path.join(args.out, name), model,
                        ema=ema.state_dict() if ema is not None else None,
                        optimizer=opt.state_dict(), step=step)

    running: dict[str, float] = {}
    t0 = time.time()
    seen_since = 0
    best_val = float("inf")
    model.train()
    for batch in loader:
        if step >= args.steps:
            break
        lr = lr_at(step, args.lr, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, stats = compute_losses(train_model, batch, args.value_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            # Short horizon early on so the EMA is not dominated by the random init.
            ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
        step += 1
        seen_since += len(batch["value"])
        for k, v in stats.items():
            running[k] = running.get(k, 0.0) + v

        if step % args.log_every == 0:
            avg = {k: v / args.log_every for k, v in running.items()}
            dt = time.time() - t0
            print(f"step {step:>7}  policy {avg['policy']:.4f}  value {avg['value']:.4f}  "
                  f"acc {avg['acc']:.3f}  v_mae {avg['v_mae']:.3f}  lr {lr:.2e}  "
                  f"{seen_since / dt:,.0f} pos/s", flush=True)
            log.write(f"{step},train,{avg['policy']:.5f},{avg['value']:.5f},{avg['acc']:.4f},"
                      f"{avg['v_mae']:.4f},{lr:.3e}\n")
            log.flush()
            running, t0, seen_since = {}, time.time(), 0

        if val_loader is not None and step % args.eval_every == 0:
            ev = evaluate(ema or model, val_loader, device, amp_dtype, args.value_weight, args.eval_batches)
            model.train()
            print(f"  val @ {step}: policy {ev['policy']:.4f}  value {ev['value']:.4f}  "
                  f"acc {ev['acc']:.3f}  v_mae {ev['v_mae']:.3f}", flush=True)
            log.write(f"{step},val,{ev['policy']:.5f},{ev['value']:.5f},{ev['acc']:.4f},{ev['v_mae']:.4f},\n")
            log.flush()
            total = ev["policy"] + args.value_weight * ev["value"]
            if total < best_val:
                best_val = total
                save("best.pt")

        if step % args.save_every == 0:
            save("last.pt")

    save("last.pt")
    print(f"finished at step {step}; checkpoints in {args.out}")


if __name__ == "__main__":
    main()
