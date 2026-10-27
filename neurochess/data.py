"""Training shards: compact .npz files of encoded positions.

Arrays per shard (N positions, K policy slots):
    tokens  uint8  [N, 64]
    meta    uint8  [N, 3]
    pol_idx int16  [N, K]   policy indices, -1 = padding
    pol_p   float16[N, K]   target probability for each index
    value   float16[N]      expected score for the side to move, in [0, 1]

K is 1 for human games (the move played), up to 5 for Stockfish multi-PV
evaluations and larger for self-play visit distributions. The loader pads or
truncates every shard to a common K.
"""
from __future__ import annotations

import glob
import os
import random
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .encoding import META_SIZE


class ShardWriter:
    def __init__(self, out_dir: str, prefix: str, k: int = 1, shard_size: int = 1 << 19):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.prefix, self.k, self.shard_size = out_dir, prefix, k, shard_size
        self.count = 0
        self.total = 0
        self.shard_no = 0
        self._alloc()

    def _alloc(self) -> None:
        n = self.shard_size
        self.tokens = np.zeros((n, 64), np.uint8)
        self.meta = np.zeros((n, META_SIZE), np.uint8)
        self.pol_idx = np.full((n, self.k), -1, np.int16)
        self.pol_p = np.zeros((n, self.k), np.float16)
        self.value = np.zeros(n, np.float16)

    def add(self, tokens: np.ndarray, meta: np.ndarray, pol_idx, pol_p, value: float) -> None:
        i = self.count
        self.tokens[i] = tokens
        self.meta[i] = meta
        m = min(len(pol_idx), self.k)
        self.pol_idx[i, :m] = pol_idx[:m]
        self.pol_p[i, :m] = pol_p[:m]
        self.value[i] = value
        self.count += 1
        self.total += 1
        if self.count == self.shard_size:
            self.flush()

    def flush(self) -> None:
        if self.count == 0:
            return
        n = self.count
        path = os.path.join(self.out_dir, f"{self.prefix}-{self.shard_no:05d}.npz")
        np.savez_compressed(
            path + ".tmp.npz",
            tokens=self.tokens[:n], meta=self.meta[:n],
            pol_idx=self.pol_idx[:n], pol_p=self.pol_p[:n], value=self.value[:n],
        )
        os.replace(path + ".tmp.npz", path)
        self.shard_no += 1
        self.count = 0
        self._alloc()

    close = flush


def list_shards(paths: str | list[str]) -> list[str]:
    if isinstance(paths, str):
        paths = [paths]
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, "**", "*.npz"), recursive=True)
                            if not f.endswith(".tmp.npz"))
        else:
            files += sorted(glob.glob(p))
    return files


def load_shard(path: str, k: int) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {name: z[name] for name in ("tokens", "meta", "pol_idx", "pol_p", "value")}
    have = d["pol_idx"].shape[1]
    if have > k:
        d["pol_idx"], d["pol_p"] = d["pol_idx"][:, :k], d["pol_p"][:, :k]
    elif have < k:
        n = len(d["value"])
        d["pol_idx"] = np.concatenate([d["pol_idx"], np.full((n, k - have), -1, np.int16)], axis=1)
        d["pol_p"] = np.concatenate([d["pol_p"], np.zeros((n, k - have), np.float16)], axis=1)
    return d


class ShardDataset(IterableDataset):
    """Yields ready-made batches. Keeps ``mix`` shards in memory at a time and
    shuffles across them, which is enough decorrelation when the shards
    themselves were written from shuffled or interleaved sources."""

    def __init__(self, paths, batch_size: int, k: int = 8, mix: int = 4, loop: bool = True,
                 shuffle: bool = True, clock_dropout: float = 0.0, seed: int = 0):
        self.files = list_shards(paths)
        if not self.files:
            raise FileNotFoundError(f"no .npz shards found in {paths}")
        self.batch_size, self.k, self.mix, self.loop = batch_size, k, mix, loop
        self.shuffle, self.clock_dropout, self.seed = shuffle, clock_dropout, seed

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        files = list(self.files)
        wid = 0
        if info is not None:
            wid = info.id
            files = files[wid::info.num_workers] or files
        rng = random.Random(self.seed * 1000 + wid)
        np_rng = np.random.default_rng(self.seed * 1000 + wid)
        carry: dict[str, np.ndarray] | None = None
        while True:
            if self.shuffle:
                rng.shuffle(files)
            for start in range(0, len(files), self.mix):
                parts = [load_shard(f, self.k) for f in files[start:start + self.mix]]
                if carry is not None:
                    parts.append(carry)
                    carry = None
                d = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
                n = len(d["value"])
                order = np_rng.permutation(n) if self.shuffle else np.arange(n)
                full = (n // self.batch_size) * self.batch_size
                for i in range(0, full, self.batch_size):
                    sel = order[i:i + self.batch_size]
                    yield self._batch(d, sel, np_rng)
                if full < n:
                    rest = order[full:]
                    carry = {name: arr[rest] for name, arr in d.items()}
            if not self.loop:
                if carry is not None and len(carry["value"]):
                    yield self._batch(carry, np.arange(len(carry["value"])), np_rng)
                return

    def _batch(self, d, sel, np_rng) -> dict[str, torch.Tensor]:
        meta = d["meta"][sel]
        if self.clock_dropout > 0:
            # Stockfish-eval positions carry no halfmove clock; randomly hiding
            # it elsewhere keeps the network from leaning on it too hard.
            drop = np_rng.random(len(sel)) < self.clock_dropout
            meta = meta.copy()
            meta[drop, 2] = 0
        return {
            "tokens": torch.from_numpy(d["tokens"][sel]),
            "meta": torch.from_numpy(meta),
            "pol_idx": torch.from_numpy(d["pol_idx"][sel].astype(np.int64)),
            "pol_p": torch.from_numpy(d["pol_p"][sel].astype(np.float32)),
            "value": torch.from_numpy(d["value"][sel].astype(np.float32)),
        }


def make_loader(paths, batch_size: int, k: int = 8, workers: int = 2, **kw) -> DataLoader:
    ds = ShardDataset(paths, batch_size, k=k, **kw)
    workers = min(workers, len(ds.files))
    return DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
