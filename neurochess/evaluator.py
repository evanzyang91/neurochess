"""Batched network inference for search."""
from __future__ import annotations

import numpy as np
import torch

from .model import ChessNet, load_model


class Evaluator:
    """Callable: (tokens uint8[B, 64], meta uint8[B, 3]) ->
    (policy logits float32[B, 4288], value float32[B] in [-1, 1] for the side to move)."""

    def __init__(self, model: ChessNet, device: str | torch.device | None = None,
                 compile_model: bool = False):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.amp_dtype = None
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._fwd = torch.compile(self.model) if compile_model else self.model
        self.evals = 0

    @classmethod
    def from_checkpoint(cls, path: str, device=None, **kw) -> "Evaluator":
        return cls(load_model(path, "cpu"), device, **kw)

    @torch.inference_mode()
    def __call__(self, tokens: np.ndarray, meta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = torch.from_numpy(tokens).to(self.device)
        m = torch.from_numpy(meta).to(self.device)
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            policy, value = self._fwd(t, m)
        v = self.model.expected_value(value) * 2.0 - 1.0
        self.evals += len(tokens)
        return policy.float().cpu().numpy(), v.float().cpu().numpy()


class UniformEvaluator:
    """Flat policy, zero value. Turns the search into plain UCT; used in tests."""

    evals = 0

    def __call__(self, tokens: np.ndarray, meta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from .encoding import POLICY_SIZE
        self.evals += len(tokens)
        return np.zeros((len(tokens), POLICY_SIZE), np.float32), np.zeros(len(tokens), np.float32)
