"""Encoder-only transformer over the 64 squares.

Design follows the Lc0 "Chessformer" line of work:
  * one token per square, learned positional embedding
  * smolgen: a small bottleneck network that reads the whole position and
    emits a per-head 64x64 additive attention bias, so attention can follow
    the actual geometry of the position (open files, diagonals, pins ...)
  * attention policy head: move logit = <from-square query, to-square key>
  * small head depth (32) and a narrow feed-forward block

The value head is categorical over win-probability bins (HL-Gauss targets)
instead of a scalar regression, which trains more stably on noisy targets.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NO_EP, NUM_PIECE_CODES, POLICY_SIZE


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512
    smolgen: bool = True
    smolgen_compress: int = 32
    smolgen_hidden: int = 256
    smolgen_gen: int = 256
    policy_dim: int = 256
    value_bins: int = 64
    value_hidden: int = 256
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelConfig] = {
    # 0.6M params, for tests and CPU smoke runs
    "tiny": ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, smolgen_compress=8,
                        smolgen_hidden=64, smolgen_gen=64, policy_dim=64, value_hidden=64),
    # 15M params: the quickest route to a useful engine
    "small": ModelConfig(d_model=256, n_layers=8, n_heads=8, d_ff=512),
    # 32M params: recommended target for a single 24 GB GPU
    "base": ModelConfig(d_model=384, n_layers=12, n_heads=12, d_ff=768, policy_dim=384),
    # 58M params: needs a few hundred million positions to pay off
    "large": ModelConfig(d_model=512, n_layers=15, n_heads=16, d_ff=1024, policy_dim=512,
                         value_hidden=512),
}


class Smolgen(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_out: nn.Linear):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.gen = cfg.smolgen_gen
        self.compress = nn.Linear(cfg.d_model, cfg.smolgen_compress, bias=False)
        self.fc1 = nn.Linear(64 * cfg.smolgen_compress, cfg.smolgen_hidden)
        self.ln1 = nn.LayerNorm(cfg.smolgen_hidden)
        self.fc2 = nn.Linear(cfg.smolgen_hidden, cfg.n_heads * cfg.smolgen_gen)
        self.ln2 = nn.LayerNorm(cfg.n_heads * cfg.smolgen_gen)
        # Weight shared across layers; not registered here to avoid duplicates.
        object.__setattr__(self, "_shared_out", shared_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.compress(x).flatten(1)
        h = self.ln1(F.silu(self.fc1(h)))
        h = self.ln2(F.silu(self.fc2(h))).view(b, self.n_heads, self.gen)
        return self._shared_out(h).view(b, self.n_heads, 64, 64)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_out: nn.Linear | None):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.smolgen = Smolgen(cfg, shared_out) if shared_out is not None else None
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.ff2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        bias = self.smolgen(h).to(qkv.dtype) if self.smolgen is not None else None
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        x = x + self.drop(self.ff2(F.silu(self.ff1(self.ln2(x)))))
        return x


class ChessNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        d = cfg.d_model

        self.piece_emb = nn.Embedding(NUM_PIECE_CODES, d)
        self.pos_emb = nn.Parameter(torch.zeros(64, d))
        self.ep_emb = nn.Parameter(torch.zeros(d))
        self.global_proj = nn.Linear(5, d)  # 4 castling flags + halfmove clock
        self.in_ln = nn.LayerNorm(d)

        self.smolgen_out = nn.Linear(cfg.smolgen_gen, 64 * 64, bias=False) if cfg.smolgen else None
        self.blocks = nn.ModuleList(Block(cfg, self.smolgen_out) for _ in range(cfg.n_layers))
        self.out_ln = nn.LayerNorm(d)

        self.pol_in = nn.Linear(d, cfg.policy_dim)
        self.pol_from = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_to = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_promo = nn.Linear(cfg.policy_dim, 3)

        self.val_in = nn.Linear(d, 32)
        self.val_fc = nn.Linear(64 * 32, cfg.value_hidden)
        self.val_out = nn.Linear(cfg.value_hidden, cfg.value_bins)
        centers = (torch.arange(cfg.value_bins, dtype=torch.float32) + 0.5) / cfg.value_bins
        self.register_buffer("bin_centers", centers, persistent=False)

        self.apply(self._init)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.ep_emb, std=0.02)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed(self, tokens: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        tokens = tokens.long()
        meta = meta.long()
        x = self.piece_emb(tokens) + self.pos_emb
        ep = F.one_hot(meta[:, 1].clamp(max=NO_EP), NO_EP + 1)[:, :NO_EP].to(x.dtype)
        x = x + ep.unsqueeze(-1) * self.ep_emb
        castling = meta[:, 0:1]
        flags = torch.cat([torch.div(castling, 2 ** i, rounding_mode="floor") % 2 for i in range(4)],
                          dim=1).to(x.dtype)
        clock = (meta[:, 2:3].to(x.dtype) / 100.0).clamp(max=1.0)
        x = x + self.global_proj(torch.cat([flags, clock], dim=1)).unsqueeze(1)
        return self.in_ln(x)

    def forward(self, tokens: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (policy logits [B, 4288], value-bin logits [B, bins])."""
        x = self.embed(tokens, meta)
        for block in self.blocks:
            x = block(x)
        x = self.out_ln(x)
        b = x.shape[0]

        p = F.silu(self.pol_in(x))
        q = self.pol_from(p)
        k = self.pol_to(p)
        from_to = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])  # [B, 64, 64]
        promo = self.pol_promo(k[:, 56:64])  # [B, 8 to-files, 3 pieces]
        under = from_to[:, 48:56, 56:64].unsqueeze(-1) + promo.unsqueeze(1)  # [B, 8, 8, 3]
        policy = torch.cat([from_to.reshape(b, -1), under.reshape(b, -1)], dim=1)
        assert policy.shape[1] == POLICY_SIZE

        v = F.silu(self.val_in(x)).flatten(1)
        value = self.val_out(F.silu(self.val_fc(v)))
        return policy, value

    def expected_value(self, value_logits: torch.Tensor) -> torch.Tensor:
        """Expected score in [0, 1] for the side to move."""
        return (F.softmax(value_logits.float(), dim=-1) * self.bin_centers).sum(-1)


def hl_gauss_targets(value: torch.Tensor, bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Smooth categorical targets for scalar values in [0, 1] (HL-Gauss)."""
    value = value.float().clamp(0.0, 1.0)
    edges = torch.linspace(0.0, 1.0, bins + 1, device=value.device)
    sigma = sigma_ratio / bins
    cdf = torch.special.erf((edges[None, :] - value[:, None]) / (math.sqrt(2.0) * sigma))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-8)


def policy_loss(logits: torch.Tensor, idx: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a sparse soft target. idx [B, K] (-1 = padding)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(1, idx.clamp(min=0).long())
    prob = prob.float() * (idx >= 0)
    prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return -(prob * picked).sum(dim=1).mean()


def value_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    t = hl_gauss_targets(target, logits.shape[-1])
    return -(t * F.log_softmax(logits.float(), dim=-1)).sum(dim=1).mean()


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def autocast(device: torch.device, dtype: torch.dtype | None):
    """Mixed precision on CUDA; a no-op everywhere else."""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def save_checkpoint(path: str, model: ChessNet, **extra) -> None:
    torch.save({"model_cfg": model.cfg.to_dict(), "model": model.state_dict(), **extra}, path)


def load_model(path: str, device: str | torch.device = "cpu", use_ema: bool = True) -> ChessNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ChessNet(ModelConfig(**ckpt["model_cfg"]))
    state = ckpt["ema"] if use_ema and ckpt.get("ema") is not None else ckpt["model"]
    model.load_state_dict(state)
    return model.to(device).eval()
