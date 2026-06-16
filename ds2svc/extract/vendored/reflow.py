"""Vendored ReFlow + LYNXNet2 velocity network.

Adapted from ``backend/ddsp/reflow/{reflow,lynxnet2}.py`` in myueqf/DDSP-SVS
(Apache-2.0), which in turn derives from yxlllc/DDSP-SVC (MIT). Inference path
only — training losses removed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── LYNXNet2 ────────────────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    def __init__(self, dim=-1): super().__init__(); self.dim = dim
    def forward(self, x):
        out, gate = torch.split(x, x.size(self.dim) // 2, dim=self.dim)
        return out * F.silu(gate)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim): super().__init__(); self.dim = dim
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Transpose(nn.Module):
    def __init__(self, dims): super().__init__(); self.dims = dims
    def forward(self, x): return x.transpose(*self.dims)


class LYNXNet2Block(nn.Module):
    def __init__(self, dim, expansion_factor, kernel_size=31, dropout=0.):
        super().__init__()
        inner_dim = int(dim * expansion_factor)
        _dropout = nn.Dropout(dropout) if float(dropout) > 0. else nn.Identity()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            Transpose((1, 2)),
            nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim),
            Transpose((1, 2)),
            nn.Linear(dim, inner_dim * 2),
            SwiGLU(),
            nn.Linear(inner_dim, inner_dim * 2),
            SwiGLU(),
            nn.Linear(inner_dim, dim),
            _dropout,
        )

    def forward(self, x):
        return x + self.net(x)


class LYNXNet2(nn.Module):
    def __init__(self, in_dims, dim_cond, n_layers=6, n_chans=512,
                 n_dilates=1, dropout=0.):
        super().__init__()
        self.input_projection = nn.Linear(in_dims, n_chans)
        self.conditioner_projection = nn.Linear(dim_cond, n_chans)
        self.diffusion_embedding = nn.Sequential(
            SinusoidalPosEmb(n_chans),
            nn.Linear(n_chans, n_chans * 4),
            nn.GELU(),
            nn.Linear(n_chans * 4, n_chans),
        )
        self.residual_layers = nn.ModuleList([
            LYNXNet2Block(dim=n_chans, expansion_factor=n_dilates,
                          kernel_size=31, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(n_chans)
        self.output_projection = nn.Linear(n_chans, in_dims)

    def forward(self, spec, diffusion_step, cond):
        """spec: [B,1,M,T]; diffusion_step: [B,1]; cond: [B,H,T] → [B,1,M,T]."""
        x = spec
        use_4_dim = False
        if x.dim() == 4:
            x = x[:, 0]
            use_4_dim = True
        x = self.input_projection(x.transpose(1, 2))
        x = x + self.conditioner_projection(cond.transpose(1, 2))
        if diffusion_step.dim() == 2:
            diffusion_step = diffusion_step.squeeze(-1)
        x = x + self.diffusion_embedding(diffusion_step).unsqueeze(1)
        for layer in self.residual_layers:
            x = layer(x)
        x = self.norm(x)
        x = self.output_projection(x).transpose(1, 2)
        return x[:, None] if use_4_dim else x


# ── RectifiedFlow (inference only) ──────────────────────────────────────────

class RectifiedFlow(nn.Module):
    def __init__(self, velocity_fn, out_dims=128, spec_min=-12, spec_max=2):
        super().__init__()
        self.velocity_fn = velocity_fn
        self.out_dims = out_dims
        self.spec_min = spec_min
        self.spec_max = spec_max

    def denorm_spec(self, x):
        return (x + 1) / 2 * (self.spec_max - self.spec_min) + self.spec_min
