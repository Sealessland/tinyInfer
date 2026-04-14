from __future__ import annotations

import torch
import torch.nn.functional as F


def silu_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return F.silu(x) * gate


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
