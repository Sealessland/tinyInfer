from __future__ import annotations

import torch

from miniinfer.config import SamplingConfig


def sample_next_token(logits: torch.Tensor, sampling: SamplingConfig) -> int:
    last_logits = logits[:, -1, :]

    if not sampling.do_sample or sampling.temperature <= 0:
        return int(torch.argmax(last_logits, dim=-1).item())

    tempered = last_logits / sampling.temperature
    probs = torch.softmax(tempered, dim=-1)

    if sampling.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative > sampling.top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        picked = torch.multinomial(sorted_probs, num_samples=1)
        token_id = sorted_indices.gather(-1, picked)
        return int(token_id.item())

    token_id = torch.multinomial(probs, num_samples=1)
    return int(token_id.item())
