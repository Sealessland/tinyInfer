from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache

from miniinfer.request import Request, RequestState
from miniinfer.sampling import sample_next_token


@dataclass(slots=True)
class ExecutorResult:
    request: Request
    token_id: int


class ModelExecutor:
    def __init__(self, model, tokenizer, device: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.eos_token_id = tokenizer.eos_token_id

    @torch.inference_mode()
    def run_prefill_batch(self, requests: list[Request]) -> list[ExecutorResult]:
        results: list[ExecutorResult] = []
        for group in self._group_by_prompt_length(requests):
            input_ids = torch.tensor(
                [req.prompt_token_ids for req in group],
                dtype=torch.long,
                device=self.device,
            )
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=self.device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

            for idx, req in enumerate(group):
                req.past_key_values = self._slice_cache(outputs.past_key_values, idx)
                req.state = RequestState.DECODE
                last_logits = outputs.logits[idx : idx + 1, -1:, :]
                token_id = sample_next_token(last_logits, req.sampling)
                req.append_token(token_id)
                if token_id == self.eos_token_id or req.metrics.generated_tokens >= req.sampling.max_new_tokens:
                    req.mark_finished("stop" if token_id == self.eos_token_id else "length")
                results.append(ExecutorResult(request=req, token_id=token_id))
        return results

    @torch.inference_mode()
    def run_decode_step(self, requests: list[Request]) -> list[ExecutorResult]:
        results: list[ExecutorResult] = []
        runnable = [req for req in requests if not req.is_finished and req.next_input_token_id is not None]
        for group in self._group_by_cache_length(runnable):
            input_ids = torch.tensor(
                [[req.next_input_token_id] for req in group],
                dtype=torch.long,
                device=self.device,
            )
            outputs = self.model(
                input_ids=input_ids,
                use_cache=True,
                past_key_values=self._merge_caches([req.past_key_values for req in group]),
            )
            for idx, req in enumerate(group):
                req.past_key_values = self._slice_cache(outputs.past_key_values, idx)
                next_token_id = sample_next_token(outputs.logits[idx : idx + 1], req.sampling)
                req.append_token(next_token_id)
                if next_token_id == self.eos_token_id or req.metrics.generated_tokens >= req.sampling.max_new_tokens:
                    req.mark_finished("stop" if next_token_id == self.eos_token_id else "length")
                results.append(ExecutorResult(request=req, token_id=next_token_id))
        return results

    def _group_by_prompt_length(self, requests: list[Request]) -> list[list[Request]]:
        groups: dict[int, list[Request]] = {}
        for req in requests:
            groups.setdefault(len(req.prompt_token_ids), []).append(req)
        return list(groups.values())

    def _group_by_cache_length(self, requests: list[Request]) -> list[list[Request]]:
        groups: dict[int, list[Request]] = {}
        for req in requests:
            groups.setdefault(self._cache_seq_len(req.past_key_values), []).append(req)
        return list(groups.values())

    def _cache_seq_len(self, cache) -> int:
        for layer in cache.layers:
            keys = getattr(layer, "keys", None)
            if keys is not None and getattr(layer, "is_initialized", False) and keys.numel() > 0:
                return int(keys.shape[-2])
        return 0

    def _merge_caches(self, caches: list) -> DynamicCache:
        merged = DynamicCache(config=self.model.config)
        merged.layers = []
        for layer_idx in range(len(caches[0].layers)):
            src_layer = caches[0].layers[layer_idx]
            new_layer = src_layer.__class__()

            keys = getattr(src_layer, "keys", None)
            if keys is not None and getattr(src_layer, "is_initialized", False):
                batch_keys = torch.cat(
                    [cache.layers[layer_idx].keys.clone() for cache in caches],
                    dim=0,
                )
                batch_values = torch.cat(
                    [cache.layers[layer_idx].values.clone() for cache in caches],
                    dim=0,
                )
                new_layer.lazy_initialization(batch_keys, batch_values)
                new_layer.keys = batch_keys
                new_layer.values = batch_values
                new_layer.is_initialized = True

            conv_states = getattr(src_layer, "conv_states", None)
            if conv_states is not None and getattr(src_layer, "is_conv_states_initialized", False):
                batch_conv_states = torch.cat(
                    [cache.layers[layer_idx].conv_states.clone() for cache in caches],
                    dim=0,
                )
                new_layer.lazy_initialization(conv_states=batch_conv_states)
                new_layer.conv_states.copy_(batch_conv_states)
                new_layer.is_conv_states_initialized = True

            recurrent_states = getattr(src_layer, "recurrent_states", None)
            if recurrent_states is not None and getattr(src_layer, "is_recurrent_states_initialized", False):
                batch_recurrent_states = torch.cat(
                    [cache.layers[layer_idx].recurrent_states.clone() for cache in caches],
                    dim=0,
                )
                if not getattr(new_layer, "is_recurrent_states_initialized", False):
                    new_layer.lazy_initialization(recurrent_states=batch_recurrent_states)
                new_layer.recurrent_states.copy_(batch_recurrent_states)
                new_layer.is_recurrent_states_initialized = True

            if hasattr(new_layer, "has_previous_state"):
                new_layer.has_previous_state = getattr(src_layer, "has_previous_state", False)

            merged.layers.append(new_layer)
        return merged

    def _slice_cache(self, cache, batch_idx: int) -> DynamicCache:
        sliced = DynamicCache(config=self.model.config)
        sliced.layers = []
        for src_layer in cache.layers:
            new_layer = src_layer.__class__()

            keys = getattr(src_layer, "keys", None)
            if keys is not None and getattr(src_layer, "is_initialized", False):
                key_states = src_layer.keys[batch_idx : batch_idx + 1].clone()
                value_states = src_layer.values[batch_idx : batch_idx + 1].clone()
                new_layer.lazy_initialization(key_states, value_states)
                new_layer.keys = key_states
                new_layer.values = value_states
                new_layer.is_initialized = True

            conv_states = getattr(src_layer, "conv_states", None)
            if conv_states is not None and getattr(src_layer, "is_conv_states_initialized", False):
                layer_conv_states = src_layer.conv_states[batch_idx : batch_idx + 1].clone()
                new_layer.lazy_initialization(conv_states=layer_conv_states)
                new_layer.conv_states.copy_(layer_conv_states)
                new_layer.is_conv_states_initialized = True

            recurrent_states = getattr(src_layer, "recurrent_states", None)
            if recurrent_states is not None and getattr(src_layer, "is_recurrent_states_initialized", False):
                layer_recurrent_states = src_layer.recurrent_states[batch_idx : batch_idx + 1].clone()
                if not getattr(new_layer, "is_recurrent_states_initialized", False):
                    new_layer.lazy_initialization(recurrent_states=layer_recurrent_states)
                new_layer.recurrent_states.copy_(layer_recurrent_states)
                new_layer.is_recurrent_states_initialized = True

            if hasattr(new_layer, "has_previous_state"):
                new_layer.has_previous_state = getattr(src_layer, "has_previous_state", False)

            sliced.layers.append(new_layer)
        return sliced
