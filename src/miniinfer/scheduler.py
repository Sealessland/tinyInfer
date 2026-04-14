from __future__ import annotations

from dataclasses import dataclass

from miniinfer.request import Request, RequestState


@dataclass(slots=True)
class StepBatch:
    prefills: list[Request]
    decodes: list[Request]


class FCFSScheduler:
    def __init__(self, max_batch_size: int, max_prefill_batch_tokens: int, max_active_requests: int) -> None:
        self.max_batch_size = max_batch_size
        self.max_prefill_batch_tokens = max_prefill_batch_tokens
        self.max_active_requests = max(1, min(max_batch_size, max_active_requests))

    def build_batch(self, waiting: list[Request], active: list[Request]) -> StepBatch:
        decode_batch = [req for req in active if req.state is RequestState.DECODE and not req.is_finished]
        decode_batch = decode_batch[: self.max_active_requests]

        remaining_slots = max(0, self.max_active_requests - len(decode_batch))
        prefill_batch: list[Request] = []
        used_tokens = 0

        for req in sorted(waiting, key=lambda req: len(req.prompt_token_ids)):
            prompt_tokens = len(req.prompt_token_ids)
            if len(prefill_batch) >= remaining_slots:
                break
            if prefill_batch and used_tokens + prompt_tokens > self.max_prefill_batch_tokens:
                break
            if used_tokens + prompt_tokens > self.max_prefill_batch_tokens and not prefill_batch:
                prefill_batch.append(req)
                break
            prefill_batch.append(req)
            used_tokens += prompt_tokens

        return StepBatch(prefills=prefill_batch, decodes=decode_batch)
