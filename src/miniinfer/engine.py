from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.executor import ModelExecutor
from miniinfer.model_loader import load_model, load_tokenizer
from miniinfer.request import Request, RequestState
from miniinfer.scheduler import FCFSScheduler


@dataclass(slots=True)
class GenerationOutput:
    request_id: str
    prompt: str
    text: str
    finish_reason: str | None
    prompt_tokens: int
    generated_tokens: int
    ttft_seconds: float | None
    total_latency_seconds: float | None


class MiniInferEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.tokenizer = load_tokenizer(config.model_path, config.trust_remote_code)
        self.model = load_model(config)
        self.executor = ModelExecutor(self.model, self.tokenizer, config.device)
        self.scheduler = FCFSScheduler(
            config.max_batch_size,
            config.max_prefill_batch_tokens,
            config.max_active_requests,
        )

    def build_request(self, request_id: str, prompt: str, sampling: SamplingConfig) -> Request:
        prompt_token_ids = self.tokenizer(prompt, add_special_tokens=True)["input_ids"]
        return Request(
            request_id=request_id,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            sampling=sampling,
            state=RequestState.WAITING,
        )

    def generate(self, prompts: list[str], sampling: SamplingConfig) -> list[GenerationOutput]:
        waiting = deque(
            self.build_request(f"req-{idx}", prompt, sampling)
            for idx, prompt in enumerate(prompts)
        )
        active: list[Request] = []
        finished: list[Request] = []

        while waiting or active:
            step_batch = self.scheduler.build_batch(list(waiting), active)

            if step_batch.prefills:
                for req in step_batch.prefills:
                    waiting.remove(req)
                    req.state = RequestState.PREFILL
                    active.append(req)
                self.executor.run_prefill_batch(step_batch.prefills)

            self.executor.run_decode_step(step_batch.decodes)

            next_active: list[Request] = []
            for req in active:
                if req.is_finished:
                    finished.append(req)
                else:
                    next_active.append(req)
            active = next_active

        return [self._to_output(req) for req in finished]

    def _to_output(self, request: Request) -> GenerationOutput:
        text = self.tokenizer.decode(request.generated_token_ids, skip_special_tokens=True)
        return GenerationOutput(
            request_id=request.request_id,
            prompt=request.prompt,
            text=text,
            finish_reason=request.finish_reason,
            prompt_tokens=request.metrics.prompt_tokens,
            generated_tokens=request.metrics.generated_tokens,
            ttft_seconds=request.metrics.ttft_seconds,
            total_latency_seconds=request.metrics.total_latency_seconds,
        )
