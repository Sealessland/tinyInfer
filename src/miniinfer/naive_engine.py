from __future__ import annotations

from miniinfer.config import EngineConfig, SamplingConfig
from miniinfer.engine import GenerationOutput, MiniInferEngine
from miniinfer.request import Request


class NaiveInferEngine(MiniInferEngine):
    """Sequential baseline: finish one request before starting the next."""

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)

    def generate(self, prompts: list[str], sampling: SamplingConfig) -> list[GenerationOutput]:
        waiting = [
            self.build_request(f"req-{idx}", prompt, sampling)
            for idx, prompt in enumerate(prompts)
        ]
        finished: list[Request] = []
        for req in waiting:
            self.executor.run_prefill_batch([req])
            while not req.is_finished:
                self.executor.run_decode_step([req])
            finished.append(req)
        return [self._to_output(req) for req in finished]
