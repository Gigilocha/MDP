import time
from transformers.generation.streamers import BaseStreamer


class TelemetryStreamer(BaseStreamer):
    """HF: put() получает тензор token-id на каждом шаге генерации. Точный счёт, почти zero overhead."""
    def __init__(self, handle):
        self.h = handle
        self._seen = False

    def put(self, value):
        n = int(value.numel()) if hasattr(value, "numel") else 1
        if not self._seen:
            self.h.first_token()
            self._seen = True
        self.h.tokens(n)

    def end(self):
        pass  # finish делает контекст-менеджер request()


class TelemetryLM:
    """Обёртка для lm-eval-harness: батч-уровень, без TTFT (внутри harness стриминга нет)."""
    def __init__(self, lm, collector):
        self._lm, self._c = lm, collector

    def __getattr__(self, name):
        return getattr(self._lm, name)   # всё остальное прозрачно делегируем

    def generate_until(self, requests, **kw):
        t0 = time.perf_counter()
        res = self._lm.generate_until(requests, **kw)
        tok = self._lm.tokenizer
        self._c.ingest_completed(
            f"gen:{len(requests)}",
            prompt_tokens=sum(len(tok.encode(r.args[0])) for r in requests),
            output_tokens=sum(len(tok.encode(x)) for x in res),
            decode_s=time.perf_counter() - t0,
            batch_size=len(requests),
        )
        return res

    def loglikelihood(self, requests, **kw):
        t0 = time.perf_counter()
        res = self._lm.loglikelihood(requests, **kw)
        tok = self._lm.tokenizer
        self._c.loglikelihood_batch(
            n_requests=len(requests),
            prompt_tokens=sum(len(tok.encode(r.args[0])) for r in requests),
            continuation_tokens=sum(len(tok.encode(r.args[1])) for r in requests),
            seconds=time.perf_counter() - t0,
        )
        return res


def ingest_vllm_outputs(collector, outputs, prompt_lens):
    """vLLM отдаёт метрики сам — просто перекладываем в общий коллектор."""
    for i, out in enumerate(outputs):
        m = out.metrics
        collector.ingest_completed(
            f"vllm:{i}", prompt_lens[i], len(out.outputs[0].token_ids),
            ttft_s=(m.first_token_time - m.arrival_time) if m and m.first_token_time else None,
            decode_s=(m.last_token_time - m.first_token_time) if m and m.first_token_time else None,
        )