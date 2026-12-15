from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Any, Optional


def _summary(values: list[float]) -> Optional[dict]:
    if not values:
        return None
    s = sorted(values)

    def pct(q: float) -> float:
        k = (len(s) - 1) * q
        lo = int(k)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"mean": sum(s) / len(s), "p50": pct(0.5), "p95": pct(0.95), "n": len(s)}


@dataclass(frozen=True)
class TelemetryConfig:
    enabled: bool = True
    memory_probe: str = "torch"        # "torch" | "nvml" | "off"
    record_workload: bool = True

    def fingerprint(self) -> str:
        # входит в хэш стадии: поменял настройки замеров -> стадия инвалидируется
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class _Request:
    task_type: str                     # "generate" | "loglikelihood"
    prompt_tokens: int
    batch_size: int = 1
    t_start: float = 0.0
    t_first: Optional[float] = None
    t_end: Optional[float] = None
    output_tokens: int = 0
    prefill_tokens: int = 0
    prefill_seconds: float = 0.0
    error: Optional[str] = None


class _TorchProbe:
    """Пиковые аллокации внутри процесса. Достаточно для HF transformers."""
    def start(self):
        import torch
        self._t = torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def snapshot_mb(self):
        return self._t.cuda.memory_allocated() / 1e6 if self._t.cuda.is_available() else None

    def stop(self):
        return {"peak_mb": self._t.cuda.max_memory_allocated() / 1e6 if self._t.cuda.is_available() else None}


class _NvmlProbe:
    """Память всей GPU. Нужно для vLLM/TGI-сервера: движок в другом процессе, torch его не видит."""
    def __init__(self, interval_s: float = 0.1):
        self._interval = interval_s

    def start(self):
        import pynvml
        pynvml.nvmlInit()
        self._nvml = pynvml
        self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._peak = 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while not self._stop.is_set():
            self._peak = max(self._peak, self.snapshot_mb() or 0.0)
            self._stop.wait(self._interval)

    def snapshot_mb(self):
        return self._nvml.nvmlDeviceGetMemoryInfo(self._h).used / 1e6

    def stop(self):
        self._stop.set()
        self._th.join(timeout=1)
        return {"peak_mb": self._peak}


@dataclass
class RequestHandle:
    """То, что стадия держит в руках. Не даёт перепутать request_id."""
    _c: "TelemetryCollector"
    request_id: str

    def first_token(self):
        self._c._first(self.request_id)

    def tokens(self, n: int = 1):
        self._c._tokens(self.request_id, n)


class TelemetryCollector:
    def __init__(self, cfg: TelemetryConfig, stage: str, workload: dict[str, Any] | None = None):
        self.cfg = cfg
        self.stage = stage
        self.workload = workload or {}
        self._lock = threading.Lock()
        self._reqs: dict[str, _Request] = {}
        self._t0: Optional[float] = None
        self._load_s: Optional[float] = None
        self._weights_mb: Optional[float] = None
        self._probe = {"torch": _TorchProbe, "nvml": _NvmlProbe}.get(cfg.memory_probe, lambda: None)()

    # --- lifecycle ---
    def stage_start(self):
        self._t0 = time.perf_counter()
        if self._probe:
            self._probe.start()

    @contextmanager
    def model_loading(self):
        t0 = time.perf_counter()
        yield
        self._load_s = time.perf_counter() - t0
        if self._probe:
            self._weights_mb = self._probe.snapshot_mb()   # память сразу после загрузки весов

    # --- live-события (HF, чат, любой стриминг) ---
    @contextmanager
    def request(self, request_id: str, prompt_tokens: int, batch_size: int = 1, task_type: str = "generate"):
        with self._lock:
            self._reqs[request_id] = _Request(task_type, prompt_tokens, batch_size, time.perf_counter())
        try:
            yield RequestHandle(self, request_id)
        except Exception as e:
            self._end(request_id, error=type(e).__name__)
            raise
        self._end(request_id)

    def _first(self, rid: str):
        with self._lock:
            r = self._reqs[rid]
            if r.t_first is None:
                r.t_first = time.perf_counter()

    def _tokens(self, rid: str, n: int):
        with self._lock:
            self._reqs[rid].output_tokens += n

    def _end(self, rid: str, error: Optional[str] = None):
        with self._lock:
            r = self._reqs[rid]
            r.t_end = time.perf_counter()
            r.error = error

    # --- offline-события: движок сам отдал метрики (vLLM RequestOutput.metrics) ---
    def ingest_completed(self, request_id: str, prompt_tokens: int, output_tokens: int,
                         ttft_s: Optional[float] = None, decode_s: Optional[float] = None,
                         batch_size: int = 1):
        now = time.perf_counter()
        with self._lock:
            r = _Request("generate", prompt_tokens, batch_size, now)
            r.output_tokens = output_tokens
            if ttft_s is not None:
                r.t_first = now + ttft_s
                r.t_end = now + ttft_s + (decode_s or 0.0)
            self._reqs[request_id] = r

    # --- loglikelihood-задачи (MMLU/ARC): генерации нет, только prefill ---
    def loglikelihood_batch(self, n_requests: int, prompt_tokens: int,
                            continuation_tokens: int, seconds: float):
        with self._lock:
            r = _Request("loglikelihood", prompt_tokens, n_requests)
            r.prefill_tokens = prompt_tokens + continuation_tokens
            r.prefill_seconds = seconds
            self._reqs[f"ll:{len(self._reqs)}"] = r

    # --- вся математика здесь, стадии её не знают ---
    def finish(self) -> dict:
        wall = time.perf_counter() - self._t0 if self._t0 else 0.0
        gen = [r for r in self._reqs.values() if r.task_type == "generate" and not r.error]
        ll = [r for r in self._reqs.values() if r.task_type == "loglikelihood"]

        ttft = [(r.t_first - r.t_start) * 1e3 for r in gen if r.t_first]
        tpot = [(r.t_end - r.t_first) * 1e3 / (r.output_tokens - 1)
                for r in gen if r.t_first and r.t_end and r.output_tokens > 1]
        out_tok = sum(r.output_tokens for r in gen)
        decode_s = sum(r.t_end - r.t_first for r in gen if r.t_first and r.t_end)
        ll_tok = sum(r.prefill_tokens for r in ll)
        ll_s = sum(r.prefill_seconds for r in ll)

        mem = {"weights_mb": self._weights_mb}
        if self._probe:
            mem.update(self._probe.stop())

        return {
            "schema_version": 1,
            "stage": self.stage,
            "config_fingerprint": self.cfg.fingerprint(),
            "workload": self.workload if self.cfg.record_workload else {},
            "wall_seconds": round(wall, 3),
            "model_load_seconds": self._load_s,
            "memory_mb": mem,
            "requests": {"total": len(self._reqs), "generate": len(gen),
                         "loglikelihood": len(ll),
                         "errors": sum(1 for r in self._reqs.values() if r.error)},
            "ttft_ms": _summary(ttft),
            "tpot_ms": _summary(tpot),
            "decode_tok_per_s": out_tok / decode_s if decode_s else None,
            "observed_throughput_tok_per_s": out_tok / wall if wall else None,
            "prefill_tok_per_s": ll_tok / ll_s if ll_s else None,   # честно: вместо "генерации" на MMLU
        }