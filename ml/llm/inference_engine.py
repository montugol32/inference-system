"""
LLM Inference Engine
"""
import logging
import threading
import time
from typing import Callable, List, Optional
from dataclasses import dataclass
from enum import Enum

# API only: with no tracer provider configured (tracing off), these spans are no-ops.
from opentelemetry import trace

try:
    from llama_cpp import Llama, StoppingCriteriaList
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    # Expected on vLLM-only hosts (e.g. Colab); fatal only if llama_cpp is the backend.
    logging.getLogger(__name__).warning("llama-cpp-python not installed")

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

class BackendType(Enum):
    LLAMA_CPP = "llama_cpp"
    VLLM = "vllm"

@dataclass
class LLMConfig:
    """Configuration for LLM inference"""
    model_path:str
    backend: BackendType = BackendType.LLAMA_CPP
    max_token : int = 512
    temprature: float = 0.7
    top_p : float = 0.9
    context_length : int = 2048
    n_thread : int = 4
    n_gpu_layer : int = 0

@dataclass
class InferenceResult:
    text : str
    tokens_generated: int
    time_ms : int
    token_per_second : float
    error : Optional[str] = None
    # Time spent waiting for the model lock before inference could start. Non-zero
    # means requests are queueing behind each other inside this ML service.
    wait_ms : int = 0
    # vLLM only: time from submitting the request to its first token. vLLM has no
    # model lock, so this replaces wait_ms as the "how long did it queue" signal.
    ttft_ms : int = 0

class LLMInferenceEngine:
    """
    LLM Inference Engine
    """
    def __init__(self,config: LLMConfig):
        self.config = config
        self.model = None

        # A Llama instance owns a single llama.cpp context and KV-cache. Concurrent
        # calls into it corrupt that state, and the gRPC server hands us requests
        # from a thread pool, so every entry into self.model must hold this lock.
        self._model_lock = threading.Lock()

        if not LLAMA_CPP_AVAILABLE:
            raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        self._load_model()
    
    def _load_model(self):
        logger.info("loading model", extra={"model": self.config.model_path})

        self.model = Llama(
            model_path = self.config.model_path,
            n_ctx = self.config.context_length,
            n_threads = self.config.n_thread,
            n_gpu_layers = self.config.n_gpu_layer,
            verbose = False
        )
        logger.info("model loaded", extra={"threads": self.config.n_thread, "gpu_layers": self.config.n_gpu_layer})

    def generate(self, prompt: str, max_tokens: Optional[int] = None,
                 temperature: Optional[float] = None, top_p: Optional[float] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> InferenceResult:
        lock_start = time.time()
        lock_start_ns = time.time_ns()
        max_tokens = max_tokens or self.config.max_token
        temperature = temperature or self.config.temprature
        top_p = top_p or self.config.top_p

        with self._model_lock:
            wait_ms = int((time.time() - lock_start) * 1000)
            # Recorded after the fact, from lock_start to now. This runs in the
            # asyncio.to_thread worker, which copied the caller's context, so the
            # span's parent is the InferBatch server span.
            tracer.start_span("model.lock_wait", start_time=lock_start_ns,
                              attributes={"lock_wait_ms": wait_ms}).end()

            # The caller may have given up while we waited for the lock.
            # Skip the model entirely, including prompt prefill.
            if should_stop is not None and should_stop():
                trace.get_current_span().set_attribute("skipped_after_lock_wait", True)
                return InferenceResult(
                    text="", tokens_generated=0, time_ms=0,
                    token_per_second=0, error="cancelled", wait_ms=wait_ms,
                )

            # llama.cpp calls this after every generated token; returning
            # True ends generation there and returns what it has so far.
            stopping_criteria = None
            if should_stop is not None:
                stopping_criteria = StoppingCriteriaList(
                    [lambda input_ids, logits: should_stop()]
                )

            start_time = time.time()
            with tracer.start_as_current_span("model.generate", attributes={
                    "max_tokens": max_tokens, "backend": "llama_cpp"}) as span:
                return self._run(prompt, max_tokens, temperature, top_p, stopping_criteria,
                                 should_stop, start_time, wait_ms, span)

    def _run(self, prompt, max_tokens, temperature, top_p, stopping_criteria,
             should_stop, start_time, wait_ms, span) -> InferenceResult:
        try:
            output = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                echo=False,
                stopping_criteria=stopping_criteria,
            )
            generate_text = output['choices'][0]['text']
            elapsed_time = int((time.time() - start_time) * 1000)

            # Real token count from llama.cpp, not a word count.
            tokens_generated = output['usage']['completion_tokens']
            tokens_per_second = (tokens_generated / elapsed_time) * 1000 if elapsed_time > 0 else 0

            # finish_reason is "stop" for both a natural end and our
            # criterion, so ask should_stop again to tell them apart.
            cancelled = should_stop is not None and should_stop()
            span.set_attributes({"tokens": tokens_generated, "cancelled": cancelled})

            return InferenceResult(
                text=generate_text,
                tokens_generated=tokens_generated,
                time_ms=elapsed_time,
                token_per_second=tokens_per_second,
                error="cancelled" if cancelled else None,
                wait_ms=wait_ms,
            )
        except Exception as e:
            elapsed_time = int((time.time() - start_time) * 1000)
            span.record_exception(e)
            span.set_status(trace.StatusCode.ERROR, str(e))
            return InferenceResult(
                text="", tokens_generated=0, time_ms=elapsed_time,
                token_per_second=0, error=str(e), wait_ms=wait_ms,
            )

    def generate_batch(self, prompts: List[str], max_tokens: Optional[int] = None,
                       temperature: Optional[float] = None, top_p: Optional[float] = None,
                       should_stop: Optional[Callable[[], bool]] = None) -> List[InferenceResult]:
        results = []
        for i, prompt in enumerate(prompts):
            if should_stop is not None and should_stop():
                logger.info("batch cancelled", extra={"prompts_done": i, "prompts": len(prompts)})
                break
            logger.debug("processing prompt", extra={"prompt_index": i, "prompts": len(prompts)})
            results.append(self.generate(prompt, max_tokens, temperature, top_p, should_stop))
        return results