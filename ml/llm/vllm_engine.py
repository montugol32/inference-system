import asyncio
import logging
import time
import uuid
from typing import List, Optional

from opentelemetry import trace

from llm.inference_engine import InferenceResult

try:
    from vllm import AsyncEngineArgs, SamplingParams
    try:
        # vLLM's current (V1) async engine.
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError:
        # Older releases expose it only under this name.
        from vllm import AsyncLLMEngine as AsyncLLM
except ImportError as e:
    raise ImportError(
        "the vLLM backend needs vLLM: pip install vllm==0.34.0 (GPU host only)"
    ) from e

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

# Batch sizes the warm-up runs before the service listens. On a T4, vLLM's attention
# and top-p kernels are Triton kernels that compile on first use for each new
# shape class (measured in M2: ~4s to first token at batch 8). Triton specializes on
# properties such as "is 1" and "divisible by 16", so the list mixes odd sizes and
# multiples of 16.
DEFAULT_WARMUP_SIZES = (1, 2, 3, 7, 8, 16, 31, 32, 64)

_WARMUP_PROMPT = "Write the numbers from 1 to 1000 in words, one per line: one, two, three,"


def _warmup_prompt(i: int) -> str:
    # Vary the prompt length too: prefill shapes depend on the token count.
    return _WARMUP_PROMPT + " four, five," * (i % 4)

class VLLMEngine:
    def __init__(
        self,
        model: str,
        dtype: str = "auto",
        max_num_seqs: int = 64,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 2048,
        default_max_tokens: int = 512,
        default_temperature: float = 0.7,
        default_top_p: float = 0.9,
    ):
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.max_num_seqs = max_num_seqs

        engine_args = AsyncEngineArgs(
            model=model,
            dtype=dtype,                    # "float16" on a T4: it has no bfloat16
            max_num_seqs=max_num_seqs,      # sequences the engine runs at once
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            disable_log_stats=True,         # no periodic throughput lines in the log
        )
        logger.info("starting vLLM engine (the first start compiles kernels)",
                    extra={"model": model, "dtype": dtype, "max_num_seqs": max_num_seqs})
        start = time.time()
        self.engine = AsyncLLM.from_engine_args(engine_args)
        logger.info("vLLM engine ready", extra={"took_s": round(time.time() - start)})

    async def generate(self, prompt: str, max_tokens: Optional[int] = None,
                       temperature: Optional[float] = None, top_p: Optional[float] = None,
                       request_id: str = "", prompt_index: int = 0) -> InferenceResult:
        # One span per prompt. With gather, each prompt runs in its own task, and
        # each task copies the context, so every span's parent is InferBatch.
        with tracer.start_as_current_span("model.generate", attributes={
                "backend": "vllm", "prompt_index": prompt_index}) as span:
            try:
                result = await self._generate(prompt, max_tokens, temperature, top_p,
                                              request_id, prompt_index)
            except asyncio.CancelledError:
                span.set_attribute("cancelled", True)
                raise
            span.set_attributes({"tokens": result.tokens_generated, "ttft_ms": result.ttft_ms,
                                 "cancelled": False})
            if result.error:
                span.set_status(trace.StatusCode.ERROR, result.error)
            return result

    async def _generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        request_id: str = "",
        prompt_index: int = 0,
    ) -> InferenceResult:
        params = SamplingParams(
            max_tokens=max_tokens or self.default_max_tokens,
            temperature=temperature or self.default_temperature,
            top_p=top_p or self.default_top_p,
        )

        rid = f"{request_id or 'req'}-{prompt_index}-{uuid.uuid4().hex[:8]}"

        start = time.time()
        ttft_ms = 0
        last = None

        try:
            # Each yield is the request's output so far (cumulative); the last one
            # is the finished result.
            async for out in self.engine.generate(prompt, params, rid):
                if last is None:
                    ttft_ms = int((time.time() - start) * 1000)
                last = out
        except asyncio.CancelledError:
            # The caller left (grpc.aio cancels our task). Closing the generator
            # should make vLLM drop the request; abort explicitly as well, so a
            # cancelled request can't keep a batch slot. Aborting an id vLLM has
            # already dropped is harmless.
            n = len(last.outputs[0].token_ids) if last else 0
            logger.warning("caller gone, aborted", extra={
                "request_id": request_id, "prompt_index": prompt_index, "vllm_request_id": rid,
                "tokens": n, "generate_ms": int((time.time() - start) * 1000)})

            try:
                await self.engine.abort(rid)
            except Exception as abort_err:  # best effort; never mask the cancel
                logger.warning("abort raised", extra={
                    "request_id": request_id, "vllm_request_id": rid, "error": repr(abort_err)})
            raise

        except Exception as e:
            return InferenceResult(
                text="", tokens_generated=0,
                time_ms=int((time.time() - start) * 1000),
                token_per_second=0, error=str(e), ttft_ms=ttft_ms,
            )

        elapsed_ms = int((time.time() - start) * 1000)
        completion = last.outputs[0]
        n = len(completion.token_ids)
        return InferenceResult(
            text=completion.text,
            tokens_generated=n,
            time_ms=elapsed_ms,
            token_per_second=(n / elapsed_ms) * 1000 if elapsed_ms > 0 else 0,
            error=None,
            ttft_ms=ttft_ms,
        )


    async def warmup(self, sizes, max_tokens: int = 16):
        """Run concurrent batches of each size so Triton compiles its kernel variants
        now, while the service isn't listening, not during a user's request."""
        sizes = sorted({s for s in sizes if 0 < s <= self.max_num_seqs})
        if not sizes:
            logger.info("warm-up skipped")
            return
        total = time.time()
        for n in sizes:
            start = time.time()
            # Same sampling settings the worker sends (temperature 0.7, top-p 0.9):
            # top-p has its own kernels, so warming up without it would miss them.
            results = await asyncio.gather(*(
                self.generate(_warmup_prompt(i), max_tokens,
                              self.default_temperature, self.default_top_p,
                              f"warmup-{n}", i)
                for i in range(n)
            ))
            errors = sum(1 for r in results if r.error)
            logger.info("warm-up batch done", extra={
                "concurrent": n, "took_ms": int((time.time() - start) * 1000), "errors": errors})
        logger.info("warm-up done", extra={"took_s": round(time.time() - total)})

    async def generate_batch(
        self,
        prompts: List[str],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        batch_id: str = "",
    ) -> List[InferenceResult]:
        # Submit all of this RPC's prompts at once. The engine batches them with
        # each other and with every other RPC in flight. If the RPC is cancelled,
        # gather cancels each generate(), and each aborts its own request.
        return list(await asyncio.gather(*(
            self.generate(p, max_tokens, temperature, top_p, batch_id, i)
            for i, p in enumerate(prompts)
        )))

    def shutdown(self):
        # The engine core runs in a separate process that holds the GPU. Stop it
        # explicitly, or it can outlive us and keep the GPU memory allocated.
        self.engine.shutdown()
