import asyncio
import logging
import time
import uuid
from typing import List, Optional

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

        engine_args = AsyncEngineArgs(
            model=model,
            dtype=dtype,                    # "float16" on a T4: it has no bfloat16
            max_num_seqs=max_num_seqs,      # sequences the engine runs at once
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            disable_log_stats=True,         # no periodic throughput lines in the log
        )
        logger.info(
            f"Starting vLLM engine: {model} (dtype={dtype}, max_num_seqs={max_num_seqs}) "
            "— the first start compiles kernels"
        )
        start = time.time()
        self.engine = AsyncLLM.from_engine_args(engine_args)
        logger.info(f"vLLM engine ready in {time.time() - start:.0f}s")

    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        request_id: str = "",
    ) -> InferenceResult:
        params = SamplingParams(
            max_tokens=max_tokens or self.default_max_tokens,
            temperature=temperature or self.default_temperature,
            top_p=top_p or self.default_top_p,
        )

        rid = f"{request_id or 'req'}-{uuid.uuid4().hex[:8]}"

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
            logger.warning(
                f"[vllm] {rid}: caller gone, aborted after {n} tokens "
                f"in {int((time.time() - start) * 1000)}ms"
            )

            try:
                await self.engine.abort(rid)
            except Exception as abort_err:  # best effort; never mask the cancel
                logger.warning(f"[vllm] {rid}: abort raised {abort_err!r}")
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
            self.generate(p, max_tokens, temperature, top_p, f"{batch_id}-{i}")
            for i, p in enumerate(prompts)
        )))

    def shutdown(self):
        # The engine core runs in a separate process that holds the GPU. Stop it
        # explicitly, or it can outlive us and keep the GPU memory allocated.
        self.engine.shutdown()
