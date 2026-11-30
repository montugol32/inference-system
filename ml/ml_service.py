import asyncio
import argparse
import logging
import signal
import threading
import time

import grpc

# JSON logging is set up before the llm modules are imported, so that anything
# they log at import time (e.g. llama-cpp missing) is JSON too.
from llm import jsonlog
jsonlog.setup("ml")

from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode
from llm import tracing

import proto.ml_service.ml_service_pb2 as ml_service_pb2
import proto.ml_service.ml_service_pb2_grpc as ml_service_pb2_grpc

from llm.inference_engine import LLMInferenceEngine, LLMConfig, BackendType


# In-flight RPCs get this long to finish after SIGTERM. Must fit inside the pod's
# terminationGracePeriodSeconds (90s) after the worker's own drain (up to 60s).
STOP_GRACE_S = 10

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

class MLService(ml_service_pb2_grpc.MLServiceServicer):
    def __init__(self, args):
        self.backend = BackendType(args.backend)
        # A .gguf path for llama.cpp, a Hugging Face id for vLLM; keep the last part.
        self.model_name = args.model.rstrip('/').split('/')[-1]
        self.n_threads = args.threads if self.backend is BackendType.LLAMA_CPP else 0
        self.n_gpu_layer = args.gpu_layer if self.backend is BackendType.LLAMA_CPP else 0

        logger.info("initializing", extra={"backend": self.backend.value, "model": args.model})

        self.engine = None   # llama.cpp
        self.vllm = None     # vLLM
        if self.backend is BackendType.VLLM:
            # Imported here, not at the top: the CPU image has no vLLM installed.
            from llm.vllm_engine import VLLMEngine
            self.vllm = VLLMEngine(
                model=args.model,
                dtype=args.dtype,
                max_num_seqs=args.max_num_seqs,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
            )
            self.warmup_sizes = [int(s) for s in args.vllm_warmup_sizes.split(",") if s.strip()]
        else:
            config = LLMConfig(
                model_path=args.model,
                backend=BackendType.LLAMA_CPP,
                max_token=512,
                temprature=0.7,
                n_thread=args.threads,
                n_gpu_layer=args.gpu_layer,
            )
            self.engine = LLMInferenceEngine(config)

        logger.info("model ready", extra={"model": self.model_name, "backend": self.backend.value,
                                          "threads": self.n_threads, "gpu_layers": self.n_gpu_layer})

    async def Health(self, request, context):
        return ml_service_pb2.HealthResponse(
            status="healthy",
            model_name=self.model_name,
            model_loaded=True,
            backend=self.backend.value,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layer,
        )

    async def InferBatch(self, request, context):
        # The server span for this RPC, continuing the worker's trace: its parent
        # comes from the `traceparent` header in the gRPC metadata. Everything below,
        # including the llama.cpp thread (asyncio.to_thread copies the context) and
        # the JSON log lines, runs inside it.
        with tracer.start_as_current_span(
            "InferBatch",
            context=tracing.extract_context(context.invocation_metadata()),
            kind=SpanKind.SERVER,
            attributes={"request_id": request.batch_id, "backend": self.backend.value,
                        "prompts": len(request.prompts)},
        ) as span:
            try:
                return await self._infer_batch(request, context)
            except asyncio.CancelledError:
                # The caller left. Not an exception the span would otherwise record:
                # CancelledError is a BaseException.
                span.set_attributes({"cancelled": True})
                span.set_status(StatusCode.ERROR, "caller cancelled")
                raise

    async def _infer_batch(self, request, context):
        batch_start = time.time()
        promts = request.prompts
        batch_id = request.batch_id or "unknow"

        # batch_id is the frontend's request id (the worker passes it through), so
        # it is logged as request_id: the same field the Go services use.
        logger.info("request received", extra={"request_id": batch_id, "prompts": len(promts)})
        max_token = request.max_tokens if request.max_tokens>0 else None
        temperature = request.temperature if request.temperature >0 else None
        top_p = request.top_p if request.top_p >0 else None

        if self.backend is BackendType.VLLM:
            # No thread, no lock: vLLM is async. A cancel raises CancelledError
            # inside its generator, which aborts the request (vllm_engine.py).
            inference_result = await self.vllm.generate_batch(
                promts, max_token, temperature, top_p, batch_id
            )
        else:
            inference_result = await self._generate_llama(
                promts, max_token, temperature, top_p, batch_id
            )

        results = [
            ml_service_pb2.InferResult(
                text=result.text,
                token_generated=result.tokens_generated,
                time_ms=result.time_ms,
                error=result.error or "",
            )
            for result in inference_result
        ]
        self._log_results(inference_result, batch_id)

        batch_time = int((time.time() - batch_start) * 1000)
        logger.info("request completed", extra={"request_id": batch_id, "total_ms": batch_time})

        return ml_service_pb2.InferBatchResponse(
            result=results,
            batch_time_ms=batch_time,
        )

    async def _generate_llama(self, promts, max_token, temperature, top_p, batch_id):
        # llama.cpp blocks, so it runs in a worker thread and the event loop stays
        # free for other RPCs. When the caller cancels or its deadline passes,
        # grpc.aio raises CancelledError here — but that does not stop the thread.
        # Setting `stop` does: the engine checks it after every token, and right
        # after it gets the model lock.
        stop = threading.Event()
        work = asyncio.ensure_future(asyncio.to_thread(
            self.engine.generate_batch,
            prompts=promts,
            max_tokens=max_token,
            temperature=temperature,
            top_p=top_p,
            should_stop=stop.is_set,
        ))
        try:
            # shield: cancelling this handler must not cancel `work`, so we can
            # still log how far the generation got once the thread stops.
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            logger.warning("caller gone, stopping generation", extra={"request_id": batch_id})
            stop.set()

            def _log_when_done(f):
                if not f.cancelled():  # cancelled only by asyncio.run's exit cleanup
                    self._log_results(f.result(), batch_id)

            work.add_done_callback(_log_when_done)
            raise

    def _log_results(self, inference_result, batch_id):
        n = len(inference_result)
        for i, result in enumerate(inference_result):
            fields = {
                "request_id": batch_id,
                "prompt_index": i,
                "prompts": n,
                "tokens": result.tokens_generated,
                "generate_ms": result.time_ms,
            }
            if self.backend is BackendType.VLLM:
                fields["ttft_ms"] = result.ttft_ms          # vLLM: time to first token
            else:
                fields["lock_wait_ms"] = result.wait_ms     # llama.cpp: waited for the model lock

            if result.error == "cancelled":
                # Not a fault: the caller left. tokens shows how far generation got
                # before it stopped (0 = cancelled before the first token).
                logger.warning("generation cancelled", extra=fields)
            elif result.error:
                logger.error("generation failed", extra={**fields, "error": result.error})
            else:
                fields["tok_per_s"] = round(result.token_per_second, 1)
                logger.info("generation done", extra=fields)

    def shutdown(self):
        if self.vllm is not None:
            logger.info("shutting down vLLM engine")
            self.vllm.shutdown()

    async def warmup(self):
        if self.vllm is not None:
            await self.vllm.warmup(self.warmup_sizes)


async def serve(args):
    # No thread pool: grpc.aio runs handlers as asyncio tasks, so concurrency is
    # not capped by a max_workers count (the old server allowed 10).
    server = grpc.aio.server()

    tracing.setup("ml")
    servicer = MLService(args)

    # Before listening: in Kubernetes the worker's startup wait and the probes keep
    # the pod unready until this returns, so no request ever waits on a compile.
    await servicer.warmup()

    ml_service_pb2_grpc.add_MLServiceServicer_to_server(servicer, server)

    server.add_insecure_port(f'[::]:{args.port}')
    await server.start()

    # Scripts wait for this message ("ML service listening"); keep its wording.
    logger.info("ML service listening", extra={"port": args.port, "backend": servicer.backend.value})

    # We run as PID 1 in the container, and Linux drops signals PID 1 has no
    # handler for — without this, SIGTERM is ignored and the kubelet waits out
    # the full grace period before SIGKILL. A loop signal handler can't await,
    # so it starts server.stop() as a task.
    loop = asyncio.get_running_loop()
    stop_tasks = []  # keep a reference so the task isn't garbage-collected

    def _shutdown(sig: signal.Signals):
        if stop_tasks:
            return  # second signal while already stopping
        logger.info("shutdown: signal received, stopping",
                    extra={"signal": sig.name, "grace_s": STOP_GRACE_S})
        stop_tasks.append(asyncio.create_task(server.stop(grace=STOP_GRACE_S)))

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _shutdown, sig)

    await server.wait_for_termination()
    servicer.shutdown()
    tracing.shutdown()   # flush the spans still buffered for export
    logger.info("ML service stopped")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Python ML service')
    parser.add_argument('--port', type=int, default=50060, help='grpc port')
    parser.add_argument('--backend', choices=[b.value for b in BackendType],
                        default=BackendType.LLAMA_CPP.value, help='inference backend')
    parser.add_argument('--model', type=str, required=True,
                        help='llama_cpp: path to a .gguf file; vllm: Hugging Face model id')
    # llama.cpp only
    parser.add_argument('--threads', type=int, default=4, help='llama_cpp: CPU threads')
    parser.add_argument('--gpu-layer', type=int, default=0, help='llama_cpp: GPU layers (0=CPU only)')
    # vLLM only
    parser.add_argument('--dtype', default='auto', help='vllm: weight dtype; float16 on a T4')
    parser.add_argument('--max-num-seqs', type=int, default=64,
                        help='vllm: sequences batched at once; keep the worker\'s --processors <= this')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.9,
                        help='vllm: fraction of GPU memory for weights + KV cache')
    parser.add_argument('--max-model-len', type=int, default=2048, help='vllm: context length')
    parser.add_argument('--vllm-warmup-sizes', default='1,2,3,7,8,16,31,32,64',
                        help='vllm: concurrent batch sizes to run before listening; "" disables')

    args = parser.parse_args()

    asyncio.run(serve(args))