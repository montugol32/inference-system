import asyncio
import argparse
import logging
import signal
import threading
import time

import grpc

import proto.ml_service.ml_service_pb2 as ml_service_pb2
import proto.ml_service.ml_service_pb2_grpc as ml_service_pb2_grpc

from llm.inference_engine import LLMInferenceEngine, LLMConfig, BackendType


# In-flight RPCs get this long to finish after SIGTERM. Must fit inside the pod's
# terminationGracePeriodSeconds (90s) after the worker's own drain (up to 60s).
STOP_GRACE_S = 10

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MLService(ml_service_pb2_grpc.MLServiceServicer):
    def __init__(self,model_path:str,n_threads:int=4,n_gpu_layer:int=0):
        logger.info(f"Initializing ML service")
        logger.info(f" Model: {model_path}")
        logger.info(f"Thread: {n_threads}")
        logger.info(f" GPU layers: {n_gpu_layer}")

        config = LLMConfig(
            model_path=model_path,
            backend=BackendType.LLAMA_CPP,
            max_token=512,
            temprature=0.7,
            n_thread=n_threads,
            n_gpu_layer=n_gpu_layer,
        )

        self.engine = LLMInferenceEngine(config)
        self.model_name = model_path.split('/')[-1]
        self.n_threads=n_threads
        self.n_gpu_layer=n_gpu_layer

        logger.info(f"ML service ready: {self.model_name}")
    
    async def Health(self, request, context):
        return ml_service_pb2.HealthResponse(
            status="healthy",
            model_name=self.model_name,
            model_loaded=True,
            backend="llama_cpp",
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layer,
        )
    
    async def InferBatch(self, request, context):
        batch_start = time.time()
        promts = request.prompts
        batch_id = request.batch_id or "unknow"

        logger.info(f"Batch {batch_id}:Received {len(promts)} promts")
        max_token = request.max_tokens if request.max_tokens>0 else None
        temperature = request.temperature if request.temperature >0 else None
        top_p = request.top_p if request.top_p >0 else None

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
            inference_result = await asyncio.shield(work)
        except asyncio.CancelledError:
            logger.warning(f"Batch {batch_id}: caller gone, stopping generation")
            stop.set()

            def _log_when_done(f):
                if not f.cancelled():  # cancelled only by asyncio.run's exit cleanup
                    self._log_results(f.result(), len(promts))

            work.add_done_callback(_log_when_done)
            raise

        results = [
            ml_service_pb2.InferResult(
                text=result.text,
                token_generated=result.tokens_generated,
                time_ms=result.time_ms,
                error=result.error or "",
            )
            for result in inference_result
        ]
        self._log_results(inference_result, len(promts))

        batch_time = int((time.time() - batch_start) * 1000)
        logger.info(f"Batch {batch_id}: Complated in {batch_time}ms")

        return ml_service_pb2.InferBatchResponse(
            result=results,
            batch_time_ms=batch_time,
        )

    def _log_results(self, inference_result, n):
        for i, result in enumerate(inference_result):
            if result.error == "cancelled":
                # Not a fault: the caller left. tokens/time show how far generation
                # got before it stopped (0 tokens = cancelled before the first token).
                logger.warning(
                    f"[{i+1}/{n}] Cancelled after {result.tokens_generated} tokens "
                    f"in {result.time_ms}ms (waited {result.wait_ms}ms for model lock)"
                )
            elif result.error:
                logger.error(f"[{i+1}/{n}] Error:{result.error}")
            else:
                logger.info(
                    f"[{i+1}/{n}] {result.tokens_generated} tokens in {result.time_ms}ms "
                    f"({result.token_per_second:.1f} tok/s, waited {result.wait_ms}ms for model lock)"
                )
        
     # We run as PID 1 in the container, and Linux drops signals PID 1 has no
    # handler for — without this, SIGTERM is ignored and the kubelet waits out
    # the full grace period before SIGKILL. A loop signal handler can't await,
    # so it starts server.stop() as a task.
async def serve(port: int, model_path: str, n_threads: int = 4, n_gpu_layer: int = 0):
    server = grpc.aio.server()

    ml_service_pb2_grpc.add_MLServiceServicer_to_server(
        MLService(model_path, n_threads, n_gpu_layer), server
    )

    server.add_insecure_port(f'[::]:{port}')
    await server.start()

    logger.info(f"ML service listening on port {port}")
    logger.info("Ready to serve inference request from go worker")

    loop = asyncio.get_running_loop()
    stop_tasks = [] 

    def _shutdown(sig: signal.Signals):
        if stop_tasks:
            return  # second signal while already stopping
        logger.info(f"{sig.name} received — stopping (grace {STOP_GRACE_S}s)")
        stop_tasks.append(asyncio.create_task(server.stop(grace=STOP_GRACE_S)))

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _shutdown, sig)

    await server.wait_for_termination()
    logger.info("ML service stopped")
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Python ML service')
    parser.add_argument('--port', type=int, default=50060, help='grpc port')
    parser.add_argument('--model', type=str, required=True, help='path model file(.gguf)')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads')
    parser.add_argument('--gpu-layer', type=int, default=0, help='GPU layers (0=CPU only)')

    args = parser.parse_args()

    asyncio.run(serve(args.port, args.model, args.threads, args.gpu_layer))

        
        