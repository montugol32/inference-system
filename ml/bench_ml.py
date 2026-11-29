"""
Benchmark and cancellation check for the ML service, talking to it directly
(no worker, no frontend). Used for Phase 6 M2; see PHASE6_PLAN.md.

    python bench_ml.py --addr localhost:50060 --levels 1,8,32,64
    python bench_ml.py --addr localhost:50060 --cancel-test

For each concurrency level it sends that many InferBatch calls at once and reports
total tokens/s and per-request latency: the same shape as the offline table in
PHASE6_PLAN.md §3, but through gRPC and the service's own code.
"""
import argparse
import asyncio
import statistics
import sys
import time

import grpc

sys.path.insert(0, ".")
import proto.ml_service.ml_service_pb2 as pb  # noqa: E402
import proto.ml_service.ml_service_pb2_grpc as pbg  # noqa: E402

# Raw prompts (no chat template) often make TinyLlama stop at once; this one
# reliably generates until max_tokens, so every request does comparable work.
PROMPT = "Write the numbers from 1 to 1000 in words, one per line: one, two, three,"


async def one(stub, batch_id, max_tokens):
    start = time.time()
    resp = await stub.InferBatch(
        pb.InferBatchRequest(prompts=[PROMPT], max_tokens=max_tokens,
                             temperature=0.7, top_p=0.9, batch_id=batch_id),
        timeout=600,
    )
    return time.time() - start, resp.result[0].token_generated, resp.result[0].error


async def level(stub, n, max_tokens, run):
    start = time.time()
    rs = await asyncio.gather(*(one(stub, f"bench-r{run}-c{n}-{i}", max_tokens) for i in range(n)))
    wall = time.time() - start
    lat = sorted(r[0] for r in rs)
    tokens = sum(r[1] for r in rs)
    errors = sum(1 for r in rs if r[2])
    print(f"{n:>4} concurrent: wall {wall:6.2f}s | {tokens / wall:7.0f} tok/s total | "
          f"latency p50 {statistics.median(lat):5.2f}s max {lat[-1]:5.2f}s | "
          f"{tokens / n:5.0f} tokens/request | errors {errors}")


async def cancel_test(stub, max_tokens):
    # 8 long requests in flight; cancel one after 0.5s. The cancelled one should be
    # aborted in the engine (see the ML service log) and the others unaffected.
    tasks = [asyncio.ensure_future(one(stub, f"cancel-test-{i}", max_tokens)) for i in range(8)]
    await asyncio.sleep(0.5)
    tasks[0].cancel()
    rs = await asyncio.gather(*tasks, return_exceptions=True)
    print(f"request 0: {'cancelled' if isinstance(rs[0], asyncio.CancelledError) else rs[0]}")
    ok = [r for r in rs[1:] if not isinstance(r, BaseException)]
    print(f"requests 1-7: {len(ok)} completed, {sum(r[1] for r in ok)} tokens, "
          f"errors {sum(1 for r in ok if r[2])}")
    print("now check the ML service log for: caller gone, aborted after N tokens")


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--addr", default="localhost:50060")
    p.add_argument("--levels", default="1,8,32,64")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--cancel-test", action="store_true")
    a = p.parse_args()

    async with grpc.aio.insecure_channel(a.addr) as ch:
        await asyncio.wait_for(ch.channel_ready(), timeout=600)
        stub = pbg.MLServiceStub(ch)
        h = await stub.Health(pb.HealthRequest())
        print(f"health: {h.status} | backend {h.backend} | model {h.model_name}")
        await one(stub, "bench-warmup", 8)
        if a.cancel_test:
            await cancel_test(stub, max(a.max_tokens, 512))
        else:
            for run, n in enumerate(int(x) for x in a.levels.split(",")):
                await level(stub, n, a.max_tokens, run)


if __name__ == "__main__":
    asyncio.run(main())