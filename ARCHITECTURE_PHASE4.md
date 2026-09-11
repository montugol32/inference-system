# Architecture Snapshot — Post Phase 4

**Type:** Temporary snapshot doc (not the living record)
**Date:** 2026-07-16
**Status:** Phase 4 (bounded queue, backpressure, metrics, graceful shutdown) implemented

> This file is a point-in-time checkpoint, written right after Phase 4 landed,
> so the next phase (dynamic batcher / router) has a clear "before" state to
> diff against. It is **not** meant to be maintained long-term — `project_2.md`
> remains the source of truth for ongoing state per `claude.md`. Delete or
> fold this into `project_2.md` once Phase 5 starts.

---

## 1. What Phase 4 Actually Delivered

The original roadmap in `claude.md` described Phase 4 as "bounded queue, in
progress." The code now on disk goes further than that scope:

| Capability | File | Status |
|---|---|---|
| Bounded queue (buffered channel) | `internal/queue/bounded_queue.go` | ✅ Done |
| Non-blocking `Enqueue`, fast rejection when full | same | ✅ Done |
| Context-aware `Dequeue` (clean goroutine exit) | same | ✅ Done |
| Processor goroutine pool | `cmd/worker/main.go` | ✅ Done |
| Backpressure → `ResourceExhausted` to caller | `cmd/worker/main.go` | ✅ Done |
| Frontend retry-on-shed across worker pool | `cmd/frontend/main.go` | ✅ Done |
| Prometheus metrics (worker + frontend) | `internal/metrics/metrics.go` | ✅ Done |
| Graceful shutdown / drain on SIGTERM | both `cmd/worker`, `cmd/frontend` | ✅ Done |
| Queue unit tests incl. concurrency/race coverage | `internal/queue/bounded_queue_test.go` | ✅ Done |
| Dynamic batcher | `internal/batch/` | ❌ Not started — flags exist (`--max-batch-size`, `--max-wait-ms`) but are unused (`_ = *maxBatchSize`) |
| Router service | `internal/router/` (dir exists, empty) | ❌ Not started |

---

## 2. High-Level Architecture

```text
Client (Go test client / curl)
        │
        │ gRPC Predict
        ▼
┌───────────────────────────────────────────┐
│   Frontend  :8080   (metrics :9100)        │
│   - Round-robin worker selection            │
│   - Retries on ResourceExhausted/Unavailable│
│   - One deadline (--request-timeout) shared │
│     across all retry attempts               │
│   - Sheds to client if ALL workers busy     │
└──────────────────┬──────────────────────────┘
                   │ gRPC Predict (per attempt)
      ┌────────────┼────────────┐
      ▼            ▼            ▼
  Worker-1     Worker-2     Worker-3
  :50051       :50051       :50051
  metrics:9101 metrics:9102 metrics:9103
      │            │            │
      │  Bounded queue (cap N) + processor pool
      │  Enqueue: non-blocking, rejects when full
      │  Processor: dequeue → InferBatch → respond
      │
      │ gRPC InferBatch (ml_service.proto)
      ▼            ▼            ▼
  ml-svc-1     ml-svc-2     ml-svc-3
  :50060       :50060       :50060
      │            │            │
      └────────────┴────────────┘
           TinyLlama GGUF (llama-cpp-python)
```

1:1 worker↔ML-service pairing is unchanged from `project_2.md`. Phase 4 adds
a resilience layer on top: **workers shed load instead of queueing
unboundedly, and the frontend routes around shed load instead of failing the
client outright.**

---

## 3. Request Lifecycle (Updated)

```text
1.  Client sends Predict(request_id, input_text) to frontend
2.  Frontend wraps the call in one shared deadline (--request-timeout, 90s default)
3.  Frontend picks a starting worker via round-robin offset
4.  Frontend calls worker.Predict
5.  Worker.Predict:
      a. Wrap request as QueuedRequest, create buffered response channel
      b. queue.Enqueue() — non-blocking
         - full?  → increment Rejected metric, return ResourceExhausted immediately
         - space? → increment Enqueued metric, block on respCh (or ctx.Done)
6.  A processor goroutine (of N, default 1 — see §4.1) dequeues the request
      a. Records queue wait time (metrics.QueueWait histogram)
      b. If caller already cancelled: short-circuits with Canceled, skips ML call
      c. Calls mlClient.InferBatch with a --ml-timeout deadline (default 60s)
      d. Records InferDuration histogram (success only)
      e. Classifies outcome into Completed{ok, cancelled, infer_error, model_error, empty_result}
      f. Sends QueuedResponse back on respCh
7.  Worker.Predict receives from respCh, returns PredictResponce with latency breakdown
8.  Frontend receives result:
      - success            → return to client, record latency
      - ResourceExhausted/Unavailable → retry next worker in pool (Retries metric++)
      - any other error    → return to client immediately (no retry)
9.  If every worker in the pool sheds the request → frontend itself returns
    ResourceExhausted to the client ("all N workers busy")
```

Compare to `project_2.md` §2.4: steps 5–6 (enqueue/backpressure) and the
frontend retry loop (step 8) are new in Phase 4. Everything from "Worker
enqueues request" onward used to be a straight call-through; it is now a
real queue with a bounded capacity and an explicit shed path.

---

## 4. Key Design Decisions Made During Phase 4

### 4.1 `--processors` must equal ML service concurrency (currently 1)

The Python ML service holds a single `llama.cpp` model instance behind a
lock — it can only run one inference at a time per pod. Running more worker
processor goroutines than that doesn't add throughput: the extra goroutines
dequeue instantly and then block on Python's internal lock, which is an
**invisible second queue** with no capacity limit, no fast-fail, and no
depth metric. Symptom if this is misconfigured: `worker_queue_depth` reads
near-zero while real end-to-end latency balloons to tens of seconds, and
requests burn through `--ml-timeout` while sitting on that hidden lock.

**Rule:** don't raise `--processors` above what the ML service can genuinely
run in parallel, without also changing the ML-service-side concurrency model.

### 4.2 Queue depth is read, not tracked

`BoundedQueue.Depth()` returns `len(q.ch)` directly rather than maintaining
a separate atomic counter incremented/decremented around each send/receive.
A separate counter can transiently read `-1` or drift under concurrency,
because there's a window between the channel operation and the counter
update where the two disagree. Reading the channel's own length has no such
window. Same reasoning applies to the Prometheus gauge:
`SetQueueDepthSource` registers a `GaugeFunc` that reads `q.Depth()` live
rather than a gauge that's `Inc()`/`Dec()`'d at call sites.

### 4.3 Frontend retry is scoped to "shed" errors only

`shouldTryNextWorker` retries only on `ResourceExhausted` (queue full) and
`Unavailable` (worker down/restarting) — anything else (bad input,
inference failure, model error) is returned to the client immediately.
Retrying those would silently hide real failures behind extra latency and
wouldn't reflect the actual outcome the client should see.

### 4.4 Shutdown ordering: processors must outlive `GracefulStop`

In `cmd/worker/main.go`, `handleShutdown` calls `GracefulStop()` (stops
accepting new RPCs, waits for in-flight ones) **before** cancelling the
processor goroutines. In-flight `Predict` handlers are blocked waiting on
`respCh`, which only a live processor can fill. Cancelling processors first
would strand every already-queued request and force every drain to hit the
full `--drain-timeout` instead of completing normally.

### 4.5 Metrics are per-process, not shared

Each worker and the frontend run their own private Prometheus `Registry`
(`newRegistry()` in `internal/metrics/metrics.go`) and serve it on their own
`--metrics-port`. There's no shared/global registry. Worker metrics carry a
`worker_id` const label so a scraper hitting all three worker metrics
endpoints (`9101`/`9102`/`9103` in compose) can tell replicas apart.

---

## 5. Docker Compose Surface (Phase 4 additions)

| Container | New in Phase 4 | Notes |
|---|---|---|
| worker-1/2/3 | `--queue-size`, `--processors`, `9100→9101/2/3` metrics port | `stop_grace_period: 90s` — must exceed `--drain-timeout` or Docker SIGKILLs mid-drain |
| frontend | `9100→9100` metrics port, retry loop | `stop_grace_period: 45s` |

Env-overridable knobs added: `WORKER_QUEUE_SIZE`, `WORKER_PROCESSORS`,
`WORKER_MAX_TOKENS`, `FRONTEND_PORT`, `FRONTEND_METRICS_PORT`.

---

## 6. What's Still Not Real (Carried Over / Unchanged)

- **Dynamic batcher**: `--max-batch-size` / `--max-wait-ms` flags exist on
  the worker but are explicitly discarded (`_ = *maxBatchSize`). Every
  `InferBatch` call still sends exactly one prompt.
- **Router service**: `internal/router/` and `proto/router/` exist but
  nothing consumes them yet; the frontend does plain round-robin, not
  model-aware or health-aware routing.
- **Pre/post-processing**: still stubs (`PreproccessMs`, `PostprocessMs`
  always `0` in the latency breakdown).

---

## 7. Next Phase

Per `claude.md`'s roadmap, next up is the **dynamic batcher**
(`internal/batch/`), which will need to reconcile with §4.1 above — batching
across requests only helps if the ML service is changed to accept and
process a batch in one call, not just Go-side buffering in front of a
still-single-request Python call.
