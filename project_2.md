# Distributed ML Inference System
## Current Project Documentation

**Version:** 0.8.0 (released 2026-12-06)  
**Documentation Date:** 2026-12-06  
**Current State:** Phases 0–8 complete. A public HTTPS/JSON gateway (API keys, per-key
rate limits and token quotas, TLS) in front of a gRPC stack that runs on a local 3-node
kind cluster or under Docker Compose, with real LLM inference end to end, a vLLM
backend measured on a T4, and full observability. This file is the detailed record of
what exists and why; [README.md](README.md) is the entry point and
[BENCHMARKS.md](BENCHMARKS.md) holds the measurements.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Current Architecture](#2-current-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Component Details](#4-component-details)
5. [Proto Definitions](#5-proto-definitions)
6. [Build & Run](#6-build--run)
7. [Development Progress](#7-development-progress)
8. [Roadmap](#8-roadmap)
9. [Technical Decisions](#9-technical-decisions)
10. [Current Gaps and Next Steps](#10-current-gaps-and-next-steps)

---

## 1. Project Overview

### 1.1 What This Project Is
A horizontally-scalable ML inference system with Go services for orchestration and Python services for model execution. The full Docker stack is running and serving real LLM inference through the complete request chain.

### 1.2 Long-Term Product Direction

| Modality | Models | Status |
|----------|--------|--------|
| **LLM** | TinyLlama, Phi-3, Llama-3, Mistral | 🔨 In Progress |
| **Image Generation** | Stable Diffusion-style models | 📋 Planned |
| **Audio** | Whisper, TTS | 📋 Planned |
| **Video** | Video generation, processing | 📋 Planned |
| **Agentic Workflows** | Multi-step reasoning, tool use | 📋 Planned |
| **RL / World Models** | Environment and simulation workloads | 📋 Planned |

### 1.3 Design Principles
1. **Production-oriented**: service boundaries and interfaces defined early.
2. **Language split by responsibility**: Go for orchestration, Python for ML inference.
3. **Proto-first interfaces**: gRPC contracts define boundaries before implementation.
4. **1:1 worker:ML service mapping**: each Go worker owns exactly one Python ML service.
5. **Fail fast**: workers refuse to start if their paired ML service is not healthy.

---

## 2. Current Architecture

### 2.1 High-Level Architecture

```text
Client (curl, any HTTP client)             Go test client (Compose: straight to the frontend)
        │ HTTPS POST /v1/completions                │ gRPC Predict
        │ Authorization: Bearer isk_…               │
        ▼                                           │
┌────────────────────────────────────────────┐      │
│   Gateway  :8443 HTTPS (metrics :9100)     │      │   Kubernetes only (Phase 8);
│   - API key → request rate → validation    │      │   host port 18080 on kind
│     → daily token quota (401/429/400)      │      │
│   - TLS, request ids, error mapping §9.28  │      │
│   - traces start here                      │      │
└──────────────────┬─────────────────────────┘      │
                   │ gRPC Predict (plaintext, in-cluster)
                   ▼◄───────────────────────────────┘
┌────────────────────────────────────────────┐
│   Frontend  :8080      (metrics :9100)     │
│   - Resolves workers via DNS (--target)    │
│   - gRPC round_robin across all of them    │
│   - Retries on ResourceExhausted/Unavailable│
│   - One deadline (--request-timeout) shared │
│     across all retry attempts               │
│   - Sheds to client if all attempts shed    │
└──────────────────┬─────────────────────────┘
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
           TinyLlama GGUF
          llama-cpp-python
```

**1:1 mapping:** each Go worker is permanently paired to one Python ML service. They share no state with other pairs.

**The edge (Phase 8):** on Kubernetes the gateway is the only public entry point
(§4.8); the frontend is ClusterIP only. Docker Compose runs the internal stack without
a gateway, reached with the gRPC client.

**Resilience layer (Phase 4):** workers shed load instead of queueing unboundedly, and
the frontend routes around shed load instead of failing the client outright.

**Same shape on Kubernetes (Phase 5):** each worker + ML pair is one two-container Pod
talking over `localhost:50060`, managed by the `inference-pair` Deployment. The ML
service runs as a native sidecar, so it starts before the worker and stops after it
(§9.17). A pod only receives traffic once its worker has run a warm-up inference
(§9.18). The frontend reaches the pods through a headless Service, so DNS returns every
ready pod IP and gRPC `round_robin` spreads requests across them (§9.14). See §6.5.

### 2.2 Docker Compose Service Map

| Container | Dockerfile | Port | Paired With |
|-----------|-----------|------|-------------|
| ml-service-1 | ml/Dockerfile | 50060 (internal) | worker-1 |
| ml-service-2 | ml/Dockerfile | 50060 (internal) | worker-2 |
| ml-service-3 | ml/Dockerfile | 50060 (internal) | worker-3 |
| worker-1 | cmd/worker/Dockerfile | 50051 (internal) | ml-service-1 |
| worker-2 | cmd/worker/Dockerfile | 50051 (internal) | ml-service-2 |
| worker-3 | cmd/worker/Dockerfile | 50051 (internal) | ml-service-3 |
| frontend | cmd/frontend/Dockerfile | **8080 (external)** | all workers |

**Worker discovery:** all three workers share the network alias `workers`, so Docker's
DNS returns all three container IPs for that name. The frontend runs with
`--target dns:///workers:50051`, the same code path as the Kubernetes headless Service.

**Metrics ports:** worker-1/2/3 expose `/metrics` on host `9101`/`9102`/`9103`
(container `9100`); frontend on host `9100`. Each process owns a private registry.

**Shutdown grace:** workers set `stop_grace_period: 90s`, frontend `45s`. These must
exceed the service's own `--drain-timeout`, or Docker SIGKILLs the process mid-drain.

### 2.3 Startup Ordering

```text
ml-service-1/2/3 start
    → GGUF model loads into memory (~3s)
    → TCP socket healthcheck passes on :50060
    → worker-1/2/3 start
        → gRPC Health RPC called on paired ml-service (5 retries × 2s)
        → checks both: status == "healthy" AND model_loaded == true
        → worker opens :50051
        → frontend resolves `workers` via DNS and connects to all 3 eagerly
        → frontend opens :8080
```

On Kubernetes the same order is enforced inside each Pod instead of by `depends_on`:

```text
ml-service sidecar starts
    → startupProbe: TCP :50060 accepts connections (only happens after the model loads)
    → worker container starts
        → Health RPC to localhost:50060 passes on attempt 1
        → worker serves gRPC; grpc.health.v1 "liveness" = SERVING, "" = NOT_SERVING
        → warm-up inference (1 token) runs
        → "" = SERVING → readinessProbe passes → pod IP appears in headless DNS
```

### 2.4 Current Request Lifecycle

```text
0.  (Kubernetes) Client sends POST /v1/completions over HTTPS to the gateway. The
    gateway authenticates the key (401), takes one request from the key's bucket
    (429), validates (400/413), reserves max_tokens from the key's daily quota (429),
    then calls the frontend's Predict with its own request id and timeout_ms as the
    deadline. After the answer it charges the real tokens_generated and maps errors
    to HTTP statuses (§9.28).
1.  Client (or gateway) sends Predict(request_id, input_text, max_tokens) to frontend
2.  Frontend wraps the call in ONE shared deadline (--request-timeout, 90s default)
3.  Frontend calls Predict on its single gRPC client; round_robin picks the next
    connected worker (the frontend learns which one via grpc.Peer)
4.  Worker receives the call
5.  Worker.Predict:
      a. Wrap request as QueuedRequest, create buffered response channel
      b. queue.Enqueue() — non-blocking
         - full?  → Rejected metric++, return ResourceExhausted immediately
         - space? → Enqueued metric++, block on respCh (or ctx.Done)
6.  A processor goroutine (of N, default 1 — see §9.9) dequeues the request
      a. Records queue wait time (worker_queue_wait_seconds)
      b. If caller already cancelled: short-circuit with Canceled, skip the ML call
      c. Calls InferBatch with a --ml-timeout deadline (default 60s)
      d. Records worker_inference_duration_seconds (success only)
      e. Classifies outcome: ok | cancelled | infer_error | model_error | empty_result
      f. Sends QueuedResponse back on respCh
7.  Worker.Predict receives from respCh, returns output + latency breakdown
8.  Frontend receives result:
      - success                        → return to client, record latency
      - ResourceExhausted/Unavailable  → retry, up to --max-attempts (Retries metric++);
                                         round_robin usually sends it to a different worker
      - any other error                → return to client immediately, no retry
9.  If every attempt sheds → frontend returns ResourceExhausted ("all N attempts shed")
```

Steps 5–6 (enqueue/backpressure) and the step-8 retry loop are Phase 4 additions.
Before Phase 4 this was a straight call-through with no bounded queue and no shed path.

### 2.5 Verified End-to-End Result

```
Stack:   docker compose up (7 containers)
Command: ./bin/client --addr localhost:8080 --text "What is machine learning?"
Output:  Real TinyLlama response (not reversed string, not placeholder)

Latency breakdown (CPU, TinyLlama Q4, 2 threads per service):
  Queue wait:    measured (real bounded queue — Phase 4)
  Compute:       ~5600ms  (real LLM inference on CPU)
  Total:         ~5660ms
```

---

## 3. Directory Structure

```text
inference-system/
│
├── cmd/
│   ├── client/
│   │   ├── main.go                 # Go test client — sends Predict requests
│   │   └── Dockerfile
│   ├── frontend/
│   │   ├── main.go                 # DNS + gRPC round_robin frontend, shed-retry, 90s deadline
│   │   └── Dockerfile
│   ├── gateway/                    # Phase 8: the public HTTPS/JSON entry point (§4.8)
│   │   ├── main.go                 # HTTPS server, timeouts, drain; gRPC client to the frontend
│   │   ├── handler.go              # POST /v1/completions (auth → limits → validate → forward), probes
│   │   ├── apikeys.go              # keys.json: hashes + limits, strict parse, reload (8.2)
│   │   ├── limits.go               # per-key request bucket + daily token quota (8.3)
│   │   ├── tls.go                  # certificate from the Secret, reloaded (8.4)
│   │   ├── validate.go             # body decoding and field validation (400/413)
│   │   ├── errors.go               # gRPC code → HTTP status (§9.28), JSON error body
│   │   └── Dockerfile
│   └── worker/
│       ├── main.go                 # gRPC worker, wired to Python ML, real inference
│       └── Dockerfile
│
├── internal/
│   ├── queue/
│   │   ├── bounded_queue.go        # ✅ Bounded queue (Phase 4 — complete)
│   │   └── bounded_queue_test.go   # ✅ Unit + concurrency/race coverage
│   ├── metrics/
│   │   └── metrics.go              # ✅ Prometheus registries (worker + frontend)
│   ├── models/                     # directory exists, not yet implemented
│   └── router/                     # directory exists, not yet implemented
│
│   NOTE: there is no internal/batch/ — the dynamic batcher was cancelled (§9.8)
│
├── proto/
│   ├── inference/
│   │   ├── inference.proto
│   │   ├── inference.pb.go
│   │   └── inference_grpc.pb.go
│   ├── ml_service/
│   │   ├── ml_service.proto        # worker ↔ Python ML contract (active)
│   │   ├── ml_service.pb.go
│   │   └── ml_service_grpc.pb.go
│   └── router/
│       ├── router.proto            # defined for future router service
│       ├── router.pb.go
│       └── router_grpc.pb.go
│
├── ml/
│   ├── Dockerfile                  # python:3.11-slim + build-essential + cmake
│   ├── ml_service.py               # Python gRPC server — Health + InferBatch RPCs
│   ├── requirements.txt            # llama-cpp-python==0.2.90, grpcio==1.62.0
│   ├── llm/
│   │   ├── __init__.py
│   │   └── inference_engine.py     # llama.cpp wrapper (LLMInferenceEngine)
│   ├── proto/
│   │   └── ml_service/
│   │       ├── ml_service_pb2.py
│   │       └── ml_service_pb2_grpc.py
│   └── models/
│       └── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf   # mounted as volume in compose
│
├── k8s/
│   ├── kind-cluster.yaml           # template for scripts/kind-up.sh (not applied): 1 control-plane +
│   │                               #   2 workers, /models mount, 30080→18080
│   ├── base/                       # environment-independent (§9.22); not deployable alone
│   │   ├── kustomization.yaml
│   │   ├── deployment.yaml         # inference-pair: worker + ML sidecar Pod, probes, scrape
│   │   │                           #   annotations; no replicas (HPA), no tags, no volumes
│   │   ├── service-worker.yaml     # headless Service for the pairs (clusterIP: None)
│   │   ├── frontend.yaml           # frontend Deployment + ClusterIP Service
│   │   ├── gateway.yaml            # gateway Deployment (1 replica, key + TLS Secrets) + Service
│   │   └── hpa.yaml                # HPA on worker_queue_depth (target 2), max 10
│   ├── overlays/local/             # kind on this laptop: kubectl apply -k k8s/overlays/local
│   │   ├── kustomization.yaml      # image tags (ml v0.7.1; worker, frontend v0.8.0; gateway v0.8.4)
│   │   ├── model-hostpath.yaml     # model volume = hostPath /models
│   │   ├── gateway-nodeport.yaml   # gateway Service → NodePort 30080 (frontend until Phase 8)
│   │   ├── tracing-*.yaml          # OTEL_EXPORTER_OTLP_* for frontend, gateway, pairs
│   │   └── hpa-max.yaml            # maxReplicas 3 (laptop memory)
│   └── monitoring/
│       ├── prometheus-values.yaml          # Helm values: server only, 15s scrape
│       └── prometheus-adapter-values.yaml  # Helm values: one rule → worker_queue_depth
│
├── scripts/
│   ├── kind-up.sh                  # creates the kind cluster, mounting this checkout's ml/models
│   ├── api-keys.sh                 # add|limits|revoke|list API keys → Secret gateway-api-keys
│   ├── make-dev-certs.sh           # dev CA + server certificate → Secret gateway-tls
│   └── integration-test.sh         # 30 end-to-end checks against kind (make integration-test)
├── secrets/                        # local key hashes and dev certificates (gitignored)
├── bin/                            # built binaries (gitignored)
├── docker-compose.yml              # full 7-service stack
├── Makefile
├── README.md                       # quick start, API, limitations
├── BENCHMARKS.md                   # every measured number, with environment and method
└── project_2.md                    # this file — current reality doc
```

---

## 4. Component Details

### 4.1 Go Client (`cmd/client`)

**Language:** Go | **Status:** ✅ Working

- Sends `Predict` gRPC requests to frontend or worker directly
- Prints request ID, output text, total latency, and full latency breakdown
- Used for local and Docker end-to-end testing

---

### 4.2 Go Frontend (`cmd/frontend`)

**Port:** 8080 | **Language:** Go | **Status:** ✅ Working

**Responsibilities:**
- Accept `Predict` gRPC requests
- Resolve workers by DNS from one gRPC target (`--target`) and balance across all of
  them with gRPC's `round_robin` policy (§9.14)
- Connect to every worker at startup and never go idle (§9.15)
- **Retry on shed errors** (`ResourceExhausted`, `Unavailable`), up to `--max-attempts`
- Enforce **one shared deadline** across all retry attempts (`--request-timeout`, 90s)
- Return `ResourceExhausted` to the client only when every attempt sheds
- Record which worker handled each attempt (`grpc.Peer`) in the attempts metric
- Serve Prometheus metrics on `--metrics-port`
- Drain in-flight requests on SIGTERM (`--drain-timeout`, 30s)

**Flags:**
```
--port             int       Frontend gRPC port (default 8080)
--metrics-port     int       HTTP port serving /metrics (default 9100)
--target           string    gRPC target (default dns:///localhost:50051)
                             k8s: dns:///inference-pair:50051   compose: dns:///workers:50051
--max-attempts     int       Attempts per request before giving up on shed errors (default 3)
--request-timeout  duration  Overall client deadline, across all retries (default 90s)
--drain-timeout    duration  Max drain time on shutdown (default 30s)
```

**What it is not yet:**
- Not an HTTP/REST gateway (gRPC only)
- No auth, no rate limiting
- No model-aware routing (all workers treated as identical)
- Not instant at noticing new workers: a pod added by scale-up starts receiving traffic
  up to ~60s after it becomes ready, when the worker's `--max-conn-age` recycles the
  frontend's connections and the DNS re-resolution rate limit allows a new lookup (§9.20)

---

### 4.3 Go Worker (`cmd/worker`)

**Port:** 50051 | **Language:** Go | **Status:** ✅ Real inference working

**Responsibilities:**
- On startup: dial paired Python ML service, call `Health` RPC
  - Checks `status == "healthy"` AND `model_loaded == true`
  - 5 retries × 2s gap — handles Docker startup race
  - `log.Fatalf` if never healthy — worker refuses to start without a model
- Accept `Predict` gRPC requests from frontend
- Enqueue request into bounded queue (backpressure if full)
- Processor goroutines dequeue and call `InferBatch` on Python ML service
- Check `InferResult.error` per result — propagate as gRPC error
- Return real model output with latency breakdown
- Serve Prometheus metrics on `--metrics-port`
- Serve the standard `grpc.health.v1` service on its gRPC port, with two names:
  `""` (readiness) starts `NOT_SERVING` and flips to `SERVING` after a one-token warm-up
  inference succeeds; `"liveness"` is `SERVING` as soon as the process is up (§9.18)
- Drain queued and in-flight work on SIGTERM (`--drain-timeout`, 60s), marking every
  health service `NOT_SERVING` first
- Close each client connection after `--max-conn-age` so clients re-resolve DNS and
  discover new pods (§9.20)

**Flags:**
```
--port                int     Worker gRPC port (default 50051)
--id                  string  Worker ID for logging (default "worker-1")
--python-ml-addr      string  Paired ML service address (default "localhost:50060")
--queue-size          int     Bounded queue capacity (default 100)
--metrics-port        int     HTTP port serving /metrics (default 9100)
--processors          int     Goroutines pulling from queue (default 1 — must match ML concurrency)
--ml-timeout          dur     Deadline for a single InferBatch call (default 60s)
--max-tokens          int     Max tokens generated per request (default 512)
--drain-timeout       dur     Max drain time on shutdown (default 60s)
--max-conn-age        dur     Close client connections after this age (default 30s)
--max-conn-age-grace  dur     Time in-flight requests get to finish on an expiring connection
                              (default 120s — must stay above the frontend's --request-timeout)
```

**Still placeholder:**
- Pre-processing and post-processing steps are stubs

**By design, not a gap:** the worker always sends `batch_size = 1` to Python. There
is no dynamic batcher and no `--max-batch-size` / `--max-wait-ms` flag — see §9.8.

---

### 4.0 Logging (all services, Phase 7.1)

Every service writes one JSON object per line to stdout, in the same shape: `time`,
`level` (`INFO`/`WARN`/`ERROR`), `msg`, `service` (`frontend` | `worker` | `ml`), plus
named fields. Go uses `log/slog` via `internal/logging`; Python uses
`ml/llm/jsonlog.py` (a stdlib `logging.Formatter`; fields are passed with `extra=`).

**Shared field names**, so one filter works across services:
- `request_id`: the frontend's id; the ML service gets it as `batch_id` and logs it as
  `request_id`;
- `worker_id`, `peer`, `code`, `error`, `attempt`;
- `queue_depth`, `queue_wait_ms`, `inference_ms`, `total_ms`;
- `tokens`, `generate_ms`, plus `lock_wait_ms` (llama.cpp) or `ttft_ms` (vLLM).

Following one request across all pods:

```bash
ID=<request_id from the client or the frontend log>
{ kubectl logs deploy/frontend; for p in $(kubectl get pods -l app=inference-pair -o name); do
    kubectl logs $p -c worker; kubectl logs $p -c ml-service; done; } \
  | jq -c --arg id "$ID" 'select(.request_id==$id) | {service, msg, queue_wait_ms, tokens, total_ms}'
```

Notes:
- **Prompt text is not logged,** only its length (`input_chars`).
- **Timestamps:** Go writes nanoseconds and trims trailing zeros; Python writes
  microseconds. So don't order lines from different services by the time string.
- **vLLM's own log lines stay plain text;** the service's own lines are JSON.

### 4.0d ML Circuit Breaker (worker, Phase 7.5)

The worker (`cmd/worker/breaker.go`) watches its ML sidecar:
- **Active input:** `Health` every `--ml-probe-interval` (2s), with a
  `--ml-probe-timeout` of 1s.
- **Passive input:** failed ML requests. A caller cancelling doesn't count, and neither
  does a per-prompt `model error`.
- **`--breaker-failures` (3) consecutive failures of either kind open it:**
  - health `""` → NOT_SERVING, so the frontend's client-side health checking skips the
    pod at once, and readiness removes it from the Service;
  - new and queued requests fail fast with `Unavailable`, which the frontend retries
    on another worker;
  - the in-flight ML call is cancelled.
- **A successful probe closes it,** after a `--breaker-cooldown` (10s) when request
  failures opened it, so it can't flap while `Health` keeps answering.
- **Health `""` = warmed up AND breaker closed;** `"liveness"` is never touched.
- **Visibility:** logs `breaker open` / `breaker closed`; metrics `worker_breaker_open`
  and `worker_breaker_transitions_total`; the dashboard panel "ML breaker open".

### 4.0c Dashboard (Grafana, Phase 7.3)

Grafana 13.3.2 (community chart 14.7.0) in namespace `monitoring`, on the existing
Prometheus. Data source and dashboard are provisioned from the repo:
`k8s/monitoring/grafana-values.yaml`, plus `k8s/monitoring/dashboards/inference.json`
loaded through a ConfigMap by the chart's sidecar.

- **Open it:** `kubectl -n monitoring port-forward svc/grafana 3000:80` →
  http://localhost:3000, dashboard "Inference system". Viewing needs no login.
  Editing needs admin; the password is in Secret `monitoring/grafana`.
- **Panels:**
  - requests/s by outcome; end-to-end p50/p95/p99; requests per worker;
  - queue depth and busy processors per pod; sheds/s;
  - queue-wait and inference p95 per pod (the slow-pod detector);
  - worker outcomes/s; ML container CPU (cAdvisor); pods serving.
- **Change the dashboard in the file**, then `kubectl apply -k k8s/monitoring/dashboards`;
  the sidecar reloads it. UI edits are lost on restart.
- **Traces** are a link to the Jaeger UI. Grafana's Jaeger data source fails with 404
  against Jaeger 2.23.
- **Percentiles are bucket estimates:** a 68s p95 showed as ~83s between the 60s and
  90s buckets.

### 4.0b Tracing (all services, Phase 7.2)

OpenTelemetry in all three services, exported to Jaeger
(`k8s/observability/jaeger.yaml`, namespace `observability`, in-memory). Tracing is
**off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set**; in kind the overlay patches set it:
OTLP/gRPC on 4317 for the Go services, OTLP/HTTP on 4318 for Python.

```
gateway   POST /v1/completions (server, tagged request_id, key_id, tokens)
gateway     Predict (client) ─ traceparent header ─▶
frontend      Predict (server, tagged request_id)
frontend    Predict (client) ─ traceparent header ─▶
worker        Predict (server)
worker          queue.wait            enqueue → dequeue
worker          worker.process        processor, tokens
worker            InferBatch (client) ─ traceparent ─▶
ml                  InferBatch (server)
ml                    model.lock_wait (llama.cpp) │ model.generate (tokens, cancelled; vLLM: ttft_ms)
```

- **UI:** `kubectl -n observability port-forward svc/jaeger 16686:16686`, then
  http://localhost:16686. Search by service, or by tag `request_id=<id>`. Every JSON log
  line logged within a request carries `trace_id`.
- **Script access:** `GET /api/v3/traces?query.service_name=frontend&query.start_time_min=…`
  returns OTLP JSON.
- **Gotchas:**
  - the TraceContext propagator must be set, or each service starts its own trace;
  - spans are flushed on exit, after draining;
  - health-check RPCs are filtered out.

### 4.4 Python ML Service (`ml/ml_service.py`)

**Port:** 50060 | **Language:** Python | **Status:** ✅ Running in Docker

**Responsibilities:**
- Load GGUF model via `llama-cpp-python` on startup
- Serve `Health` RPC: returns `status`, `model_name`, `model_loaded`, `backend`, `n_threads`, `n_gpu_layers`
- Serve `InferBatch` RPC: accepts `prompts[]`, `max_tokens`, `temperature`, `top_p`, `batch_id`
- Returns `InferBatchResponse` with `results[]` (each: `text`, `tokens_generated`, `time_ms`, `error`)

**Deployment:**
- Built from `ml/Dockerfile` (python:3.11-slim + build-essential + cmake for llama-cpp compile)
- GGUF model mounted as read-only volume: `./ml/models:/models:ro`
- One container per worker (1:1 mapping); on Kubernetes it is a native sidecar (§9.17)

**Async gRPC server (image v0.6.0, Phase 6 M1):** `grpc.aio.server()` replaced
`grpc.server(ThreadPoolExecutor(max_workers=10))`, so requests in flight are no longer
capped at 10. That matters for vLLM, which needs 64–128 per replica. Handlers are
`async def`. The blocking llama.cpp call runs in `asyncio.to_thread`, still behind the
model lock, so llama.cpp behaviour is unchanged. Three things about `grpc.aio` (grpcio
1.62), all measured:
- **`context.is_active()` doesn't exist** in the aio context. A client cancel or an
  expired deadline instead raises `asyncio.CancelledError` at the handler's `await`.
- **Cancelling the `await` doesn't stop the worker thread.** So the handler creates a
  `threading.Event`, passes `stop.is_set` to the engine as `should_stop`, and sets the
  Event in `except CancelledError`. Only that Event crosses threads; the gRPC context
  stays on the event loop.
- **The thread's result is still logged after a cancel.** The work is wrapped in
  `asyncio.shield`, so cancelling the handler doesn't cancel it, and a done-callback
  logs `Cancelled after N tokens` once the thread stops. Without the shield that line
  was lost.

SIGTERM is handled with `loop.add_signal_handler`, which starts `server.stop(grace=10)`
as a task, because a `signal.signal` handler can't `await`. M1 checks on kind (v0.6.0):
- warm cancel: `Cancelled after 53 tokens`, next request `waited 0ms`;
- `kubectl delete pod`: 1.8s (was 4.96s);
- new pod: 0 restarts, warm-up before ready.

Locally, a generation that outlives the grace period exits at the grace (10.09s), the
same as the old threaded server. Health pings stay at ≤9ms while a generation runs.

**vLLM backend (Phase 6 M2):** `--backend vllm` runs `ml/llm/vllm_engine.py`
(`VLLMEngine` on vLLM's `AsyncLLM`). There is no lock: every request goes straight to the
engine, which batches all in-flight requests together. `--backend` defaults to
`llama_cpp`, and vLLM is imported only for `vllm`, so the CPU image and the Kubernetes
deployment are unchanged.

How the vLLM path differs from llama.cpp:
- **Cancellation:** a client cancel raises `CancelledError` inside the engine's
  generator. The request is also aborted explicitly, so it can't hold a batch slot.
- **Request ids:** each submission gets a random suffix, because vLLM rejects a
  duplicate in-flight id and a frontend retry can reuse ours.
- **Logging:** the log reports `first token after Xms` instead of `waited Xms for model
  lock`.

Measured on a Colab T4 with `bench_ml.py`: **3145 tok/s at 64 in flight**, 90% of
offline `LLM.generate`, against 19 tok/s for llama.cpp on the laptop. Known issue: on
a T4, Triton compiles kernels on first use per shape, so without warm-up the first
batch of 8 waited ~6s for its first token. Fixed in M3: `--vllm-warmup-sizes` runs
concurrent batches of 1–64 before the server listens. After that, the first token
arrives in ≤107ms at every size, with no JIT warnings. With vLLM's and Triton's caches
warm, startup is 40s; a cold start is ~140s (estimated). Details in Phase 6
(M3 step 1).

**Shutdown (image v0.5.5):** SIGTERM and SIGINT call `server.stop(grace=10)`;
`wait_for_termination()` then returns and Python exits 0. This matters because the
process runs as **PID 1** in its container, and Linux drops any signal PID 1 has no
handler for. Before this, `serve()` only caught `KeyboardInterrupt`, so SIGTERM was
silently ignored: every pod removal (scale-down, rollout step) waited out the whole
90s `terminationGracePeriodSeconds` and ended in SIGKILL (exit 137), holding ~1GB the
whole time. The old `KeyboardInterrupt` path was broken too: it called `server.stop()`
without the required `grace` argument, which raises `TypeError`.

| | Before | After |
|---|---|---|
| `SigCgt` in `/proc/1/status` | `…00000002` (SIGINT only) | `…00004002` (SIGTERM added) |
| SIGTERM → ML service stopped | never (SIGKILL at 90s) | 236ms |
| `time kubectl delete pod` | ~97s | **4.96s** |

The 10s grace fits inside the pod's 90s budget after the worker's 60s drain; with the
sidecar ordering (§9.17) nothing is normally in flight by the time the ML service is
signalled. If an inference *were* in flight, `grace` cancels the RPC, and cancellable
generation (below) stops llama.cpp within a token, so Python exits promptly.

**Cancellable generation (image v0.5.6, log line v0.5.7):** when the caller gives up,
generation stops and the model lock is released. Before this, `InferBatch` checked
`context.is_active()` only once, before inference; llama.cpp then ran to completion
holding the lock, and the next request waited for output nobody would read.

- `ml_service.py` passes a `should_stop` callable into the engine. Since v0.6.0 it is
  `threading.Event().is_set`, set on cancel (see the async server above); before, it
  was `lambda: not context.is_active()`.
  The engine takes a plain `Callable[[], bool]`, not the gRPC context, so it stays
  transport-agnostic (a vLLM backend or a test can pass anything).
- `generate()` checks `should_stop` right after acquiring the lock (a caller that left
  while queued skips the model, prefill included), and passes it to llama.cpp as
  `stopping_criteria`, which llama-cpp-python 0.2.90 calls after **every sampled
  token** (`llama.py:830`). After generation it checks again, because `finish_reason`
  is `"stop"` both for a natural end and for a criterion stop.
- A cancelled result has `error="cancelled"` and logs as a warning, with how far it got:
  `Cancelled after 59 tokens in 2960ms (waited 0ms for model lock)`.
- `tokens_generated` is now `usage.completion_tokens` from llama.cpp (it was a word count).

Measured on kind (one pod; a client with `--timeout 3s`, then a normal request):

| | v0.5.5 | v0.5.6, model cold | v0.5.6+, model warm |
|---|---|---|---|
| Abandoned request held the lock | 35.2s (ran to completion) | 8.5s | 2.9s (= the client's deadline) |
| Next request `waited` | 30966ms | 5195ms | **0ms** |

The criterion runs only *after* a token, so prompt prefill and the first token can't
be interrupted. On a warm model that is milliseconds; after idle on this machine the
first token can take seconds (see first-inference latency in §6.5), and a cancel waits
for it.

**Known gaps:**
- Handlers are installed only after the model loads and the server starts, so a pod
  deleted during its first ~15s still ignores SIGTERM and waits out the grace period.
  Rare; not worth a separate startup-phase handler yet.
- Prefill and the first token are not cancellable (above).

**Unbuffered stdout (v0.5.6):** `ENV PYTHONUNBUFFERED=1` in `ml/Dockerfile`. Before it,
`inference_engine.py`'s `print()` lines were block-buffered (stdout is not a terminal in
a container) and reached `kubectl logs` only at clean exit — once 27 min late — or never
under SIGKILL. `logger` writes to stderr, which was never buffered.

---

### 4.5 LLM Inference Engine (`ml/llm/inference_engine.py`)

**Language:** Python | **Status:** ✅ Working

- Loads GGUF model via `Llama` (llama-cpp-python)
- Generates text per prompt; loops for batch
- **Batch processing is sequential**: `generate_batch()` loops over prompts and calls
  `generate()` once each, and every `generate()` takes `self._model_lock`. An 8-prompt
  batch is 8 sequential inferences, not one batched forward pass. This is the reason
  there is no Go-side batcher (§9.8).

---

### 4.6 Bounded Queue (`internal/queue/bounded_queue.go`)

**Language:** Go | **Status:** ✅ Complete (Phase 4)

- Backed by a buffered channel (inherently thread-safe, no mutex needed)
- `Enqueue`: non-blocking — returns `ResourceExhausted` error immediately if full
- `Dequeue`: blocks until item available or context cancelled (shutdown signal)
- `Depth()`: returns `len(q.ch)` directly, not a tracked counter — see §9.10
- `Capacity()`: fixed capacity, reported to the `worker_queue_capacity` gauge
- Worker starts N processor goroutines that each loop on `Dequeue`
- Covered by `bounded_queue_test.go`, including concurrency/race tests

---

### 4.7 Metrics (`internal/metrics/metrics.go`)

**Language:** Go | **Status:** ✅ Complete (Phase 4)

Each process builds its own private `prometheus.Registry` and serves it on its own
`--metrics-port`. There is no global registry (§9.13).

**Worker metrics** (all carry a `worker_id` const label):

| Metric | Type | Meaning |
|---|---|---|
| `worker_queue_depth` | GaugeFunc | Live `q.Depth()` read, not an Inc/Dec gauge |
| `worker_queue_capacity` | Gauge | Configured `--queue-size` |
| `worker_requests_enqueued_total` | Counter | Accepted into the queue |
| `worker_requests_rejected_total` | Counter | Shed — queue was full |
| `worker_processors_busy` | Gauge | Processors currently inside an ML call |
| `worker_requests_completed_total` | CounterVec | By outcome: ok, cancelled, infer_error, model_error, empty_result |
| `worker_queue_wait_seconds` | Histogram | Enqueue → dequeue |
| `worker_inference_duration_seconds` | Histogram | InferBatch duration (success only) |

**Frontend metrics:**

| Metric | Type | Meaning |
|---|---|---|
| `frontend_requests_total` | CounterVec | By final outcome |
| `frontend_worker_attempts_total` | CounterVec | By worker + result, one per forward attempt |
| `frontend_retries_total` | Counter | Shed-triggered retries to another worker |
| `frontend_request_duration_seconds` | Histogram | End-to-end client latency |

`worker_queue_depth` is the **HPA signal** on Kubernetes: Prometheus scrapes it and
prometheus-adapter serves it through `custom.metrics.k8s.io` (§9.21). It counts requests
*waiting*, not the one being processed.

---

### 4.8 Gateway (`cmd/gateway`, Phase 8) and Router

**Gateway — ✅ 8.1–8.4 built** (design decisions: §9.28). The one public entry point: HTTPS/JSON
in, plaintext gRPC to the frontend. Host port 18080 reaches it; the frontend is ClusterIP
only. Every request is checked in this order: API key → request rate → validation →
token quota → frontend.

```
POST /v1/completions  {"model":"tinyllama","prompt":"...","max_tokens":64,"timeout_ms":60000}
→ 200 {"id","model","text","usage":{"completion_tokens"},"latency_ms","worker_id"}
```
- **Validation at the edge:** one JSON object ≤ 64 KiB, no unknown fields; `model` =
  `tinyllama`; prompt 1–8000 characters; `max_tokens` 1–`--max-tokens-limit` (128,
  the workers' `--max-tokens`), default 128; `timeout_ms` 1000–90000, default 60000,
  sent on as the gRPC deadline. Rejected requests never reach the frontend.
- **Errors** (`{"error":{"type","message","request_id"}}`): 400/413 bad input; 503
  `overloaded` + `Retry-After: 2` when every worker shed it; 503 `unavailable` when no
  worker was reachable; 504 on `timeout_ms`; 500 with only the request id (the real
  error is logged); a client that leaves is logged as 499, nothing written.
- **Request ids** are always made by the gateway and returned as `X-Request-Id`.
- **API keys (8.2):** `Authorization: Bearer isk_…`. The Secret `gateway-api-keys`
  holds `keys.json`: ids, SHA-256 hashes and limits, never keys. The gateway looks keys
  up by hash and re-reads the file every 10 s. Revocation took 59–77 s with no restart
  (the kubelet's pod sync dominates). No, wrong or revoked key → 401 `unauthorized`.
  Managed with `scripts/api-keys.sh add|limits|revoke|list`; the local file
  `secrets/api-keys.json` is gitignored.
- **Limits (8.3), per key, in this process's memory:** `requests_per_minute` + `burst`
  (token bucket) and `tokens_per_day` (UTC). The token quota reserves `max_tokens`, then
  charges the real count. Over either limit → 429 `rate_limited` / `quota_exceeded` with
  `Retry-After`. Responses carry `X-RateLimit-Limit/-Remaining/-Reset` (requests) and
  `X-RateLimit-Limit-Tokens/-Remaining-Tokens`. With N gateway replicas a key would get
  N× its limits; we run 1.
- **TLS (8.4):** HTTPS only, TLS 1.2+ (1.3 negotiated). The certificate comes from the
  Secret `gateway-tls`, made by `scripts/make-dev-certs.sh` (a local CA in
  `secrets/tls/`), and is re-read every 10 s. Clients use
  `curl --cacert secrets/tls/ca.crt`, never `-k`. Plain HTTP gets a 400 from net/http.
- **Observability:** on `:9100`, plain HTTP and never the public port:
  - `gateway_requests_total{status,key_id}` (`key_id="none"` before auth);
  - `gateway_rejected_total{reason}`;
  - `gateway_tokens_total{key_id}`;
  - `gateway_request_duration_seconds`;
  - `gateway_api_keys`, `gateway_api_keys_reload_errors_total`.

  `key_id` is also in the logs and on the span; the key never is (a test checks).
  Traces start at the gateway; a client's `traceparent` becomes a link, never the
  parent. The Grafana dashboard has a "Gateway (per API key)" row.
- **Probes:** `/healthz` and `/readyz` both reflect only the gateway itself (§9.27).
- **Cost:** ~3 ms per request at the median (p95 6–16 ms), against 0.8–4 s of
  generation. A TLS handshake adds ~11 ms once per connection.

**Router — 📋 not built** (§9.26): `proto/router/router.proto` exists as the design;
`internal/router/` is empty.

---

## 5. Proto Definitions

### 5.1 `inference.proto` — ✅ Active
Client ↔ Frontend ↔ Worker interface. Defines `Predict`, `PredictBatch`, latency breakdown.

### 5.2 `ml_service.proto` — ✅ Active
Worker ↔ Python ML service interface.

```protobuf
service MLService {
  rpc InferBatch(InferBatchRequest) returns (InferBatchResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
}

// Key fields used today:
// InferBatchRequest:  prompts[], max_tokens, temperature, top_p, batch_id
// InferBatchResponse: results[] (InferResult), batch_time_ms
// InferResult:        text, tokens_generated, time_ms, error
// HealthResponse:     status, model_name, model_loaded, backend, n_threads, n_gpu_layers
```

### 5.3 `router.proto` — 📋 Defined, not implemented
Exists for future router service. No `cmd/router` yet.

---

## 6. Build & Run

### 6.1 Prerequisites

```bash
go version          # 1.21+
python3 --version   # 3.11+
protoc --version
docker --version
docker compose version
```

### 6.2 Run Full Stack (Docker — recommended)

```bash
# First time: builds all images (slow — llama-cpp-python compiles C++)
docker compose up --build

# Subsequent runs (images cached)
docker compose up

# Test through full chain
./bin/client --addr localhost:8080 --text "What is machine learning?"

# Load test — 200 requests, 50 in flight (exercises backpressure)
./bin/client --addr localhost:8080 -n 200 -c 50

# Scrape metrics
curl -s localhost:9100/metrics | grep frontend_    # frontend
curl -s localhost:9101/metrics | grep worker_      # worker-1
```

### 6.3 Run Locally (without Docker)

```bash
# Terminal 1 — Python ML service
cd ml
python ml_service.py --port 50060 \
  --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --threads 4

# Terminal 2 — Go worker (waits for ML service health check)
./bin/worker --port 50051 --id worker-1 --python-ml-addr localhost:50060

# Terminal 3 — Frontend
./bin/frontend --port 8080 --target dns:///localhost:50051

# Terminal 4 — Test client
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

### 6.4 Build Binaries

```bash
make proto    # regenerate gRPC stubs from .proto files
make build    # builds bin/worker, bin/client, bin/frontend
```

### 6.5 Run on Kubernetes (kind) — Phase 5

**One-time host setup (WSL2).** Both of these were needed on this machine before a
cluster would start:

- **cgroup v2.** Kubernetes 1.37 will not run on cgroup v1: kubelet never starts, so the
  API server never listens and `kind create cluster` times out in `kubeadm init`. WSL's
  5.15 kernel boots hybrid v1 even with systemd enabled. Add to `C:\Users\<you>\.wslconfig`
  under `[wsl2]`:
  `kernelCommandLine = cgroup_no_v1=all systemd.unified_cgroup_hierarchy=1`, then run
  `wsl --shutdown` from Windows. Verify with `stat -fc %T /sys/fs/cgroup/`, which should
  print `cgroup2fs`.
- **inotify instances.** The default of 128 is too low for a 3-node cluster.
  `echo 'fs.inotify.max_user_instances = 512' | sudo tee /etc/sysctl.d/99-kind.conf`
  then `sudo sysctl --system`.
- Tools: kind v0.33.0 and kubectl v1.37.0 in `~/.local/bin` (kind's default node image
  is `kindest/node:v1.37.0`, so client and cluster versions match).

**Bring it up:**

```bash
scripts/kind-up.sh      # kind create cluster with this checkout's ml/models; ~90s once the node image is cached

# kind nodes have their own containerd and cannot see host images: build, then load.
# Versioned tags only, never :latest — new code gets a new tag.
docker build -t inference-worker:v0.8.0   -f cmd/worker/Dockerfile .
docker build -t inference-frontend:v0.8.0 -f cmd/frontend/Dockerfile .
docker build -t inference-gateway:v0.8.4  -f cmd/gateway/Dockerfile .
docker build -t inference-ml:v0.7.1       -f ml/Dockerfile .   # slow the first time (llama-cpp compiles)
for img in inference-worker:v0.8.0 inference-frontend:v0.8.0 inference-gateway:v0.8.4 inference-ml:v0.7.1; do
  kind load docker-image $img --name inference --nodes inference-worker,inference-worker2
done

kubectl apply -f k8s/observability/jaeger.yaml   # tracing backend (Phase 7.2)
# The gateway's two Secrets, made locally (secrets/, gitignored) — before apply -k,
# or the gateway pod waits in ContainerCreating.
scripts/make-dev-certs.sh                          # dev CA + certificate → gateway-tls
KEY=$(scripts/api-keys.sh add dev-1)               # printed once; only its hash is stored
kubectl apply -k k8s/overlays/local    # Kustomize: base + kind-specific overlay
kubectl get pods -o wide                               # one inference-pair pod per node

# Host port 18080 is the gateway (HTTPS/JSON) since Phase 8; the gRPC client no longer
# reaches the frontend from the host.
curl -s --cacert secrets/tls/ca.crt https://localhost:18080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -d '{"model":"tinyllama","prompt":"The capital of France is","max_tokens":8}'
```

`--nodes` skips the control-plane: it is tainted `NoSchedule`, so no app pod ever runs
there and loading the 924MB ML image onto it is wasted.

**What a pod start looks like** (`kubectl get pods -w`): `Init:0/1` while the ML sidecar
loads the model, then `PodInitializing`, then `1/2 Running` while the worker runs its
warm-up inference, then `2/2`. Restarts should stay at 0. A cold warm-up has measured
37.6s; with the model already in the page cache it is a few seconds.

**Rollouts replace one pod at a time** (`maxSurge: 0, maxUnavailable: 1`, §9.19), and
each new pod must be warm before the next old pod is removed. Capacity drops to one
pod for the duration of each warm-up.

**kind caveats that do not carry over to cloud:**
- Every node reports the full host's memory and CPU (3 × 12GB), but they share one
  machine. The scheduler will overcommit; you get OOM kills rather than `Pending`.
- The model is a `hostPath` volume backed by `extraMounts` (§9.16). All nodes share one
  kernel page cache, so a pod's model load and warm-up are faster if another pod read
  the model recently. On real nodes each pod pays its own cold start.
- **First-inference latency on this machine is unreliable.** Cold first inferences have
  measured 19–83s, against 7–15s warm, and a pod that passed warm-up has later served
  its first real request at cold speed (60–68s) four minutes afterwards. Measured on
  2026-09-25: Linux kept the model 100% in page cache through 6 idle minutes, but Windows
  was badly overcommitted — 15.7GB physical RAM, 1.1GB free, and the WSL VM holding
  11.7GB of memory with only 3.0GB of it in physical RAM (the rest in the Windows
  pagefile). Windows paging the VM's memory is the most likely cause, but a direct
  re-test after 13 idle minutes ran at normal speed, so it is not proven. Linux cannot
  see this paging: no major faults are recorded. Trust relative comparisons (pinned vs
  balanced) on this box, not absolute first-request latency. To reduce it: close heavy
  Windows apps, stop idle containers (`docker stop open-webui`), or lower `memory=` in
  `.wslconfig` (at the cost of Linux evicting pages itself).

**Autoscaling (Step 5).** Needs Helm (v4.3.0, installed to `~/.local/bin` with its
checksum verified). On this network Helm times out downloading charts from GitHub (the
download host takes ~15s to respond), so fetch the chart files with curl, check each
against the digest in Helm's repository index, and install from the local file:

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
mkdir -p ~/charts && cd ~/charts                  # outside the repo: only values files are ours
IDX=~/.cache/helm/repository/prometheus-community-index.yaml
for c in prometheus-29.33.1 prometheus-adapter-5.3.0; do
  curl -sSL -m 180 -o $c.tgz \
    https://github.com/prometheus-community/helm-charts/releases/download/$c/$c.tgz
  L=$(grep -n "releases/download/$c/$c.tgz" $IDX | head -1 | cut -d: -f1)
  echo "$c expected $(head -n $L $IDX | grep digest: | tail -1 | awk '{print $NF}')"
  echo "$c actual   $(sha256sum $c.tgz | cut -d' ' -f1)"
done
cd ~/inference-system

helm install prometheus ~/charts/prometheus-29.33.1.tgz -n monitoring --create-namespace \
  -f k8s/monitoring/prometheus-values.yaml
helm install prometheus-adapter ~/charts/prometheus-adapter-5.3.0.tgz -n monitoring \
  -f k8s/monitoring/prometheus-adapter-values.yaml
helm install grafana ~/charts/grafana-14.7.0.tgz -n monitoring \
  -f k8s/monitoring/grafana-values.yaml          # Phase 7.3; chart from grafana-community
kubectl apply -k k8s/monitoring/dashboards        # the dashboard ConfigMap
# The HPA is part of the overlay, so `apply -k` above already created it. Until the
# adapter is up it shows TARGETS <unknown> and holds minReplicas (2) — harmless.
```

Check each link before trusting the next (details in §9.21):

```bash
kubectl -n monitoring port-forward svc/prometheus-server 9090:80 &
curl -s 'localhost:9090/api/v1/query?query=worker_queue_depth'          # one series per pod
kubectl get apiservice v1beta1.custom.metrics.k8s.io                     # AVAILABLE True
kubectl get --raw "/apis/custom.metrics.k8s.io/v1beta1/namespaces/default/pods/*/worker_queue_depth"
kubectl get hpa inference-pair                                           # TARGETS 0/2
```

**`base/deployment.yaml` has no `replicas` field on purpose** — the HPA owns the count.
Removing it from a Deployment that was already applied needs one extra step, or the next
`kubectl apply` resets it to 1: run `kubectl apply set-last-applied -f <rendered manifest>`
once after deleting the line (§9.21). (Done in September, before the Kustomize move.)

Use `kubectl diff -k k8s/overlays/local` to see exactly what an apply would change, and
`kubectl kustomize k8s/overlays/local` to print the rendered YAML. The client-side
`--dry-run=server` can print `configured` even when nothing would change.

Tear down with `kind delete cluster --name inference`. To free RAM without deleting it,
delete the HPA first (`kubectl delete hpa inference-pair`), then
`kubectl scale deployment inference-pair --replicas=0` — otherwise the HPA scales it
straight back to 2.

---

## 7. Development Progress

### ✅ Phase 0: Foundation
Go module, `inference.proto`, Go client + frontend (round-robin) + worker (dummy inference), Dockerfiles, Docker Compose (workers + frontend), Makefile.

### ✅ Phase 1: Python ML Layer
`ml_service.proto` defined and generated. Python ML service (`ml_service.py`) running with TinyLlama GGUF via `llama-cpp-python`. Real inference verified standalone. `ml/Dockerfile` written.

### ✅ Phase 2: Worker-to-ML Integration
Go worker wired to Python ML via `InferBatch` gRPC call. Dummy reverse-string logic removed. Health check on startup (fail fast, 5 retries). `InferResult.error` handling. End-to-end verified: `worker → Python → real output`.

### ✅ Phase 3: Full Docker Stack
`ml/Dockerfile` with build-essential + cmake for llama-cpp compile. Docker Compose updated: 3 ml-service containers, 1:1 pairing via `--python-ml-addr`, `depends_on: service_healthy`, TCP socket healthcheck, frontend timeout raised 10s → 60s, `grpc.Dial` → `grpc.NewClient`. Full stack verified: `client → frontend → worker → Python → real output` in Docker.

### ✅ Phase 4: Production Hardening — COMPLETE (commit `55af12f`)

| Task | Status | Notes |
|------|--------|-------|
| Bounded queue (buffered channel) | ✅ Done | `internal/queue/bounded_queue.go` |
| Non-blocking `Enqueue`, fast rejection when full | ✅ Done | same |
| Context-aware `Dequeue` (clean goroutine exit) | ✅ Done | same |
| Processor goroutine pool | ✅ Done | `cmd/worker/main.go` |
| Backpressure → `ResourceExhausted` to caller | ✅ Done | `cmd/worker/main.go` |
| Frontend retry-on-shed across worker pool | ✅ Done | `cmd/frontend/main.go` |
| Prometheus metrics (worker + frontend) | ✅ Done | `internal/metrics/metrics.go` |
| Graceful shutdown / drain on SIGTERM | ✅ Done | worker + frontend |
| Queue unit tests incl. concurrency/race coverage | ✅ Done | `bounded_queue_test.go` |
| Real dynamic batcher | ❌ Cancelled | Batching belongs in the engine — see §9.8 |
| Structured logging (JSON) | 📋 Deferred | still stdlib `log`; folded into Phase 7 |

### ✅ Phase 5: Kubernetes — COMPLETE

Ordered ahead of the vLLM work because it is unblocked on current hardware, while
vLLM is not (§8). Run instructions in §6.5.

| Task | Status | Notes |
|------|--------|-------|
| kind cluster: 1 control-plane + 2 workers | ✅ Done | `k8s/kind-cluster.yaml`; needed WSL cgroup v2 + inotify fixes (§6.5) |
| Versioned images loaded into kind | ✅ Done | never `:latest`; new code gets a new tag |
| Worker + ML as a **two-container Pod** | ✅ Done | `localhost:50060`; the k8s form of the 1:1 mapping (§9.3) |
| Per-pod identity via downward API | ✅ Done | `POD_NAME` → `--id` → `worker_id` metric label |
| Deployment, 2 replicas, one per node | ✅ Done | `k8s/base/deployment.yaml`, required pod anti-affinity |
| Model volume | ✅ Done | `hostPath` locally, not a PVC (§9.16) |
| Headless Service + gRPC `round_robin` | ✅ Done | `k8s/base/service-worker.yaml`, frontend v0.5.2 (§9.14) |
| Eager connect, no idle channel | ✅ Done | fixes first-burst pinning (§9.15) |
| Compose on the same discovery code path | ✅ Done | network alias `workers` |
| ML service as a native sidecar | ✅ Done | worker waits for the model: 0 restarts per start (was 2–3); ML stops after the worker drains (§9.17) |
| `terminationGracePeriodSeconds: 90` | ✅ Done | default 30s was shorter than the worker's 60s drain |
| Anti-affinity `required` → `preferred` | ✅ Done | `required` blocked the rollout outright (§9.19) |
| Rollout one pod at a time | ✅ Done | `maxSurge: 0, maxUnavailable: 1` — no spare slot needed (§9.19) |
| `grpc.health.v1` on the worker + warm-up | ✅ Done | worker v0.5.3 (§9.18) |
| Readiness + liveness probes on the worker | ✅ Done | readiness waits for warm-up; liveness checks only the process |
| Worker `MaxConnectionAge` | ✅ Done | worker v0.5.4; a scaled-up pod gets traffic within ~60s instead of never (§9.20) |
| Prometheus scraping the worker pods | ✅ Done | Helm chart `prometheus` 29.33.1, server only, 15s scrape; pods opt in by annotation |
| prometheus-adapter serving `worker_queue_depth` | ✅ Done | chart 5.3.0, one explicit rule; `custom.metrics.k8s.io` available |
| HPA on `worker_queue_depth` | ✅ Done | 2–3 replicas, target 2 waiting per pod; scaled up and back down as predicted (§9.21) |
| ML service SIGTERM handler | ✅ Done | image v0.5.5; pod removal ~97s → 4.96s (§4.4) |
| Kustomize `base/` + `overlays/local` | ✅ Done | pure refactor: `kubectl diff -k` empty, apply `unchanged` (§9.22) |
| Cancellable generation | ✅ Done | image v0.5.6/v0.5.7; next request's lock wait 30966ms → 0ms (§4.4) |
| Unbuffered ML stdout | ✅ Done | `PYTHONUNBUFFERED=1`; `print()` lines appear live in `kubectl logs` |

### ✅ Phase 6: vLLM Backend — COMPLETE (M1–M3, 2026-11-29)

Developed and measured on Google Colab (T4); numbers in [BENCHMARKS.md](BENCHMARKS.md).

| Milestone | Result |
|---|---|
| M1 `grpc.aio` ML server (llama.cpp only) | pure refactor, image v0.6.0; the Phase 5 checks unchanged (§4.4) |
| M2 `--backend vllm` on `AsyncLLM` | 3145 tok/s at 64 in flight, straight to the ML service; cancel aborts; SIGTERM frees the GPU |
| M3 step 1: vLLM warm-up | first token ≤107ms at every batch size (was 5957ms on the first batch of 8); 0 JIT warnings |
| M3 step 2: full chain + sweep | **2865 tok/s per replica at P = S = 64**, ~143× llama.cpp; P ≤ S confirmed (§9.9) |

Defaults: worker `--processors 64`, ML `--max-num-seqs 64` (§9.23). The Kubernetes
deployment still runs llama.cpp on kind; vLLM on Kubernetes is M4, in a later version.

### ✅ Phase 7: Observability, then Load-Aware Routing — COMPLETE (2026-12-04)
Observability first:
- **7.1** JSON logs with `request_id`/`trace_id`;
- **7.2** OpenTelemetry tracing into Jaeger;
- **7.3** a Grafana dashboard on the existing Prometheus.

Then routing, built into the frontend:
- **7.4** `round_robin` vs `least_request`, measured with one pod slowed;
- **7.5** a circuit breaker in the worker's health status, read by the frontend's
  client-side health checking.

A separate router service is postponed: the frontend already discovers, balances and
retries, and model-aware routing needs a second model (§9.26).

| Milestone | Result |
|---|---|
| 7.1 JSON logs | every line in all 3 services is JSON; one request followed across pods by `request_id` (§4.0) |
| 7.2 Tracing | OTel + Jaeger; 26 of 26 requests traced across 3 services; `trace_id` in the logs (§4.0b) |
| 7.3 Dashboard | Grafana 13 on Prometheus, 12 panels provisioned from the repo (§4.0c) |
| 7.4 Routing | keep `round_robin`; DNS-polling discovery (`dnspoll`) replaces the 30s-reconnect trick (§9.24) |
| 7.5 Breaker | a frozen model: 12 of 24 failures → **0 of 24**; pod out of rotation in ~6–8s (§9.25) |

### ✅ Phase 8: API Gateway — COMPLETE (2026-12-06)
A separate `cmd/gateway` in front of the frontend: HTTPS/JSON at the edge, gRPC inside
(§4.8; decisions §9.28).

| Milestone | Result |
|---|---|
| 8.1 Gateway skeleton | HTTP/JSON → frontend; validation, error mapping, metrics, traces from the gateway; ~3 ms overhead at p50. Step 7 fixed 3 problems: `max_tokens` limit, frontend retry classification, readiness (§9.27) |
| 8.2 API keys | no / wrong key → 401; `key_id` in logs, spans, metrics; revocation without restart in **59–77 s** (5 trials, kubelet pod sync); a broken key file on the live gateway kept the old keys |
| 8.3 Rate limits, token quotas | burst 5 + 6/min: 20 at once → **exactly 5 × 200, 15 × 429**; `tokens_per_day: 200` → charged to exactly 200, then 429 until UTC midnight; other keys unaffected |
| 8.4 TLS | HTTPS only: `curl --cacert` 200 over TLS 1.3, plain HTTP → 400, untrusted client refused; handshake ~11 ms once per connection |
| 8.5 Gateway API (optional) | ⏭️ skipped: not needed for the first release (§9.28) |

---

## 8. Roadmap

### Done (Phase 5 — Kubernetes)
Delivered: cluster, two-container Pod, Deployment, headless Service + round_robin,
native-sidecar startup ordering, warm-up-gated readiness, liveness, discovery of
scaled-up pods (MaxConnectionAge), autoscaling on queue depth, clean ML shutdown,
cancellable generation, Kustomize base/ + overlays/local.

### Done (Phase 6 — vLLM, M1–M3)
```
M1. ✅ grpc.aio ML server, llama.cpp only — pure refactor, image v0.6.0
M2. ✅ VLLMBackend on AsyncLLM + --backend flag (Colab T4): 3145 tok/s at 64 in flight
M3. ✅ warm-up (no JIT stalls) + full-chain sweep: 2865 tok/s at P = S = 64
```

### Later version (deferred from Phase 6)
```
M4. vLLM on Kubernetes with a GPU: overlays/gpu (rented VM), startupProbe for a
    ~140s cold start, cache volumes for TRITON_CACHE_DIR and ~/.cache/vllm
M5. HPA metric for a batching backend (busy/P works only while P <= S)
```

### Longer-term
```
1. Router service — model-aware selection, health checks, circuit breaker
2. Streaming responses (SSE) for LLM output
3. API Gateway with auth and rate limiting
4. Multi-modal support (image generation, audio)
5. Agentic workflow support
```

---

## 9. Technical Decisions

### 9.1 Go for Orchestration Layer
High concurrency (goroutines), low memory (~100MB/service), strong gRPC support, single binary deployment.

### 9.2 Python for ML Execution
ML ecosystem (llama-cpp-python, PyTorch, future vLLM) exists in Python first. Go services never need to change when model backend changes.

### 9.3 1:1 Worker:Python Mapping
Simple, isolated failures, GPU-ready (each pod gets dedicated GPU), industry standard (OpenAI, vLLM pattern).

### 9.4 gRPC for Internal Communication
Strongly typed (protobuf), high performance (HTTP/2), language agnostic (Go ↔ Python without hassle).

### 9.5 Buffered Channel for Bounded Queue
Go's buffered channel is thread-safe by design. Non-blocking `Enqueue` via `select/default` gives backpressure without mutexes or condition variables.

### 9.6 Fail Fast on Startup
Workers call `log.Fatalf` if Python ML service is not healthy after 5 retries. A worker without a model is useless and should not accept traffic. Docker Compose restarts it automatically if needed.

Under Kubernetes, ordinary containers in a Pod all start at once. With the ML service
as an ordinary container, the model took ~14s to load while the worker gave up after
10s, so every pair start showed 2–3 worker restarts before it settled. That was this
decision working as intended (crash, get restarted, succeed once the dependency is up).
The fix was ordering, not weakening the fail-fast: the ML service is now a native
sidecar, so the worker only starts after the model is loaded (§9.17). Restarts per
start went from 2–3 to 0.

### 9.7 TCP Socket Healthcheck (not gRPC)
The Docker healthcheck uses a Python socket connection rather than a gRPC channel check. Reason: `grpc.channel_ready_future` is deprecated in grpcio 1.62.0 and caused false failures. A socket check is simpler, more reliable, and avoids shell quoting issues with `CMD-SHELL`.

### 9.8 No Go-Side Dynamic Batcher — Batching Belongs in the Engine

**Decided 2026-09-19.** The planned dynamic batcher (`internal/batch/`) is cancelled.
The unused `--max-batch-size` and `--max-wait-ms` flags are removed from `cmd/worker`.

A dynamic batcher trades latency for throughput: it holds requests for up to
`--max-wait-ms` so they can be submitted as one group. That trade only pays off if the
model processes the group faster than it would process the requests one by one.

**Ours does not.** `LLMInferenceEngine.generate_batch()` loops over the prompts and
calls `generate()` once per prompt, and every `generate()` acquires `self._model_lock`.
An 8-prompt batch is 8 sequential inferences — exactly the work of 8 separate
`InferBatch` calls, plus the batching delay. A Go-side batcher would have added
latency and nothing else.

Real batching requires a batched forward pass inside the engine, which
llama-cpp-python does not usefully expose. That capability is precisely what vLLM's
continuous batching provides, so **batching returns as a property of the vLLM backend,
not as Go orchestration code.** The `BackendType` enum in `inference_engine.py`
already provides the seam for that swap.

**Consequence to watch when vLLM lands:** the `--processors = 1` rule
(§9.9) exists because the current engine serializes on one
model lock. vLLM inverts it — continuous batching only pays off with many requests
in flight per replica. `--processors` must stay a per-backend knob and must not be
hardcoded to 1 in the Kubernetes manifests.

### 9.9 `--processors` Must Equal Real ML Concurrency (1 for llama.cpp, = `--max-num-seqs` for vLLM)

The Python ML service holds a single `llama.cpp` model instance behind a lock — one
inference at a time per pod. Running more processor goroutines than that adds no
throughput: the extras dequeue instantly and then block on Python's internal lock,
which is an **invisible second queue** with no capacity limit, no fast-fail, and no
depth metric.

**Symptom if misconfigured:** `worker_queue_depth` reads near-zero while real
end-to-end latency balloons to tens of seconds, and requests burn through
`--ml-timeout` while sitting on that hidden lock.

**Rule:** do not raise `--processors` above what the ML service can genuinely run in
parallel without also changing the ML-side concurrency model. **This inverts under
vLLM** — continuous batching only pays off with many requests in flight per replica,
so keep this a per-backend knob and never hardcode `1` in the k8s manifests.

**Measured under vLLM (Phase 6 M3, T4):** the rule becomes `--processors` (P) ≤
`--max-num-seqs` (S), and in practice P = S. With P > S, the invisible queue moves into
vLLM's scheduler:
- 128/64 gave the same throughput as 64/64 (2931 vs 2865 tok/s) at twice the p50
  (10.2s vs 5.0s);
- 64/16 gave the same as 16/16 (1166 vs 1167) at four times the p50.

The worker's metrics hid it: `worker_processors_busy` read P in those rows, as if every
processor were working. Full table in §9.23.

### 9.10 Queue Depth Is Read, Not Tracked

`BoundedQueue.Depth()` returns `len(q.ch)` directly rather than maintaining a separate
atomic counter around each send/receive. A separate counter can transiently read `-1`
or drift under concurrency, because there is a window between the channel operation
and the counter update where the two disagree. Reading the channel's own length has no
such window.

Same reasoning for the gauge: `SetQueueDepthSource` registers a `GaugeFunc` that reads
`q.Depth()` live, rather than a gauge `Inc()`/`Dec()`'d at call sites.

### 9.11 Frontend Retry Is Scoped to Shed Errors Only

`shouldTryNextWorker` retries only on `ResourceExhausted` (queue full) and
`Unavailable` (worker down/restarting). Anything else — bad input, inference failure,
model error — returns to the client immediately. Retrying those would hide real
failures behind extra latency and misreport the actual outcome.

Note this stays necessary under Kubernetes: gRPC's built-in `round_robin` balancer
knows nothing about `ResourceExhausted`, so service discovery replaces the *selection*
logic but not the *shed-retry* logic.

### 9.12 Shutdown Ordering: Processors Must Outlive `GracefulStop`

`handleShutdown` calls `GracefulStop()` (stop accepting new RPCs, wait for in-flight
ones) **before** cancelling the processor goroutines. In-flight `Predict` handlers are
blocked waiting on `respCh`, which only a live processor can fill. Cancelling
processors first would strand every queued request and force every drain to hit the
full `--drain-timeout` instead of completing normally.

Corollary for deployment: the orchestrator's grace period must exceed
`--drain-timeout` (compose uses 90s worker / 45s frontend), or the process is SIGKILLed
mid-drain. The same constraint becomes `terminationGracePeriodSeconds` in k8s.

### 9.13 Metrics Are Per-Process, Not Shared

Each worker and the frontend build their own private `prometheus.Registry`
(`newRegistry()`), served on their own `--metrics-port`. There is no global registry.
Worker metrics carry a `worker_id` const label so a scraper hitting all three endpoints
can tell replicas apart.

### 9.14 Headless Service + Client-Side `round_robin`

gRPC turns a name into connections in two stages: the **resolver** turns the name into
addresses, then the **load-balancing policy** decides which address each RPC uses.
Balancing across pods needs both stages fixed, and each fix alone does nothing:

| Setup (measured on kind, 4 concurrent requests) | Result |
|---|---|
| ClusterIP Service, default `pick_first` | 8/8 on one pod across two runs |
| Headless Service, default `pick_first` | 4/0 — DNS now returns both pod IPs, but `pick_first` uses one |
| Headless + `round_robin`, first burst into a fresh frontend | 4/0 (see §9.15) |
| Headless + `round_robin`, channel already connected | 2/2 |
| Headless + `round_robin` + eager connect | 2/2 on the first burst |

- **Why ClusterIP fails:** kube-proxy load-balances per *connection*. gRPC sends every
  request over one long-lived HTTP/2 connection, so kube-proxy chooses a pod once and
  every request follows it. The virtual IP also hides the pods: DNS returns one address.
- **Headless** (`clusterIP: None`) makes DNS return every ready pod's IP. The frontend
  then connects to pods directly and kube-proxy is out of the request path.
- **`round_robin`** (set with `grpc.WithDefaultServiceConfig`) opens a connection to
  every resolved address and rotates RPCs across the ready ones.

**The retry loop had to change with it.** It used to try each entry of a static worker
list once (`attempts := pool.Size()`). With one gRPC client there is no list, so that
would have silently become one attempt. It now retries up to `--max-attempts` on the
same client and lets `round_robin` move each attempt on. Under concurrent load a retry
can land on the pod that just shed it; that is acceptable because a shed is a fast-fail.
`grpc.Peer` reports which pod served each attempt for the metrics label. Pod IPs change
whenever a pod is replaced, so that label's cardinality grows with pod churn.

Compose uses the same code path: a shared network alias `workers` makes Docker's DNS
return all three worker IPs, like a headless Service.

gRPC re-resolves DNS only when a connection breaks, so on its own this setup never
discovers a pod added by scale-up. That gap is closed by §9.20.

### 9.15 Connect Eagerly, Never Go Idle

`grpc.NewClient` is lazy: it opens no connections until the first RPC. A frontend that
had just started and then received a burst of 4 requests sent **all 4 to one pod**,
reproduced twice, landing on a different pod each time. The first RPC woke the
channel, which started connecting to both pods; `round_robin` only picks *ready*
connections, so all waiting RPCs were released to whichever connection became ready
first. The second became ready milliseconds later with nothing left to send.

grpc-go also returns an unused channel to idle after 30 minutes by default, so the same
thing would recur after any quiet period.

**Fix (frontend v0.5.2):** `conn.Connect()` right after `NewClient` so connections come
up at startup, and `grpc.WithIdleTimeout(0)` so they stay up. The cost is one permanently
open connection per worker, which is negligible for a small internal pool.

### 9.16 Model Volume: `hostPath` Locally, Not a PVC

The model is mounted into both kind worker nodes by `extraMounts`, and the Pod uses a
`hostPath` volume at `/models` (read-only). A PersistentVolumeClaim looked like the more
portable choice, but a PV backed by node-local storage belongs to one node, and the two
replicas run on different nodes. That only works with `ReadWriteMany` storage, which
node-local storage is not.

The portable design is instead: **the Pod always mounts a volume at `/models`; only the
volume's source changes per environment.** Locally that source is `hostPath`. In cloud it
becomes an init container that downloads the model into an `emptyDir`, or a real RWX
volume. Baking the 638MB model into the image was rejected because every `kind load`
would then move it.

### 9.17 ML Service as a Native Sidecar

The ML service is listed under `initContainers` with `restartPolicy: Always`, which
makes it a **native sidecar** rather than a run-once init container. Kubernetes then:

1. **Starts it first** and waits for its `startupProbe` before starting the worker —
   the Pod-level equivalent of Compose's `depends_on: service_healthy`.
2. **Keeps it running** alongside the worker.
3. **Stops it after** the worker on termination.

Point 1 removed the 2–3 worker restarts per pod start (§9.6). Point 3 guarantees the
ML service is still running for the whole of the worker's drain, however the ML
service handles SIGTERM, because it is only signalled once the worker has exited.
Compose provided the same guarantee by stopping services in reverse dependency order.

(An earlier version of this section said the ML service used to "die while the worker
was still draining". That was wrong: the ML service ran as PID 1 with no SIGTERM
handler, so it *ignored* SIGTERM and was only stopped by SIGKILL when the grace period
ran out. Before `terminationGracePeriodSeconds: 90`, that meant the whole pod was
SIGKILLed at the 30s default, cutting any drain longer than 30s short. Fixed in ML
image v0.5.5 — see §4.4.)

The startupProbe is a plain TCP check on 50060. That is a correct "model loaded"
signal only because `ml_service.py` builds `MLService(...)` — which loads the model —
before it binds the port. If that order ever changes, this probe becomes wrong.

A terminated pod's status is decided by its main containers only, so it shows
`Completed` when the worker exits 0 after draining, whatever the sidecar's exit code.
(This hid the sidecar's SIGKILL before v0.5.5; it now exits 0 as well.)
`terminationGracePeriodSeconds: 90` covers the worker's 60s drain plus the sidecar's
shutdown; the 30s default would have cut the drain short.

### 9.18 Readiness Means Warm; Liveness Means Alive

The worker serves `grpc.health.v1`, which Kubernetes' `grpc:` probes call, with two
service names answering two different questions:

| Name | Question | Probe | `SERVING` when |
|---|---|---|---|
| `""` | Should this pod get traffic? | readiness | a one-token warm-up inference succeeds |
| `"liveness"` | Is the Go process responsive? | liveness | immediately at startup |

- **Warm-up, not just "started".** A pod that has loaded its model can still take
  19–83s on its first inference. Before this change, a rollout sent real requests to
  cold pods, which timed out. One token is enough: generating it runs a full forward
  pass, which touches every weight. Warm-up has its own 180s timeout and retries every
  5s until it succeeds.
- **Liveness must not depend on warm-up or on the ML service.** If it did, a slow cold
  start would get the worker killed and restarted, which restarts the cold start —
  forever. Liveness answers only "is this process alive".
- `health.NewServer()` starts `""` as `SERVING`, so the code sets it to `NOT_SERVING`
  explicitly before registering; without that the probe would pass before warm-up.
- On SIGTERM the worker calls `hs.Shutdown()`, which marks every service
  `NOT_SERVING` and **ignores later updates**, so a warm-up that finishes during
  shutdown cannot mark a terminating pod ready again. It also flips `liveness`, which is
  harmless because the kubelet stops liveness probes once a pod is being deleted.
- Readiness is a gate, not a guarantee. It can't detect that a ready pod has gone cold
  again later (see the WSL caveat in §6.5).

With readiness gating, a rollout now waits for each new pod to be *warm* before
removing the next old one: a cold pod was held at `1/2` for 37.6s, and no request
reached it until it was ready.

### 9.19 Rollout Strategy and Anti-Affinity

The first version used `requiredDuringScheduling` anti-affinity (one pod per node) with
the default rolling update (`maxSurge: 1, maxUnavailable: 0`). The first rollout
deadlocked: the surge pod needed a node without an `inference-pair` pod, both worker
nodes had one, and the old pods could not be removed until the new pod was ready.
Two lessons from getting out of it:

- **Anti-affinity is checked in both directions.** Switching the template to
  `preferred` did not unblock the rollout, because the *running* pods still carried
  `required` and the scheduler refused to place the new pod next to them ("didn't
  satisfy existing pods anti-affinity rules"). Running pods keep the spec they were
  created with.
- **Terminating pods still count.** A new pod created while an old `required` pod was
  still terminating had only one legal node, so both new pods landed on the same node.
  Deleting one fixed it; the replacement preferred the empty node.

Current settings:
- **`preferred` anti-affinity (weight 100).** Spreads pods when possible and never
  blocks scheduling; `required` would also cap the Deployment at 2 pods, which HPA
  can't work with.
- **`maxSurge: 0, maxUnavailable: 1`.** Replace one pod at a time instead of adding a
  spare first. The cost is a capacity dip during each pod's warm-up. Chosen with Phase 6
  in mind: with GPUs, a surge pod needs a spare GPU that usually doesn't exist, so it
  would sit `Pending` and deadlock the rollout the same way.

### 9.20 Worker `MaxConnectionAge`: How the Frontend Finds New Pods

> **Superseded in Phase 7.4 (§9.24):** the frontend now finds pods by polling DNS
> itself (`dnspoll:///`, every 10s), and the manifests set `--max-conn-age 10m`. The
> reasoning below is why the 30s workaround existed.

gRPC's DNS resolver doesn't poll. It looks the name up again only when a connection
breaks. Rollouts break connections (old pods die), so the frontend kept up with them.
Scale-up breaks nothing, so a new pod was never discovered. Measured before the fix: a
third pod was ready and in DNS for 3h40m and the frontend never sent it a request,
while 6 requests queued on the other two (42.5s for the batch).

**Fix (worker v0.5.4):** the worker's gRPC server sets
`keepalive.ServerParameters{MaxConnectionAge, MaxConnectionAgeGrace}`. When a client
connection reaches `--max-conn-age` (30s, with ±10% jitter added by gRPC so connections
don't all expire together), the worker sends an HTTP/2 GOAWAY. The frontend stops
sending new requests on that connection, reconnects, and the lost connection makes it
re-resolve DNS, which is when a new pod appears.

- **Discovery takes up to ~60s, not zero.** 30s of connection age, plus the DNS
  resolver's own limit of one re-resolution per 30s. Measured: the frontend held a
  connection to the new pod ~2m45s after it became ready, and all three frontend
  connections had new source ports within 45s. A load test run 2s after the new pod
  became ready still missed it; the same test after discovery split 2/2/2 and took
  25.2s instead of 42.5s. For HPA this delay is fine: autoscaling reacts to load that
  builds over minutes.
- **`--max-conn-age-grace` (120s) must stay above the frontend's `--request-timeout`
  (90s).** It is how long requests already running on an expiring connection get to
  finish. If it were shorter, a slow inference could be cut off mid-way when its
  connection expired.
- The cost is one TCP + HTTP/2 handshake per worker every ~30s inside the cluster,
  negligible next to a multi-second inference.

Both settings are flags, and their comments state the constraints, because the failure
mode of "tuning" them badly is silent: a long max age just quietly stops scale-up from
helping.

### 9.21 Autoscaling on Queue Depth

**Pipeline.** The HPA never talks to Prometheus. It asks the Kubernetes API for
`custom.metrics.k8s.io`, which prometheus-adapter serves (it registers an `APIService`,
so the API server forwards those requests to it):

```text
worker :9100/metrics ─scrape 15s─► Prometheus ◄─PromQL─ prometheus-adapter
  worker_queue_depth                                    (custom.metrics.k8s.io)
                                                               ▲
                                              HPA controller ──┘ every 15s ──► Deployment
```

- **Prometheus** (Helm chart `prometheus`, server only). Its `kubernetes-pods` job
  scrapes pods annotated `prometheus.io/scrape: "true"` (port and path from the other
  two annotations) and adds `namespace` and `pod` labels. Default scrape interval is
  1m; set to 15s because the HPA can only react as fast as data arrives. Each pod is
  scraped once even though it declares three container ports.
- **prometheus-adapter.** `rules.default: false` plus one explicit rule, so exactly one
  metric is exposed. `resources.overrides` maps the Prometheus labels `namespace`/`pod`
  to Kubernetes objects — this is why those labels matter. The chart's default
  Prometheus URL (`prometheus.default.svc:9090`) is wrong here and would fail silently;
  it is set to `prometheus-server.monitoring.svc:80`.
- **HPA** (`autoscaling/v2`, `type: Pods`, `AverageValue: 2`, 2–3 replicas). Computes
  `ceil(replicas × average / target)` with a 10% tolerance. Target 2 waiting requests per
  pod ≈ 20s of queueing on this hardware before adding capacity. Scale-up: no
  stabilization window, 1 pod/min. Scale-down: 5-minute window, 1 pod/min — a removed
  pod's warm-up has to be paid again when load returns. `maxReplicas: 3` is this
  laptop's memory limit.

Third-party infrastructure comes from pinned Helm charts plus a small values file in
git; the application stays plain YAML written by hand.

**`replicas` belongs to the HPA.** With `replicas: 2` in `deployment.yaml`, every
`kubectl apply` would reset whatever the HPA chose. Deleting the line isn't enough:
client-side apply remembers the last applied config, treats a removed field as "delete
it", and the count falls to the default of 1. The fix (from the Kubernetes docs) is
`kubectl apply set-last-applied -f k8s/deployment.yaml` after deleting the line, which
updates only apply's record, not the live object.

**Measured** (`-n 30 -c 12`, 2 → 3 pods):

| HPA age | Reading | Event |
|---|---|---|
| 1m52s | `5/2` | 12 in flight on 2 pods → `ceil(2 × 5/2) = 5`, capped at 3 |
| 2m09s | `5/2`, 3 replicas | `New size: 3; reason: pods metric worker_queue_depth above target` |
| 2m24s | `3333m/2` | 10 waiting averaged over 3 pods — the new pod isn't serving yet |
| 4m16s | `0/2` | load finished; 30/30 OK, max 69s |
| 9m06s | 2 replicas | `New size: 2; reason: All metrics below target` (after the 5-minute window) |

The new pod took ~20s to start, ~38s to warm up, then up to ~60s to be discovered
(§9.20). From queues building to useful capacity: **~2–2.5 minutes**. The burst lasted
2m15s, so the new pod served only 2 of 30 requests; the queue absorbed the burst.

Lessons:
- **Autoscaling is for sustained load changes, not bursts**, when a replica takes minutes
  to become useful. Bursts are handled by the queue and backpressure (Phase 4), by
  `minReplicas`, and by shortening startup. Warm-up (38s) and discovery (≤60s) are the
  parts under this project's control.
- **Pods that are warming up or not yet discovered report a queue depth of 0**, which
  lowers the average and can make the HPA under-scale while new pods come up.
  Immaterial at `maxReplicas: 3`; worth handling in a larger cluster.

### 9.22 Kustomize: Base Plus a Per-Environment Overlay

**Decided 2026-11-28.** `k8s/` was flat files that mixed what is true everywhere (pod
layout, probes, sidecar ordering, rollout strategy, Services, the HPA metric) with what
is true only for kind on this laptop. Kustomize, built into `kubectl`, splits them.

| Lives in `overlays/local` | Why it is local |
|---|---|
| Image tags (`images:` transformer) | kind loads specific tags; a cloud overlay points at a registry |
| Model volume = `hostPath: /models` | backed by kind `extraMounts` (§9.16); cloud would use a PVC |
| Gateway Service `type: NodePort`, `nodePort: 30080` (the frontend's until Phase 8) | wired to kind's `extraPortMappings` → host 18080 |
| HPA `maxReplicas: 3` | this laptop's memory; the base says 10 |

**The base declares no `volumes:`.** `ml-service` still mounts `model`, so applying the
base alone is rejected by the API server (`volumeMounts[0].name: Not found: "model"`).
That is deliberate: no environment can deploy without saying where the model comes from.

**Kustomize, not Helm, for our own manifests.** We aren't distributing a chart or
templating many values. Kustomize keeps the manifests plain, valid YAML, and patches stay
small. Helm remains for third-party software (Prometheus, the adapter).

**Verified as a pure refactor:** `kubectl diff -k k8s/overlays/local` was empty (exit 0),
and `kubectl apply -k` reported every object `unchanged`. To check the diff wasn't
trivially empty, changing one tag in the overlay made it show exactly that image line.

**One behaviour change in the workflow:** the HPA now ships with everything else in one
`apply -k`. On a fresh cluster it exists before prometheus-adapter is installed; it shows
`TARGETS <unknown>` and holds `minReplicas` until the metric appears, which is harmless.

### 9.23 vLLM Defaults: `--processors 64`, `--max-num-seqs 64`

**Decided 2026-11-29** from the Phase 6 M3 sweep: full chain on a Colab T4, TinyLlama
1.1B fp16, 128 tokens per request, the client keeping 2×P requests in flight.

| P (`--processors`) | S (`--max-num-seqs`) | tok/s | p50 | p95 |
|---|---|---|---|---|
| 1 | 64 | 103 | 2.44s | 2.50s |
| 16 | 64 | 1172 | 3.27s | 3.37s |
| 16 | 16 | 1167 | 3.31s | 3.43s |
| **64** | **64** | **2865** | **5.03s** | **5.63s** |
| 64 | 128 | 2868 | 5.01s | 5.51s |
| 128 | 64 | 2931 | 10.19s | 10.97s |
| 64 | 16 | 1166 | 12.68s | 13.63s |
| 128 | 128 | 3881 | 7.77s | 8.32s |

**Why 64/64 and not 128/128:** 128/128 gives +35% throughput (3881 vs 2865 tok/s) for
+55% p50 (7.8s vs 5.0s); one batch takes ~3.9s instead of ~2.5s. These responses are
waited on by people, so latency per request matters more than squeezing one replica.
More throughput comes from more replicas, which scale linearly. 128/128 stays available
by flag for batch-style workloads.

**Caveats:** measured on a T4 with one small model. A different GPU or model moves the
knee, so re-run the sweep before reusing these numbers.

### 9.24 Load Balancing: Keep `round_robin`; Discover Pods by Polling DNS

**Decided 2026-12-02** (Phase 7.4), from a measured comparison:
- 2 pods, HPA pinned at 2;
- one pod slowed by 2 CPU burners inside its ML container;
- `bin/client -n 36 -c 6` per run, alternating C, D, C, D.

| Run | Policy | Split (fast/slow) | Picks to the busier pod | p50 | p95 | Failures | Queue max (fast/slow) |
|---|---|---|---|---|---|---|---|
| A | round_robin, both healthy | 17/19 | — | 24.0s | 37.1s | 0 | 4/4 |
| B | least_request, both healthy | 19/17 | — | 23.4s | 33.8s | 0 | 2/3 |
| C1 | round_robin, slow pod | 18/18 | 17 of 36 | 19.1s | 63.4s | 0 | 3/5 |
| D1 | least_request, slow pod | 24/12 | **0** of 36 | 27.5s | 69.2s | 0 | 2/2 |
| C2 | round_robin, slow pod | 18/17 | 15 of 35 | 15.2s | 84.2s | 1 | 1/5 |
| D2 | least_request, slow pod | 25/11 | **0** of 36 | 22.3s | 78.2s | 0 | 2/2 |

Picks were reconstructed from the frontend's logs: for each request, the in-flight count
on the chosen pod vs the other pod at that moment.

**Decision: keep `round_robin` as the default.** The rule agreed before the runs was:
adopt `least_request` if its p95 with a slow pod is ≥ 20% better. It was not: D averaged
73.7s, C 73.8s.
- **What `least_request` equalizes is the in-flight count, not latency.** It still sends
  ~1/3 of the requests to the slow pod, and each of those takes 45–52s to generate.
  With 36 requests, p95 is about the 2nd-slowest request, which is always a slow-pod
  request. p50 got worse (≈25s vs ≈17s), because the fast pod carries more and its
  requests queue behind each other.
- **What it did deliver:** zero picks to the busier pod, both queues ≤ 2, no failures.
  It costs nothing when pods are equal (B vs A). It stays available as `--lb-policy
  least_request`.
- **Cutting the tail needs avoiding a slow pod, not just balancing queues:**
  latency-aware routing (e.g. peak-EWMA) or removing pods that are too slow (outlier
  ejection). Not built. 7.5's circuit breaker handles *failing* pods; a merely *slow*
  pod remains a known gap.
- **Unexplained:** the slow pod's per-request time was ~2× longer in the D runs (45–52s)
  than in the C runs (26–27s), with the same burners. Possibly the i7-1255U's mixed
  performance and efficiency cores, with threads landing differently per run;
  unverified.

**Fixed on the way: worker discovery no longer depends on connections closing.** The
first D run sent **12 of 36** picks to the busier pod, sometimes with 5 in flight there
vs 0 on the other. The cause, in grpc-go v1.78 `leastrequest.go`:
1. Workers closed every connection after ≤ 30s (§9.20).
2. While a pod reconnects it isn't READY, and `least_request` deletes its in-flight
   counter.
3. The counter restarts at 0 when the pod returns, while its old requests are still
   queued. So every ~30s a busy pod looked idle.

The fix:
- **`dnspoll:///`:** a small resolver in the frontend (`cmd/frontend/resolver.go`)
  re-resolves the headless Service every `--resolve-interval` (10s). It pushes the pod
  list only on change and keeps the last list on DNS errors.
- **The manifests set `--max-conn-age 10m`.** The flag's default stays 30s, for plain
  `dns:///` clients such as Docker Compose.
- **Result:** after the fix, 0 of 72 `least_request` picks went to the busier pod. New
  pods are found within ~10s, without forced reconnects; during the rollout, the
  frontend's worker list tracked each pod replacement within 20s.


### 9.25 Failing Pods: ML Circuit Breaker + Client-Side Health Checking

**Decided 2026-12-04** (Phase 7.5). A pod whose model froze stayed in rotation for
good. Its worker was fine, readiness only asks the worker, and the ML sidecar has just
a TCP startup probe. Each request sent there hung 60s (`--ml-timeout`), then failed as
`Unknown`, which isn't retried.

**Chosen:**
- **An active `Health` probe (2s) in the worker,** as well as counting failed requests.
  Request failures alone need 3 × 60s to notice a freeze; the probe needs ~6s. `Health`
  isn't fooled by a busy model: it stays ≤ 9ms during generation (Phase 6 M1).
- **The breaker drives health `""`, which readiness also reads.** The ML service is a
  pod-local sidecar, not a shared dependency, so failing readiness on it can't take
  every pod out at once. The cost is slower recovery (~15–20s, through readiness and
  DNS).
- **Client-side health checking in the frontend,** so removal doesn't wait for
  Kubernetes.
- **Retryable errors:** ML failures return `Unavailable`; ML timeouts are their own
  outcome.

Measured on kind, by freezing one pod's ML with SIGSTOP from the kind node:

| | Before (no breaker) | After (breaker + client-side health) |
|---|---|---|
| Client failures | **12 of 24** (DeadlineExceeded) | **0 of 24** |
| Requests sent to the frozen pod | ~half, for the whole run | **0** |
| Load run duration | 5m 38s | **2m 8s** |
| Breaker opened | — | ~6–8s after the freeze (3 missed 2s probes) |
| Breaker closed after resume | — | within ~1s |
| Frozen pod served again after resume | 18.0s | 20.4s (readiness 5s + endpoints + DNS poll ≤10s) |

**Not built:**
- restarting a frozen ML container (needs `grpc.health.v1` in the ML service for a
  liveness probe);
- detecting a slow-but-working pod (§9.24).

### 9.26 No Separate Router Service (for now)

**Decided 2026-11-29, confirmed 2026-12-04** (Phase 7). `proto/router/router.proto`
describes a router between a gateway and the workers. The frontend already does what
that router would:
- **discovery:** polling DNS (§9.24);
- **balancing:** `round_robin` / `least_request`;
- **retries:** shed and unavailable requests go to another worker;
- **failure handling:** client-side health checks with the workers' breaker (§9.25).

A separate service would add a network hop and duplicate that. What it would add that
is genuinely new is model-aware routing, which only matters with two or more models.
Revisit when a second model or a gateway (Phase 8) arrives; `router.proto` stays as the
design.

### 9.27 Gateway Readiness Does Not Follow the Frontend

**Decided 2026-12-06** (Phase 8.1 step 7). `/readyz` first reported ready only while
the gateway's connection to the frontend was up. Deleting the frontend pod showed what
that costs with one gateway:

| After delete | `/readyz` | Clients got |
|---|---|---|
| 0–11 s | 503 | JSON 503 `unavailable` |
| 11–26 s | no answer | **connection refused**: no ready gateway, so no Service endpoints |

**Chosen:** readiness reflects only the gateway's own state (for 8.1 the same as
`/healthz`). Retest: the same restart gave 23 s of JSON 503 `unavailable`, then 200,
and no refused connection.

**Why:** taking a pod out of rotation helps only if another pod can do better. Every
gateway shares the one frontend, so all would go unready together, and clients lose the
error body, `X-Request-Id` and metrics. The same reasoning as the worker's liveness
ignoring the model (§9.18). Frontend trouble stays visible as 503s in
`gateway_requests_total` and the logs. Checks of the gateway's own state belong in
`/readyz`. API keys and the certificate need none: the gateway does not start without
them, and a failed reload keeps the last good ones (8.2, 8.4).

### 9.28 Gateway Design (Phase 8)

**Decided 2026-12-04, refined while building 8.1–8.4.**

1. **HTTP/JSON at the edge, gRPC inside.** Clients of an LLM service expect HTTP and
   JSON; gRPC stays the internal protocol (typed contract, deadlines, HTTP/2). The API
   is our own small one with OpenAI-style field names, deliberately *not*
   "OpenAI-compatible": partial compatibility misleads clients.
2. **A separate gateway service, not more code in the frontend.** The frontend is the
   internal router; the gateway is the public edge (identity, limits, validation, TLS).
   They change for different reasons. The cost is one in-cluster hop, ~2 ms. The
   NodePort moved from the frontend to the gateway; the frontend is ClusterIP only.
3. **Per-request limits are real:** `PredictRequest.max_tokens` (the worker uses
   `min(request, --max-tokens)`) and `PredictResponce.tokens_generated` (for `usage` and
   the token quota), as new field numbers. The gateway's `--max-tokens-limit` equals the
   workers' `--max-tokens`, so the edge never accepts what a worker would silently cap.
4. **API keys as SHA-256 hashes in a Secret, re-read without a restart.** Keys are 32
   random bytes, so plain SHA-256 is enough (bcrypt protects low-entropy passwords) and
   lookup by hash needs no constant-time compare. `scripts/api-keys.sh` applies the
   Secret, not a Kustomize `secretGenerator`, whose hash suffix would restart the gateway
   on every key change. Every key states its limits; no defaults. A failed reload keeps
   the last good keys (and certificate) and logs once per distinct error.
5. **Limits in memory, per key** (`golang.org/x/time/rate` bucket + tokens per UTC day).
   The token quota *reserves* `max_tokens`, then settles to the real count:
   check-then-charge lets concurrent requests overshoot. One gateway replica: N
   replicas would give a key N× its limits (§10.5).
6. **TLS terminated in the gateway** with a dev CA (`scripts/make-dev-certs.sh`); plain
   gRPC inside the cluster. A Kubernetes Gateway API controller in front (8.5) was
   skipped: it would add a controller, a proxy and third-party images, and move TLS out
   of the gateway, for nothing the release needs.
7. **Who is at fault decides the status:**

| Situation | Frontend (gRPC) | Gateway returns |
|---|---|---|
| Invalid input | — | 400 / 413 `invalid_request` |
| No, wrong or revoked key | — | 401 `unauthorized` |
| This key over its rate or quota | — | 429 `rate_limited` / `quota_exceeded` + `Retry-After` |
| Every worker shed the request | `ResourceExhausted` | 503 `overloaded` + `Retry-After: 2` (not 429: the client did nothing wrong) |
| No worker reachable | `Unavailable` | 503 `unavailable` |
| Deadline passed | `DeadlineExceeded` | 504 `timeout` |
| Client went away | `Canceled` | logged as 499, nothing written |
| Anything else | other | 500 `internal`, only the request id exposed |

---

## 10. Current Gaps and Next Steps

### 10.1 What Is Working Today
- `docker compose up` starts all 7 services correctly
- Startup ordering enforced: ml-services → workers → frontend
- Full request chain live: `client → frontend → worker → Python ML → real LLM output`
- Bounded queue with real backpressure — shed as `ResourceExhausted` when full
- Frontend retries shed requests across the worker pool under one shared deadline
- Prometheus metrics on every process (queue depth, wait, inference duration, outcomes)
- Graceful drain on SIGTERM for both worker and frontend
- Per-result error propagation from Python to client
- Load-testing client (`-n`, `-c`) for exercising the shed path
- Local 3-node kind cluster running the full chain: worker + ML pairs as a 2-replica
  Deployment, one per node, reached through a headless Service with gRPC `round_robin`
- One frontend code path for both Compose and Kubernetes (DNS target)
- Pod startup in the right order with no restarts (native sidecar); pods receive traffic
  only after a warm-up inference; liveness independent of the model; one-at-a-time
  rollouts that wait for warm pods
- Pods added by scaling up start receiving traffic within ~60s, with no restart of the
  frontend
- Autoscaling on queue depth: Prometheus scrapes the workers, prometheus-adapter serves
  `worker_queue_depth` through the Kubernetes API, and an HPA scales 2–3 pods on it
- Clean shutdown of every container: a pod is removed in ~5s, not ~97s
- An abandoned generation stops within a token and releases the model lock
- Manifests as a Kustomize base plus a kind overlay; one `kubectl apply -k`
- Async gRPC ML server (`grpc.aio`), no 10-request cap
- vLLM backend (`--backend vllm`) with continuous batching, warm-up and cancellation:
  2865 tok/s per T4 replica through the full chain, ~143× llama.cpp (Colab-verified)
- A public HTTPS/JSON API through the gateway (Phase 8): input validated at the edge,
  per-request `max_tokens`, clear 400/401/429/503/504 errors, traces that start at the
  gateway
- API keys stored as hashes, revocable without a restart; per-key request rate and daily
  token quota; TLS at the edge with a reloadable certificate

### 10.2 What Is Not Yet Built
- vLLM on Kubernetes with a GPU, and an HPA metric for it (deferred Phase 6 M4–M5)
- Router service (no model-aware selection)
- Shared (multi-replica) rate limits; the gateway runs 1 replica (§9.28)
- Kubernetes Gateway API in front of the gateway (8.5, skipped for the first release)
- Streaming responses; OpenAI API compatibility; more than one model
- OAuth/JWT and user accounts; mTLS between services; per-IP limits
- Pre/post-processing (`PreproccessMs`/`PostprocessMs` always report 0)

**Deliberately not built:** dynamic batcher — cancelled, see §9.8.

### 10.3 Immediate Next Action
```
v0.8.0 is released (Phase 8 complete, 8.5 skipped). Next: open.
Also open:
- M4–M5: vLLM on Kubernetes with a GPU (needs a rented GPU VM for a few hours)
- Small gaps from Phase 7: grpc.health.v1 in the ML service (liveness restart of a
  frozen model); detecting a slow-but-working pod
- The pre-existing issues in §10.4
```

### 10.4 Known Issues (pre-existing, found during Phase 8.1)

Found while testing the gateway; none is caused by it, and none is fixed yet.

1. **Empty completions.** About a third of short requests return `""` with 0 tokens in
   ~50–150 ms, on both workers. The worker samples at temperature 0.7 and the raw prompt
   has no chat template, so TinyLlama sometimes samples end-of-text first; llama.cpp
   doesn't count it. Matters for clients and for the 8.3 token quota (charged 0).
   Likely fixes: the chat template, or a lower temperature or a client-set one.
2. **Slow stop after cancellation.** On a 1 s timeout the worker cancels at 1.0 s and the
   ML service logs "caller gone" at 1.2 s, but "generation cancelled" only at 5.6 s: the
   model stayed busy ~4.4 s for nobody. §10.1 says an abandoned generation stops within a
   token; this case contradicts it. Needs a look at where the stop check runs.
3. **Misleading worker log line.** The worker logs "cancelled while in queue" for a
   request that a processor had already picked up: `Predict`'s `select` can't tell
   whether the request is still queued.
4. **Slow first requests on a cold model.** 26 s for 1 token after ~48 idle minutes, and
   54 s for 8 tokens on freshly started workers (warm: 0.1–1.5 s). Consistent with the
   page-cache and Windows-paging caveat in §6.5; affects any timing taken first.

### 10.5 Release Limitations (first release, 2026-12-06)

Accepted for the first release; each is a design limit, not a bug.

1. **Limits live in the gateway's memory.** A restart or rollout resets every key's
   request bucket and daily token count, and N replicas would give a key N× its limits.
   The manifest runs 1 replica. Shared limits need a store such as Redis.
2. **Limits are kept per key id for the UTC day,** even after the key is revoked: a key
   re-issued under the same id continues that day's count (intended for rotation).
3. **The token quota refunds failed requests in full,** including 504 (timeout) and 499
   (client gone), although the model may have generated for them (up to ~4.4 s after a
   cancel, §10.4 item 2). The request rate bounds how much this can be used.
4. **Unauthenticated requests are not rate-limited;** each costs one SHA-256. No per-IP
   limits.
5. **Key and certificate changes take ~1 minute** (59–77 s measured): the kubelet
   rewrites a mounted Secret only at its periodic pod sync.
6. **Development credentials:** a self-signed CA (`scripts/make-dev-certs.sh`, keys
   unencrypted in `secrets/tls/`), keys managed in a local file. No cert-manager, no
   external secret store.
7. **Plaintext inside the cluster:** gateway → frontend → worker → ML, and every metrics
   port.
8. **The kind setup is single-machine:** images are loaded with `kind load`, not pulled
   from a registry; containers run as root with no `securityContext`; base images use
   `alpine:latest`.

---

## Summary

As of 2026-12-06, the full distributed stack serves real TinyLlama inference end-to-end
under Docker Compose and on a local 3-node kind cluster, with bounded queues,
backpressure, Prometheus metrics, graceful shutdown of every container, gRPC load
balancing across pods, ordered pod startup and shutdown, warm-up-gated readiness,
automatic discovery of scaled-up pods, autoscaling on queue depth, and cancellation of
abandoned generations in place. A vLLM backend with continuous batching serves
2865 tok/s per T4 replica through the full chain (Colab-verified). Every request is
observable (JSON logs, traces in Jaeger, a Grafana dashboard), and a pod whose model
fails leaves rotation in seconds. A gateway is the one public entry point: an HTTPS/JSON API
with API keys, per-key rate limits and token quotas, validation at the edge and clear
errors, in front of the gRPC stack (Phase 8.1–8.4).

**Milestone log:**
```
✅ Phase 0 — Go scaffold (client, frontend, workers, dummy inference, Docker)
✅ Phase 1 — Python ML service (TinyLlama, standalone verified)
✅ Phase 2 — Worker wired to Python (real inference, single process)
✅ Phase 3 — Full Docker stack (7 services, 1:1 mapping, healthchecks, compose)
✅ Phase 4 — Production hardening (bounded queue, backpressure, metrics, drain)
✅ Phase 5 — Kubernetes (cluster, Pod, Deployment, service discovery, sidecar
             ordering, probes, scale-up discovery, autoscaling, clean shutdown,
             cancellable generation, Kustomize base/overlays)
✅ Phase 6 — vLLM backend (grpc.aio server, AsyncLLM backend, warm-up, P = S = 64;
             2865 tok/s per T4 replica; M4–M5 deferred)
✅ Phase 7 — Observability + routing (JSON logs, OTel tracing, Grafana, DNS-polling
             discovery, round_robin kept after measurement, ML circuit breaker)
✅ Phase 8 — API gateway: HTTP/JSON edge, validation, error mapping, traces from
             the edge; API keys; per-key rate limits + token quotas; TLS
             (8.5 Gateway API skipped)
```

Next: release preparation — see §10.3.
The dynamic batcher was evaluated and cancelled — see §9.8.