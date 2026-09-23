# Distributed ML Inference System
## Current Project Documentation

**Version:** 0.5.2  
**Status:** Active Development  
**Documentation Date:** 2026-09-24  
**Goal:** Production-grade distributed ML inference system  
**Current State:** Runs under Docker Compose and on a local 3-node kind cluster. Real LLM
inference verified end-to-end in both. Phase 4 is complete. Phase 5 (Kubernetes) is in
progress: cluster, two-container Pod, Deployment, and gRPC load balancing via a headless
Service are done; probes and autoscaling are next.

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
Client (Go test client / curl)
        │
        │ gRPC Predict
        ▼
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

**Resilience layer (Phase 4):** workers shed load instead of queueing unboundedly, and
the frontend routes around shed load instead of failing the client outright.

**Same shape on Kubernetes (Phase 5):** each worker + ML pair is one two-container Pod
talking over `localhost:50060`, managed by the `inference-pair` Deployment. The frontend
reaches the pods through a headless Service, so DNS returns every pod IP and gRPC
`round_robin` spreads requests across them (§9.14). See §6.5.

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

### 2.4 Current Request Lifecycle

```text
1.  Client sends Predict(request_id, input_text) to frontend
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
│   ├── kind-cluster.yaml           # 1 control-plane + 2 workers, /models mount, 30080→18080
│   ├── deployment.yaml             # inference-pair: worker + ml-service Pod, 2 replicas
│   ├── service-worker.yaml         # headless Service for the pairs (clusterIP: None)
│   └── frontend.yaml               # frontend Deployment + NodePort Service (30080)
│
├── bin/                            # built binaries (gitignored)
├── docker-compose.yml              # full 7-service stack
├── Makefile
├── README.md
├── project.md                      # original aspirational architecture doc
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
- Does not notice new workers until a connection fails: gRPC only re-resolves DNS on
  connection failure, so pods added by scale-up get no traffic (fix planned: worker
  `MaxConnectionAge`, Phase 5)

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
- Drain queued and in-flight work on SIGTERM (`--drain-timeout`, 60s)

**Flags:**
```
--port            int     Worker gRPC port (default 50051)
--id              string  Worker ID for logging (default "worker-1")
--python-ml-addr  string  Paired ML service address (default "localhost:50060")
--queue-size      int     Bounded queue capacity (default 100)
--metrics-port    int     HTTP port serving /metrics (default 9100)
--processors      int     Goroutines pulling from queue (default 1 — must match ML concurrency)
--ml-timeout      dur     Deadline for a single InferBatch call (default 60s)
--max-tokens      int     Max tokens generated per request (default 512)
--drain-timeout   dur     Max drain time on shutdown (default 60s)
```

**Still placeholder:**
- Pre-processing and post-processing steps are stubs

**By design, not a gap:** the worker always sends `batch_size = 1` to Python. There
is no dynamic batcher and no `--max-batch-size` / `--max-wait-ms` flag — see §9.8.

---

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
- One container per worker (1:1 mapping)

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

`worker_queue_depth` is the intended **HPA signal** under Kubernetes — scaling on queue
depth rather than CPU is the payoff for this phase.

---

### 4.8 Router and Gateway

**Status:** 📋 Planned — proto defined, no implementation yet

- `proto/router/router.proto` exists
- `cmd/router/` and `cmd/gateway/` do not exist yet
- `internal/router/` directory exists but is empty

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
kind create cluster --config k8s/kind-cluster.yaml    # ~90s once the node image is cached

# kind nodes have their own containerd and cannot see host images: build, then load.
# Versioned tags only, never :latest — new code gets a new tag.
docker build -t inference-worker:v0.5.0   -f cmd/worker/Dockerfile .
docker build -t inference-frontend:v0.5.2 -f cmd/frontend/Dockerfile .
docker build -t inference-ml:v0.5.0       -f ml/Dockerfile .   # slow; or retag the compose image
for img in inference-worker:v0.5.0 inference-frontend:v0.5.2 inference-ml:v0.5.0; do
  kind load docker-image $img --name inference --nodes inference-worker,inference-worker2
done

kubectl apply -f k8s/deployment.yaml -f k8s/service-worker.yaml -f k8s/frontend.yaml
kubectl get pods -o wide                               # one inference-pair pod per node

./bin/client --addr localhost:18080 -n 4 -c 4          # expect ~2 requests per pod
```

`--nodes` skips the control-plane: it is tainted `NoSchedule`, so no app pod ever runs
there and loading the 924MB ML image onto it is wasted.

**Expected on every pair start:** the worker container restarts 2–3 times. The model
takes ~14s to load and the worker's startup health check gives up after 5 × 2s = 10s.
Kubernetes has no `depends_on`, so this is the crash-and-restart path working as
designed (§9.6) until startup probes land.

**kind caveats that do not carry over to cloud:**
- Every node reports the full host's memory and CPU (3 × 12GB), but they share one
  machine. The scheduler will overcommit; you get OOM kills rather than `Pending`.
- The model is a `hostPath` volume backed by `extraMounts` (§9.16). All nodes share one
  kernel page cache, so a pod's first inference is faster if another pod read the model
  recently. On real nodes each pod pays its own cold start.
- The first inference after a pod starts or idles for hours is slow (19–60s measured,
  versus 7–10s warm).

Tear down with `kind delete cluster --name inference`. To free RAM without deleting it:
`kubectl scale deployment inference-pair --replicas=0`.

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

### 🔨 Phase 5: Kubernetes — IN PROGRESS

Ordered ahead of the vLLM work because it is unblocked on current hardware, while
vLLM is not (§8). Run instructions in §6.5.

| Task | Status | Notes |
|------|--------|-------|
| kind cluster: 1 control-plane + 2 workers | ✅ Done | `k8s/kind-cluster.yaml`; needed WSL cgroup v2 + inotify fixes (§6.5) |
| Versioned images loaded into kind | ✅ Done | never `:latest`; new code gets a new tag |
| Worker + ML as a **two-container Pod** | ✅ Done | `localhost:50060`; the k8s form of the 1:1 mapping (§9.3) |
| Per-pod identity via downward API | ✅ Done | `POD_NAME` → `--id` → `worker_id` metric label |
| Deployment, 2 replicas, one per node | ✅ Done | `k8s/deployment.yaml`, required pod anti-affinity |
| Model volume | ✅ Done | `hostPath` locally, not a PVC (§9.16) |
| Headless Service + gRPC `round_robin` | ✅ Done | `k8s/service-worker.yaml`, frontend v0.5.2 (§9.14) |
| Eager connect, no idle channel | ✅ Done | fixes first-burst pinning (§9.15) |
| Compose on the same discovery code path | ✅ Done | network alias `workers` |
| Startup / readiness / liveness probes | 📋 Next | stops the 2–3 worker restarts per start; warm-up before traffic. Native gRPC probes call `grpc.health.v1`, **which the worker does not register yet** |
| Anti-affinity `required` → `preferred` | 📋 | `required` caps the Deployment at 2 pods, which would block HPA |
| Worker `MaxConnectionAge` | 📋 | forces periodic reconnects so the frontend re-resolves DNS and finds scaled-up pods |
| HPA on `worker_queue_depth` | 📋 | needs Prometheus + prometheus-adapter for a custom metric |
| Kustomize `base/` + `overlays/local` | 📋 | manifests are flat files today |

### 📋 Phase 6: vLLM Backend
Add `BackendType.VLLM` beside `LLAMA_CPP` in `inference_engine.py` — the enum already
provides the seam. Brings real continuous batching (§9.8). **Blocked on a hardware
decision:** no GPU on the current box, so this needs either a rented GPU instance or
a CPU-backend source build. Inverts the `--processors = 1` rule (§9.9).

### 📋 Phase 7: Routing Layer + Observability
Router service (`cmd/router`) — model-aware selection, health checking, circuit
breaker; proto already defined. Grafana dashboards, OpenTelemetry tracing, structured
JSON logging.

### 📋 Phase 8: API Gateway
`cmd/gateway` — auth (API keys), rate limiting (token bucket), request validation, TLS termination.

---

## 8. Roadmap

### Now (Phase 5 — Kubernetes, remaining)
```
1. Register grpc.health.v1 on the worker; add startup/readiness/liveness probes
2. Relax pod anti-affinity from required to preferred
3. Worker MaxConnectionAge so the frontend picks up new pods
4. Prometheus + prometheus-adapter, then HPA on worker_queue_depth
5. Restructure k8s/ into Kustomize base/ + overlays/local
```
Done so far: cluster, two-container Pod, Deployment, headless Service + round_robin.

### Next (Phase 6 — vLLM)
```
0. DECIDE FIRST: rented GPU instance, or CPU-backend source build?
   No GPU on the current box — this is what blocks the phase, not the code.
1. Add BackendType.VLLM behind the existing enum seam in inference_engine.py
2. Raise --processors above 1 for that backend (continuous batching needs
   many in-flight requests per replica — see §9.9)
3. Re-measure: throughput per replica, p99 latency, tokens/s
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

Under Kubernetes this matters more, because there is no `depends_on`: both containers
in a Pod start at once. The model takes ~14s to load and the worker gives up after 10s,
so every pair start shows 2–3 worker restarts before it settles. That is this decision
working as intended (crash, get restarted, succeed once the dependency is up). The
noise goes away with a startup probe, not by weakening the fail-fast.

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

### 9.9 `--processors` Must Equal Real ML Concurrency (currently 1)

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

**Known gap:** gRPC re-resolves DNS only when a connection fails. With steady traffic
nothing fails, so a pod added by scale-up is never discovered. Planned fix: worker-side
`MaxConnectionAge`, which ends connections periodically so clients re-resolve.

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

### 10.2 What Is Not Yet Built
- Kubernetes probes, autoscaling, Kustomize layout (Phase 5 — remaining, see §7)
- vLLM backend / GPU execution (Phase 6 — blocked on hardware decision)
- Router service (no model-aware selection)
- API Gateway (no auth, no rate limiting)
- Grafana dashboards, tracing, structured JSON logging
- Streaming responses
- Pre/post-processing (`PreproccessMs`/`PostprocessMs` always report 0)

**Deliberately not built:** dynamic batcher — cancelled, see §9.8.

### 10.3 Immediate Next Action
```
1. Register the standard grpc.health.v1 service on the worker
2. Startup probe (ends the restart loop), readiness probe (warm-up before traffic),
   liveness probe
3. Then anti-affinity → preferred, MaxConnectionAge, HPA
```

---

## Summary

As of 2026-09-24, the full distributed stack serves real TinyLlama inference end-to-end
under Docker Compose and on a local 3-node kind cluster, with bounded queues,
backpressure, Prometheus metrics, graceful shutdown, and gRPC load balancing across
pods in place.

**Milestone log:**
```
✅ Phase 0 — Go scaffold (client, frontend, workers, dummy inference, Docker)
✅ Phase 1 — Python ML service (TinyLlama, standalone verified)
✅ Phase 2 — Worker wired to Python (real inference, single process)
✅ Phase 3 — Full Docker stack (7 services, 1:1 mapping, healthchecks, compose)
✅ Phase 4 — Production hardening (bounded queue, backpressure, metrics, drain)
🔨 Phase 5 — Kubernetes (cluster, Pod, Deployment, service discovery done;
             probes and autoscaling next)
📋 Phase 6 — vLLM backend (blocked on GPU decision)
```

Next: health service on the worker, then startup/readiness/liveness probes.
The dynamic batcher was evaluated and cancelled — see §9.8.