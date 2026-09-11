# Distributed ML Inference System
## Current Project Documentation

**Version:** 0.4.0  
**Status:** Active Development  
**Documentation Date:** 2026-05-15  
**Goal:** Production-grade distributed ML inference system  
**Current State:** Full distributed stack running in Docker. Real LLM inference verified end-to-end.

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
        │ gRPC
        ▼
┌─────────────────────────────┐
│     Frontend  :8080         │
│  Round-robin load balancer  │
└──────────────┬──────────────┘
               │ gRPC
    ┌──────────┼──────────┐
    ▼          ▼          ▼
Worker-1    Worker-2    Worker-3
 :50051      :50051      :50051
    │          │          │
    │ gRPC (ml_service.proto)
    ▼          ▼          ▼
ml-svc-1    ml-svc-2    ml-svc-3
 :50060      :50060      :50060
    │          │          │
    └──────────┴──────────┘
         TinyLlama GGUF
       llama-cpp-python
```

**1:1 mapping:** each Go worker is permanently paired to one Python ML service. They share no state with other pairs.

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

### 2.3 Startup Ordering

```text
ml-service-1/2/3 start
    → GGUF model loads into memory (~3s)
    → TCP socket healthcheck passes on :50060
    → worker-1/2/3 start
        → gRPC Health RPC called on paired ml-service (5 retries × 2s)
        → checks both: status == "healthy" AND model_loaded == true
        → worker opens :50051
        → frontend connects to all 3 workers
        → frontend opens :8080
```

### 2.4 Current Request Lifecycle

```text
1.  Client sends Predict(request_id, input_text) via gRPC
2.  Frontend receives request, picks next worker (round-robin)
3.  Frontend forwards with 60s timeout
4.  Worker receives request
5.  Worker enqueues request → if queue full: return ResourceExhausted immediately
6.  Processor goroutine dequeues request
7.  Processor calls InferBatch on paired Python ML service
8.  Python runs llama.cpp inference
9.  InferResult.text returned (with token count, time_ms, error field)
10. Worker checks InferResult.error — propagates as gRPC error if set
11. Worker returns output + full latency breakdown
12. Frontend returns response to client
```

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
│   │   ├── main.go                 # Round-robin frontend, 60s timeout, grpc.NewClient
│   │   └── Dockerfile
│   └── worker/
│       ├── main.go                 # gRPC worker, wired to Python ML, real inference
│       └── Dockerfile
│
├── internal/
│   ├── queue/
│   │   └── bounded_queue.go        # 🔨 Real bounded queue (Phase 4 — in progress)
│   ├── batch/                      # directory exists, not yet implemented
│   ├── models/                     # directory exists, not yet implemented
│   └── router/                     # directory exists, not yet implemented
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
- Select next worker with round-robin (thread-safe via mutex)
- Forward with **60s timeout** (raised from 10s — CPU LLM inference needs headroom)
- Return worker response to client

**What it is not yet:**
- Not an HTTP/REST gateway (gRPC only)
- No auth, no rate limiting
- No health-aware routing (does not remove dead workers from pool)
- No model-aware routing (all workers treated as identical)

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

**Flags:**
```
--port            int     Worker gRPC port (default 50051)
--id              string  Worker ID for logging (default "worker-1")
--python-ml-addr  string  Paired ML service address (default "localhost:50060")
--queue-size      int     Bounded queue capacity (default 100)
--processors      int     Goroutines pulling from queue (default 4)
--max-batch-size  int     Future batcher — not yet active (default 8)
--max-wait-ms     int     Future batcher — not yet active (default 20)
```

**Still placeholder:**
- Pre-processing and post-processing steps are stubs
- Sends batch size = 1 to Python always (real dynamic batcher not yet built)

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
- Batch processing is sequential (one prompt at a time) — acceptable until GPU batching is needed

---

### 4.6 Bounded Queue (`internal/queue/bounded_queue.go`)

**Language:** Go | **Status:** 🔨 In Progress (Phase 4)

- Backed by a buffered channel (inherently thread-safe, no mutex needed)
- `Enqueue`: non-blocking — returns `ResourceExhausted` error immediately if full
- `Dequeue`: blocks until item available or context cancelled (shutdown signal)
- `Depth()`: atomic read — safe to call from metrics code
- Worker starts N processor goroutines that each loop on `Dequeue`

---

### 4.7 Router and Gateway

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
./bin/frontend --port 8080 --workers localhost:50051

# Terminal 4 — Test client
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

### 6.4 Build Binaries

```bash
make proto    # regenerate gRPC stubs from .proto files
make build    # builds bin/worker, bin/client, bin/frontend
```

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

### 🔨 Phase 4: Production Hardening — IN PROGRESS

| Task | Status | Notes |
|------|--------|-------|
| Real bounded queue | 🔨 In Progress | `internal/queue/bounded_queue.go` written |
| Worker updated to use queue | 🔨 In Progress | processor goroutine pool pattern |
| Real dynamic batcher | 📋 Next | after queue is live |
| Graceful shutdown | 📋 Next | SIGTERM → drain queue → exit |
| Prometheus metrics | 📋 Planned | queue depth, compute latency, tokens/s |
| Structured logging (JSON) | 📋 Planned | zerolog or slog |

### 📋 Phase 5: Routing Layer
Router service (`cmd/router`) — model-aware worker selection, health checking, circuit breaker. Proto already defined.

### 📋 Phase 6: API Gateway
`cmd/gateway` — auth (API keys), rate limiting (token bucket), request validation, TLS termination.

### 📋 Phase 7: Observability
Prometheus metrics, Grafana dashboards, distributed tracing (OpenTelemetry), structured logging (Loki).

### 📋 Phase 8: Kubernetes & Cloud
K8s manifests, Helm chart, HPA on queue depth, GPU node pools.

---

## 8. Roadmap

### Now (Phase 4)
```
1. Compile and test bounded queue in worker
2. Verify backpressure: send 200 requests → first 100 queue, rest get ResourceExhausted
3. Build real dynamic batcher (internal/batch/)
4. Add graceful shutdown (SIGTERM handling)
```

### Near-term (1-2 months)
```
1. Router service — model-aware selection, health checks, circuit breaker
2. Prometheus metrics — queue depth, p99 latency, tokens/s
3. Streaming responses (SSE) for LLM output
4. Kubernetes deployment
```

### Longer-term
```
1. API Gateway with auth and rate limiting
2. GPU migration (vLLM replacing llama-cpp-python)
3. Multi-modal support (image generation, audio)
4. Agentic workflow support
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

### 9.7 TCP Socket Healthcheck (not gRPC)
The Docker healthcheck uses a Python socket connection rather than a gRPC channel check. Reason: `grpc.channel_ready_future` is deprecated in grpcio 1.62.0 and caused false failures. A socket check is simpler, more reliable, and avoids shell quoting issues with `CMD-SHELL`.

---

## 10. Current Gaps and Next Steps

### 10.1 What Is Working Today
- `docker compose up` starts all 7 services correctly
- Startup ordering enforced: ml-services → workers → frontend
- Full request chain live: `client → frontend → worker → Python ML → real LLM output`
- Backpressure via bounded queue (code written, integration in progress)
- Per-result error propagation from Python to client

### 10.2 What Is Not Yet Built
- Dynamic batcher (workers send batch size = 1 always)
- Graceful shutdown (SIGTERM not handled)
- Router service (no model-aware selection)
- API Gateway (no auth, no rate limiting)
- Metrics and observability
- Kubernetes deployment

### 10.3 Immediate Next Action
```
1. Save bounded_queue.go to internal/queue/bounded_queue.go
2. Update cmd/worker/main.go with processor goroutine pattern
3. go build -o bin/worker ./cmd/worker/
4. docker compose up --build
5. Send concurrent requests to verify queue depth and backpressure
```

---

## Summary

As of 2026-05-15, the full distributed stack runs with one command (`docker compose up`) and serves real TinyLlama inference end-to-end.

**Milestone log:**
```
✅ Phase 0 — Go scaffold (client, frontend, workers, dummy inference, Docker)
✅ Phase 1 — Python ML service (TinyLlama, standalone verified)
✅ Phase 2 — Worker wired to Python (real inference, single process)
✅ Phase 3 — Full Docker stack (7 services, 1:1 mapping, healthchecks, compose)
🔨 Phase 4 — Production hardening (bounded queue in progress)
```

Next: compile and test the bounded queue, then build the dynamic batcher.