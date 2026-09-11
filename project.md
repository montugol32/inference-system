# Distributed ML Inference System
## Project Documentation

**Version:** 0.2.0  
**Status:** Active Development  
**Goal:** Production-grade multi-modal ML inference system  
**Inspiration:** vLLM, Ray Serve, Triton Inference Server, SGLang

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Component Details](#4-component-details)
5. [Proto Definitions](#5-proto-definitions)
6. [Build & Run](#6-build--run)
7. [Development Progress](#7-development-progress)
8. [Roadmap](#8-roadmap)
9. [Technical Decisions](#9-technical-decisions)
10. [Future Plans](#10-future-plans)

---

## 1. Project Overview

### 1.1 What We Are Building
A production-ready, horizontally-scalable ML inference system that serves multiple AI modalities:

| Modality | Models | Status |
|----------|--------|--------|
| **LLM** | TinyLlama, Phi-3, Llama-3, Mistral | 🔨 In Progress |
| **Image Generation** | Stable Diffusion, DALL-E style | 📋 Planned |
| **Audio** | Whisper (STT), TTS, MusicGen | 📋 Planned |
| **Video** | Video generation, processing | 📋 Planned |
| **World Models** | Physics simulation, environment | 📋 Planned |
| **Agentic Workflows** | Multi-step reasoning, tool use | 📋 Planned |
| **RL Environments** | Training & inference for RL | 📋 Planned |

### 1.2 Design Principles
1. **Production-first** - Not a demo, built to serve real traffic
2. **Modality-agnostic** - Core system supports any model type
3. **GPU efficiency** - Dynamic batching, KV-cache (when GPU available)
4. **Industry-standard** - Follows OpenAI/Anthropic/Google patterns
5. **Cloud-native** - Kubernetes-ready, auto-scaling capable
6. **Observability** - Metrics, logging, tracing from day 1

### 1.3 Comparison with Industry Leaders

| Feature | Our System | vLLM | Ray Serve | Triton |
|---------|-----------|------|-----------|--------|
| LLM Support | ✅ | ✅ | ✅ | ✅ |
| Multi-Modal | ✅ (planned) | ❌ | ✅ | ✅ |
| Dynamic Batching | ✅ | ✅ | ✅ | ✅ |
| Agentic Workflows | ✅ (planned) | ❌ | ✅ | ❌ |
| RL Support | ✅ (planned) | ❌ | ✅ | ❌ |
| Go Control Plane | ✅ | ❌ | ❌ | ✅ |
| Open Source | ✅ | ✅ | ✅ | ✅ |

---

## 2. Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         CLIENT                               │
│              (Go client / curl / Python SDK)                 │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP/gRPC
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                  API GATEWAY (Go)                            │
│                  cmd/gateway/main.go                         │
│                  Port: 8080                                  │
│                                                              │
│  ✅ API Key authentication                                   │
│  ✅ Rate limiting (token bucket per user)                   │
│  ✅ Request validation & sanitization                       │
│  ✅ Structured request logging                              │
│  ✅ Prometheus metrics                                       │
│  ✅ TLS termination (Phase 4)                               │
└────────────────────────┬────────────────────────────────────┘
                         │ gRPC (internal)
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                 ROUTER SERVICE (Go)                          │
│                 cmd/router/main.go                           │
│                 Port: 9090                                   │
│                                                              │
│  ✅ Model selection (which model serves this request?)      │
│  ✅ Worker selection (which worker is least loaded?)        │
│  ✅ Health checks (remove dead workers automatically)       │
│  ✅ Circuit breakers (stop calling failing workers)         │
│  ✅ Retries with exponential backoff                        │
│  ✅ A/B testing (route % traffic to new model)             │
│  ✅ Worker registry (track all available workers)           │
└────────────────────────┬────────────────────────────────────┘
                         │ gRPC (internal)
           ┌─────────────┼─────────────┐
           ▼             ▼             ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Worker Pod 1│ │  Worker Pod 2│ │  Worker Pod 3│
│              │ │              │ │              │
│  ┌────────┐  │ │  ┌────────┐  │ │  ┌────────┐  │
│  │Go      │  │ │  │Go      │  │ │  │Go      │  │
│  │Worker  │  │ │  │Worker  │  │ │  │Worker  │  │
│  │:50051  │  │ │  │:50051  │  │ │  │:50051  │  │
│  │        │  │ │  │        │  │ │  │        │  │
│  │Queue   │  │ │  │Queue   │  │ │  │Queue   │  │
│  │Batcher │  │ │  │Batcher │  │ │  │Batcher │  │
│  │Metrics │  │ │  │Metrics │  │ │  │Metrics │  │
│  └───┬────┘  │ │  └───┬────┘  │ │  └───┬────┘  │
│      │ gRPC  │ │      │ gRPC  │ │      │ gRPC  │
│      ▼       │ │      ▼       │ │      ▼       │
│  ┌────────┐  │ │  ┌────────┐  │ │  ┌────────┐  │
│  │Python  │  │ │  │Python  │  │ │  │Python  │  │
│  │ML Svc  │  │ │  │ML Svc  │  │ │  │ML Svc  │  │
│  │:50060  │  │ │  │:50060  │  │ │  │:50060  │  │
│  │        │  │ │  │        │  │ │  │        │  │
│  │llama   │  │ │  │llama   │  │ │  │llama   │  │
│  │.cpp    │  │ │  │.cpp    │  │ │  │.cpp    │  │
│  └────────┘  │ │  └────────┘  │ │  └────────┘  │
└──────────────┘ └──────────────┘ └──────────────┘
```

### 2.2 Layer Responsibilities

| Layer | Component | Language | Responsibility |
|-------|-----------|----------|----------------|
| 1 | API Gateway | Go | Auth, rate limiting, validation |
| 2 | Router | Go | Model/worker selection, health checks |
| 3 | Go Worker | Go | Queue, batching, metrics |
| 4 | Python ML | Python | ONLY model inference (llama.cpp) |

### 2.3 Control Plane vs Data Plane

**Control Plane (Stateless - Go):**
- API Gateway
- Router Service
- Go Workers (queue/batch orchestration)

**Data Plane (Stateful - Python):**
- Python ML Service (model in RAM/VRAM)
- Model weights loaded on startup
- KV-cache (when GPU available)

### 2.4 Worker Pod Design (1:1 Mapping)

Each worker pod contains exactly:
- **1 Go Worker** - Handles queue, batching, metrics
- **1 Python ML Service** - Handles ONLY inference

```
Why 1:1?
✅ Simple architecture
✅ Isolated failures
✅ Easy horizontal scaling
✅ GPU-ready (each pod gets dedicated GPU)
✅ Industry standard (vLLM, OpenAI pattern)
✅ Predictable performance
```

### 2.5 Request Lifecycle

```
1. Client Request
   └─ "Generate text about AI"

2. API Gateway
   ├─ Validate API key
   ├─ Check rate limit
   ├─ Validate request
   └─ Forward to Router

3. Router
   ├─ Select model (tinyllama)
   ├─ Find workers serving tinyllama
   ├─ Select least-loaded worker
   └─ Forward to Worker-1:50051

4. Go Worker-1
   ├─ Enqueue request
   ├─ Batcher waits (max 20ms or 8 requests)
   ├─ Batch ready (4 requests)
   └─ Forward to Python ML Service

5. Python ML Service
   ├─ Receive batch of 4 prompts
   ├─ Run llama.cpp inference
   └─ Return 4 responses

6. Go Worker-1
   ├─ De-batch responses
   ├─ Record metrics
   └─ Return to Router

7. Router → Gateway → Client
```

---

## 3. Directory Structure

```
inference-system/
│
├── cmd/                          # Binary entry points
│   ├── gateway/                  # 🔨 API Gateway (NEW)
│   │   ├── main.go
│   │   └── Dockerfile
│   │
│   ├── router/                   # 🔨 Router Service (NEW)
│   │   ├── main.go
│   │   └── Dockerfile
│   │
│   ├── worker/                   # ✅ Go Worker (EXISTS - modify)
│   │   ├── main.go
│   │   └── Dockerfile
│   │
│   └── client/                   # ✅ Test Client (EXISTS)
│       ├── main.go
│       └── Dockerfile
│
├── internal/                     # Private application code
│   ├── gateway/                  # 🔨 Gateway internals (NEW)
│   │   ├── auth.go               # API key validation
│   │   ├── ratelimit.go          # Token bucket rate limiter
│   │   └── middleware.go         # Request pipeline
│   │
│   ├── router/                   # 🔨 Router internals (EXPAND)
│   │   ├── router.go             # Core routing logic
│   │   ├── balancer.go           # Load balancing strategies
│   │   ├── health.go             # Health check manager
│   │   ├── circuit.go            # Circuit breaker
│   │   └── registry.go           # Worker/model registry
│   │
│   ├── queue/                    # ✅ Queue (EXISTS)
│   │   └── bounded_queue.go      # Thread-safe bounded queue
│   │
│   └── batch/                    # ✅ Batcher (EXISTS)
│       └── dynamic_batcher.go    # Dynamic batching logic
│
├── proto/                        # gRPC definitions
│   ├── inference/                # ✅ Client-facing API (EXISTS)
│   │   ├── inference.proto
│   │   ├── inference.pb.go       # Generated
│   │   └── inference_grpc.pb.go  # Generated
│   │
│   ├── router/                   # 🔨 Gateway→Router (NEW)
│   │   └── router.proto
│   │
│   └── ml_service/               # 🔨 Worker→Python (NEW)
│       └── ml_service.proto
│
├── ml/                           # Python ML service
│   ├── ml_service.py             # 🔨 gRPC server (NEW)
│   ├── Dockerfile                # 🔨 Python container (NEW)
│   ├── requirements.txt          # 🔨 Dependencies (NEW)
│   │
│   ├── llm/                      # LLM inference code
│   │   ├── __init__.py
│   │   └── inference_engine.py   # 🔨 llama.cpp wrapper (NEW)
│   │
│   └── models/                   # Model files (gitignored)
│       └── .gitkeep
│
├── deployments/                  # Deployment configurations
│   ├── docker-compose.yml        # ✅ EXISTS (update)
│   └── kubernetes/               # 📋 Phase 4 (Planned)
│       ├── base/
│       └── overlays/
│
├── scripts/                      # Utility scripts
│   ├── download_model.sh         # 🔨 Download LLM model
│   └── test_system.sh            # 🔨 End-to-end tests
│
├── docs/                         # Documentation
│   ├── ARCHITECTURE.md           # System design details
│   ├── API.md                    # API reference
│   └── DEPLOYMENT.md             # Deployment guide
│
├── PROJECT.md                    # This file
├── go.mod                        # Go module definition
├── go.sum                        # Go dependencies
├── Makefile                      # Build automation
├── .gitignore
└── .dockerignore
```

---

## 4. Component Details

### 4.1 API Gateway (cmd/gateway)

**Port:** 8080  
**Language:** Go  
**Status:** 🔨 Next to build

**Responsibilities:**
```
✅ API Key validation
   - Check key exists in registry
   - Check key is not expired/revoked
   - Attach user context to request

✅ Rate Limiting
   - Token bucket per API key
   - Configurable: requests/minute, tokens/day
   - Return 429 Too Many Requests

✅ Request Validation
   - Required fields present
   - Input length limits
   - Model name valid

✅ Structured Logging
   - JSON format
   - request_id, user_id, model, latency

✅ Metrics
   - requests_total (by model, status)
   - request_latency_seconds (histogram)
   - rate_limit_hits_total
```

**Configuration:**
```yaml
gateway:
  port: 8080
  router_addr: "router:9090"
  rate_limit:
    requests_per_minute: 60
    tokens_per_day: 100000
  auth:
    api_keys:
      - "sk-dev-123"    # Development key
      - "sk-prod-456"   # Production key
```

---

### 4.2 Router Service (cmd/router)

**Port:** 9090  
**Language:** Go  
**Status:** 🔨 Next to build

**Responsibilities:**
```
✅ Model Registry
   - Track which workers serve which models
   - Register/deregister workers dynamically
   - Store worker metadata (capacity, load)

✅ Load Balancing Strategies
   - Round Robin (simple, default)
   - Least Loaded (prefer workers with empty queues)
   - Power-of-Two (pick best of 2 random workers)

✅ Health Checks
   - Periodic gRPC health check to each worker
   - Remove unhealthy workers from pool
   - Re-add recovered workers

✅ Circuit Breaker
   - Track failure rate per worker
   - Open circuit after N failures
   - Half-open: probe with single request
   - Close circuit when healthy

✅ Retries
   - Retry on transient failures
   - Exponential backoff
   - Max 3 retries
   - Don't retry on permanent errors

✅ A/B Testing
   - Route X% traffic to model version A
   - Route (100-X)% to model version B
   - Track metrics per version
```

**Configuration:**
```yaml
router:
  port: 9090
  load_balancing: "least_loaded"
  health_check_interval: "10s"
  circuit_breaker:
    failure_threshold: 5
    recovery_timeout: "30s"
  retry:
    max_attempts: 3
    backoff: "exponential"
  workers:
    - id: "worker-1"
      addr: "worker-1:50051"
      models: ["tinyllama", "phi-3"]
    - id: "worker-2"
      addr: "worker-2:50051"
      models: ["tinyllama"]
    - id: "worker-3"
      addr: "worker-3:50051"
      models: ["tinyllama"]
```

---

### 4.3 Go Worker (cmd/worker)

**Port:** 50051  
**Language:** Go  
**Status:** ✅ Exists (needs update)

**Responsibilities:**
```
✅ gRPC Server
   - Accept requests from Router
   - Handle concurrent connections

✅ Request Queue (bounded)
   - Thread-safe enqueue/dequeue
   - Backpressure (reject if full)
   - Queue depth metrics

✅ Dynamic Batcher
   - Collect requests up to max_wait_time
   - Or until max_batch_size reached
   - Send batch to Python ML Service

✅ Python ML Client
   - Maintain gRPC connection to Python service
   - Health check Python service on startup
   - Forward batches for inference

✅ Metrics
   - queue_depth (gauge)
   - batch_size (histogram)
   - inference_latency (histogram)
   - requests_total (counter)
```

**Configuration:**
```yaml
worker:
  port: 50051
  worker_id: "worker-1"
  python_ml_addr: "localhost:50060"
  queue:
    capacity: 100
    enqueue_timeout_ms: 100
  batching:
    max_batch_size: 8
    max_wait_time_ms: 20
```

---

### 4.4 Python ML Service (ml/ml_service.py)

**Port:** 50060  
**Language:** Python  
**Status:** 🔨 Next to build

**Responsibilities:**
```
✅ Model Loading
   - Load GGUF model on startup
   - Validate model file exists
   - Report model info in health check

✅ Batch Inference
   - Accept batch of prompts from Go Worker
   - Run llama.cpp inference for each
   - Return batch of results

✅ Health Check
   - Report: healthy/unhealthy
   - Report: model loaded status
   - Report: model name

✅ Configuration
   - Model path (from args/env)
   - CPU threads
   - Context length
   - Temperature, top_p
```

**Configuration:**
```yaml
ml_service:
  port: 50060
  model_path: "/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
  backend: "llama_cpp"
  inference:
    max_tokens: 512
    temperature: 0.7
    top_p: 0.9
    context_length: 2048
  cpu:
    n_threads: 4
    n_gpu_layers: 0  # 0 = CPU only, >0 = GPU offloading
```

---

## 5. Proto Definitions

### 5.1 inference.proto (Client API) ✅ EXISTS
```
Client → Gateway → Router → Worker
```
```protobuf
service InferenceService {
  rpc Predict(PredictRequest) returns (PredictResponse);
  rpc PredictBatch(PredictBatchRequest) returns (PredictBatchResponse);
}
```

### 5.2 router.proto (Gateway → Router) 🔨 NEW
```protobuf
service RouterService {
  rpc Route(RouteRequest) returns (RouteResponse);
  rpc GetWorkers(Empty) returns (WorkerList);
  rpc RegisterWorker(WorkerInfo) returns (RegisterResponse);
}
```

### 5.3 ml_service.proto (Worker → Python) 🔨 NEW
```protobuf
service MLService {
  rpc InferBatch(InferBatchRequest) returns (InferBatchResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
}
```

---

## 6. Build & Run

### 6.1 Prerequisites

```bash
# Go 1.21+
go version

# Python 3.11+
python3 --version

# protoc compiler
protoc --version

# Docker & Docker Compose
docker --version
docker compose version
```

### 6.2 Install Dependencies

```bash
# Go dependencies
go mod tidy

# Install protoc plugins
go install google.golang.org/protobuf/cmd/protoc-gen-go@latest
go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@latest
export PATH=$PATH:~/go/bin

# Python dependencies
cd ml
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 6.3 Download Model

```bash
# Download TinyLlama (700MB, fast on CPU)
mkdir -p ml/models
cd ml/models
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

### 6.4 Generate Proto Files

```bash
# Generate all proto files
make proto
```

### 6.5 Build All Binaries

```bash
make build
```

### 6.6 Run (Docker Compose)

```bash
# Start entire system
docker compose up --build

# Send test request
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

### 6.7 Run (Local Development)

```bash
# Terminal 1: Python ML Service
cd ml
source venv/bin/activate
python ml_service.py --port 50060 --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# Terminal 2: Go Worker
./bin/worker --port 50051 --id worker-1 --python-ml-addr localhost:50060

# Terminal 3: Router
./bin/router --port 9090 --workers worker-1:50051

# Terminal 4: API Gateway
./bin/gateway --port 8080 --router-addr localhost:9090

# Terminal 5: Test Client
./bin/client --addr localhost:8080 --text "Hello!"
```

### 6.8 Makefile Targets

```bash
make proto          # Generate gRPC code
make build          # Build all binaries
make test           # Run tests
make docker-build   # Build Docker images
make docker-up      # Start all services
make docker-down    # Stop all services
make docker-logs    # View logs
make clean          # Clean build artifacts
```

---

## 7. Development Progress

### ✅ Phase 0: Foundation (COMPLETE)

| Task | Status | Notes |
|------|--------|-------|
| Project structure (monorepo) | ✅ Done | Go module initialized |
| gRPC proto definition | ✅ Done | inference.proto |
| Go Worker (dummy model) | ✅ Done | Reverses input text |
| Test Client | ✅ Done | Sends gRPC requests |
| Docker containerization | ✅ Done | Multi-stage builds |
| Docker Compose (3 workers) | ✅ Done | Port 50051-50053 |
| Frontend with round-robin | ✅ Done | Routes to 3 workers |
| Git repository | ✅ Done | Tagged v0.1.0-phase0 |
| Makefile automation | ✅ Done | proto, build, run targets |

**Key Learnings:**
- gRPC service implementation in Go
- Docker networking (internal vs external ports)
- Round-robin load balancing
- 1:1 worker:Python ML mapping decision

---

### 🔨 Phase 1: Core Production Features (IN PROGRESS)

| Task | Status | Notes |
|------|--------|-------|
| Dynamic batching | 🔨 In Progress | DynamicBatcher in internal/batch |
| Bounded request queue | 🔨 In Progress | BoundedQueue in internal/queue |
| Health checks | 📋 Next | gRPC health protocol |
| Graceful shutdown | 📋 Next | SIGTERM handling |
| Structured logging | 📋 Next | JSON format, zerolog |
| Prometheus metrics | 📋 Next | /metrics endpoint |
| Configuration management | 📋 Next | env vars, config files |

---

### 📋 Phase 2: LLM Support (PLANNED - Starting Now)

| Task | Status | Notes |
|------|--------|-------|
| Python ML Service (gRPC server) | 📋 Next | ml/ml_service.py |
| llama.cpp integration | 📋 Next | llama-cpp-python |
| TinyLlama model download | 📋 Next | GGUF format, 700MB |
| ml_service.proto definition | 📋 Next | Worker → Python API |
| Go Worker update (call Python) | 📋 Next | Remove dummy model |
| Router Service | 📋 Next | Model/worker selection |
| API Gateway | 📋 Next | Auth, rate limiting |
| Full system integration test | 📋 Next | Client → Gateway → Router → Worker → Python |
| Docker Compose (full system) | 📋 Next | All 6 services |

---

### 📋 Phase 3: Production Hardening (PLANNED)

| Task | Status | Notes |
|------|--------|-------|
| Circuit breakers | 📋 Planned | Stop calling failing workers |
| Retry logic (exponential backoff) | 📋 Planned | Transient failure handling |
| Request timeout enforcement | 📋 Planned | Per-request deadlines |
| A/B testing | 📋 Planned | Route % traffic to model versions |
| Model hot-swapping | 📋 Planned | Zero-downtime model updates |
| Streaming responses | 📋 Planned | SSE/WebSocket for LLM |
| Prefix caching | 📋 Planned | Reuse common prompt prefixes |

---

### 📋 Phase 4: Kubernetes & Cloud (PLANNED)

| Task | Status | Notes |
|------|--------|-------|
| Kubernetes manifests | 📋 Planned | Deployments, Services |
| Helm chart | 📋 Planned | Configurable deployment |
| Horizontal Pod Autoscaler | 📋 Planned | Scale on queue depth |
| GPU node pools | 📋 Planned | nvidia.com/gpu scheduling |
| Multi-region deployment | 📋 Planned | GeoDNS, regional clusters |
| CI/CD pipeline | 📋 Planned | GitHub Actions |

---

### 📋 Phase 5: Multi-Modal Support (PLANNED)

| Task | Status | Notes |
|------|--------|-------|
| Image generation (Diffusers) | 📋 Planned | Stable Diffusion |
| Audio (Whisper STT) | 📋 Planned | Speech-to-text |
| Audio (TTS) | 📋 Planned | Text-to-speech |
| Video processing | 📋 Planned | Frame extraction, captioning |
| World models | 📋 Planned | Physics simulation |
| Agentic workflows | 📋 Planned | Tool use, planning |
| RL environments | 📋 Planned | Gym, Isaac |

---

### 📋 Phase 6: Observability Stack (PLANNED)

| Task | Status | Notes |
|------|--------|-------|
| Prometheus metrics | 📋 Planned | All components |
| Grafana dashboards | 📋 Planned | Latency, throughput, errors |
| Distributed tracing (OpenTelemetry) | 📋 Planned | Jaeger backend |
| Alerting rules | 📋 Planned | Alertmanager |
| Log aggregation | 📋 Planned | Loki or ELK |
| Cost tracking | 📋 Planned | Per-request cost metrics |

---

## 8. Roadmap

### Short-term (Next 2 weeks)
```
Week 1:
├─ Python ML Service with llama.cpp
├─ ml_service.proto definition
├─ Go Worker updated to call Python
└─ Basic end-to-end test (no Gateway/Router yet)

Week 2:
├─ Router Service (model selection, load balancing)
├─ API Gateway (auth, rate limiting)
├─ Full Docker Compose (all 6+ services)
└─ End-to-end integration test
```

### Medium-term (1-2 months)
```
Month 1:
├─ Production hardening (circuit breakers, retries)
├─ Streaming responses
├─ Prometheus + Grafana
└─ Kubernetes deployment

Month 2:
├─ Image generation support
├─ Audio (Whisper) support
├─ CI/CD pipeline
└─ Performance benchmarks
```

### Long-term (3-6 months)
```
├─ Full multi-modal support
├─ Agentic workflows
├─ RL environments
├─ Multi-region deployment
└─ Production release v1.0.0
```

---

## 9. Technical Decisions

### 9.1 Go for Control Plane
**Decision:** Use Go for Gateway, Router, Worker orchestration  
**Reason:**
- High concurrency (goroutines)
- Low latency (<1ms overhead)
- Low memory (~100MB per service)
- Strong gRPC support
- Single binary deployment

### 9.2 Python for ML Inference
**Decision:** Use Python for ONLY model inference  
**Reason:**
- ML ecosystem (PyTorch, llama-cpp-python, Transformers)
- All models available in Python first
- Easy model switching
- Future GPU support (vLLM, TensorRT are Python-based)

### 9.3 1:1 Worker:Python Mapping
**Decision:** Each Go Worker has exactly one Python ML Service  
**Reason:**
- Simple architecture
- Isolated failures
- Easy horizontal scaling
- GPU-ready (each pod gets dedicated GPU)
- Industry standard pattern

### 9.4 gRPC for Internal Communication
**Decision:** Use gRPC between all internal services  
**Reason:**
- Strongly typed (protobuf)
- High performance (HTTP/2)
- Bidirectional streaming
- Built-in service discovery
- Language agnostic

### 9.5 llama.cpp for CPU Inference
**Decision:** Use llama.cpp (via llama-cpp-python) for CPU inference  
**Reason:**
- Optimized for CPU (SIMD, quantization)
- Supports GGUF format (most models available)
- Easy GPU migration (change n_gpu_layers)
- Fast startup
- Low memory footprint (quantized models)

### 9.6 Dynamic Batching Strategy
**Decision:** Dynamic batching with configurable time/size windows  
**Reason:**
- Better GPU utilization
- Configurable trade-off (throughput vs latency)
- Can tune per model type

---

## 10. Future Plans

### 10.1 GPU Migration Path
When moving to GPU inference:
```
Current:                     Future:
Python ML Service            Python ML Service
└─ llama.cpp (CPU)    →     └─ vLLM (GPU)
   n_gpu_layers=0               GPU: A100/H100
   model: GGUF               model: HuggingFace format
   batch: sequential          batch: continuous batching
                               KV-cache: PagedAttention
```

Changes needed:
1. Replace llama-cpp-python with vLLM
2. Update ml_service.py (same gRPC interface)
3. No changes to Go code needed!

### 10.2 Performance Targets

| Metric | Current (CPU) | Target (GPU) |
|--------|--------------|--------------|
| Throughput | ~5 tokens/s | >5000 tokens/s |
| Latency (p50) | ~1-2s | <100ms |
| Latency (p99) | ~5s | <500ms |
| GPU Utilization | N/A | >85% |
| Concurrent users | ~5 | >1000 |

### 10.3 Cloud Deployment Targets
- **AWS:** EKS + A100 instances
- **GCP:** GKE + A100 instances
- **Azure:** AKS + A100 instances
- **Local:** NVIDIA GPU workstation

### 10.4 License
**Apache 2.0** - Allows commercial use, same as vLLM, Ray, Kubernetes

---

## Appendix: Key Concepts

### Dynamic Batching
```
Collect multiple requests for max_wait_time (20ms)
Or until max_batch_size (8) reached
Process together → better GPU utilization
```

### Circuit Breaker Pattern
```
CLOSED → (failure threshold exceeded) → OPEN
OPEN → (recovery timeout) → HALF-OPEN
HALF-OPEN → (success) → CLOSED
HALF-OPEN → (failure) → OPEN
```

### Token Bucket Rate Limiting
```
Bucket capacity: 60 tokens
Refill rate: 1 token/second
Request costs: 1 token
If bucket empty: reject with 429
```

### KV-Cache (for GPU - Future)
```
Store attention K,V matrices for processed tokens
Reuse when same prefix appears again
Reduces compute for common prefixes
PagedAttention: non-contiguous memory blocks
```

---

*Last updated: February 2026*  
*Next milestone: Phase 2 - Python ML Service with llama.cpp*