# Distributed ML Inference System

A horizontally-scalable ML inference system: **Go** services handle orchestration (load balancing,
queueing, backpressure, metrics), **Python** services handle model execution. The full stack runs
under Docker Compose or on a local Kubernetes (kind) cluster and serves real TinyLlama inference
end-to-end.

```text
Client ──gRPC──► Frontend :8080 ──gRPC──► Worker ×N :50051 ──gRPC──► ML service ×N :50060
                 DNS + round_robin        bounded queue             llama-cpp-python
                 + shed-retry             + processor pool          TinyLlama GGUF
```

Each Go worker is permanently paired 1:1 with one Python ML service. Pairs share no state, so
scaling out means adding another pair.

---

## Quick start

**Prerequisites:** Go 1.24+, Python 3.11+, `protoc`, Docker with Compose.

```bash
# 1. Fetch the model (~700MB) — not in git
mkdir -p ml/models && cd ml/models
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
cd ../..

# 2. Start the stack (first build is slow — llama-cpp-python compiles C++)
docker compose up --build

# 3. Build the client and send a request
make build
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

Expect roughly 5–6s per response: that is real CPU inference, not a placeholder.

---

## Services

| Service | Port | Language | Role |
|---------|------|----------|------|
| `frontend` | 8080 (external) | Go | DNS discovery, gRPC round_robin, shed-retry, request deadline |
| `worker-1/2/3` | 50051 | Go | Bounded queue, backpressure, processor pool, metrics |
| `ml-service-1/2/3` | 50060 | Python | GGUF model execution via llama-cpp-python |

Every Go service also exposes Prometheus metrics on its `--metrics-port` (9100 in-container).
Compose maps them to the host at 9100 (frontend) and 9101–9103 (workers).

```bash
curl localhost:9100/metrics   # frontend
curl localhost:9101/metrics   # worker-1
```

Workers are also published directly on host ports 50051–50053, so you can bypass the frontend when
testing a single worker.

---

## Build

```bash
make proto    # regenerate Go + Python gRPC stubs
make build    # proto, then bin/worker, bin/client, bin/frontend
make test     # go test -v -race ./...
```

`make proto` generates the Python stubs with `./.venv/bin/python -m grpc_tools.protoc`, so a local
virtualenv with `grpcio-tools` must exist before `make build` will work:

```bash
python3 -m venv .venv
./.venv/bin/pip install grpcio-tools
```

---

## Running without Docker

```bash
# Terminal 1 — Python ML service
cd ml && python ml_service.py \
  --port 50060 --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --threads 4

# Terminal 2 — worker (exits if the ML service is not healthy)
./bin/worker --port 50051 --id worker-1 --python-ml-addr localhost:50060

# Terminal 3 — frontend
./bin/frontend --port 8080 --target dns:///localhost:50051

# Terminal 4 — client
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

---

## Configuration

### Worker (`cmd/worker`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--port` | 50051 | gRPC port |
| `--metrics-port` | 9100 | HTTP port serving `/metrics` |
| `--id` | worker-1 | Worker ID, used in logs and metric labels |
| `--python-ml-addr` | localhost:50060 | Paired ML service |
| `--queue-size` | 100 | Bounded queue capacity; excess requests are rejected |
| `--processors` | 1 | Goroutines calling the ML service — must match ML service concurrency |
| `--ml-timeout` | 60s | Deadline for a single `InferBatch` call |
| `--max-tokens` | 512 | Max tokens generated per request |
| `--drain-timeout` | 60s | Max time to drain in-flight requests on shutdown |
| `--max-conn-age` | 30s | Close client connections after this age so clients re-resolve DNS and find new pods |
| `--max-conn-age-grace` | 120s | Time in-flight requests get to finish on an expiring connection; keep above the frontend's `--request-timeout` |

There are no batching flags. The worker always sends `batch_size = 1` to its ML
service by design — batching belongs in the inference engine, not in the Go layer
(see §9.8 of `project_2.md`).

### Frontend (`cmd/frontend`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--port` | 8080 | gRPC port |
| `--metrics-port` | 9100 | HTTP port serving `/metrics` |
| `--target` | dns:///localhost:50051 | gRPC target; every address it resolves to is load-balanced with `round_robin` |
| `--max-attempts` | 3 | Attempts per request when workers shed (`ResourceExhausted` / `Unavailable`) |
| `--request-timeout` | 90s | Overall client deadline, covering all retries |
| `--drain-timeout` | 30s | Max time to drain in-flight requests on shutdown |

### Client (`cmd/client`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--addr` | localhost:50051 | Frontend or worker address |
| `--text` | Hello ML Inference! | Input prompt |
| `-n` | 1 | Total requests to send |
| `-c` | 1 | Requests in flight at once |
| `--timeout` | 70s | Per-request timeout |
| `-v` | false | Print each response body (load runs print a summary instead) |

### Compose environment variables

```bash
FRONTEND_PORT=8081 docker compose up          # host port for the frontend
WORKER_QUEUE_SIZE=200 docker compose up       # per-worker queue capacity
WORKER_PROCESSORS=2 docker compose up         # concurrent ML calls per worker
WORKER_MAX_TOKENS=256 docker compose up       # generation length (compose default: 128)
```

---

## How requests flow

1. Client sends `Predict(request_id, input_text)` to the frontend.
2. The frontend holds connections to every worker its `--target` resolves to; gRPC `round_robin`
   picks the next one. One overall deadline covers the whole request.
3. Worker enqueues the request; if the queue is full it returns `ResourceExhausted` immediately.
4. Frontend treats `ResourceExhausted` (queue full) and `Unavailable` (worker down) as retryable and
   tries again, up to `--max-attempts`; if every attempt sheds, the client gets `ResourceExhausted`.
5. A processor goroutine dequeues and calls `InferBatch` on the paired ML service.
6. Python runs llama.cpp inference and returns text, token count, time, and a per-result error field.
7. Worker propagates any per-result error as a gRPC error, otherwise returns the output with a
   latency breakdown (queue wait, compute, and the pre/post-process stubs).

### Startup ordering

ML services load the GGUF model (~3s) and pass a TCP socket healthcheck before workers start. Each
worker then calls the `Health` RPC on its paired ML service (5 retries × 2s) and checks both
`status == "healthy"` and `model_loaded == true`. A worker that never sees a healthy ML service
calls `log.Fatalf` rather than accepting traffic without a model.

### Shutdown

On SIGTERM a worker stops accepting new requests, drains the queue within `--drain-timeout`, then
exits. Compose sets `stop_grace_period` above that (90s for workers) so Docker does not SIGKILL
mid-drain.

---

## Running on Kubernetes (kind)

The same services run on a local 3-node [kind](https://kind.sigs.k8s.io/) cluster. Each worker and
its ML service run as one two-container Pod, and the frontend reaches the pods through a headless
Service.

```bash
kind create cluster --config k8s/kind-cluster.yaml

# kind nodes cannot see host images: build with a version tag, then load
docker build -t inference-worker:v0.8.0   -f cmd/worker/Dockerfile .
docker build -t inference-frontend:v0.8.0 -f cmd/frontend/Dockerfile .
docker build -t inference-gateway:v0.8.4  -f cmd/gateway/Dockerfile .
docker build -t inference-ml:v0.7.1       -f ml/Dockerfile .
for img in inference-worker:v0.8.0 inference-frontend:v0.8.0 inference-gateway:v0.8.4 inference-ml:v0.7.1; do
  kind load docker-image $img --name inference --nodes inference-worker,inference-worker2
done

scripts/make-dev-certs.sh                  # dev CA + certificate → Secret gateway-tls
KEY=$(scripts/api-keys.sh add dev-1)       # printed once; only its hash is stored
kubectl apply -k k8s/overlays/local    # Kustomize: base + kind-specific overlay
curl -s --cacert secrets/tls/ca.crt https://localhost:18080/v1/completions \
  -H "Authorization: Bearer $KEY" \
  -d '{"model":"tinyllama","prompt":"The capital of France is","max_tokens":8}'
```

The API gateway (Phase 8) is exposed on host port **18080** as HTTPS/JSON, with API keys,
per-key rate limits and daily token quotas (`scripts/api-keys.sh add <id> --rpm 60
--burst 10 --tokens-per-day 100000`; `revoke <id>` takes effect in about a minute,
without a restart). Keys and dev certificates live in `secrets/`, which is gitignored.
The frontend is internal only. On WSL2 you need cgroup v2 and a higher inotify
limit before the cluster will start; see §6.5 of [project_2.md](project_2.md).

Each pod starts in a fixed order: the ML service runs as a native sidecar and the worker waits for
its model to load, then the worker runs one warm-up inference before its readiness probe passes. A
new pod shows `1/2` during warm-up and only receives traffic once it reaches `2/2`.

### Autoscaling

The Deployment scales between 2 and 3 pods on `worker_queue_depth`: Prometheus scrapes the workers,
prometheus-adapter serves the metric through the Kubernetes API, and an HPA acts on it. The two
monitoring components are installed from pinned Helm charts with values files in `k8s/monitoring/`:

```bash
helm install prometheus ~/charts/prometheus-29.33.1.tgz -n monitoring --create-namespace \
  -f k8s/monitoring/prometheus-values.yaml
helm install prometheus-adapter ~/charts/prometheus-adapter-5.3.0.tgz -n monitoring \
  -f k8s/monitoring/prometheus-adapter-values.yaml
# the HPA itself was created by `kubectl apply -k` above
kubectl get hpa inference-pair -w
```

The charts are downloaded with curl and checked against Helm's repository index first, because
Helm's own download times out on this network; see §6.5 of [project_2.md](project_2.md) for the
full commands. A new pod takes roughly 2–2.5 minutes from queues building to serving traffic, so
autoscaling helps with sustained load, while short bursts are absorbed by the worker queues.

| Manifest | Contents |
|----------|----------|
| `k8s/kind-cluster.yaml` | 1 control-plane + 2 workers, model directory mounted into the workers, port 30080 → 18080 |
| `k8s/base/deployment.yaml` | `inference-pair`: worker + ML sidecar Pod, spread across nodes, gRPC readiness/liveness probes, one-at-a-time rollouts, Prometheus scrape annotations. No `replicas` field (the HPA owns it), no image tags or model volume (the overlay sets them) |
| `k8s/base/service-worker.yaml` | Headless Service, so DNS returns every pod IP |
| `k8s/base/frontend.yaml` | Frontend Deployment + ClusterIP Service |
| `k8s/base/hpa.yaml` | HPA: target 2 waiting requests per pod |
| `k8s/overlays/local/` | kind-specific: image tags, `hostPath` model volume, frontend NodePort 30080, HPA max 3 replicas |
| `k8s/monitoring/` | Helm values for Prometheus (server only, 15s scrape) and prometheus-adapter (one rule) |

---

## Testing backpressure

```bash
# 200 requests, 50 in flight, against a queue of 100
./bin/client --addr localhost:8080 -n 200 -c 50
```

The client prints per-request status codes plus p50/p95/max latency. Watch
`worker_requests_rejected_total` and `worker_queue_depth` on the worker metrics endpoints to see
shedding in action.

Key metrics: `worker_queue_depth`, `worker_queue_capacity`, `worker_requests_enqueued_total`,
`worker_requests_rejected_total`, `worker_queue_wait_seconds`, `worker_inference_duration_seconds`,
`worker_processors_busy`, `frontend_requests_total`, `frontend_retries_total`,
`frontend_request_duration_seconds`.

---

## Repository layout

```text
cmd/            Service entry points — client, frontend, worker
k8s/            Kubernetes manifests (kind cluster, Deployments, Services)
internal/       Private Go packages — queue (bounded queue), metrics (Prometheus)
proto/          gRPC contracts — inference (client↔frontend↔worker),
                ml_service (worker↔Python), router (defined, not implemented)
ml/             Python ML service, llama.cpp engine wrapper, GGUF models (gitignored)
bin/            Built binaries (gitignored)
```

---

## Status

**Working:** full Docker stack, real LLM inference end-to-end, bounded queue with backpressure,
frontend shed-retry across workers, Prometheus metrics on all Go services, graceful shutdown with
queue drain, local Kubernetes deployment with gRPC load balancing across pods, ordered pod startup,
warm-up-gated readiness probes, autoscaling on queue depth, clean shutdown of every container
(a pod is removed in ~5s), and cancellation of generations whose caller gave up. A vLLM backend
(`--backend vllm`) with continuous batching serves 2865 tok/s per T4 replica through the full chain;
it is verified on Google Colab, while the kind deployment still runs llama.cpp.

**Not yet built:** router service
(model-aware routing, circuit breakers), API gateway (auth, rate limiting, TLS), streaming
responses, multi-modal support
beyond LLM.

**Deliberately not built:** a Go-side dynamic batcher. Batching belongs in the engine: llama.cpp
runs one prompt at a time, and vLLM batches continuously on its own; see §9.8 of
[project_2.md](project_2.md).

See [project.md](project.md) for the target architecture and [project_2.md](project_2.md) for the
detailed current-state writeup.

---

## Make targets

```bash
make help           # list targets
make proto          # generate gRPC code
make build          # build all binaries
make test           # run tests with race detector
make fmt            # go fmt ./...
make deps           # go mod download && tidy
make docker-up      # compose up -d
make docker-down    # compose down
make docker-logs    # tail logs
make docker-clean   # down -v and remove images
```
