# Distributed ML Inference System

A horizontally scalable LLM inference service. **Go** services handle the edge and the
orchestration (API keys, rate limits, TLS, load balancing, queueing, backpressure,
metrics, tracing); **Python** services run the model. It serves real TinyLlama inference
end to end on a local Kubernetes (kind) cluster or under Docker Compose, and has a vLLM
backend measured at 2865 tok/s per T4 GPU.

```text
                 Kubernetes (kind)                                   inside one Pod, ×N
               ┌──────────────────────────────────────────────────────────────────────────┐
 client ─HTTPS─┼─► Gateway :8443 ──gRPC──► Frontend :8080 ──gRPC──► Worker :50051 ──gRPC──► ML service :50060
 (curl)  JSON  │   API keys, per-key       DNS polling,             bounded queue,         llama-cpp-python
 host :18080   │   rate limit + token      round_robin,             processor pool,        (or vLLM),
               │   quota, validation,      shed-retry,              circuit breaker        TinyLlama
               │   TLS, request ids        one deadline                                          │
               └──────────────────────────────────────────────────────────────────────────┘
   Prometheus scrapes every Go service · traces start at the gateway → Jaeger · Grafana dashboard
```

Each worker is paired 1:1 with one ML service in the same Pod; pairs share no state, so
scaling out means adding pods (an HPA does it on queue depth). The gateway is the only
public entry point; everything behind it is cluster-internal.

---

## Quick start (Kubernetes, the full system)

**Prerequisites:** Docker, [kind](https://kind.sigs.k8s.io/), `kubectl`, Go 1.24+,
`openssl`, `python3`. On WSL2 you also need cgroup v2 and a higher inotify limit; see §6.5
of [project_2.md](project_2.md).

```bash
# 1. The model (~700 MB, not in git)
mkdir -p ml/models
wget -P ml/models https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# 2. The cluster: 1 control plane + 2 workers, with this checkout's ml/models mounted
scripts/kind-up.sh

# 3. Images: kind nodes cannot see host images, so build with a version tag and load
docker build -t inference-worker:v0.8.0   -f cmd/worker/Dockerfile .
docker build -t inference-frontend:v0.8.0 -f cmd/frontend/Dockerfile .
docker build -t inference-gateway:v0.8.4  -f cmd/gateway/Dockerfile .
docker build -t inference-ml:v0.7.1       -f ml/Dockerfile .      # slow the first time
for img in inference-worker:v0.8.0 inference-frontend:v0.8.0 inference-gateway:v0.8.4 inference-ml:v0.7.1; do
  kind load docker-image $img --name inference --nodes inference-worker,inference-worker2
done

# 4. The gateway's credentials (written to secrets/, which is gitignored)
scripts/make-dev-certs.sh                    # dev CA + server certificate → Secret gateway-tls
scripts/api-keys.sh add dev-1 > secrets/dev-1.key   # the key is printed once; only its hash is stored

# 5. Deploy (optional first: kubectl apply -f k8s/observability/jaeger.yaml for traces)
kubectl apply -k k8s/overlays/local
kubectl rollout status deploy/inference-pair deploy/frontend deploy/gateway

# 6. Call it
curl -s --cacert secrets/tls/ca.crt https://localhost:18080/v1/completions \
  -H "Authorization: Bearer $(cat secrets/dev-1.key)" \
  -d '{"model":"tinyllama","prompt":"The capital of France is","max_tokens":8}'
```

A fresh deploy is ready in ~1–2 minutes (each pod loads the model and runs a warm-up
inference first). Then run the end-to-end checks: `make integration-test` (~5 minutes).

### Docker Compose (no gateway)

Compose runs the internal stack only (3 worker + ML pairs and the frontend), reached over
gRPC with the bundled client. It has no gateway, so no HTTPS, API keys or limits.

```bash
docker compose up --build             # first build compiles llama.cpp: slow
make build
./bin/client --addr localhost:8080 --text "What is machine learning?"
```

Each worker runs a warm-up inference before it accepts requests (~30 s on a laptop;
`docker compose logs worker-1 | grep "warmup done"`); until then the client gets
`Unavailable`. Expect roughly 5–8 s per response after that: real CPU inference.

---

## The API

`POST /v1/completions` on the gateway (HTTPS only):

```text
Authorization: Bearer isk_…
{"model": "tinyllama", "prompt": "…", "max_tokens": 64, "timeout_ms": 60000}

200 {"id": "…", "model": "tinyllama", "text": "…", "usage": {"completion_tokens": 64},
     "latency_ms": 1234, "worker_id": "inference-pair-…"}
```

- **Fields:** `model` must be `tinyllama`; `prompt` 1–8000 characters; `max_tokens`
  1–128 (default 128); `timeout_ms` 1000–90000 (default 60000). Unknown fields, bodies
  over 64 KiB and trailing data are rejected.
- **Every response** carries `X-Request-Id`; errors are
  `{"error": {"type", "message", "request_id"}}`.

| Status | `type` | When |
|---|---|---|
| 400 / 413 | `invalid_request` | bad input (never reaches a worker) |
| 401 | `unauthorized` | missing, wrong or revoked key (`WWW-Authenticate: Bearer`) |
| 429 | `rate_limited` / `quota_exceeded` | this key's requests per minute / tokens per UTC day; `Retry-After` |
| 503 | `overloaded` | every worker shed the request; `Retry-After: 2` |
| 503 | `unavailable` | no worker reachable |
| 504 | `timeout` | `timeout_ms` passed |
| 500 | `internal` | anything else; details only in the logs, under the request id |

Rate headers: `X-RateLimit-Limit` / `-Remaining` / `-Reset` (requests) and
`X-RateLimit-Limit-Tokens` / `-Remaining-Tokens` (daily tokens).

**Managing keys:** `scripts/api-keys.sh add <id> [--rpm 60] [--burst 10]
[--tokens-per-day 100000]`, `limits <id> …`, `revoke <id>`, `list`. Changes reach the
running gateway without a restart, in about a minute (the kubelet's Secret sync).

---

## Services

| Service | Port | Language | Role |
|---------|------|----------|------|
| `gateway` | 8443 HTTPS (host 18080 on kind) | Go | Public edge: API keys, per-key limits, validation, TLS, error mapping, request ids |
| `frontend` | 8080 gRPC | Go | Worker discovery (DNS polling), `round_robin`, shed-retry, one deadline per request |
| `worker` | 50051 gRPC | Go | Bounded queue, backpressure, processor pool, ML circuit breaker |
| `ml-service` | 50060 gRPC | Python | Model execution: llama-cpp-python (GGUF) or vLLM |

Every Go service exposes Prometheus metrics on `--metrics-port` (9100 in the
container), never on its public port. Logs are JSON with `request_id` and `trace_id`.

**Observability on kind:** Prometheus and Grafana (dashboard "Inference system", with a
per-API-key gateway row) in namespace `monitoring`, Jaeger in `observability`; install
and port-forward commands are in §6.5 and §4.0b–c of [project_2.md](project_2.md).

---

## Build and test

```bash
make build              # bin/worker, bin/frontend, bin/gateway, bin/client (no protoc needed)
make test               # go test -race ./...
make integration-test   # end-to-end checks against the kind deployment
make proto              # only after editing a .proto: needs protoc and a .venv with grpcio-tools
```

The generated gRPC code is committed, so a clean clone builds without `protoc`.
`make proto` generates the Python stubs with `./.venv/bin/python -m grpc_tools.protoc`:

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

### Gateway (`cmd/gateway`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--port` | 8443 | HTTPS port of the public API |
| `--metrics-port` | 9100 | HTTP port serving `/metrics` |
| `--target` | dns:///localhost:8080 | gRPC target of the frontend |
| `--max-tokens-limit` | 512 (128 in the manifest) | Largest `max_tokens` accepted; must equal the workers' `--max-tokens` |
| `--api-keys-file` | /etc/gateway/keys/keys.json | Key ids, SHA-256 hashes and limits (Secret `gateway-api-keys`) |
| `--api-keys-reload-interval` | 10s | How often the key file and the certificate are re-read |
| `--tls-cert`, `--tls-key` | /etc/gateway/tls/tls.{crt,key} | Certificate (Secret `gateway-tls`) |
| `--drain-timeout` | 30s | Max time to finish in-flight requests on shutdown |

### Frontend (`cmd/frontend`)

| Flag | Default | Purpose |
|------|---------|---------|
| `--port` | 8080 | gRPC port |
| `--metrics-port` | 9100 | HTTP port serving `/metrics` |
| `--target` | dns:///localhost:50051 | gRPC target. `dnspoll:///inference-pair:50051` (Kubernetes) re-resolves every `--resolve-interval`; `dns:///` is grpc's resolver (Compose) |
| `--resolve-interval` | 10s | DNS re-resolution interval for `dnspoll:///` targets |
| `--lb-policy` | round_robin | `round_robin` or `least_request` (§9.24 of project_2.md) |
| `--lb-choice-count` | 10 | `least_request`: workers sampled per pick (2–10) |
| `--max-attempts` | 3 | Attempts per request when workers shed (`ResourceExhausted` / `Unavailable`) |
| `--request-timeout` | 90s | Overall client deadline, covering all retries |
| `--drain-timeout` | 30s | Max time to drain in-flight requests on shutdown |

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
| `--max-conn-age` | 30s (10m in the manifest) | Close client connections after this age so `dns:///` clients re-resolve and find new pods |
| `--breaker-failures` | 3 | Consecutive ML probe or request failures that open the circuit breaker (pod leaves rotation) |
| `--breaker-cooldown` | 10s | Min time the breaker stays open after request failures |
| `--ml-probe-interval` | 2s | How often the ML service's `Health` is probed |
| `--ml-probe-timeout` | 1s | Deadline for one probe |
| `--max-conn-age-grace` | 120s | Time in-flight requests get to finish on an expiring connection; keep above the frontend's `--request-timeout` |

There are no batching flags. The worker always sends `batch_size = 1` to its ML
service by design — batching belongs in the inference engine, not in the Go layer
(see §9.8 of `project_2.md`).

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

1. The client sends `POST /v1/completions` over HTTPS to the gateway.
2. The gateway checks, in order: the API key (401), the key's request rate (429), the
   input (400/413), and the key's daily token quota (429). Only then does it call the
   frontend over gRPC, with `timeout_ms` as the deadline. It answers with the D7 error
   mapping (`PHASE8_PLAN.md` §2) and charges the tokens actually generated.
3. The frontend holds connections to every ready worker pod (found by polling DNS);
   gRPC `round_robin` picks one. One overall deadline covers all retries.
4. The worker enqueues the request; if the queue is full it returns `ResourceExhausted`
   at once. The frontend retries shed (`ResourceExhausted`) and unreachable
   (`Unavailable`) attempts on other workers, up to `--max-attempts`.
5. A processor goroutine dequeues and calls `InferBatch` on the paired ML service.
6. The ML service generates, and returns the text, the token count and a per-result
   error field; a cancelled caller stops generation within a token.
7. The answer travels back with a latency breakdown; one trace covers the whole path.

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

## Running on Kubernetes (kind): details

Each worker and its ML service run as one two-container Pod; the ML service is a native
sidecar, and the worker runs a warm-up inference before its readiness probe passes. A new
pod shows `1/2` during warm-up and only receives traffic at `2/2`.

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
| `k8s/kind-cluster.yaml` | Template for `scripts/kind-up.sh`: 1 control plane + 2 workers, the model directory mounted into the workers, port 30080 → host 18080 |
| `k8s/base/gateway.yaml` | Gateway Deployment (1 replica: limits are in memory) with the key and TLS Secrets mounted as directories, HTTPS probes; ClusterIP Service |
| `k8s/base/frontend.yaml` | Frontend Deployment + ClusterIP Service |
| `k8s/base/deployment.yaml` | `inference-pair`: worker + ML sidecar Pod, spread across nodes, gRPC probes, one-at-a-time rollouts, Prometheus annotations. No `replicas` (the HPA owns it), no image tags or model volume (the overlay sets them) |
| `k8s/base/service-worker.yaml` | Headless Service, so DNS returns every pod IP |
| `k8s/base/hpa.yaml` | HPA: target 2 waiting requests per pod |
| `k8s/overlays/local/` | kind-specific: image tags, `hostPath` model volume, gateway NodePort 30080, HPA max 3, tracing endpoints |
| `k8s/monitoring/`, `k8s/observability/` | Helm values for Prometheus, prometheus-adapter and Grafana; the dashboard; Jaeger |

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
cmd/            Service entry points: gateway, frontend, worker, client
internal/       Shared Go packages: queue, metrics, logging (JSON), tracing (OpenTelemetry)
proto/          gRPC contracts: inference (gateway↔frontend↔worker), ml_service (worker↔Python),
                router (defined, not implemented)
ml/             Python ML service, llama.cpp and vLLM engines, GGUF models (gitignored)
k8s/            Kubernetes manifests: kind cluster, Kustomize base + overlay, monitoring, tracing
scripts/        kind-up.sh, api-keys.sh, make-dev-certs.sh, integration-test.sh
secrets/        Local API key hashes and dev certificates (gitignored, created by the scripts)
bin/            Built binaries (gitignored)
```

---

## Status

**Working:** an HTTPS/JSON API with API keys (stored as hashes, revocable without a
restart), per-key request rates and daily token quotas, validation at the edge and clear
errors; real LLM inference end to end; bounded queues with backpressure and shed-retry
across workers; Kubernetes deployment with ordered pod startup, warm-up-gated readiness,
discovery of new pods in ~10 s, autoscaling on queue depth and clean shutdown in ~5 s;
an ML circuit breaker; cancellation of abandoned generations; JSON logs, traces from the
gateway to the model, Prometheus metrics and a Grafana dashboard. A vLLM backend
(`--backend vllm`) serves 2865 tok/s per T4 through the full chain (verified on Colab;
the kind deployment runs llama.cpp). Measurements: [BENCHMARKS.md](BENCHMARKS.md).

**Deliberately not built:** a Go-side dynamic batcher; batching belongs in the engine
(§9.8 of [project_2.md](project_2.md)).

## Known limitations

- **Rate limits and token quotas live in the gateway's memory.** A gateway restart or
  rollout resets every key's counters, and N replicas would give each key N× its limits
  (the manifest runs 1). Shared limits would need a store such as Redis.
- **Key and certificate changes take ~1 minute** to reach the gateway (kubelet sync).
- **Development credentials only:** a self-signed CA from `make-dev-certs.sh`, keys in a
  local file. No certificate manager, no external secret store.
- **Unauthenticated requests are not rate-limited** (no per-IP limits; each costs one
  hash).
- **The token quota does not charge** requests that time out (504) or whose client
  disconnects (499), even though the model may already have generated for them.
- **Inside the cluster traffic is plaintext** (no mTLS); the metrics ports are plain HTTP.
- **Single model** (`tinyllama`); no streaming responses; no OpenAI API compatibility.
- **The kind setup is for one machine:** images are loaded with `kind load`, not pulled
  from a registry; containers run as root, on `alpine:latest` base images.
- **Model behaviour:** about a third of short completions come back empty (no chat
  template, temperature 0.7); the first request on a cold model can take 26–54 s.
- **A slow (not failing) pod** still gets its share of requests; the circuit breaker
  only removes failing ones.

The full list, with causes, is in §10 of [project_2.md](project_2.md).

## Deferred features

vLLM on Kubernetes with a GPU (`PHASE6_PLAN.md` M4–M5) · Kubernetes Gateway API in front
of the gateway (Phase 8.5, skipped) · shared multi-replica rate limits · streaming
responses · a router service for model-aware routing (§9.26) · latency-aware routing or
outlier ejection for slow pods · `grpc.health.v1` in the ML service · OAuth/JWT and user
accounts · mTLS between services.

---

## Documentation

| File | Contents |
|---|---|
| [project_2.md](project_2.md) | The current system in detail: components, decisions (§9), known issues (§10). The source of truth |
| [BENCHMARKS.md](BENCHMARKS.md) | Every measured number, with environment and method |
| [PHASE6_PLAN.md](PHASE6_PLAN.md), [PHASE7_PLAN.md](PHASE7_PLAN.md), [PHASE8_PLAN.md](PHASE8_PLAN.md) | Plans, predictions and results of the vLLM, observability/routing and gateway phases |
| [project.md](project.md) | The original target architecture (aspirational, not current) |
