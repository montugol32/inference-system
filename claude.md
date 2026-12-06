# inference-system — Claude Code Context

This file is read automatically at session start. It exists so you don't have
to re-explain project state every time. Keep it updated at milestones.

## Source of truth

- **`project_2.md`** = actual current state of the repo. Trust this one.
- **`project.md`** = original aspirational/target architecture doc. Useful for
  long-term direction, but do NOT treat it as reflecting what's built today.
- **`ARCHITECTURE_PHASE4.md`** = archived stub. Its content was folded into
  `project_2.md` on 2026-09-19. Don't read it for current state; it only maps
  old sections to new ones. Safe to delete.
- If any two disagree, `project_2.md` wins.

## What this project is

A production-quality, containerized distributed ML inference system.
- **Go** handles orchestration: frontend, workers, (future) router.
- **Python** handles ML execution: llama-cpp-python running TinyLlama (GGUF).
- Core pattern: **1:1 permanent mapping** between each Go worker service and
  its Python ML service. This is implemented and working — don't propose
  N:1 or shared-pool alternatives without discussing first.

## Current state (last updated 2026-12-06)

- Full Docker stack, 7 containers, verified live request chain:
  `client → frontend:8080 → worker-N:50051 → ml-service-N:50060 → TinyLlama → real output`
- **Phase 4 is COMPLETE** (commit `55af12f`): bounded queue, backpressure
  (`ResourceExhausted` when full), frontend retry-on-shed across the pool,
  Prometheus metrics on every process, graceful drain on SIGTERM, queue unit
  tests with race coverage.
- **Phase 5 (Kubernetes) is COMPLETE.** A 3-node kind cluster named
  `inference` exists (context `kind-inference`). Running: `inference-pair`
  Deployment (worker v0.8.0 + ML v0.7.1 as a native sidecar, spread across
  nodes, gRPC readiness/liveness probes), headless Service `inference-pair`,
  frontend v0.8.0 (ClusterIP), gateway v0.8.4 behind NodePort 30080 → host
  18080 (HTTPS), HPA `inference-pair`
  (2–3 replicas on `worker_queue_depth`). Namespace `monitoring` holds Helm
  releases `prometheus`, `prometheus-adapter` and `grafana` (community chart
  14.7.0; dashboard from `k8s/monitoring/dashboards`). Namespace
  `observability` runs Jaeger 2.23 (`k8s/observability/jaeger.yaml`). Load balancing, warm-up
  gating, scale-up discovery, autoscaling, clean pod shutdown (~5s) and
  cancellable generation are all verified. Manifests are Kustomize:
  `k8s/base/` + `k8s/overlays/local/`; deploy with `kubectl apply -k
  k8s/overlays/local` (bump image tags in the overlay's `images:`).
- **Phase 6 (vLLM, M1–M3) is COMPLETE** (2026-11-29, Colab T4). `ml_service.py`
  is a `grpc.aio` server; `--backend vllm` runs `ml/llm/vllm_engine.py` on vLLM's
  `AsyncLLM`, with a warm-up over batch sizes before listening
  (`--vllm-warmup-sizes`). Chosen defaults: worker `--processors 64`, ML
  `--max-num-seqs 64` → 2865 tok/s per T4 replica through the full chain. vLLM
  is Colab-only so far; kind still runs llama.cpp. `ml/bench_ml.py` benchmarks
  the ML service directly.
- **Phase 7 (observability + routing) is COMPLETE** (2026-12-04). JSON logs with
  `request_id`/`trace_id` in all services (§4.0); OTel tracing into Jaeger
  (§4.0b); a Grafana dashboard provisioned from `k8s/monitoring/dashboards`
  (§4.0c); the frontend finds workers by polling DNS (`dnspoll:///`, §9.24)
  and keeps `round_robin` after measuring `least_request`; the worker has an ML
  circuit breaker read by the frontend's client-side health checks (§4.0d,
  §9.25). No separate router service (§9.26).
- **Phase 8 (API gateway) is COMPLETE** (2026-12-06; 8.5 skipped). `cmd/gateway`:
  HTTPS/JSON `POST /v1/completions`, API keys as SHA-256 hashes in the Secret
  `gateway-api-keys` (`scripts/api-keys.sh`), per-key request rate + daily token
  quota in memory, TLS from the Secret `gateway-tls` (`scripts/make-dev-certs.sh`),
  both reloaded without a restart. Local credentials live in `secrets/`
  (gitignored); the working key is `secrets/dev-1.key`. End-to-end checks:
  `make integration-test`. Results: `PHASE8_PLAN.md`; numbers: `BENCHMARKS.md`.
- `project_2.md` reflects actual (not planned) state. Progress tables in §7,
  kind run steps in §6.5, decisions §9, known issues and release limitations §10.
  `PHASE6_PLAN.md` holds the Phase 6 measurements and the deferred M4–M5 design.

## On the horizon (in order)

1. **Release preparation** (`RELEASE_CHECKLIST.md`): the user reviews the checklist
   before any GitHub release. No new features until then. Afterwards: the deferred
   Phase 6 M4–M5 (vLLM on Kubernetes, rented GPU VM), `grpc.health.v1` in the ML
   service, detecting a slow-but-working pod.
2. **Experiment hygiene on kind** (learned in Phase 7): pin the HPA *after*
   `kubectl apply -k` (apply resets it); start background processes via
   `kubectl exec` with output redirected (or exec never returns); signal a
   container's PID 1 from the kind node (`docker exec <node> kill -STOP <pid>`
   via `crictl inspect`), not from inside the container.
3. Generated `*.pb.go` are committed (a clean clone builds). After editing a
   `.proto`, run `make proto` and commit the result.
4. Update `project_2.md` again at each milestone

## Working agreements

- **Read actual code before suggesting changes.** Don't infer struct/field
  names or file structure — open the file and check.
- **Exact proto field names matter.** e.g. `mlResp.Results[0].Text`, not
  `mlResp.Outputs[0]`. Small mismatches fail silently.
- **Healthchecks (Docker):** use TCP socket checks, not
  `grpc.channel_ready_future` (deprecated in grpcio 1.62.0, false failures).
  Under Kubernetes, prefer native gRPC probes instead (k8s 1.24+, GA 1.27).
- **ML service healthcheck** must verify both `status=="healthy"` AND
  `model_loaded==true` before routing traffic to it.
- **Go bounded queues:** buffered channels are inherently thread-safe here —
  no mutex needed on top.
- **Frontend timeout** should stay generous — `--request-timeout` is now 90s,
  and it is ONE deadline shared across all retry attempts, not per-attempt.
  CPU-bound LLM inference needs the headroom; don't tighten without discussion.
- **No dynamic batcher, on purpose.** Don't propose one. `generate_batch()`
  loops prompts behind a single model lock, so Go-side batching adds latency
  and zero throughput. Batching comes back via vLLM. See `project_2.md` §9.8.
- **`--processors` must equal real ML concurrency:** 1 for llama.cpp,
  `--max-num-seqs` for vLLM (measured: P > S adds no throughput and hides the
  queue inside vLLM, where `worker_processors_busy` can't see it). Keep it a
  per-backend knob and never hardcode 1 in k8s manifests. See §9.9, §9.23.
- **gRPC + Kubernetes (implemented, §9.14–9.15):** the frontend takes one
  `--target` (`dns:///inference-pair:50051` in k8s, `dns:///workers:50051` in
  Compose via a shared network alias) and uses `round_robin`. `--workers` no
  longer exists. Don't remove `conn.Connect()` or `WithIdleTimeout(0)`: without
  them a fresh or idle frontend sends its whole first burst to one pod. Keep
  the shed-retry loop — `round_robin` knows nothing about `ResourceExhausted`.
- **Probes (§9.18):** readiness = the worker's `grpc.health.v1` service `""`,
  SERVING only after the warm-up inference; liveness = service `"liveness"`,
  SERVING as soon as the process runs. Never make liveness depend on warm-up
  or the ML service — a slow cold start would then cause an endless restart
  loop. The probe's `service:` string must match the Go code exactly.
- **Rollouts (§9.19):** `maxSurge: 0, maxUnavailable: 1` and `preferred`
  anti-affinity are deliberate. `required` + surge deadlocked a rollout, and
  surge needs spare capacity that GPU clusters won't have in Phase 6.
- **New pods take up to ~60s to get traffic (§9.20).** The worker's
  `--max-conn-age` (30s) makes the frontend reconnect and re-resolve DNS, and
  gRPC limits re-resolution to once per 30s. A load test run right after
  scaling up will show the new pod idle — wait ~60s after it's `2/2`. Keep
  `--max-conn-age-grace` above the frontend's `--request-timeout`.
- **Never put `replicas` back in `deployment.yaml` (§9.21).** The HPA owns it;
  a `replicas` field would reset the HPA's choice on every apply. To free RAM,
  delete the HPA before scaling to 0, or it scales straight back to 2.
- **Helm can't download charts on this network** (GitHub's asset host takes
  ~15s; Helm times out). Fetch the `.tgz` with curl into `~/charts/`, verify
  it against the digest in `~/.cache/helm/repository/*-index.yaml`, install
  from the file. Charts are pinned: prometheus 29.33.1, prometheus-adapter 5.3.0.
- **Containers run as PID 1, and PID 1 only receives signals it has a
  handler for (§4.4).** The ML service needed an explicit SIGTERM handler
  (v0.5.5) — without it, pod removal took ~97s and ended in SIGKILL. Any new
  process that runs as a container's main command needs one too.
- **ML images before v0.5.6 buffer `print()` output** until the process exits;
  v0.5.6+ sets `PYTHONUNBUFFERED=1`. Keep it in `ml/Dockerfile`, and on an older
  image don't conclude a `print()` line "didn't run" from logs.
- **`kubectl diff -f <file>`** shows exactly what an apply would change;
  `--dry-run=server` can say `configured` when nothing would.
- **Validate manifests with `kubectl apply --dry-run=server`** before a real
  apply; it checks against the live API schema without changing anything.
- **First-inference latency on this laptop is unreliable** (19–83s cold vs
  7–15s warm). Windows (15.7GB RAM) is overcommitted by the 12GB WSL VM and
  pages VM memory out; Linux can't see it. Compare relative results, not
  absolute cold latency, and don't redesign the app around it (§6.5).
- **Check the running image before trusting a k8s test.**
  `kubectl get pods -o custom-columns=POD:.metadata.name,IMAGE:.spec.containers[0].image`.
  A test once "passed" on the old image because the manifest tag was never
  bumped. New code gets a new tag; `kubectl apply` must say `configured`,
  not `unchanged`. Change manifests, not `kubectl set image` (drift).
- **llama-cpp-python** needs `build-essential` and `cmake` in the Docker
  build stage (C++ compilation).
- **Debugging style:** trace docker-compose issues methodically through
  container names, mount paths, command flags, and hostnames. Past bugs have
  come from `/model/` vs `/models/` typos, missing entries in a command
  array, flag formatting (`"threads"` vs `"--threads"`), and hostname typos.
  Check these first before assuming logic bugs.
- **Update `project_2.md` at each milestone** to reflect actual, not
  aspirational, state — this file is the project's living record.

## Stack reference

- Languages: Go, Python 3.11
- Model: TinyLlama (GGUF), served via llama-cpp-python
- Infra: Docker Compose, gRPC/protobuf, Prometheus (per-process registries),
  kind v0.33.0 + kubectl v1.37.0 (in `~/.local/bin`)
- WSL is configured for kind: cgroup v2 via `.wslconfig` kernelCommandLine,
  `fs.inotify.max_user_instances=512`. kind nodes each report the full host
  RAM, so the scheduler will overcommit — don't trust it here.
- Metrics: workers on host 9101/2/3, frontend on 9100; key gauge is
  `worker_queue_depth` (the intended HPA signal)
- Hardware: WSL2, 12 cores, ~11GB RAM, **no GPU**
- Repo: `montugol32/inference-system` on GitHub