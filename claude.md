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

## Current state (last updated 2026-09-20, v0.5.0 milestone)

- Full Docker stack, 7 containers, verified live request chain:
  `client → frontend:8080 → worker-N:50051 → ml-service-N:50060 → TinyLlama → real output`
- **Phase 4 is COMPLETE** (commit `55af12f`): bounded queue, backpressure
  (`ResourceExhausted` when full), frontend retry-on-shed across the pool,
  Prometheus metrics on every process, graceful drain on SIGTERM, queue unit
  tests with race coverage.
- `project_2.md` is at v0.5.0 and reflects actual (not planned) state.

## On the horizon (in order)

1. **Kubernetes** (Phase 5 — current). kind cluster, worker+ML as a
   two-container Pod, headless Service, gRPC probes, HPA on queue depth.
   Nothing is installed yet: no kubectl/kind/helm on this box.
2. **vLLM backend** (Phase 6). Blocked on a hardware decision — there is no GPU
   on this machine, so it needs a rented GPU instance or a CPU-backend source
   build. Don't start the code until that's settled.
3. Router service, then API gateway.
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
- **`--processors` must equal real ML concurrency (1 today).** Raising it just
  moves the queue inside Python where it has no limit, no fast-fail and no
  metric. This rule INVERTS under vLLM — keep it a per-backend knob and never
  hardcode 1 in k8s manifests. See §9.9.
- **gRPC + Kubernetes:** a ClusterIP Service balances at L4 and gRPC
  multiplexes over one long-lived HTTP/2 connection, so all traffic pins to a
  single pod. Use a headless Service + `dns:///` resolver + `round_robin`.
  Keep the frontend's shed-retry loop regardless — `round_robin` knows nothing
  about `ResourceExhausted`.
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
- Infra: Docker Compose, gRPC/protobuf, Prometheus (per-process registries)
- Metrics: workers on host 9101/2/3, frontend on 9100; key gauge is
  `worker_queue_depth` (the intended HPA signal)
- Hardware: WSL2, 12 cores, ~11GB RAM, **no GPU**
- Repo: `montugol32/inference-system` on GitHub