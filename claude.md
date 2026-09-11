# inference-system — Claude Code Context

This file is read automatically at session start. It exists so you don't have
to re-explain project state every time. Keep it updated at milestones.

## Source of truth

- **`project_2.md`** = actual current state of the repo. Trust this one.
- **`project.md`** = original aspirational/target architecture doc. Useful for
  long-term direction, but do NOT treat it as reflecting what's built today.
- If the two disagree, `project_2.md` wins.

## What this project is

A production-quality, containerized distributed ML inference system.
- **Go** handles orchestration: frontend, workers, (future) router.
- **Python** handles ML execution: llama-cpp-python running TinyLlama (GGUF).
- Core pattern: **1:1 permanent mapping** between each Go worker service and
  its Python ML service. This is implemented and working — don't propose
  N:1 or shared-pool alternatives without discussing first.

## Current state (last updated at v0.4.0 milestone)

- Full Docker stack, 7 containers, verified live request chain:
  `client → frontend:8080 → worker-N:50051 → ml-service-N:50060 → TinyLlama → real output`
- Phase 4 (bounded queue) is **in progress**:
  - `internal/queue/bounded_queue.go` written
  - Worker updated with a processor goroutine pool pattern consuming from it
  - Not yet done: confirm backpressure behavior under load, queue-depth
    metrics, integration test against the full compose stack
- `project_2.md` is at v0.4.0, rewritten to reflect actual (not planned) state.

## On the horizon (in order)

1. Finish bounded queue (current)
2. Dynamic batcher
3. Router service
4. Update `project_2.md` again at each milestone

## Working agreements

- **Read actual code before suggesting changes.** Don't infer struct/field
  names or file structure — open the file and check.
- **Exact proto field names matter.** e.g. `mlResp.Results[0].Text`, not
  `mlResp.Outputs[0]`. Small mismatches fail silently.
- **Healthchecks:** use TCP socket checks, not `grpc.channel_ready_future`
  (deprecated in grpcio 1.62.0, causes false failures).
- **ML service healthcheck** must verify both `status=="healthy"` AND
  `model_loaded==true` before routing traffic to it.
- **Go bounded queues:** buffered channels are inherently thread-safe here —
  no mutex needed on top.
- **Frontend timeout** should stay generous (~60s) to accommodate CPU-bound
  LLM inference latency — don't tighten it without discussion.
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
- Infra: Docker Compose, gRPC/protobuf
- Repo: `montugol32/inference-system` on GitHub