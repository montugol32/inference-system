# Phase 7 Plan — Observability, then Load-Aware Routing

**Type:** Forward-looking plan. Fold the results into `project_2.md` as each milestone
lands, and turn this file into a stub when Phase 7 is done, so two documents never
describe the same system.
**Written:** 2026-11-29
**Status:** 🔨 In progress. 7.1 ✅ (2026-11-30, images v0.7.0); 7.2 ✅ (2026-12-01, images v0.7.1); 7.3 ✅ (2026-12-01); 7.4 ✅ (2026-12-02, decided: keep round_robin); 7.5 ✅ (2026-12-04, images v0.7.4). **Phase 7 complete.**
**Where:** laptop + the kind cluster. Phase 7 needs no GPU and no Colab units; the
kind deployment runs the llama.cpp backend.

---

## 1. Goal

Two things the system can't do today:

1. **See inside one request.** Metrics show totals per pod, but not where a single
   request spent its time (frontend, worker queue, processor, model lock,
   generation), and the logs are free-form text that can't be joined across the
   three services.
2. **Route by load.** The frontend sends requests round-robin, so a slow pod gets
   the same share as a fast one, and a failing pod keeps receiving traffic until
   Kubernetes notices.

The order matters: observability first, because it is the measuring tool for the
routing work.

**Phase 7 is done when:**

| # | Criterion | How it is measured |
|---|---|---|
| 1 | Every log line from the frontend, worker and ML service is JSON and carries `request_id` and `trace_id` | `kubectl logs … \| jq` follows one request across all three |
| 2 | One trace shows a request from the frontend down to the model, with spans for queue wait, model-lock wait and generation | Jaeger UI, for a normal request and for a cancelled one |
| 3 | A Grafana dashboard shows throughput, latency percentiles, queue depth, sheds and busy processors per pod, from the existing Prometheus | a load test is visible on it as it runs |
| 4 | Routing policy chosen from a measured comparison, with one pod deliberately slowed | a table: p50, p95 and requests per pod for each policy |
| 5 | A pod whose model fails is taken out of rotation faster than the readiness probe can do it, and returns when it recovers | timed fault injection, 0 failed client requests beyond those already in flight |

---

## 2. Decision: routing goes into the frontend, not a separate router service (2026-11-29)

`proto/router/router.proto` describes a separate router between a gateway and the
workers. Today the frontend already does most of a router's work: it discovers
workers through DNS (headless Service), balances requests over them
(`round_robin`), and retries a shed request on another worker under one deadline
(§9.11, §9.14).

A separate router would add a network hop and duplicate that logic. What it would add
that is genuinely new is load-aware selection, circuit breaking and model-aware
routing, and the first two fit in the frontend's gRPC client config. Model-aware
routing only matters with two or more models, and this system serves one.

**So:** the routing work lands in the frontend. The router service is postponed until
there is a second model or a gateway that needs one. `router.proto` stays as the design
for that day. Record this as a §9 decision in `project_2.md` when Phase 7 closes, as
§9.8 did for the batcher.

---

## 3. What exists to build on

| Piece | State today |
|---|---|
| Logging | stdlib `log` in Go, `logging` in Python; free text; `request_id` appears in some lines |
| Metrics | Prometheus registries in every process (`internal/metrics/metrics.go`); the Prometheus server in namespace `monitoring` scrapes the worker pods (15s) |
| Request id | the frontend sets it; the worker passes it to the ML service as `batch_id` |
| Health | the worker serves `grpc.health.v1`: `""` turns SERVING after warm-up and drives the readiness probe; `"liveness"` drives the liveness probe |
| Load balancing | the frontend's `grpc.WithDefaultServiceConfig` sets `round_robin` (`cmd/frontend/main.go:113`) |
| Frontend → worker | the frontend learns which worker served a call via `grpc.Peer` (`main.go:68-69`) |
| Laptop memory | ~6.4 GB available with the cluster running |

---

## 4. Design

### 4.1 Structured logs (7.1)
- **Go:** `log/slog` (stdlib since Go 1.21) with `slog.NewJSONHandler(os.Stdout, …)`.
  No new dependency. Every line has `ts`, `level`, `msg`, `service`, and where known
  `request_id`, `worker_id` and `trace_id`.
- **Python:** a small `logging.Formatter` subclass that writes JSON. No new dependency.
  It replaces the format string in `ml_service.py`. The `print()` lines in
  `inference_engine.py` become `logger` calls.
- **The key is `request_id`:** the frontend already creates it; it rides to the worker
  in `PredictRequest` and to Python as `batch_id`. 7.2 adds `trace_id` next to it.

### 4.2 Tracing (7.2)
- **Backend:** Jaeger (`jaegertracing/jaeger`, v2, all-in-one, in-memory storage) as
  one Deployment + Service in a new `observability` namespace. It accepts OTLP directly
  on 4317 (gRPC) and 4318 (HTTP), so no separate collector is needed. UI on 16686 via
  `kubectl port-forward`.
- **Go:** the OpenTelemetry SDK with the OTLP gRPC exporter, and `otelgrpc` stats
  handlers on the frontend's server and client and the worker's server and ML client.
  These create spans and carry trace context in gRPC metadata automatically.
- **Manual spans,** where the interesting time is:
  - worker `queue.wait`: enqueue → dequeue. `QueuedRequest` already carries the
    request context (`req.Ctx`), so the span parents correctly across goroutines;
  - worker `ml.infer`: the `InferBatch` call;
  - Python `model.lock_wait` and `model.generate` (llama.cpp), with token count and
    `cancelled` as attributes.
- **Python:** the OTel SDK with the **OTLP/HTTP exporter**, not gRPC. The gRPC exporter
  pins its own `grpcio` range, and the ML image is on `grpcio==1.62.0`; HTTP avoids
  that conflict. Server spans come from the grpc instrumentation's aio server
  instrumentor. If its version needs a newer `grpcio`, fall back to extracting the
  context from metadata by hand in `InferBatch`: a few lines, no instrumentation
  package.
- **Sampling:** 100%. Volume in kind is tiny. Write this down: it is the first thing to
  change in a real deployment.
- **Config:** standard OTel environment variables (`OTEL_EXPORTER_OTLP_ENDPOINT`,
  `OTEL_SERVICE_NAME`), set in `k8s/base` and pointed at Jaeger in `overlays/local`. With
  no endpoint set, tracing is off, so Docker Compose and local runs are unaffected.

### 4.3 Dashboard (7.3)
- **Grafana** from its Helm chart, pinned and fetched with curl + digest check like the
  Prometheus charts (`claude.md`: Helm can't download on this network). Namespace
  `monitoring`, no persistence, small resource limits.
- **Provisioned, not clicked:** the Prometheus and Jaeger datasources come from the
  chart values, and the dashboard JSON is committed at
  `k8s/monitoring/dashboards/inference.json`. A fresh cluster gets the same dashboard.
- **Panels:**
  - requests/s by status code: `frontend_requests_total`;
  - p50/p95/p99 from the `frontend_request_duration_seconds` histogram;
  - `worker_queue_depth` and `worker_processors_busy` per pod;
  - sheds: `worker_requests_rejected_total`;
  - inference duration p95 and queue-wait p95 per pod;
  - replicas: `count(up{…})` per job. kube-state-metrics is off, so this proxy will do.
- **Check first:** whether the frontend's `/metrics` is scraped. The frontend pod may
  lack the scrape annotations the worker pods have. If so, add them in 7.3.

### 4.4 Load-aware routing (7.4)
gRPC-Go v1.78 (already a dependency) ships the candidate policies; switching is a
service-config change plus a blank import. A `--lb-policy` flag on the frontend
selects one:

| Policy | How it chooses | Needs |
|---|---|---|
| `round_robin` (today) | next worker in turn | — |
| `least_request_experimental` | picks 2 workers at random, sends to the one with fewer RPCs outstanding *from this frontend* (power of two choices) | `import _ "google.golang.org/grpc/balancer/leastrequest"` |
| `weighted_round_robin` (stretch) | weights by load the workers report (ORCA: utilization, QPS) | the worker reports ORCA metrics (`google.golang.org/grpc/orca`) |

**Experiment: one slow pod.**
- Slow down one pod's ML container by running a CPU-burning process inside it with
  `kubectl exec` (it shares the container's 2-CPU limit), while the other pod runs normally.
- Load: `bin/client -n 200 -c 8` through the frontend, for each policy.
- Record p50, p95 and requests per pod (the client prints successes per worker),
  plus the slow pod's queue depth from the dashboard.

**Caveat:** `least_request` counts only *this frontend's* outstanding requests. With
one frontend replica, that equals the worker's real load. With several frontends, each
sees only its own share; that is where `weighted_round_robin` with server-reported
load wins. Record this with the result.

### 4.5 Failing pods leave rotation fast (7.5)
- **Today:** when a pod's model fails, the frontend keeps routing to it until the
  readiness probe fails (`periodSeconds: 5`, `failureThreshold: 3` by default) and the
  endpoint removal reaches DNS. Meanwhile, every request that lands there fails or
  retries.
- **Server side:** the worker counts consecutive ML failures. After N failures (start
  with 3) it sets health `""` to NOT_SERVING; a background probe (`Health` RPC to the
  ML service every 2s) sets it back to SERVING when the model answers. This is a circuit
  breaker that lives where the knowledge is: the worker knows its own dependency.
  `"liveness"` is left untouched, so the pod is not restarted.
- **Client side:** client-side health checking in the frontend: service config
  `"healthCheckConfig": {"serviceName": ""}` plus `import _ "google.golang.org/grpc/health"`.
  The frontend watches each worker's health stream and stops picking a NOT_SERVING
  worker immediately, without waiting for Kubernetes.
- **Design note:** the readiness probe reads the same `""` status, so Kubernetes also
  takes the pod out of the Service a few seconds later. The two paths agree; the client
  side is just faster.
- **Fault injection:** freeze one pod's ML process with `kill -STOP` (via `kubectl
  exec`), then resume it with `kill -CONT`. Requests to a frozen ML time out
  (`--ml-timeout`), and so count as failures.

---

## 5. Milestones

Each milestone has a prediction, written before the run, and a done check. New image
tags: `inference-frontend:v0.7.x`, `inference-worker:v0.7.x`, `inference-ml:v0.7.x`,
bumped in `k8s/overlays/local`.

### 7.1 — Structured JSON logs (no new infrastructure) — ✅ DONE 2026-11-30
- `slog` JSON in the frontend and worker; JSON formatter in the ML service; `print()`
  → `logger`.
- `request_id` on every line that handles a request; `service` on every line.
- **Done when** `kubectl logs` for all three, piped through `jq 'select(.request_id ==
  "<id>")'`, shows one request's path in order: frontend received → worker enqueued →
  processor picked → ML received → ML done → worker done → frontend done.
- **Prediction:** no behaviour change. Log volume rises a little (JSON is longer).
- **Result (images v0.7.0 on kind):**
  - All 88 lines from the frontend, both workers and both ML containers are valid JSON.
  - One request (`…233227.656`) reads end to end: frontend received → worker received,
    enqueued, picked up (`queue_wait_ms` 0) → ML generated 128 tokens in 7058ms →
    worker completed (7062ms) → frontend completed (7075ms).
  - Locally, a request cancelled at 1.5s showed every side of the cancel: frontend
    `request failed` (Canceled), worker `inference failed`, ML `generation cancelled`
    after 25 tokens.
- **Built:**
  - `internal/logging` (`slog` JSON setup, `Fatal`) and `ml/llm/jsonlog.py`;
  - the field names in `project_2.md` §4.0.
- **Changed along the way:**
  - the worker no longer logs prompt text, only its length;
  - fixed a latent crash in the worker's warm-up log (it indexed `Result[0]` on an
    empty result);
  - the "processor started" lines are gone (64 of them with vLLM settings).
- **Changed messages:** `frontend listening` (was `Frontend listing on port`) and
  `warmup done, marking ready` (was `[warmup] done`). The Colab helpers from Phase 6
  matched the old text.
- **Seen in passing, for 7.4:** 6 requests split 4/2 between the two pods under
  `round_robin`.

### 7.2 — Tracing with OpenTelemetry + Jaeger — ✅ DONE 2026-12-01
- Jaeger Deployment + Service in namespace `observability`; OTel SDK in the three
  services; `otelgrpc` handlers; the manual spans from §4.2; `trace_id` in the 7.1 logs.
- **Done when:**
  - one Jaeger trace spans frontend → worker → ML, and the child spans account for the
    client-measured latency within ~5%;
  - a request cancelled at 3s shows `model.generate` ending at the cancel, with
    `cancelled=true`;
  - under load (`-n 40 -c 8` against 2 pods), `queue.wait` is visibly the largest
    span for most requests.
- **Prediction:** at `-c 1`, the trace is ~100% `model.generate`, with `queue.wait`
  ≈ 0. At `-c 8` with 2 pods, each worker has ~3 waiting, so `queue.wait` ≈ 3× the
  generation time. The trace shows what `worker_queue_wait_seconds` only shows in
  aggregate.
- **Step 0, done first as its own commit:** the ML image moved to `grpcio`/`grpcio-tools`
  1.86 and protobuf 7. OTel's Python exporter needs protobuf ≥ 5, which `grpcio-tools`
  1.62 ruled out. The Python stubs were regenerated; they now need `grpcio>=1.86` at
  runtime, so Colab regenerates them anyway. Verified alone: same throughput, cancel
  and SIGTERM behaviour.
- **Versions:**
  - Go: otel v1.40.0 / otelgrpc v0.65.0, the newest built for Go 1.24 and grpc v1.78.
    (v0.72 needs Go 1.26 and grpc v1.83.)
  - Python: OTel 1.45.2, OTLP/HTTP exporter.
  - Jaeger 2.23.0. Its query API for scripts is `/api/v3/traces`, returning OTLP
    JSON; the old `/api/traces` is gone.
- **Built:**
  - `internal/tracing` (no-op unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set; TraceContext
    propagator; flush on exit);
  - `otelgrpc` handlers with health checks filtered out;
  - worker spans: `queue.wait` (created at dequeue with the enqueue time as its start)
    and `worker.process`;
  - Python: a hand-extracted `traceparent` → `InferBatch` server span, then
    `model.lock_wait` and `model.generate`; vLLM gets `model.generate` per prompt;
  - `trace_id`/`span_id` in both languages' JSON logs;
  - `k8s/observability/jaeger.yaml`, plus overlay patches `tracing-frontend.yaml` and
    `tracing-pair.yaml` with the endpoints.
- **Result (kind, v0.7.1):**
  - **All 26 requests traced** (1 single + 24 load + 1 cancel). 25 span frontend →
    worker → ML; the 26th was cancelled in the worker queue and correctly never
    reached ML. Each trace's `trace_id` appears in the logs of every service it
    touched.
  - **Root span vs client:** 16.3s vs 16.4s.
  - **Cancels:** status ERROR (`code 2`) on the frontend, worker (`worker.process`,
    the `InferBatch` client span) and ML (`caller cancelled`).
  - **Under load (`-n 24 -c 8`):** `queue.wait` was a median 41% of each request's
    time, and up to 100% for those cancelled in the queue.
- **What the traces caught: a slow pod plus round-robin.**
  - Pod `59hf2` was cold and generated 128 tokens in **55.9s** (the other pod: 9–12s).
    Round-robin kept feeding it, so its requests waited **54–70s** in its queue, and
    3 hit the client's 70s timeout. Meanwhile the fast pod was often idle.
  - That is 7.4's scenario, found on its own. The HPA also added a 3rd pod mid-run;
    the final cancel request landed on it, cold, before its first token.
- **Clock caveat (this WSL machine):** Python span durations sometimes read ~1s longer
  than their Go parents. The wall clock steps forward periodically. Go's span ends are
  start + monotonic elapsed time; Python uses plain wall time. Not a code bug, and not
  expected on a normal host.

### 7.3 — Grafana dashboard — ✅ DONE 2026-12-01
- Grafana Helm release in `monitoring`; datasources and dashboard provisioned from the
  repo; frontend scraping fixed if needed.
- **Done when** `bin/client -n 200 -c 50` shows on the dashboard as it runs: requests/s
  rising, queue depth rising on both pods, sheds appearing (`ResourceExhausted`), p95
  climbing. If the load lasts long enough, the HPA adds a third pod.
- **Prediction:** the 15s scrape interval makes the panels lag the load by up to ~15–30s.
  Exact per-request numbers stay the client's and Jaeger's job; the dashboard is for
  trends.
- **Decisions at review (2026-12-01):**
  1. **Chart moved.** The Grafana chart in `grafana/helm-charts` is deprecated (last
     release 10.5.15). We use `grafana-community/helm-charts` **14.7.0 (Grafana 13.3.2)**,
     curl + sha256 checked against the index digest.
  2. **No Jaeger data source; the dashboard links to the Jaeger UI.** Jaeger 2.23 serves
     only `/api/v3`.
  3. **Frontend scraping fixed in the base:** `frontend_*` was never collected because
     the pod lacked the `prometheus.io/*` annotations.
- **Built:**
  - `k8s/monitoring/grafana-values.yaml`: no persistence; anonymous Viewer; the
    Prometheus data source with fixed uid `prometheus`; the dashboards sidecar
    watching label `grafana_dashboard=1`.
  - `k8s/monitoring/dashboards/` (`inference.json` + a kustomization generating the
    ConfigMap): 11 panels, every query checked against Prometheus before install.
- **Fixed on the way:** the sidecar was OOMKilled at a 96Mi limit, so it now has 192Mi.
- **Result:**
  - Grafana healthy; data source test OK; dashboard visible without login; all 15
    panel queries return data through Grafana.
  - **The load run used `-n 40 -c 10`, not the planned `-n 200 -c 50`.** At ~0.2
    completions/s, 50 in flight means ~250s of queueing, far past the frontend's 90s
    deadline, so the run would have shown mostly timeouts.
  - What the dashboard showed:
    - queue depth 4–6 per pod; busy processors 1 per pod throughout;
    - the HPA took **pods serving 2 → 3** at ~60s;
    - ok/s rose to 0.24–0.30; p95 rose to ~80s;
    - **no sheds**, as predicted with a 100-deep queue.
  - The client agreed: 39 OK, 1 DeadlineExceeded, p95 68s.
- **What the panels taught:**
  - **The p95 panel read ~83s; the client measured 68s.** The histogram has buckets at
    60s and 90s only, and `histogram_quantile` interpolates between them. Add finer
    buckets around 60s if that range ever matters.
  - **The new pod got 2 of 40 requests** and sat at queue 0 while `59hf2` held 5–6. A
    new pod is discovered only when connections recycle (`MaxConnectionAge` ≤ 30s),
    and round_robin ignores load. More 7.4 baseline.
- **The Jaeger data source, tested anyway:** a temporary one, URL
  `http://jaeger.observability.svc:16686`, failed with `404 Not Found`. Grafana uses
  the old REST API. Left for later: Grafana's preview `jaegerEnableGrpcEndpoint` flag
  plus exposing Jaeger's gRPC query port 16685.

### 7.4 — Load-aware routing, measured — ✅ DONE 2026-12-02
- `--lb-policy` on the frontend (`round_robin` | `least_request`, and optionally
  `weighted_round_robin`); the slow-pod experiment from §4.4.
- **Done when** the table (policy × p50, p95, requests per pod) is in `project_2.md` and
  the default policy is chosen from it.
- **Prediction:**
  - with `round_robin`, the requests split ~50/50, and p95 is set by the slow pod;
  - with `least_request`, the fast pod takes clearly more than half (60–75%), and p95
    drops noticeably;
  - with both pods healthy, the two policies are within noise.
- **Result: keep `round_robin`** (`project_2.md` §9.24, with the full table).
  - **Predictions right:**
    - round_robin split ~50/50 with p95 set by the slow pod;
    - least_request sent 67–69% to the fast pod (24/12, 25/11);
    - healthy pods were within noise (p95 33.8s vs 37.1s).
  - **Prediction wrong: p95 did not drop.** 73.7s vs 73.8s, short of the agreed 20%.
    `least_request` equalizes in-flight counts, not latency; ~1/3 of requests still go
    to the slow pod, and those set p95.
- **Found and fixed on the way:**
  - Workers closing connections every 30s (§9.20) reset `least_request`'s in-flight
    counters; the first D run sent 12 of 36 picks to the busier pod.
  - Fix: a `dnspoll:///` resolver in the frontend (DNS polled every 10s) and
    `--max-conn-age 10m` in the manifests. Afterwards, 0 of 72 picks went to the busier
    pod.
- **Built:**
  - `--lb-policy` / `--lb-choice-count` (default 10: sampling is with replacement, so
    the default of 2 picks blindly half the time with 2 pods);
  - the `dnspoll` resolver, with 5 unit tests in total, including a fake-worker test
    of both policies;
  - images: frontend v0.7.3; worker and ML unchanged.
- **Experiment mistakes, recorded:**
  - **HPA pinning was undone by `kubectl apply -k`:** the first A run got a cold third
    pod and was discarded. Pin after applying.
  - **CPU burners started via `kubectl exec` held its output stream open,** so exec
    never returned. Redirect their output to `/dev/null`.
  - **The burners slowed both pods,** since kind nodes share the host CPU; the slowdown
    varied 1.4–3.6× between runs.

### 7.5 — Failing pods leave rotation fast — ✅ DONE 2026-12-04
- The worker circuit breaker on health `""`; client-side health checking in the
  frontend; the freeze/resume experiment from §4.5.
- **Done when:** after one pod's ML is frozen, the frontend stops sending it new
  requests within a few seconds of the 3rd failure. Client requests started after that
  point all succeed on the other pod. After `kill -CONT`, the pod is back in rotation
  within ~5s of the model answering.
- **Prediction:**
  - without the change, requests keep landing on the frozen pod until readiness fails
    (~15s plus DNS);
  - with it, removal takes about as long as 3 ML timeouts. So `--ml-timeout` (60s)
    dominates. Lowering it is likely the real lever, and the experiment will show
    whether that's worth changing.
- **Both predictions were revised at review (2026-12-03) after reading the code:**
  - **Readiness never fails for a frozen model.** It only asks the worker, and the ML
    sidecar has just a TCP startup probe.
  - **Request failures alone would take ~3 × 60s.** So the design added an **active
    probe**: the ML `Health` RPC every 2s, with a 1s timeout.
  - **A failed ML call reached the frontend as `Unknown`,** which isn't retried; it now
    returns `Unavailable`.
  - **An ML timeout was counted as `cancelled`;** it is now its own outcome,
    `ml_timeout`.
- **Built:** `cmd/worker/breaker.go`.
  - **Inputs:** active probes, plus passive request failures (caller cancels don't
    count). Three in a row of either opens it.
  - **While open:** health `""` goes NOT_SERVING, requests fail fast with `Unavailable`,
    and the in-flight ML call is cancelled through `context.AfterFunc`.
  - **Closing:** on a successful probe, with a 10s cooldown when requests, not the
    probe, opened it.
  - **Health `""`** now means warmed up AND breaker closed.
  - **Frontend:** `healthCheckConfig` plus a blank import of `grpc/health`.
  - **Visibility:** metrics `worker_breaker_open` and
    `worker_breaker_transitions_total`, and a dashboard panel "ML breaker open".
  - **Tests:** 5 breaker unit tests with a fake clock; a frontend test where a
    NOT_SERVING worker gets 0 of 20 calls under both policies and gets calls again
    after recovery.
  - **Locally (SIGSTOP):** the breaker opened ~6s after the freeze, the in-flight call
    was cut at that moment, a new request failed in 0.21s, and the breaker closed
    0.8s after SIGCONT.
- **Result in kind** (freeze one pod's ML from the kind node with SIGSTOP, then
  `-n 24 -c 4`):

| | Before (no breaker) | After (breaker + client-side health) |
|---|---|---|
| Client failures | **12 of 24** (DeadlineExceeded) | **0 of 24** |
| Requests sent to the frozen pod | ~half, for the whole run | **0** |
| Load run duration | 5m 38s | **2m 8s** |
| Breaker opened | — | ~6–8s after the freeze (3 missed 2s probes) |
| Breaker closed after resume | — | within ~1s |
| Frozen pod served again after resume | 18.0s | 20.4s (readiness 5s + endpoints + DNS poll ≤10s) |

  - **Fault injection note:** Linux ignores signals sent to a container's PID 1 from
    inside the container. So the runner sends SIGSTOP from the kind node: `docker exec
    <node> kill -STOP <pid>`, with the PID found via `crictl inspect`.
- **Known limits, recorded rather than built:**
  - **A frozen ML container is taken out of rotation but never restarted.** A
    liveness probe would need `grpc.health.v1` in the ML service; a TCP probe passes
    even when the process is stopped.
  - **Recovery runs through readiness and DNS** (~15–20s). Faster recovery would mean
    readiness not following the breaker; rejected, because readiness should reflect
    whether the pod can serve.
  - **A merely slow pod is still not detected** (§9.24).

---

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| Laptop memory: Jaeger (~100–200 MB in memory) and Grafana (~100–150 MB) on top of the cluster | small resource limits; Jaeger in-memory with a span cap; scale the inference-pair to 2 during experiments |
| Helm can't download charts on this network | curl + digest check, as for the Prometheus charts |
| OTel Python packages want a newer `grpcio` than the ML image's 1.62 | OTLP/HTTP exporter; hand-extract the trace context if the aio instrumentor doesn't fit |
| `otelgrpc` / OTel Go versions must suit grpc-go v1.78 | pin matching versions in `go.mod`; check with `go build` before any image build |
| `least_request_experimental` is an experimental API | pinned grpc-go version; the flag can always fall back to `round_robin` |
| A slow-pod CPU burner inside a container can be uneven | measure the slow pod's own generation time in Jaeger, so the slowdown is a known number |
| The circuit breaker could flap if N is too small | N=3 consecutive failures and a recovery probe that needs a real `Health` answer |

---

## 7. Out of scope for Phase 7

- **Deferred:** a separate router service (postponed, §2), model-aware routing, the
  API gateway (Phase 8).
- **Not now:** log aggregation (Loki), alerting, trace sampling strategies, multiple
  frontend replicas, and vLLM on Kubernetes (deferred Phase 6 M4–M5).

---

## 8. Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-11-29 | Observability before routing | routing policies need tracing and a dashboard to be compared honestly |
| 2026-11-29 | Routing in the frontend; router service postponed | the frontend already discovers, balances and retries; a router adds a hop for features that fit in the gRPC client config |
| 2026-11-29 | Jaeger all-in-one, no OTel Collector | one Deployment, takes OTLP directly; a collector adds nothing at this scale |
| 2026-11-29 | `slog` and a stdlib JSON formatter, no logging libraries | no new dependencies for something the standard libraries do |
| 2026-11-29 | OTLP/HTTP exporter in Python | avoids a `grpcio` version conflict with the ML image |
| 2026-11-29 | Circuit breaker in the worker's health status, read by client-side health checking | the worker knows its ML dependency; gRPC already has the client-side mechanism |
