# Benchmarks and Measurements

Every number here was measured on this project; none are vendor figures. The detailed
method and reasoning for each is in the section of `project_2.md` or the phase plan
named in the last column (phase labels mark when a number was measured). Treat them as **this hardware, this model** results: re-run
before reusing them elsewhere.

## Test environments

| Name | Hardware | Software |
|---|---|---|
| **Laptop** | Intel i7-1255U (2 performance + 8 efficiency cores), 12 GB RAM, WSL2 | kind (1 control plane + 2 workers, all on the same machine), TinyLlama 1.1B Chat Q4_K_M GGUF on llama-cpp-python 0.2.90, 2 threads per ML service |
| **Colab T4** | NVIDIA T4 16 GB (Google Colab) | vLLM `AsyncLLM`, TinyLlama 1.1B fp16 |

The kind nodes share one machine, so CPU-bound numbers on the laptop include
contention between pods.

## Inference throughput and latency

| Measurement | Result | Environment | Source |
|---|---|---|---|
| llama.cpp generation speed | ~19 tok/s per ML service | Laptop | `project_2.md` §4.4 |
| One request through the Compose stack (default generation length) | ~5.6 s, almost all of it generation | Laptop, Docker Compose | `project_2.md` §2.5 |
| Compose: 30 requests, 10 in flight, 3 CPU workers (2026-12-06) | 24 OK (p50 47.8 s, p95 64.2 s), 6 cancelled by the client's 70 s timeout while queued | Laptop, Docker Compose | release check, 2026-12-06 |
| Worker warm-up inference at startup | 27.6 s (Compose, cold) | Laptop | release check, 2026-12-06 |
| Short request (1–16 tokens), warm model, through the gateway | 0.1–1.5 s | Laptop, kind | `project_2.md` §10.4 |
| First request on a cold model | 26–54 s | Laptop, kind | `project_2.md` §10.4 (known issue 4) |
| vLLM, straight to the ML service | 3145 tok/s at 64 in flight (90% of offline `LLM.generate`) | Colab T4 | Phase 6 M2 |
| vLLM, full chain (frontend → worker → ML) | **2865 tok/s per replica** at `--processors 64 --max-num-seqs 64`, p50 5.03 s, p95 5.63 s, 128 tokens per request | Colab T4 | `project_2.md` §9.23 |

**vLLM concurrency sweep** (full chain, 128 tokens per request, 2×P requests in flight):

| P (`--processors`) | S (`--max-num-seqs`) | tok/s | p50 | p95 |
|---|---|---|---|---|
| 1 | 64 | 103 | 2.44 s | 2.50 s |
| 16 | 64 | 1172 | 3.27 s | 3.37 s |
| 16 | 16 | 1167 | 3.31 s | 3.43 s |
| **64** | **64** | **2865** | **5.03 s** | **5.63 s** |
| 64 | 128 | 2868 | 5.01 s | 5.51 s |
| 128 | 64 | 2931 | 10.19 s | 10.97 s |
| 64 | 16 | 1166 | 12.68 s | 13.63 s |
| 128 | 128 | 3881 | 7.77 s | 8.32 s |

64/64 is the default: 128/128 gives +35% throughput for +55% p50. Requests are waited
on by people, and more throughput scales out with more replicas.

## Gateway (Phase 8)

| Measurement | Result | Method | Source |
|---|---|---|---|
| Gateway overhead per request | p50 **3.2 ms**, p95 6.4 ms (sequential); p50 3.4 ms, p95 15.8 ms (8 in flight) | gateway server span − frontend server span, 50 requests each | Phase 8.1 |
| TLS handshake | ~11 ms p50 (max 25 ms) per new connection; a reused connection costs ~1.6 ms per request | `curl` timings against `/healthz`, 30 runs | Phase 8.4 |
| API key revocation, no restart | 59–77 s (5 trials: 66, 77, 76, 59, 62 s) | revoke, then poll until 401 | Phase 8.2 |
| Adding an API key | 9–78 s (same trials) | add, then poll until accepted | Phase 8.2 |
| Request rate limit accuracy | burst 5, 6/min, 20 requests at once → exactly 5 × 200, 15 × 429 | concurrent `curl` | Phase 8.3 |
| Token quota accuracy | 200-token quota charged to exactly 200, then 429 | sequential requests | Phase 8.3 |
| Overload | 300 requests at once → 214 × 200, 86 × 503 `overloaded` with `Retry-After: 2` | concurrent `curl` | Phase 8.1 |

Key changes take about a minute because the kubelet rewrites a mounted Secret only at
its periodic pod sync (1 min plus jitter); the gateway's 10 s re-read adds the rest.

## Resilience and operations (kind, laptop)

| Measurement | Before | After | Source |
|---|---|---|---|
| `kubectl delete pod` (pod removal) | ~97 s (SIGKILL at the grace period) | **4.96 s** | `project_2.md` §4.4 |
| Abandoned request holding the model | 35.2 s (ran to completion) | 2.9 s (= the client's deadline), next request waits 0 ms | `project_2.md` §4.4 |
| Scaled-up pod receives traffic | never (long-lived connections) | within ~10 s (DNS polling) | `project_2.md` §9.20, §9.24 |
| Frozen model on one of 2 pods, 24 requests | 12 of 24 failed, run 5 m 38 s | **0 of 24** failed, run 2 m 8 s; pod out of rotation in ~6–8 s | `project_2.md` §9.25 |
| Autoscaling, queues building → new capacity | — | ~2–2.5 min (a cold pod's warm-up is ~38 s of it) | `project_2.md` §9.21 |
| Fresh deploy (`kubectl apply -k`) → all pods ready | — | 76 s, 0 restarts (images already loaded) | release check, 2026-12-06 |

## Load balancing with one slow pod (Phase 7.4)

2 pods, one slowed by CPU burners, 36 requests with 6 in flight per run:

| Policy | p50 | p95 | Requests sent to the busier pod |
|---|---|---|---|
| `round_robin` (default) | 15–19 s | 63–84 s | 15–17 of 36 |
| `least_request` | 22–28 s | 69–78 s | **0** of 36 |

`least_request` balanced the queues perfectly but did not improve the tail, so
`round_robin` stayed the default (`project_2.md` §9.24).

## Reproducing

- **Gateway, limits, TLS, revocation:** `scripts/integration-test.sh` against the kind
  deployment (about 5 minutes; 30 checks).
- **Load through the frontend (Compose):** `./bin/client --addr localhost:8080 -n 200 -c 50`.
- **vLLM:** `ml/bench_ml.py` against the ML service, and the client against the full
  chain, on a GPU machine (`--backend vllm`).
