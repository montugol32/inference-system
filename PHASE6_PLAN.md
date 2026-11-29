# Phase 6 Plan — vLLM Backend

**Type:** Forward-looking plan. Fold the results into `project_2.md` as each milestone
lands, and turn this file into a stub when Phase 6 is done (as with
`ARCHITECTURE_PHASE4.md`), so two documents never describe the same system.
**Written:** 2026-11-28
**Status:** ✅ Phase 6 (M1–M3) complete, 2026-11-29. Defaults chosen: `--processors 64`,
`--max-num-seqs 64`. This file stays as the design doc for the deferred M4–M5;
the results are folded into `project_2.md` (§7, §9.9, §9.23).
**Scope:** Phase 6 is **M1–M3**. M4 (vLLM on Kubernetes with a GPU) and M5 (HPA metric)
are deferred to a later version; their notes are kept in §5 so the design work isn't lost.

---

## 1. Goal

Add vLLM as a second inference backend next to llama.cpp, so one replica serves many
requests at once through **continuous batching**. Today every replica runs one request
at a time behind a model lock (`project_2.md` §9.8, §9.9).

**Phase 6 (M1–M3) is done when:**

| # | Criterion | How it is measured |
|---|---|---|
| 1 | `--backend llama_cpp` still behaves exactly as Phase 5 did | the Phase 5 experiments re-run (§5, M1) |
| 2 | `--backend vllm` serves the full chain: client → frontend → worker → ML | `bin/client -n 512 -c 64` through the frontend |
| 3 | Throughput per replica is ≥ 100× today's ~20 tok/s | the client's total tok/s on a T4 |
| 4 | A cancelled request stops generating on vLLM too | the ML log shows the abort; the next request isn't delayed |
| 5 | `--processors` and `max_num_seqs` are chosen from a measured throughput/latency curve | the M3 table |

---

## 2. Hardware decision (made 2026-11-28)

- **All of Phase 6 (M1–M3) runs on Google Colab.** The account has 86.75 compute units, and more can be
  bought. A T4 measured at about 1.2–1.8 units per hour, so this is roughly 50+ GPU hours.
- **The L4 was unavailable; the plan assumes a T4** (16GB, compute capability 7.5).
  T4 consequences: always pass `dtype="float16"`, since the T4 has no bfloat16;
  vLLM may take its older engine path; and some newer kernels don't run on this
  generation. Use an L4 if one shows up; nothing else in the plan changes.
- **The deferred M4 (Kubernetes on a GPU) will need a rented VM for a few hours**, because
  Colab has no Docker or Kubernetes. The provider is chosen when that version starts.
- **Disconnect the Colab runtime after every session** (Runtime → Disconnect and delete
  runtime). Closing the tab keeps it running and spending units.

---

## 3. What we already measured (Colab T4, vLLM 0.34.0, torch 2.14.0+cu130)

Offline `LLM.generate`, TinyLlama 1.1B chat (HF weights, fp16), 128 tokens per prompt,
`ignore_eos=True`, identical short prompts started together:

| Prompts in one call | Time | Total tok/s | Latency per request |
|---|---|---|---|
| 1 | 1.24s | 103 | 1.24s |
| 8 | 1.41s | 726 | 1.41s |
| 32 | 1.98s | 2064 | 1.98s |
| 64 | 2.35s | 3492 | 2.35s |
| 128 | 3.17s | 5169 | 3.17s |
| 256 | 5.51s | 5949 | 5.51s |

**What the measurements tell us:**
- **One stream is limited by memory bandwidth, not compute.** Every token reads all
  2.2GB of weights; at the T4's ~320 GB/s that is ~6.9ms per token, a ~145 tok/s ceiling.
  We measured 103 tok/s.
- **Batching reuses each weight read for the whole batch.** 32 prompts took 1.6× the
  time of 1, for 20× the throughput.
- **The knee is 64–128 requests in flight.** Going from 128 to 256 gave +15% throughput
  for +74% latency.
- **For comparison:** 32 requests behind today's lock at ~20 tok/s would take ~205s;
  vLLM took 2s.
- **Engine startup took ~2 minutes** (engine start 14:26:59 → ready 14:28:53), mostly
  one-time compilation. That is longer than the ML sidecar's current startupProbe
  budget (60 × 2s = 120s).

These are best-case numbers. Real traffic arrives spread out with mixed lengths, so
M3 measures through the real chain.

---

## 4. Design

### 4.1 What has to change, and why

Three parts of the stack assume one request at a time. vLLM needs the opposite.

| Today | Problem for vLLM | Change |
|---|---|---|
| `LLMInferenceEngine.generate()` takes `_model_lock` and blocks | concurrent requests never meet in one batch | an async backend on vLLM's `AsyncLLM`; no lock |
| `grpc.server(ThreadPoolExecutor(max_workers=10))` | a hard cap of 10 requests in flight, far below the 64–128 knee | the `grpc.aio` server |
| Worker `--processors 1` | the worker sends one request at a time to the ML service | `--processors 64` (a flag; no Go change) |

### 4.2 ML service structure (after M2)

```
ml_service.py          grpc.aio server; picks a backend from --backend
  └── engine backend   one interface, two implementations
        ├── LlamaCppBackend   blocking llama.cpp call via asyncio.to_thread,
        │                     keeps _model_lock and should_stop (Phase 5 behaviour)
        └── VLLMBackend       AsyncLLM; `async for out in engine.generate(...)`;
                              no lock: the engine batches every in-flight request
```

**The interface** is one async method per prompt:
`async def generate(prompt, max_tokens, temperature, top_p, request_id) -> InferenceResult`.
`InferBatch` keeps its proto and fans its prompts out with `asyncio.gather`. The worker
sends one prompt per call, so in practice **batching happens across RPCs inside the
engine**, not inside one RPC. That matches the reasoning in §9.8.

**Cancellation:**
- **llama.cpp:** keeps `should_stop` (`not context.is_active()` → `stopping_criteria`).
- **vLLM:** a client cancel cancels the `grpc.aio` handler task, so `asyncio.CancelledError`
  is raised inside `async for`. Closing vLLM's generator should abort the request in the
  engine. **Verify this in M2** (the abort appears in vLLM's log); if it doesn't, call
  `engine.abort(request_id)` in a `finally`.

**Shutdown:** `AsyncLLM` runs its engine core in a separate process (the `spawn`
warning seen in Colab). The SIGTERM handler must call `await server.stop(grace)` and
then shut the engine down. Otherwise a leftover engine process holds the GPU, and
the pod-removal time from Phase 5 regresses.

**Health:** `HealthResponse.backend` is hard-coded to `"llama_cpp"`. Report the real
backend. `n_threads` and `n_gpu_layers` are llama.cpp-only; leave them 0 for vLLM.

### 4.3 Configuration

| Flag | llama.cpp | vLLM |
|---|---|---|
| `--backend` | `llama_cpp` (default) | `vllm` |
| `--model` | path to `.gguf` | HF id, e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `--threads`, `--gpu-layer` | used | ignored |
| `--dtype` | — | `float16` on T4 |
| `--max-num-seqs` | — | the engine's in-flight limit; start at 64 |
| `--gpu-memory-utilization` | — | vLLM default 0.9 (one process per GPU) |
| `--max-model-len` | — | 2048 (matches `context_length`) |

vLLM loads Hugging Face weights, not GGUF (its GGUF support is experimental). The two
backends use different model files, and `--model` means "that backend's identifier".

### 4.4 Worker: the §9.9 rule changes, it doesn't go away

§9.9 says `--processors` must equal real ML concurrency, or requests pile up in an
invisible queue. Under vLLM the rule becomes **`--processors` ≤ `--max-num-seqs`**.
Processors beyond the engine's limit wait in vLLM's internal scheduler queue: the same
invisible second queue, just in a new place. Start at `--processors 64`,
`--max-num-seqs 64`, `--queue-size 256`. M3 picks the final values.

There should be no Go code changes. Check two things in M3:
- the worker's gRPC client multiplexes 64 concurrent streams over one connection to the
  ML service;
- `--ml-timeout 60s` still fits once requests are batched.

### 4.5 Packaging

Keep vLLM out of the CPU image. Add `ml/Dockerfile.vllm` and `ml/requirements-vllm.txt`
(`vllm==0.34.0` pinned: the API changes between releases). The llama.cpp image stays
~228MB; the vLLM image will be many GB (CUDA and torch). The image is only needed for the deferred
M4; M2 and M3 run with pip in Colab, so Phase 6 doesn't build it.

---

## 5. Milestones

Each milestone has a prediction, written before the run, and a done check.

### M1 — `grpc.aio` server, llama.cpp only (laptop + kind; no GPU) — ✅ DONE 2026-11-29
- Convert `ml_service.py` to `grpc.aio`. `InferBatch` and `Health` become `async def`.
- Wrap the blocking llama.cpp call in `asyncio.to_thread`, keeping the lock and `should_stop`.
- Move the SIGTERM handler to the asyncio loop (`loop.add_signal_handler`).
- Image `inference-ml:v0.6.0`; bump the tag in `overlays/local`.
- **Done when all three Phase 5 experiments pass unchanged:**
  1. Cancellation: a client with `--timeout 3s`, then a normal request → `Cancelled after
     N tokens`, and the next request waits about 0ms.
  2. `time kubectl delete pod` ≈ 5s.
  3. Pod start shows 0 restarts, and readiness waits for warm-up.
- **Prediction:** no measurable change in latency or behaviour. M1 is a pure refactor;
  any difference is a bug.
- **Result (v0.6.0 on kind):**
  1. Warm cancel: `caller gone` at exactly 3.0s, `Cancelled after 53 tokens` 35ms
     later, next request `waited 0ms`. A cold-model run gave `0 tokens in 7598ms` and a
     4594ms wait: the known gap where prompt processing can't be interrupted, not a
     regression.
  2. `kubectl delete pod`: 1.8s (Phase 5: 4.96s).
  3. 0 restarts, and readiness after warm-up.
- **What we learned (`project_2.md` §4.4):**
  - `grpc.aio` has no `context.is_active()`; a cancel arrives as `CancelledError` at
    the `await`.
  - Cancelling the `await` doesn't stop the `to_thread` worker, so a `threading.Event`
    does that.
  - `asyncio.shield` keeps the work alive long enough to log how far it got.
  - These carry over to M2: vLLM's async generator gets the same `CancelledError`.

### M2 — `VLLMBackend` and `--backend` (Colab T4) — ✅ DONE 2026-11-29
- Add the backend interface; `LlamaCppBackend` wraps the M1 code, `VLLMBackend` uses `AsyncLLM`.
- Add the flags from §4.3 and make `Health.backend` real.
- Colab setup: clone the repo (push `main` first), `pip install vllm==0.34.0`, run
  `ml_service.py --backend vllm`. If the 1.62-generated stubs fail to import with
  Colab's newer `grpcio`, regenerate them there.
- Test with a small Python async gRPC client: 1, 8, 32, 64 concurrent `InferBatch` calls.
- **Done when:**
  - total tok/s at 64 concurrent is within ~30% of the offline 3492;
  - cancelling one call aborts it (vLLM log), and the others are unaffected;
  - SIGTERM exits cleanly within the grace period, and `nvidia-smi` shows the GPU freed.
- **Prediction:** a little below the offline table, because requests arrive over the
  network a few ms apart and not in one call.
- **Built:** `ml/llm/vllm_engine.py` (`VLLMEngine` on `AsyncLLM`) and `--backend
  llama_cpp|vllm`. The llama.cpp path was moved into `_generate_llama()` unchanged.
  `ml/bench_ml.py` sends N concurrent `InferBatch` calls straight to the ML service.
  Not an interface class, as first planned: two engines with an `if` in `InferBatch`
  were enough. Revisit if a third backend appears.
- **Result (vLLM 0.34.0, T4, TinyLlama fp16, `--max-num-seqs 64`, 128 tokens):**

  | In flight | Total tok/s | vs offline (§3) | Latency |
  |---|---|---|---|
  | 1 | 103 | 100% | 1.25s |
  | 8 | 91 ⚠️ | 13% | 8.84s (see below) |
  | 32 | 1798 | 87% | 2.21s |
  | 64 | **3145** | **90%** | 2.56s |

  The rest of the checks:
  - engine ready in 107s, and `Health.backend = vllm`;
  - cancelling 1 of 8 aborted it in vLLM, and the other 7 completed with 0 errors;
  - SIGTERM gave `ML service stopped` and **GPU memory 0 MiB**.

  One replica now does 3145 tok/s, against **19 tok/s** for llama.cpp on the laptop.
  The gRPC + async layer costs ~10% compared with offline `LLM.generate`.
- **Open issue → first M3 item: Triton JIT stalls on the T4.** 8 requests at once
  waited **~4.1s for the first token** (32 at once: 85ms). vLLM logged *"Triton kernel
  JIT compilation during inference"* for four kernels in that window:
  `kernel_unified_attention`, plus the top-p sampler's `_topp_sb_stats`, `_topp_sb_step`
  and `_topp_sb_mask`. Why the T4: it can't run FlashAttention (compute capability
  7.5), so vLLM uses a Triton attention kernel, and Triton compiles a version per new
  input shape class. A **second** batch of 8 in the same process also stalled 3.5s
  before its first token, with no new warnings. The guess is that the monitor warns
  once per kernel name while new shape variants keep compiling; unverified. This is
  why the cancelled request logged `0 tokens in 499ms`: the cancel landed inside the
  stall.

### M3 — Full chain in Colab (T4)
- **First: remove the Triton JIT stalls found in M2.**
  - Add a vLLM warm-up inside the ML service, before it starts listening: concurrent
    batches of several sizes (1, 2, 3, 7, 8, 16, 31, 32, 64), with the production
    sampling settings (temperature 0.7, top-p 0.9).
  - That way the compilation happens while the pod isn't ready yet, not on a user's
    request.
  - Before the change, run `bench_ml.py --levels 8,8,32,8,1,8,16` against a fresh
    server to reproduce the stalls and see whether they repeat.
  - **Done when** the same sweep after warm-up shows a first token in < 200ms at every
    level, with no `jit_monitor` warnings in `ml.log`.
  - **Later, for Kubernetes:** a persistent `TRITON_CACHE_DIR` volume would let
    restarted pods skip the compilation.
  - **✅ Result (2026-11-29, T4).** `--vllm-warmup-sizes` (default
    `1,2,3,7,8,16,31,32,64`; `""` disables) runs before the server listens. Each run
    used its own empty `TRITON_CACHE_DIR`:

    | | A: no warm-up | B: warm-up, empty Triton cache | C: warm-up, B's cache |
    |---|---|---|---|
    | `engine ready` | 99s | 47s | 23s |
    | warm-up | — | 16s | 3s |
    | to `listening` | 120s | ~63s + imports | 40s |
    | first batch of 8: first token | **5957ms** | 61ms | — |
    | JIT warnings after listening | 4 | **0** | 0 |

    - **The stall is one-time per process.** In A, only the first multi-sequence
      batch paid it; the repeated 8s were 48–65ms. M2's second stall (cancel test,
      `max_tokens=512`, new client process) didn't recur in this sweep and wasn't
      re-tested.
    - **Two caches matter, not one.** A → B dropped `engine ready` 99 → 47s through
      vLLM's own compile cache (`~/.cache/vllm`, filled by A). B → C dropped it again,
      47 → 23s, and warm-up 16 → 3s, through the Triton cache, because engine startup
      compiles Triton kernels too.
    - **Estimated fully cold start with warm-up: ~140s** (A's 120s + ~16s or more of
      compilation; not measured). With both caches warm: 40s.
    - **For M4:** warm-up is required; the startupProbe must cover a ~140s cold start;
      and persistent volumes for `TRITON_CACHE_DIR` and `~/.cache/vllm` would cut pod
      startup ~3.5×.
    - **Gap found: an orphaned engine.** The SIGTERM handler is installed only after
      startup. A SIGTERM during vLLM's ~2-minute startup kills Python before
      `shutdown()` can run, and the `EngineCore` child process survives, holding
      13 GB of GPU. A second server then fails with CUDA OOM (seen in run C's first
      attempt). In a container the kernel kills every process when the main one
      exits, so this mainly bites bare processes (Colab). Fix later: install the
      handler before the engine starts.
- Build the Go binaries static (`CGO_ENABLED=0 go build`) on the laptop, upload them,
  and run ML, worker and frontend as background processes in the notebook.
  (Done instead: Colab clones the repo, generates the Go stubs with protoc 3.12.4 +
  protoc-gen-go v1.36.11 + protoc-gen-go-grpc v1.6.0, since `*.pb.go` are gitignored,
  and builds there. The frontend used port 8081, because 8080 is taken on Colab's VM.)
- Sweep `--processors` × `--max-num-seqs` ∈ {1, 16, 64, 128}, with
  `bin/client -n 512 -c <processors>` through the frontend.
- Record total tok/s, p50 and p99 latency, and `worker_queue_depth`.
- **Done when** the table is in `project_2.md` and the defaults are chosen from it.
- **Prediction:** `--processors 1` ≈ 100 tok/s (the batch-1 ceiling); 64 → ~2500–3500
  tok/s; 128 → more throughput for clearly higher p99.
- **✅ Result, step 2 (2026-11-29, T4, full chain: client → frontend → worker → vLLM).**
  The client kept 2×P requests in flight, so the worker queue stayed full and each row
  measures capacity. 128 tokens per request; all 2,976 requests `OK`.

| P (`--processors`) | S (`--max-num-seqs`) | tok/s | p50 | p95 |
|---|---|---|---|---|
| 1 | 64 | 103 | 2.44s | 2.50s |
| 16 | 64 | 1172 | 3.27s | 3.37s |
| 16 | 16 | 1167 | 3.31s | 3.43s |
| **64** | **64** | **2865** | **5.03s** | **5.63s** |
| 64 | 128 | 2868 | 5.01s | 5.51s |
| 128 | 64 | 2931 | 10.19s | 10.97s |
| 64 | 16 | 1166 | 12.68s | 13.63s |
| 128 | 128 | 3881 | 7.77s | 8.32s |

  - **P ≤ S, and in practice P = S.** P > S adds no throughput: 128/64 gave 2931 and
    64/64 2865; 64/16 gave 1166 and 16/16 1167. Instead, the extra requests wait inside
    vLLM and p50 doubles or quadruples. That is §9.9's invisible queue, moved from the
    llama.cpp lock into vLLM's scheduler.
  - **The worker's metrics can't see that queue.** `worker_processors_busy` read P (128
    or 64) in the overloaded rows too, and queue depth looked normal.
  - **128/128 reached 3881 tok/s,** 75% of the offline 5169; the prediction was
    4000–4700. Unmeasured guess: continuous arrival makes vLLM interleave new prefills
    with running decodes, which the offline single wave never did. `bench_ml.py
    --levels 128` would separate vLLM from the frontend/worker hop.
  - **Defaults chosen: P = S = 64** (§9.23 in `project_2.md`): 2865 tok/s with ~2.5s
    per batch. 128/128 gives +35% throughput for +55% p50; it stays available as a
    flag setting for batch-style workloads.
  - **vs llama.cpp:** 2865 tok/s per replica against ~20 tok/s on the laptop, **~143×**
    (target ≥ 100×).

### Deferred to a later version: M4 and M5

Not part of Phase 6. Kept here so the design isn't lost.

### M4 — vLLM on Kubernetes with a GPU (rented VM, a few hours)
- Use a single-node cluster on a GPU VM: k3s or minikube with the NVIDIA device plugin.
  kind's GPU support is awkward, so not kind.
- Add `k8s/overlays/gpu`. Like `overlays/local`, it patches only what differs:
  - the vLLM image and its tag;
  - `--backend vllm` and its flags;
  - `resources.limits: nvidia.com/gpu: 1` on the ML sidecar;
  - the model from an HF cache volume, not `hostPath`;
  - a startupProbe budget ≥ 300s: a cold start is ~140s with warm-up (M3 step 1);
  - persistent volumes for `TRITON_CACHE_DIR` and `~/.cache/vllm`: startup 140s → 40s
    when the caches are warm (M3 step 1);
  - worker `--processors 64` and `--queue-size 256`.
- The base stays unchanged. If the base needs editing for this, the split in §9.22 was
  wrong; record why.
- **Done when** the full chain runs in the cluster, and a rollout replaces the pod with
  no failed requests (minReplicas sized so one replica can serve while the other warms).

### M5 — HPA metric for a batching backend (on the M4 cluster)
- **The problem:** the HPA scales on more than 2 requests *waiting* per pod. With 64
  processors, requests almost never wait, so the queue stays near 0 until the replica is
  already overloaded.
- **Candidate metric:** utilization = `worker_processors_busy` / `--processors`
  (`worker_processors_busy` already exists). Target ~0.7. Add the denominator as a
  `worker_processors` gauge.
- **Caveat measured in M3:** busy/P read 100% both at 64/64 (healthy) and at 128/64
  (overloaded, with requests hidden in vLLM's queue). It is only meaningful when
  P ≤ S is enforced. A better signal may be vLLM's own running/waiting request counts.
- **Done when** a load step makes the HPA scale up before p99 crosses an agreed limit.
  Record the decision as a §9 entry.

---

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| vLLM APIs change between releases (`AsyncLLM` import path, generate signature) | pin `vllm==0.34.0`; check the API in Colab before writing M2 |
| T4 quirks: fp16 only, possibly the older engine path, missing kernels | `dtype=float16`; record the engine path from the startup log; use an L4 if one appears |
| T4 uses Triton attention, which compiles on the fly per shape class: stalls of 3.5–4s at batch 8 (measured, M2) | warm-up over many batch sizes before listening (M3); persistent Triton cache later |
| Colab VMs are temporary (each session reinstalls ~5 min and re-downloads 2.2GB) | pin versions; optionally set `HF_HOME` to a Drive folder |
| Colab's `grpcio` is newer than the stubs (generated with 1.62) | regenerate the stubs in Colab if the import fails; the proto doesn't change |
| Cancellation through `grpc.aio` + `AsyncLLM` may not abort the engine request | verify in M2; fall back to `engine.abort(request_id)` |
| An engine subprocess left behind holds the GPU after SIGTERM | explicit engine shutdown in the signal path; check with `nvidia-smi` |
| ~2 min startup interacts with rollouts and the HPA | longer startupProbe in `overlays/gpu`; minReplicas covers one pod warming |
| The vLLM image is very large, so pulls are slow on M4 | a node-local image cache; pull once per VM |

---

## 7. Out of scope for Phase 6

Streaming responses, prefix caching, multiple models per replica, quantized vLLM models,
the router service (Phase 7) and the gateway (Phase 8). Each is easier once M3's
measurements exist, but none of them is needed to meet §1.

---

## 8. Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-11-28 | Colab for M1–M3; a rented VM only for M4–M5 | the GPU work doesn't need Kubernetes; existing Colab units cover it |
| 2026-11-28 | Phase 6 = M1–M3; M4–M5 move to a later version | gets the backend built and measured first; the Kubernetes GPU work needs a paid VM and builds on M3's numbers |
| 2026-11-28 | T4 (L4 unavailable) | fine for TinyLlama (2.2GB of 16GB); continuous batching shows on any GPU |
| 2026-11-28 | `grpc.aio` instead of a bigger thread pool | it matches `AsyncLLM`; concurrency no longer capped by threads; simpler cancellation |
| 2026-11-28 | HF weights for vLLM, GGUF stays for llama.cpp | vLLM's GGUF support is experimental |
| 2026-11-28 | Separate `Dockerfile.vllm` | keeps the CPU image small; vLLM is only needed where there is a GPU |
