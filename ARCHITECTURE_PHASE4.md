# Architecture Snapshot — Post Phase 4 (ARCHIVED)

**Type:** Point-in-time snapshot — superseded
**Written:** 2026-07-16
**Folded into `project_2.md`:** 2026-09-19
**Status:** ⚠️ Do not use as a reference. `project_2.md` is the source of truth.

---

## Why this file is now a stub

This snapshot existed for one job: to capture a clean "before" state right after
Phase 4 landed, so the next phase had something to diff against. That job is done.

Phase 4 is complete and `project_2.md` has been brought up to date (v0.5.0), which
means keeping the full text here would create exactly the thing `claude.md` warns
against — **two documents describing the same system, drifting apart.** The content
was not discarded; it was moved. Full original text is in git history:

```bash
git show b5b30dd:ARCHITECTURE_PHASE4.md
```

## Where each section went

| Original section | Now lives in `project_2.md` |
|---|---|
| §1 What Phase 4 delivered | §7, Phase 4 table (all ✅) |
| §2 High-level architecture | §2.1 architecture diagram |
| §3 Request lifecycle | §2.4 current request lifecycle |
| §4.1 `--processors` must match ML concurrency | §9.9 |
| §4.2 Queue depth is read, not tracked | §9.10 |
| §4.3 Retry scoped to shed errors | §9.11 |
| §4.4 Shutdown ordering vs `GracefulStop` | §9.12 |
| §4.5 Metrics are per-process | §9.13 |
| §5 Docker compose surface | §2.2 service map |
| §6 What's still not real | §10.2 gaps |
| §7 Next phase (dynamic batcher) | **Cancelled** — see §9.8 |

## The one thing that changed, not just moved

§7 of the original named the **dynamic batcher** as the next phase. That was
cancelled on 2026-09-19: `generate_batch()` runs prompts sequentially behind a single
model lock, so Go-side batching would have added latency without adding throughput.
Batching returns as a property of vLLM's continuous batching instead. The reasoning is
recorded in `project_2.md` §9.8.

The order is now **Phase 5 Kubernetes → Phase 6 vLLM**, because Kubernetes is
unblocked on current hardware and vLLM is not (no GPU on this box).

---

*This file can be deleted at any time — nothing references it.*
