# Release Checklist: first release

**Prepared:** 2026-12-06 · **Status:** decisions taken and applied; ready for the
release steps (§6). No push, tag or GitHub release has been made.

Legend: ✅ done and verified · ⚠️ needs your decision · ⬜ to do at release time

---

## 1. Decisions (all taken 2026-12-06: the recommendations were accepted)

| # | Item | Decision | Outcome |
|---|---|---|---|
| D1 | Version number | **`v0.8.0`** (pre-1.0: dev credentials, single-machine deployment). Image tags stay per service | ⬜ tag at release |
| D2 | `k8s/kind-cluster.yaml` hard-coded `/home/montu/…/ml/models` | Fix before release | ✅ The file is now a template (no path, no username); `scripts/kind-up.sh` fills in this checkout's `ml/models` and the host port. Verified on a throwaway cluster (`CLUSTER_NAME=kindup-check HOST_PORT=28080`): both workers see the model at `/models`, 30080 → 28080 mapped; then deleted, and the kubectl context restored. Your `inference` cluster was not touched. The old path remains in git history |
| D3 | Token quota on 504/499 | Ship as documented | ✅ README "Known limitations", `project_2.md` §10.5 item 3 |
| D4 | `alpine:latest`, root containers | Ship as documented (dev/laptop release) | ✅ README "Known limitations", `project_2.md` §10.5 item 8 |
| D5 | Docker Compose stack | Run once before tagging | ✅ With kind stopped: 7 containers up in 112 s; first request after the workers' warm-up (27.6 s); one request 7.4 s of compute; 30 requests at 10 in flight → 24 OK, 6 cancelled by the client's 70 s timeout while queued on 3 CPU workers (p50 47.8 s; expected saturation, not a defect). README now mentions the warm-up wait. kind restarted afterwards: every pod in every namespace ready in ~2 min; integration test 30 / 30 again |
| D6 | Commit the release-prep changes | One "Release preparation" commit | ✅ committed (see `git log`) |

## 2. Verified (2026-12-06)

| Check | Result |
|---|---|
| ✅ Unit and regression tests | `go vet ./...` clean; `go test -race ./...`: all 4 packages pass, run from the main checkout and from a fresh clone. Mutation checks done for the key-leak, reservation and per-key-state tests |
| ✅ Integration tests (`scripts/integration-test.sh`) | **30 / 30 pass** against a deployment made from a fresh clone: TLS (HTTPS ok, plain HTTP refused, untrusted client refused, TLS 1.3), 401s, completion with `usage`, 7 validation cases never reaching the frontend, 504, burst 5 × 200 / 15 × 429 with headers, quota charged to exactly 20 then 429, another key unaffected, `key_id` metrics, key absent from metrics and logs, revocation in 47 s without restart |
| ✅ Fresh-clone reproducibility | `git clone` → build, vet, race tests, kustomize render, all 4 images built from the clone (121 s, cached base layers), app torn down and redeployed with the README steps: all pods ready in 76 s, 0 restarts; the README `curl` returns a completion |
| ✅ Not covered by the fresh-clone check | A full cluster rebuild: `scripts/kind-up.sh` was verified on a separate cluster (D2), but the app was not deployed there; and the Helm installs of Prometheus, prometheus-adapter and Grafana (charts are local files in `~/charts`; commands in `project_2.md` §6.5) |
| ✅ Secrets | No API key, private key or `secrets/` file anywhere in git history; `secrets/` is gitignored and now also in `.dockerignore` |
| ✅ Test credentials removed | Cluster and checkout now hold one key (`dev-1`, plaintext only in `secrets/dev-1.key`, mode 0600) and a new dev CA. Old test keys, plaintext copies and the clone are deleted; integration-test keys are revoked by the script |
| ✅ Temporary artifacts removed | Intermediate gateway images v0.8.2 and v0.8.3 (the broken build) deleted locally and on the kind nodes; v0.8.1 kept as the rollback image |

## 3. Release-prep changes (committed in the release-preparation commit)

| File | Change |
|---|---|
| `scripts/api-keys.sh`, `scripts/make-dev-certs.sh` | **Executable bit fixed** (staged). They were committed as 644 because `core.fileMode=false`; a fresh clone could not run them. Found by the fresh-clone check |
| `scripts/integration-test.sh` | New: the 30 end-to-end checks; `make integration-test` |
| `scripts/kind-up.sh`, `k8s/kind-cluster.yaml` | New script; the config is now a template (D2) |
| `.dockerignore` | `secrets/` excluded from build contexts (the Go builder stage copied the dev CA key into the build cache) |
| `Makefile` | `build` adds the gateway and no longer needs `protoc`; `clean` no longer deletes the committed `*.pb.go`; removed targets that could not work (`--worker` flag, `pkills` typo, `:latest` images); `integration-test` target |
| `cmd/` (7 files) | Comments only: trimmed restating comments and "before step 7…" history; 37 lines fewer. Verified: the only non-comment diff is gofmt alignment |
| `README.md` | Rewritten for the release: diagram with the gateway, Kubernetes quick start with keys and TLS, the API and error table, gateway flags, missing frontend and worker flags (Phase 7), known limitations, deferred features, docs index |
| `BENCHMARKS.md` | New: every measured number with environment, method and source |
| `project_2.md` | Architecture diagram and request lifecycle with the gateway, trace tree from the gateway, §10.5 release limitations, doc tree |
| `claude.md` | Current state through Phase 8; next step: release preparation |
| `RELEASE_CHECKLIST.md` | This file |

## 4. Known limitations shipped (documented in README and `project_2.md` §10.4–10.5)

Limits in memory (reset on restart; N× with replicas) · ~1 min for key and certificate
changes · dev CA and local key file only · no per-IP limits · 504/499 not charged
(D3) · plaintext inside the cluster · single model, no streaming · kind setup tied to
one laptop (D2) · empty completions for ~⅓ of short prompts · slow first request on a
cold model · slow (not failing) pods keep their share of traffic.

## 5. Deferred features (not in this release)

vLLM on Kubernetes with a GPU (M4–M5) · Gateway API / Envoy Gateway (8.5, skipped) ·
shared rate limits (Redis) · streaming · router service · latency-aware routing ·
`grpc.health.v1` in the ML service · OAuth/JWT · mTLS.

## 6. Release steps (after your approval)

1. ✅ D1–D6 resolved; `make test` and `make integration-test` pass after them.
2. ✅ Release-prep changes committed.
3. ⬜ Push `main` to `origin`. It is **26 commits ahead**, and nothing since Phase 7 has
   been pushed.
4. ⬜ Tag: `git tag -a v0.8.0 -m "…"` and `git push origin v0.8.0`.
5. ⬜ `gh release create v0.8.0 --notes-file …` with the notes below. No binaries
   attached: images are built locally (no registry).

### Draft release notes

> **v0.8.0: public API gateway**
>
> A distributed LLM inference service (Go orchestration, Python model execution) with a
> public HTTPS/JSON API.
>
> - `POST /v1/completions` through a new gateway: API keys stored as SHA-256 hashes and
>   revocable without a restart; per-key requests per minute and daily token quotas
>   (429 with `Retry-After` and `X-RateLimit-*`); validation at the edge; TLS; clear
>   400/401/429/503/504 errors with request ids.
> - Observability from the edge: traces start at the gateway; `key_id` in logs, spans
>   and metrics (never the key); a per-key Grafana row.
> - Measured: ~3 ms gateway overhead at p50; exact rate-limit and quota accounting;
>   revocation in ~1 min. See `BENCHMARKS.md`.
> - Runs on a local kind cluster (`README.md` quick start) or Docker Compose (internal
>   stack only). Development credentials only; see Known limitations in the README.
