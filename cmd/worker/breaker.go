package main

import (
	"context"
	"log/slog"
	"sync"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
)

// breaker is a circuit breaker on this pod's ML service (Phase 7.5).
//
// Two inputs count failures, each with its own consecutive counter:
//   - active: an ML Health probe every few seconds. A frozen model can't answer,
//     so this opens the breaker in ~interval*threshold (6s by default) whether or
//     not any traffic is flowing. A busy model still answers: Health runs on the
//     asyncio loop while generation runs in a thread (measured <=9ms in Phase 6).
//   - passive: ML request failures (unavailable, internal, the worker's own ML
//     timeout). These catch a model that answers Health but fails inference. A
//     caller cancelling is never a failure.
//
// While open, the pod reports NOT_SERVING on health service "" (the frontend's
// client-side health checking stops picking it at once, and the readiness probe
// takes it out of the Service), new and queued requests fail fast with
// Unavailable so the frontend retries them elsewhere, and the in-flight ML call
// is cancelled through OpenCtx.
//
// It closes on a successful probe. If it was opened by request failures (Health
// kept answering), it first stays open for cooldown, or it would close again on
// the next probe and flap.
type breaker struct {
	threshold int
	cooldown  time.Duration
	now       func() time.Time // replaceable in tests

	setServing func(healthpb.HealthCheckResponse_ServingStatus)
	m          *metrics.WorkerMetrics

	mu            sync.Mutex
	probeFails    int
	requestFails  int
	open          bool
	openedAt      time.Time
	openedByProbe bool
	warm          bool
	// openCtx is cancelled when the breaker opens; a fresh one starts when it
	// closes. ML calls tie their own cancel to it with context.AfterFunc.
	openCtx    context.Context
	openCancel context.CancelFunc
}

func newBreaker(threshold int, cooldown time.Duration,
	setServing func(healthpb.HealthCheckResponse_ServingStatus), m *metrics.WorkerMetrics) *breaker {
	b := &breaker{threshold: threshold, cooldown: cooldown, now: time.Now, setServing: setServing, m: m}
	b.openCtx, b.openCancel = context.WithCancel(context.Background())
	return b
}

// SetWarm marks warm-up done. The pod serves only when warm AND closed, so the
// breaker can never mark a pod ready before its first inference succeeded.
func (b *breaker) SetWarm() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.warm = true
	b.publishLocked()
}

func (b *breaker) IsOpen() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.open
}

// OpenCtx is cancelled the moment the breaker opens.
func (b *breaker) OpenCtx() context.Context {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.openCtx
}

func (b *breaker) ProbeResult(err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err != nil {
		b.probeFails++
		if !b.open && b.probeFails >= b.threshold {
			b.openLocked(true, "ML health probe failed", b.probeFails, err)
		}
		return
	}
	b.probeFails = 0
	if b.open && (b.openedByProbe || b.now().Sub(b.openedAt) >= b.cooldown) {
		b.closeLocked()
	}
}

func (b *breaker) RequestResult(err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err != nil {
		b.requestFails++
		if !b.open && b.requestFails >= b.threshold {
			b.openLocked(false, "ML requests failed", b.requestFails, err)
		}
		return
	}
	b.requestFails = 0
}

func (b *breaker) openLocked(byProbe bool, reason string, fails int, err error) {
	b.open, b.openedAt, b.openedByProbe = true, b.now(), byProbe
	b.openCancel() // cancels in-flight ML calls
	b.m.BreakerOpen.Set(1)
	b.m.BreakerTransitions.WithLabelValues("open").Inc()
	slog.Warn("breaker open", "reason", reason, "consecutive_failures", fails, "error", err.Error())
	b.publishLocked()
}

func (b *breaker) closeLocked() {
	openFor := b.now().Sub(b.openedAt)
	b.open, b.probeFails, b.requestFails = false, 0, 0
	b.openCtx, b.openCancel = context.WithCancel(context.Background())
	b.m.BreakerOpen.Set(0)
	b.m.BreakerTransitions.WithLabelValues("closed").Inc()
	slog.Info("breaker closed", "open_ms", openFor.Milliseconds())
	b.publishLocked()
}

func (b *breaker) publishLocked() {
	if b.warm && !b.open {
		b.setServing(healthpb.HealthCheckResponse_SERVING)
	} else {
		b.setServing(healthpb.HealthCheckResponse_NOT_SERVING)
	}
}

// runProbes calls probe every interval, each bounded by timeout, until ctx ends.
func (b *breaker) runProbes(ctx context.Context, interval, timeout time.Duration, probe func(context.Context) error) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		pctx, cancel := context.WithTimeout(ctx, timeout)
		err := probe(pctx)
		cancel()
		if ctx.Err() == nil { // not shutting down
			b.ProbeResult(err)
		}
	}
}
