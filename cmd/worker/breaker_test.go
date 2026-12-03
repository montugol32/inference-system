package main

import (
	"errors"
	"testing"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	dto "github.com/prometheus/client_model/go"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
)

type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time          { return c.t }
func (c *fakeClock) advance(d time.Duration) { c.t = c.t.Add(d) }

// newTestBreaker returns a warm breaker (threshold 3, cooldown 10s), the clock,
// and a function reporting the health status last published.
func newTestBreaker(t *testing.T) (*breaker, *fakeClock, func() healthpb.HealthCheckResponse_ServingStatus) {
	t.Helper()
	var last healthpb.HealthCheckResponse_ServingStatus
	m := metrics.NewWorkerMetrics("test")
	b := newBreaker(3, 10*time.Second, func(s healthpb.HealthCheckResponse_ServingStatus) { last = s }, m)
	clock := &fakeClock{t: time.Unix(0, 0)}
	b.now = clock.now
	b.SetWarm()
	return b, clock, func() healthpb.HealthCheckResponse_ServingStatus { return last }
}

var errDown = errors.New("ML down")

func TestNotServingUntilWarm(t *testing.T) {
	var last healthpb.HealthCheckResponse_ServingStatus = -1
	b := newBreaker(3, time.Second, func(s healthpb.HealthCheckResponse_ServingStatus) { last = s },
		metrics.NewWorkerMetrics("test"))
	b.ProbeResult(nil) // closed, but not warm: must not publish SERVING
	if last == healthpb.HealthCheckResponse_SERVING {
		t.Fatal("published SERVING before warm-up")
	}
	b.SetWarm()
	if last != healthpb.HealthCheckResponse_SERVING {
		t.Fatalf("after warm-up: %v, want SERVING", last)
	}
}

func TestProbeFailuresOpenAtThresholdAndOneSuccessCloses(t *testing.T) {
	b, _, status := newTestBreaker(t)
	openCtx := b.OpenCtx()

	b.ProbeResult(errDown)
	b.ProbeResult(errDown)
	if b.IsOpen() || status() != healthpb.HealthCheckResponse_SERVING {
		t.Fatal("opened after 2 failures; threshold is 3")
	}
	b.ProbeResult(errDown)
	if !b.IsOpen() || status() != healthpb.HealthCheckResponse_NOT_SERVING {
		t.Fatal("not open / still SERVING after 3 consecutive probe failures")
	}
	if openCtx.Err() == nil {
		t.Fatal("OpenCtx not cancelled on open: in-flight ML calls would not be cut")
	}
	var pm dto.Metric
	if err := b.m.BreakerOpen.Write(&pm); err != nil {
		t.Fatal(err)
	}
	if got := pm.GetGauge().GetValue(); got != 1 {
		t.Fatalf("worker_breaker_open = %v, want 1", got)
	}

	b.ProbeResult(nil) // opened by the probe: closes on the first success
	if b.IsOpen() || status() != healthpb.HealthCheckResponse_SERVING {
		t.Fatal("still open after a successful probe")
	}
	if b.OpenCtx().Err() != nil {
		t.Fatal("OpenCtx after closing is already cancelled")
	}
}

func TestProbeSuccessResetsTheCount(t *testing.T) {
	b, _, _ := newTestBreaker(t)
	b.ProbeResult(errDown)
	b.ProbeResult(errDown)
	b.ProbeResult(nil) // not consecutive any more
	b.ProbeResult(errDown)
	b.ProbeResult(errDown)
	if b.IsOpen() {
		t.Fatal("opened on non-consecutive failures")
	}
}

func TestRequestFailuresOpenAndCooldownPreventsFlapping(t *testing.T) {
	b, clock, status := newTestBreaker(t)
	for i := 0; i < 3; i++ {
		b.ProbeResult(nil) // Health keeps answering...
		b.RequestResult(errDown)
	}
	if !b.IsOpen() {
		t.Fatal("3 consecutive request failures did not open the breaker")
	}

	// ...so the next probe succeeds, but within the cooldown it must stay open.
	clock.advance(5 * time.Second)
	b.ProbeResult(nil)
	if !b.IsOpen() || status() != healthpb.HealthCheckResponse_NOT_SERVING {
		t.Fatal("closed during cooldown: would flap open/closed every probe")
	}
	clock.advance(6 * time.Second)
	b.ProbeResult(nil)
	if b.IsOpen() {
		t.Fatal("still open after the cooldown and a successful probe")
	}
}

func TestRequestSuccessResetsRequestCount(t *testing.T) {
	b, _, _ := newTestBreaker(t)
	b.RequestResult(errDown)
	b.RequestResult(errDown)
	b.RequestResult(nil)
	b.RequestResult(errDown)
	b.RequestResult(errDown)
	if b.IsOpen() {
		t.Fatal("opened on non-consecutive request failures")
	}
}
