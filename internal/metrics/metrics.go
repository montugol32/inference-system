// Package metrics exposes Prometheus instrumentation for the inference services.
//
// Each process serves its own /metrics endpoint on a private registry; the
// worker_id label lets a scraper tell replicas apart behind the frontend.
package metrics

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promauto"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Buckets sized for CPU-bound LLM inference, where one request costs seconds
// rather than the milliseconds the client library defaults assume.
var (
	queueWaitBuckets = []float64{0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60}
	inferBuckets     = []float64{0.5, 1, 2.5, 5, 7.5, 10, 15, 20, 30, 60}
	e2eBuckets       = []float64{0.5, 1, 2.5, 5, 7.5, 10, 15, 30, 60, 90}
)

// Outcome labels for WorkerMetrics.Completed.
const (
	OutcomeOK          = "ok"
	OutcomeCancelled   = "cancelled"
	OutcomeInferError  = "infer_error"
	OutcomeModelError  = "model_error"
	OutcomeEmptyResult = "empty_result"
	// The worker's own --ml-timeout fired while the caller was still waiting: the
	// ML service is stuck, not the caller impatient (Phase 7.5; was "cancelled").
	OutcomeMLTimeout = "ml_timeout"
	// Failed fast because the ML circuit breaker was open (Phase 7.5).
	OutcomeBreakerOpen = "breaker_open"
)

func newRegistry() *prometheus.Registry {
	reg := prometheus.NewRegistry()
	reg.MustRegister(
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
	)
	return reg
}

// WorkerMetrics instruments the bounded queue and the processor pool.
type WorkerMetrics struct {
	registry *prometheus.Registry
	workerID string

	QueueCapacity  prometheus.Gauge
	Enqueued       prometheus.Counter
	Rejected       prometheus.Counter
	ProcessorsBusy prometheus.Gauge
	Completed      *prometheus.CounterVec
	QueueWait      prometheus.Histogram
	InferDuration  prometheus.Histogram
	// ML circuit breaker (Phase 7.5): 1 while open, and transitions by target state.
	BreakerOpen        prometheus.Gauge
	BreakerTransitions *prometheus.CounterVec
}

func NewWorkerMetrics(workerID string) *WorkerMetrics {
	reg := newRegistry()
	f := promauto.With(reg)
	lbl := prometheus.Labels{"worker_id": workerID}

	m := &WorkerMetrics{
		registry: reg,
		workerID: workerID,
		QueueCapacity: f.NewGauge(prometheus.GaugeOpts{
			Name:        "worker_queue_capacity",
			Help:        "Configured bounded queue capacity.",
			ConstLabels: lbl,
		}),
		Enqueued: f.NewCounter(prometheus.CounterOpts{
			Name:        "worker_requests_enqueued_total",
			Help:        "Requests accepted onto the queue.",
			ConstLabels: lbl,
		}),
		Rejected: f.NewCounter(prometheus.CounterOpts{
			Name:        "worker_requests_rejected_total",
			Help:        "Requests rejected because the queue was full (backpressure).",
			ConstLabels: lbl,
		}),
		ProcessorsBusy: f.NewGauge(prometheus.GaugeOpts{
			Name:        "worker_processors_busy",
			Help:        "Processor goroutines currently running inference.",
			ConstLabels: lbl,
		}),
		Completed: f.NewCounterVec(prometheus.CounterOpts{
			Name:        "worker_requests_completed_total",
			Help:        "Requests that left the queue, by terminal outcome.",
			ConstLabels: lbl,
		}, []string{"outcome"}),
		QueueWait: f.NewHistogram(prometheus.HistogramOpts{
			Name:        "worker_queue_wait_seconds",
			Help:        "Time a request spent queued before a processor picked it up.",
			Buckets:     queueWaitBuckets,
			ConstLabels: lbl,
		}),
		InferDuration: f.NewHistogram(prometheus.HistogramOpts{
			Name:        "worker_inference_duration_seconds",
			Help:        "Time spent in the InferBatch call to the paired ML service.",
			Buckets:     inferBuckets,
			ConstLabels: lbl,
		}),
		BreakerOpen: f.NewGauge(prometheus.GaugeOpts{
			Name:        "worker_breaker_open",
			Help:        "1 while the ML circuit breaker is open (the pod reports NOT_SERVING).",
			ConstLabels: lbl,
		}),
		BreakerTransitions: f.NewCounterVec(prometheus.CounterOpts{
			Name:        "worker_breaker_transitions_total",
			Help:        "ML circuit breaker state changes, by the state entered.",
			ConstLabels: lbl,
		}, []string{"to"}),
	}

	// Pre-create outcome series so a scraper sees 0 rather than a missing series
	// before the first failure of each kind happens.
	for _, o := range []string{OutcomeOK, OutcomeCancelled, OutcomeInferError, OutcomeModelError,
		OutcomeEmptyResult, OutcomeMLTimeout, OutcomeBreakerOpen} {
		m.Completed.WithLabelValues(o)
	}
	for _, to := range []string{"open", "closed"} {
		m.BreakerTransitions.WithLabelValues(to)
	}
	return m
}

// SetQueueDepthSource registers queue depth as a GaugeFunc reading straight from
// the queue. Sourcing it from the queue rather than incrementing a gauge at each
// call site means the metric cannot drift out of sync with the real depth.
func (m *WorkerMetrics) SetQueueDepthSource(depth func() int64) {
	m.registry.MustRegister(prometheus.NewGaugeFunc(
		prometheus.GaugeOpts{
			Name:        "worker_queue_depth",
			Help:        "Requests currently waiting in the bounded queue.",
			ConstLabels: prometheus.Labels{"worker_id": m.workerID},
		},
		func() float64 { return float64(depth()) },
	))
}

func (m *WorkerMetrics) Registry() *prometheus.Registry { return m.registry }

// FrontendMetrics instruments routing and retry behaviour.
type FrontendMetrics struct {
	registry *prometheus.Registry

	Requests *prometheus.CounterVec // by outcome
	Attempts *prometheus.CounterVec // by worker + result, one per forward attempt
	Retries  prometheus.Counter
	Latency  prometheus.Histogram
}

func NewFrontendMetrics() *FrontendMetrics {
	reg := newRegistry()
	f := promauto.With(reg)

	return &FrontendMetrics{
		registry: reg,
		Requests: f.NewCounterVec(prometheus.CounterOpts{
			Name: "frontend_requests_total",
			Help: "Client requests, by terminal outcome.",
		}, []string{"outcome"}),
		Attempts: f.NewCounterVec(prometheus.CounterOpts{
			Name: "frontend_worker_attempts_total",
			Help: "Forward attempts to a worker, by worker and result.",
		}, []string{"worker", "result"}),
		Retries: f.NewCounter(prometheus.CounterOpts{
			Name: "frontend_retries_total",
			Help: "Retries triggered by a worker shedding load (ResourceExhausted).",
		}),
		Latency: f.NewHistogram(prometheus.HistogramOpts{
			Name:    "frontend_request_duration_seconds",
			Help:    "End-to-end request duration as observed by the frontend.",
			Buckets: e2eBuckets,
		}),
	}
}

func (m *FrontendMetrics) Registry() *prometheus.Registry { return m.registry }

// GatewayMetrics instruments the public API (Phase 8). Every label has a small,
// fixed set of values: status is an HTTP code, reason one of the gateway's
// rejection reasons. Never a message, a prompt or a request id: each distinct
// label value is a new time series in Prometheus.
type GatewayMetrics struct {
	registry *prometheus.Registry

	Requests *prometheus.CounterVec // by HTTP status and key_id, incl. 499 (client went away)
	Rejected *prometheus.CounterVec // rejected at the edge, by reason
	Latency  prometheus.Histogram   // forwarded requests only, any outcome
	Tokens   *prometheus.CounterVec // generated tokens, by key_id

	KeysLoaded      prometheus.Gauge   // API keys in the current set
	KeyReloadErrors prometheus.Counter // reloads that failed (the previous keys stayed)
	KeyLastReloadOK prometheus.Gauge   // unix time of the last successful load
}

func NewGatewayMetrics() *GatewayMetrics {
	reg := newRegistry()
	f := promauto.With(reg)

	return &GatewayMetrics{
		registry: reg,
		Requests: f.NewCounterVec(prometheus.CounterOpts{
			Name: "gateway_requests_total",
			Help: "Completion requests, by HTTP status (499: the client went away) and API key id (none: no valid key).",
		}, []string{"status", "key_id"}),
		Rejected: f.NewCounterVec(prometheus.CounterOpts{
			Name: "gateway_rejected_total",
			Help: "Requests rejected at the edge before reaching the frontend, by reason.",
		}, []string{"reason"}),
		// Rejections are left out: they take microseconds and would drag the
		// distribution toward zero, hiding the cost of real requests.
		Latency: f.NewHistogram(prometheus.HistogramOpts{
			Name:    "gateway_request_duration_seconds",
			Help:    "Duration of requests forwarded to the frontend, as observed by the gateway.",
			Buckets: e2eBuckets,
		}),
		Tokens: f.NewCounterVec(prometheus.CounterOpts{
			Name: "gateway_tokens_total",
			Help: "Tokens generated for completed requests, by API key id.",
		}, []string{"key_id"}),
		KeysLoaded: f.NewGauge(prometheus.GaugeOpts{
			Name: "gateway_api_keys",
			Help: "API keys in the gateway's current key set.",
		}),
		KeyReloadErrors: f.NewCounter(prometheus.CounterOpts{
			Name: "gateway_api_keys_reload_errors_total",
			Help: "Failed reloads of the API key file; the previous keys stay in use.",
		}),
		KeyLastReloadOK: f.NewGauge(prometheus.GaugeOpts{
			Name: "gateway_api_keys_last_reload_success_timestamp_seconds",
			Help: "Unix time of the last successful load of the API key file.",
		}),
	}
}

func (m *GatewayMetrics) Registry() *prometheus.Registry { return m.registry }

// Serve starts an HTTP server exposing reg at /metrics on addr. Failures are
// logged rather than fatal: losing metrics must not take inference down.
func Serve(addr string, reg *prometheus.Registry) *http.Server {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(reg, promhttp.HandlerOpts{}))
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})

	srv := &http.Server{Addr: addr, Handler: mux}
	go func() {
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Error("metrics server error", "addr", addr, "error", err)
		}
	}()
	slog.Info("metrics listening", "addr", addr)
	return srv
}

// Shutdown stops the metrics server without blocking shutdown for long.
func Shutdown(srv *http.Server) {
	if srv == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}
