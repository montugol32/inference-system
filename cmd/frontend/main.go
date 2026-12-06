package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/montugol32/inference-system/internal/logging"
	"github.com/montugol32/inference-system/internal/metrics"
	"github.com/montugol32/inference-system/internal/tracing"
	pb "github.com/montugol32/inference-system/proto/inference"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc/filters"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	// Registers the least_request_experimental policy; without this import gRPC
	// rejects a service config that names it.
	_ "google.golang.org/grpc/balancer/leastrequest"
	// Registers client-side health checking (the healthCheckConfig below).
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	_ "google.golang.org/grpc/health"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
)

var (
	port         = flag.Int("port", 8080, "Frontend server port")
	metricsPort  = flag.Int("metrics-port", 9100, "HTTP port serving /metrics")
	target       = flag.String("target", "dns:///localhost:50051", "gRPC target. dnspoll:///inference-pair:50051 re-resolves on a timer (Kubernetes); dns:/// is grpc's resolver")
	maxAttempts  = flag.Int("max-attempts", 3, "Max attempts to send a request to a worker")
	requestTO    = flag.Duration("request-timeout", 90*time.Second, "Overall deadline for a client request, across all retries")
	drainTimeout = flag.Duration("drain-timeout", 30*time.Second, "Max time to drain in-flight requests on shutdown")
	// How the frontend picks a worker for each call (Phase 7.4). round_robin takes
	// turns and ignores load; least_request sends to the worker with fewer calls in
	// flight from this frontend, i.e. its queue plus its running request.
	lbPolicy = flag.String("lb-policy", "round_robin", "Load-balancing policy: round_robin | least_request")
	// least_request samples this many workers at random, WITH replacement, and picks
	// the least loaded. With 2 workers and the default of 2, half the picks sample
	// the same worker twice and are effectively random; 10 makes that ~0.2%.
	lbChoiceCount = flag.Int("lb-choice-count", 10, "least_request: workers sampled per pick (2-10)")
	// For dnspoll:/// targets: how often the worker name is re-resolved, i.e. how
	// soon a scaled-up pod starts receiving traffic.
	resolveInterval = flag.Duration("resolve-interval", 10*time.Second, "dnspoll targets: DNS re-resolution interval")
)

type Frontend struct {
	pb.UnimplementedInferenceServiceServer
	client  pb.InferenceServiceClient
	metrics *metrics.FrontendMetrics
}

// shouldTryNextWorker reports whether err means "this worker can't take it, but
// another might" — as opposed to a genuine failure the client should see.
func shouldTryNextWorker(err error) bool {
	switch status.Code(err) {
	case codes.ResourceExhausted: // worker queue full — shedding load
		return true
	case codes.Unavailable: // worker down or restarting
		return true
	default:
		return false
	}
}

func (f *Frontend) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	startTime := time.Now()
	// Shadows the log package on purpose: every line here carries request_id, and
	// a leftover log.Printf in this function would no longer compile.
	log := slog.With("request_id", req.RequestId)
	log.InfoContext(ctx, "request received")
	// Makes the trace findable in Jaeger by request id (Tags: request_id=...), the
	// bridge from a log line or a client error to the full trace.
	trace.SpanFromContext(ctx).SetAttributes(attribute.String("request_id", req.RequestId))

	// One deadline covers every attempt, so retries can't extend past what the
	// client agreed to wait.
	ctx, cancel := context.WithTimeout(ctx, *requestTO)
	defer cancel()

	var lastErr error
	// Whether any attempt reached a worker that was busy. Without one, every
	// attempt found no worker at all: that is "unavailable", not "overloaded".
	sawBusy := false
	for i := 0; i < *maxAttempts; i++ {
		if ctx.Err() != nil {
			f.metrics.Requests.WithLabelValues("cancelled").Inc()
			return nil, status.Errorf(codes.Canceled, "request cancelled: %v", ctx.Err())
		}

		var p peer.Peer
		resp, err := f.client.Predict(ctx, req, grpc.Peer(&p))

		addr := "unknown"
		if p.Addr != nil {
			addr = p.Addr.String()
		}
		if err == nil {
			f.metrics.Attempts.WithLabelValues(addr, "ok").Inc()
			f.metrics.Requests.WithLabelValues("ok").Inc()
			elapsed := time.Since(startTime)
			f.metrics.Latency.Observe(elapsed.Seconds())
			log.InfoContext(ctx, "request completed",
				"total_ms", elapsed.Milliseconds(), "worker_id", resp.WorkerId, "peer", addr, "attempts", i+1)
			return resp, nil
		}
		code := status.Code(err)
		f.metrics.Attempts.WithLabelValues(addr, code.String()).Inc()
		lastErr = err

		if !shouldTryNextWorker(err) {
			f.metrics.Requests.WithLabelValues("error").Inc()
			log.ErrorContext(ctx, "request failed",
				"peer", addr, "code", code.String(), "attempt", i+1, "error", err)
			return nil, err
		}

		if code == codes.ResourceExhausted {
			sawBusy = true
		}
		f.metrics.Retries.Inc()
		log.WarnContext(ctx, "worker shed request, trying next",
			"peer", addr, "code", code.String(), "attempt", i+1, "max_attempts", *maxAttempts)
	}

	// Every attempt failed. If any reached a busy worker, the pool is saturated:
	// ResourceExhausted tells the client to back off. If none did, no worker was
	// reachable at all: Unavailable. Before Phase 8.1 step 7 both were reported
	// as ResourceExhausted, so the gateway told clients "busy, retry later" when
	// there were no workers.
	if !sawBusy {
		f.metrics.Requests.WithLabelValues("unavailable").Inc()
		log.WarnContext(ctx, "no worker available, rejecting", "max_attempts", *maxAttempts)
		return nil, status.Errorf(codes.Unavailable,
			"no worker available after %d attempts, last error: %v", *maxAttempts, lastErr)
	}
	f.metrics.Requests.WithLabelValues("exhausted").Inc()
	log.WarnContext(ctx, "all attempts shed, rejecting", "max_attempts", *maxAttempts)
	return nil, status.Errorf(codes.ResourceExhausted,
		"all %d attempts shed, last error: %v", *maxAttempts, lastErr)
}

// lbServiceConfig returns the gRPC service config for calls to the workers: the
// load-balancing policy, plus client-side health checking (Phase 7.5). With it,
// gRPC watches each worker's grpc.health.v1 status for service "" over a stream
// and skips workers that report NOT_SERVING, e.g. one whose ML breaker opened,
// within milliseconds instead of waiting for Kubernetes readiness and DNS.
func lbServiceConfig(policy string, choiceCount int) (string, error) {
	const health = `"healthCheckConfig": {"serviceName": ""}`
	switch policy {
	case "round_robin":
		return `{"loadBalancingConfig": [{"round_robin":{}}], ` + health + `}`, nil
	case "least_request":
		if choiceCount < 2 || choiceCount > 10 {
			return "", fmt.Errorf("--lb-choice-count must be 2-10, got %d", choiceCount)
		}
		return fmt.Sprintf(`{"loadBalancingConfig": [{"least_request_experimental":{"choiceCount":%d}}], %s}`,
			choiceCount, health), nil
	default:
		return "", fmt.Errorf("unknown --lb-policy %q (want round_robin or least_request)", policy)
	}
}

func main() {
	flag.Parse()
	logging.Setup("frontend")
	serviceConfig, err := lbServiceConfig(*lbPolicy, *lbChoiceCount)
	if err != nil {
		logging.Fatal("invalid load-balancing flags", "error", err)
	}
	shutdownTracing := tracing.Setup(context.Background(), "frontend")

	conn, err := grpc.NewClient(
		*target,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultServiceConfig(serviceConfig),
		// Makes dnspoll:/// targets available to this client (see resolver.go).
		grpc.WithResolvers(&dnsPollBuilder{interval: *resolveInterval}),
		grpc.WithIdleTimeout(0),
		// A client span per call to a worker, and the traceparent header that makes
		// the worker's spans children of ours.
		grpc.WithStatsHandler(otelgrpc.NewClientHandler()),
	)
	if err != nil {
		logging.Fatal("failed to create client", "target", *target, "error", err)
	}
	conn.Connect()
	m := metrics.NewFrontendMetrics()
	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	// create frontend service
	frontend := &Frontend{
		client:  pb.NewInferenceServiceClient(conn),
		metrics: m,
	}

	// grpc server
	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		logging.Fatal("failed to listen", "port", *port, "error", err)
	}
	// A server span per incoming request: the root of each trace.
	grpsServer := grpc.NewServer(grpc.StatsHandler(otelgrpc.NewServerHandler(
		otelgrpc.WithFilter(filters.Not(filters.HealthCheck())))))
	pb.RegisterInferenceServiceServer(grpsServer, frontend)

	go handleShutdown(grpsServer, metricsSrv)

	slog.Info("frontend listening", "port", *port, "metrics_port", *metricsPort,
		"target", *target, "lb_policy", *lbPolicy, "max_attempts", *maxAttempts)

	if err := grpsServer.Serve(lis); err != nil {
		logging.Fatal("failed to serve", "error", err)
	}
	// Serve returns after the drain: flush the spans still buffered for export.
	flushCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := shutdownTracing(flushCtx); err != nil {
		slog.Warn("tracing flush failed", "error", err)
	}
	slog.Info("frontend stopped")
}

func handleShutdown(grpcServer *grpc.Server, metricsSrv *http.Server) {
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	sig := <-sigCh

	slog.Info("shutdown: signal received, draining in-flight requests",
		"signal", sig.String(), "drain_timeout", drainTimeout.String())

	drained := make(chan struct{})
	go func() {
		grpcServer.GracefulStop()
		close(drained)
	}()

	select {
	case <-drained:
		slog.Info("shutdown: all in-flight requests completed")
	case <-time.After(*drainTimeout):
		slog.Warn("shutdown: drain timed out, forcing stop", "drain_timeout", drainTimeout.String())
		grpcServer.Stop()
	}

	metrics.Shutdown(metricsSrv)
}
