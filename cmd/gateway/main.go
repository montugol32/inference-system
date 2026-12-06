package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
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
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

var (
	port        = flag.Int("port", 8443, "HTTP port of the public API")
	metricsPort = flag.Int("metrics-port", 9100, "HTTP port serving /metrics (kept off the public port)")
	target      = flag.String("target", "dns:///localhost:8080", "gRPC target of the frontend (Kubernetes: dns:///frontend:8080)")
	// Must match the workers' --max-tokens (128 in k8s/base/deployment.yaml), or
	// the workers silently cap what the edge accepted.
	maxTokensLimit = flag.Int("max-tokens-limit", 512, "Largest max_tokens a request may ask for; set to the workers' --max-tokens")
	drainTimeout   = flag.Duration("drain-timeout", 30*time.Second, "Max time to finish in-flight requests on shutdown")
)

// frontendDialOptions are the options for the connection to the frontend;
// shared with the tests so they exercise the same tracing setup.
func frontendDialOptions() []grpc.DialOption {
	return []grpc.DialOption{
		grpc.WithTransportCredentials(insecure.NewCredentials()), // TLS stops at the gateway (D6)
		grpc.WithIdleTimeout(0),
		// A client span per call, and the traceparent header that makes the
		// frontend's server span a child of the gateway's.
		grpc.WithStatsHandler(otelgrpc.NewClientHandler()),
	}
}

func main() {
	flag.Parse()
	logging.Setup("gateway")
	if *maxTokensLimit < 1 {
		logging.Fatal("--max-tokens-limit must be at least 1", "max_tokens_limit", *maxTokensLimit)
	}
	shutdownTracing := tracing.Setup(context.Background(), "gateway")

	conn, err := grpc.NewClient(*target, frontendDialOptions()...)
	if err != nil {
		logging.Fatal("failed to create frontend client", "target", *target, "error", err)
	}

	conn.Connect()

	m := metrics.NewGatewayMetrics()
	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	g := &gateway{client: pb.NewInferenceServiceClient(conn), metrics: m, maxTokensLimit: *maxTokensLimit}

	srv := &http.Server{
		Addr:              fmt.Sprintf(":%d", *port),
		Handler:           g.routes(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      maxTimeoutMs*time.Millisecond + 5*time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    32 << 10,
	}

	drained := make(chan struct{})
	go func() {
		defer close(drained)
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
		sig := <-sigCh
		slog.Info("shutdown: signal received, draining in-flight requests",
			"signal", sig.String(), "drain_timeout", drainTimeout.String())

		ctx, cancel := context.WithTimeout(context.Background(), *drainTimeout)
		defer cancel()
		// Stops accepting, closes idle connections, waits for running handlers.
		if err := srv.Shutdown(ctx); err != nil {
			slog.Warn("shutdown: drain timed out, closing connections", "error", err)
			_ = srv.Close()
		} else {
			slog.Info("shutdown: all in-flight requests completed")
		}
	}()

	slog.Info("gateway listening", "port", *port, "metrics_port", *metricsPort, "target", *target,
		"max_tokens_limit", *maxTokensLimit)
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		logging.Fatal("failed to serve", "error", err)
	}
	<-drained
	_ = conn.Close()
	metrics.Shutdown(metricsSrv)
	// After the drain: flush the spans still buffered for export.
	flushCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := shutdownTracing(flushCtx); err != nil {
		slog.Warn("tracing flush failed", "error", err)
	}
	slog.Info("gateway stopped")
}
