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
	port        = flag.Int("port", 8443, "HTTPS port of the public API (TLS only, 8.4)")
	metricsPort = flag.Int("metrics-port", 9100, "HTTP port serving /metrics (kept off the public port)")
	target      = flag.String("target", "dns:///localhost:8080", "gRPC target of the frontend (Kubernetes: dns:///frontend:8080)")
	// Must match the workers' --max-tokens (128 in k8s/base/deployment.yaml), or
	// the workers silently cap what the edge accepted.
	maxTokensLimit = flag.Int("max-tokens-limit", 512, "Largest max_tokens a request may ask for; set to the workers' --max-tokens")
	drainTimeout   = flag.Duration("drain-timeout", 30*time.Second, "Max time to finish in-flight requests on shutdown")
	// The Secret gateway-api-keys, mounted as a directory (never subPath, which
	// is never updated): see apikeys.go.
	apiKeysFile     = flag.String("api-keys-file", "/etc/gateway/keys/keys.json", "API key file (ids and SHA-256 hashes, never keys)")
	apiKeysInterval = flag.Duration("api-keys-reload-interval", 10*time.Second, "How often the API key file and the TLS certificate are re-read")
	// The Secret gateway-tls (type kubernetes.io/tls), mounted as a directory.
	tlsCert = flag.String("tls-cert", "/etc/gateway/tls/tls.crt", "TLS certificate (PEM, leaf first)")
	tlsKey  = flag.String("tls-key", "/etc/gateway/tls/tls.key", "TLS private key (PEM)")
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
	keys, err := newKeyStore(*apiKeysFile, keyReloadMetrics(m))
	if err != nil {
		logging.Fatal("failed to load API keys", "file", *apiKeysFile, "error", err)
	}
	certs, err := newCertReloader(*tlsCert, *tlsKey)
	if err != nil {
		logging.Fatal("failed to load the TLS certificate", "error", err)
	}
	reloadCtx, stopReloads := context.WithCancel(context.Background())
	defer stopReloads()
	go keys.run(reloadCtx, *apiKeysInterval)
	go certs.run(reloadCtx, *apiKeysInterval)

	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	g := &gateway{client: pb.NewInferenceServiceClient(conn), metrics: m, maxTokensLimit: *maxTokensLimit,
		keys: keys, limiter: newLimiter(nil)}

	srv := &http.Server{
		Addr:              fmt.Sprintf(":%d", *port),
		Handler:           g.routes(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      maxTimeoutMs*time.Millisecond + 5*time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    32 << 10,
		TLSConfig:         serverTLSConfig(certs),
		// net/http logs TLS handshake failures (a plain-HTTP client, a client
		// that does not trust our CA) through ErrorLog: keep them in JSON.
		ErrorLog: slog.NewLogLogger(slog.Default().Handler(), slog.LevelWarn),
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

	slog.Info("gateway listening (HTTPS)", "port", *port, "metrics_port", *metricsPort, "target", *target,
		"max_tokens_limit", *maxTokensLimit, "api_keys", len(keys.current.Load().byHash),
		"api_keys_file", *apiKeysFile)
	// HTTPS only (D6): the certificate comes from TLSConfig, so no file names here.
	if err := srv.ListenAndServeTLS("", ""); !errors.Is(err, http.ErrServerClosed) {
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

// keyReloadMetrics records each key file load in m.
func keyReloadMetrics(m *metrics.GatewayMetrics) func(*keySet, error) {
	return func(s *keySet, err error) {
		if err != nil {
			m.KeyReloadErrors.Inc()
			return
		}
		m.KeysLoaded.Set(float64(len(s.byHash)))
		m.KeyLastReloadOK.SetToCurrentTime()
	}
}
