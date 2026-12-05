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
	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

var (
	port         = flag.Int("port", 8443, "HTTP port of the public API")
	target       = flag.String("target", "dns:///localhost:8080", "gRPC target of the frontend (Kubernetes: dns:///frontend:8080)")
	drainTimeout = flag.Duration("drain-timeout", 30*time.Second, "Max time to finish in-flight requests on shutdown")
)

func main() {
	flag.Parse()
	logging.Setup("gateway")

	conn, err := grpc.NewClient(*target, grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithIdleTimeout(0))
	if err != nil {
		logging.Fatal("failed to create frontend client", "target", *target, "error", err)
	}

	conn.Connect()

	g := &gateway{client: pb.NewInferenceServiceClient(conn), connState: conn.GetState}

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

	slog.Info("gateway listening", "port", *port, "target", *target)
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		logging.Fatal("failed to serve", "error", err)
	}
	<-drained
	_ = conn.Close()
	slog.Info("gateway stopped")
}
