package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
)

var (
	port         = flag.Int("port", 8080, "Frontend server port")
	metricsPort  = flag.Int("metrics-port", 9100, "HTTP port serving /metrics")
	target       = flag.String("target", "dns:///localhost:50051", "gRPC target, e.g. dns:///inference-pair:50051")
	maxAttempts  = flag.Int("max-attempts", 3, "Max attempts to send a request to a worker")
	requestTO    = flag.Duration("request-timeout", 90*time.Second, "Overall deadline for a client request, across all retries")
	drainTimeout = flag.Duration("drain-timeout", 30*time.Second, "Max time to drain in-flight requests on shutdown")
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
	log.Printf("[Frontend] Received request:%s", req.RequestId)

	// One deadline covers every attempt, so retries can't extend past what the
	// client agreed to wait.
	ctx, cancel := context.WithTimeout(ctx, *requestTO)
	defer cancel()

	var lastErr error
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
			log.Printf("[Frontend] Completed request :%s (total:%dms,worker:%s,attempts:%d)",
				req.RequestId, elapsed.Milliseconds(), resp.WorkerId, i+1)
			return resp, nil
		}
		code := status.Code(err)
		f.metrics.Attempts.WithLabelValues(addr, code.String()).Inc()
		lastErr = err

		if !shouldTryNextWorker(err) {
			f.metrics.Requests.WithLabelValues("error").Inc()
			log.Printf("[Frontend] Request %s failed on %s: %v", req.RequestId, addr, err)
			return nil, err
		}

		f.metrics.Retries.Inc()
		log.Printf("[Frontend] Worker %s shed request %s (%s) — trying next worker (attempt %d/%d)",
			addr, req.RequestId, code, i+1, *maxAttempts)
	}

	// Every worker shed the request: the whole pool is saturated, so tell the
	// client to back off rather than reporting a per-worker error.
	f.metrics.Requests.WithLabelValues("exhausted").Inc()
	log.Printf("[Frontend] All %d workers shed request %s — rejecting", *maxAttempts, req.RequestId)
	return nil, status.Errorf(codes.ResourceExhausted,
		"all %d attempts shed, last error: %v", *maxAttempts, lastErr)
}

func main() {
	flag.Parse()

	conn, err := grpc.NewClient(
		*target,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultServiceConfig(`{"loadBalancingConfig": [{"round_robin":{}}]}`),
		grpc.WithIdleTimeout(0),
	)
	if err != nil {
		log.Fatalf("failed to create client for %s: %v", *target, err)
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
		log.Fatalf("failed to listen:%v", err)
	}
	grpsServer := grpc.NewServer()
	pb.RegisterInferenceServiceServer(grpsServer, frontend)

	go handleShutdown(grpsServer, metricsSrv)

	log.Printf("Frontend listing on port %d (metrics :%d)", *port, *metricsPort)
	log.Printf("Routing to %s (round_robin, max %d attempts)", *target, *maxAttempts)

	if err := grpsServer.Serve(lis); err != nil {
		log.Fatalf("Failed to serve:%v", err)
	}
	log.Printf("[shutdown] Frontend stopped")
}

func handleShutdown(grpcServer *grpc.Server, metricsSrv *http.Server) {
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	sig := <-sigCh

	log.Printf("[shutdown] %v received — draining in-flight requests (timeout %v)", sig, *drainTimeout)

	drained := make(chan struct{})
	go func() {
		grpcServer.GracefulStop()
		close(drained)
	}()

	select {
	case <-drained:
		log.Printf("[shutdown] all in-flight requests completed")
	case <-time.After(*drainTimeout):
		log.Printf("[shutdown] drain timed out after %v — forcing stop", *drainTimeout)
		grpcServer.Stop()
	}

	metrics.Shutdown(metricsSrv)
}
