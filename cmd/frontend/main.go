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
	"sync"
	"syscall"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
)

var (
	port         = flag.Int("port", 8080, "Frontend server prot")
	metricsPort  = flag.Int("metrics-port", 9100, "HTTP port serving /metrics")
	workers      = flag.String("workers", "localhost:50051,localhost:50052,localhost:50053", "comma-separated worker addresses")
	requestTO    = flag.Duration("request-timeout", 90*time.Second, "Overall deadline for a client request, across all retries")
	drainTimeout = flag.Duration("drain-timeout", 30*time.Second, "Max time to drain in-flight requests on shutdown")
)

type Frontend struct {
	pb.UnimplementedInferenceServiceServer
	workerPool *WorkerPool
	metrics    *metrics.FrontendMetrics
}

type worker struct {
	addr   string
	client pb.InferenceServiceClient
}

type WorkerPool struct {
	workers []worker
	mu      sync.Mutex
	current int
}

func NewWorkerPool(addresses []string) (*WorkerPool, error) {
	pool := &WorkerPool{
		workers: make([]worker, 0, len(addresses)),
	}

	for _, addr := range addresses {
		conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			log.Printf(" Failed to connect worker %s: %v", addr, err)
			continue
		}
		pool.workers = append(pool.workers, worker{addr: addr, client: pb.NewInferenceServiceClient(conn)})
		log.Printf("Connected to worker: %s ", addr)
	}

	if len(pool.workers) == 0 {
		return nil, fmt.Errorf("no worker available")
	}
	return pool, nil
}

func parseWorkers(workerStr string) []string {
	if workerStr == "" {
		return nil
	}
	var result []string

	for i := 0; i < len(workerStr); {
		end := i

		for end < len(workerStr) && workerStr[end] != ',' {
			end++
		}
		addr := workerStr[i:end]

		start := 0
		for start < len(addr) && addr[start] == ' ' {
			start++
		}
		addrEnd := len(addr)
		for addrEnd > start && addr[addrEnd-1] == ' ' {
			addrEnd--
		}

		if addrEnd > start {
			result = append(result, addr[start:addrEnd])
		}
		i = end + 1
	}
	return result
}

func (p *WorkerPool) Size() int { return len(p.workers) }

// nextOffset advances the round-robin cursor and returns the index this request
// should start from. Retries walk forward from here so a single request always
// tries distinct workers, even while other requests move the shared cursor.
func (p *WorkerPool) nextOffset() int {
	p.mu.Lock()
	defer p.mu.Unlock()

	offset := p.current
	p.current = (p.current + 1) % len(p.workers)
	return offset
}

func (p *WorkerPool) at(i int) worker {
	return p.workers[i%len(p.workers)]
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

	offset := f.workerPool.nextOffset()
	attempts := f.workerPool.Size()

	var lastErr error
	for i := 0; i < attempts; i++ {
		if ctx.Err() != nil {
			f.metrics.Requests.WithLabelValues("cancelled").Inc()
			return nil, status.Errorf(codes.Canceled, "request cancelled: %v", ctx.Err())
		}

		w := f.workerPool.at(offset + i)
		resp, err := w.client.Predict(ctx, req)
		if err == nil {
			f.metrics.Attempts.WithLabelValues(w.addr, "ok").Inc()
			f.metrics.Requests.WithLabelValues("ok").Inc()
			elapsed := time.Since(startTime)
			f.metrics.Latency.Observe(elapsed.Seconds())
			log.Printf("[Frontend] Completed request :%s (total:%dms,worker:%s,attempts:%d)",
				req.RequestId, elapsed.Milliseconds(), resp.WorkerId, i+1)
			return resp, nil
		}

		code := status.Code(err)
		f.metrics.Attempts.WithLabelValues(w.addr, code.String()).Inc()
		lastErr = err

		if !shouldTryNextWorker(err) {
			f.metrics.Requests.WithLabelValues("error").Inc()
			log.Printf("[Frontend] Request %s failed on %s: %v", req.RequestId, w.addr, err)
			return nil, err
		}

		f.metrics.Retries.Inc()
		log.Printf("[Frontend] Worker %s shed request %s (%s) — trying next worker (attempt %d/%d)",
			w.addr, req.RequestId, code, i+1, attempts)
	}

	// Every worker shed the request: the whole pool is saturated, so tell the
	// client to back off rather than reporting a per-worker error.
	f.metrics.Requests.WithLabelValues("exhausted").Inc()
	log.Printf("[Frontend] All %d workers shed request %s — rejecting", attempts, req.RequestId)
	return nil, status.Errorf(codes.ResourceExhausted,
		"all %d workers busy, last error: %v", attempts, lastErr)
}

func main() {
	flag.Parse()

	// worker address
	workerAddr := parseWorkers(*workers)

	if len(workerAddr) == 0 {
		log.Fatal("No worker address provided")
	}
	// worker pool
	pool, err := NewWorkerPool(workerAddr)

	if err != nil {
		log.Fatalf("Failed to create worker pool:%v", err)
	}

	m := metrics.NewFrontendMetrics()
	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	// create frontend service
	frontend := &Frontend{
		workerPool: pool,
		metrics:    m,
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
	log.Printf("Connected to %d workers", pool.Size())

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
