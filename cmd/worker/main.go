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
	"github.com/montugol32/inference-system/internal/queue"
	pb "github.com/montugol32/inference-system/proto/inference"
	mlpb "github.com/montugol32/inference-system/proto/ml_service"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/status"
)

type server struct {
	pb.UnimplementedInferenceServiceServer
	workerID string
	mlClient mlpb.MLServiceClient
	queue    *queue.BoundedQueue
	metrics  *metrics.WorkerMetrics
}

var (
	port         = flag.Int("port", 50051, "The server port")
	metricsPort  = flag.Int("metrics-port", 9100, "HTTP port serving /metrics")
	workerID     = flag.String("id", "worker-1", "worker id")
	pythonMLAddr = flag.String("python-ml-addr", "localhost:50060", "Python ML service")
	queueCap     = flag.Int("queue-size", 100, "Bounded queue capacity — requests beyond this are rejected")
	// Forces clients to reconnect periodically, which makes them re-resolve DNS.
	// Without it the frontend never discovers pods added by scale-up: gRPC only
	// re-resolves when a connection breaks, and scaling up breaks nothing.
	maxConnAge = flag.Duration("max-conn-age", 30*time.Second, "Close client connections after this age so clients re-resolve DNS and find new pods")
	// Requests already running on an expiring connection get this long to finish.
	// Must exceed the frontend's --request-timeout (90s), or a slow request can be
	// cut off mid-inference when its connection expires.
	maxConnAgeGrace = flag.Duration("max-conn-age-grace", 120*time.Second, "Time in-flight requests get to finish on an expiring connection; keep above the frontend's --request-timeout")
	// Must match the paired ML service's real concurrency, which is 1: it holds a
	// single llama.cpp model instance behind a lock. Setting this higher does not
	// add throughput — the extra processors dequeue instantly and then block on
	// that lock, forming a second, invisible queue inside Python that has no
	// capacity limit, no fast-fail, and no depth metric. The bounded queue then
	// reads near-empty while real waits run to tens of seconds, and requests burn
	// their --ml-timeout while blocked. Raise only if the ML service can truly
	// serve N requests in parallel.
	numProcessors = flag.Int("processors", 1, "Goroutines calling the ML service; must match ML service concurrency")
	mlTimeout     = flag.Duration("ml-timeout", 60*time.Second, "Deadline for a single InferBatch call")
	// Dominates latency: TinyLlama on 2 CPU threads runs ~10-17 tok/s, so 512
	// tokens is ~30-50s per request while 128 is ~8-12s.
	maxTokens    = flag.Int("max-tokens", 512, "Max tokens generated per request")
	drainTimeout = flag.Duration("drain-timeout", 60*time.Second, "Max time to drain in-flight requests on shutdown")
	// There are deliberately no --max-batch-size / --max-wait-ms flags. Batching
	// belongs in the inference engine, not here: the paired ML service runs
	// prompts one at a time behind a single model lock, so grouping requests on
	// the Go side would add the batching delay without adding throughput. See
	// §9.8 in project_2.md.
)

func connectToMLservice(addr string) mlpb.MLServiceClient {
	log.Printf("[starup] Connecting to python ML service at %s ...", addr)

	conn, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		log.Fatalf("[startup] Failed to create gRPC connection to ML service :%v ", err)
	}

	client := mlpb.NewMLServiceClient(conn)

	const maxRetries = 5
	const retryDelay = 2 * time.Second

	for attempt := 1; attempt <= maxRetries; attempt++ {
		log.Printf("[startup] Health check attempt %d/%d ...", attempt, maxRetries)

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)

		resp, err := client.Health(ctx, &mlpb.HealthRequest{})
		cancel()

		if err != nil {
			log.Printf("[startup] health check failed (attempt:%d):%v", attempt, err)
		} else {
			log.Printf("[startup] ML service responded: status=%s, model_loaded=%v, model=%s",
				resp.Status, resp.ModelLoaded, resp.ModelName)

			if resp.Status == "healthy" && resp.ModelLoaded {
				log.Printf("[startup]  Python ML service is healthy. Model [%s] loaded. Worker starting.", resp.ModelName)
				return client
			}
			log.Printf("[startup] ML service not ready yet (status=%s, model_loaded=%v)", resp.Status, resp.ModelLoaded)

			if attempt < maxRetries {
				log.Printf("[startup] Retrying in %v ...", retryDelay)
				time.Sleep(retryDelay)
			}

		}
	}

	log.Fatalf("[startup]  Python ML service not healthy after %d attempts. Refusing to start.", maxRetries)
	return nil
}

func (s *server) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	startTime := time.Now()

	log.Printf("[%s] Received request : %s (text: %s)", s.workerID, req.RequestId, req.InputText)

	respCh := make(chan *queue.QueuedResponse, 1)

	queuedReq := &queue.QueuedRequest{
		Ctx:        ctx,
		InputText:  req.InputText,
		RequestID:  req.RequestId,
		EnqueuedAt: time.Now(),
		RespCh:     respCh,
	}

	if err := s.queue.Enqueue(queuedReq); err != nil {
		s.metrics.Rejected.Inc()
		log.Printf("[%s] Queue full — rejecting %s (depth: %d/%d)", s.workerID, req.RequestId, s.queue.Depth(), s.queue.Capacity())
		return nil, status.Error(codes.ResourceExhausted, "worker queue full")
	}

	s.metrics.Enqueued.Inc()
	log.Printf("[%s] Enqueued %s (queue depth: %d/%d)",
		s.workerID, req.RequestId, s.queue.Depth(), s.queue.Capacity())

	select {
	case result := <-respCh:
		if result.Err != nil {
			return nil, result.Err
		}
		totalLatency := time.Since(startTime).Milliseconds()
		log.Printf("[%s] Completed %s — queue: %dms, compute: %dms, total: %dms",
			s.workerID, req.RequestId, result.QueueWaitMs, result.InferTimeMs, totalLatency)

		return &pb.PredictResponce{
			RequestId:  req.RequestId,
			OutputText: result.OutputText,
			LatencyMs:  totalLatency,
			WorkerId:   s.workerID,
			LatencyBreakdown: &pb.LatencyBreakdown{
				QueueWaitMs:   result.QueueWaitMs,
				PreproccessMs: 0,
				BatchWaitMs:   0,
				ComputeMs:     result.InferTimeMs,
				PostprocessMs: 0,
			},
		}, nil

	case <-ctx.Done():
		log.Printf("[%s] Request %s cancelled while in queue", s.workerID, req.RequestId)
		return nil, status.Errorf(codes.Canceled, "request cancelled: %v", ctx.Err())
	}

}

func startProcessors(ctx context.Context, q *queue.BoundedQueue, mlClient mlpb.MLServiceClient, workerID string, n int, m *metrics.WorkerMetrics) {
	for i := 0; i < n; i++ {
		id := i + 1
		go func() {
			log.Printf("[%s] Processor %d started", workerID, id)
			for {
				req, err := q.Dequeue(ctx)
				if err != nil {
					log.Printf("[%s] Processor %d stopping: %v", workerID, id, err)
					return
				}
				processRequest(req, mlClient, workerID, id, m)
			}
		}()
	}
}

func processRequest(req *queue.QueuedRequest, mlClient mlpb.MLServiceClient, workerID string, processorID int, m *metrics.WorkerMetrics) {
	queueWait := time.Since(req.EnqueuedAt)
	queueWaitMs := queueWait.Milliseconds()
	m.QueueWait.Observe(queueWait.Seconds())

	log.Printf("[%s] Processor %d picked up %s (queue wait: %dms)",
		workerID, processorID, req.RequestID, queueWaitMs)
	if req.Ctx.Err() != nil {
		m.Completed.WithLabelValues(metrics.OutcomeCancelled).Inc()
		log.Printf("[%s] Skipping %s — client already cancelled", workerID, req.RequestID)
		req.RespCh <- &queue.QueuedResponse{
			Err: status.Errorf(codes.Canceled, "cancelled before processing"),
		}
		return
	}

	m.ProcessorsBusy.Inc()
	defer m.ProcessorsBusy.Dec()

	computeStart := time.Now()

	mlCtx, mlCancel := context.WithTimeout(req.Ctx, *mlTimeout)
	defer mlCancel()

	mlResp, err := mlClient.InferBatch(mlCtx, &mlpb.InferBatchRequest{
		Prompts:     []string{req.InputText},
		MaxTokens:   int32(*maxTokens),
		Temperature: 0.7,
		TopP:        0.9,
		BatchId:     req.RequestID, // correlates Go request ID with Python logs
	})

	inferDuration := time.Since(computeStart)

	if err != nil {
		// A caller that gave up mid-inference surfaces here as a cancelled RPC;
		// count it as cancellation rather than a backend fault.
		outcome := metrics.OutcomeInferError
		if status.Code(err) == codes.Canceled || status.Code(err) == codes.DeadlineExceeded {
			outcome = metrics.OutcomeCancelled
		}
		m.Completed.WithLabelValues(outcome).Inc()
		log.Printf("[%s] InferBatch failed for %s: %v", workerID, req.RequestID, err)
		req.RespCh <- &queue.QueuedResponse{Err: fmt.Errorf("inference failed: %w", err)}
		return
	}

	if len(mlResp.Result) == 0 {
		m.Completed.WithLabelValues(metrics.OutcomeEmptyResult).Inc()
		req.RespCh <- &queue.QueuedResponse{
			Err: fmt.Errorf("ML service returned empty results for %s", req.RequestID),
		}
		return
	}

	result := mlResp.Result[0]
	if result.Error != "" {
		m.Completed.WithLabelValues(metrics.OutcomeModelError).Inc()
		log.Printf("[%s] Model error for %s: %s", workerID, req.RequestID, result.Error)
		req.RespCh <- &queue.QueuedResponse{Err: fmt.Errorf("model error: %s", result.Error)}
		return
	}

	// Only successful inferences are observed: a failed call is usually a 30s
	// timeout, which would drag the latency distribution toward an artefact
	// rather than describing real inference cost. Failures live in Completed.
	m.InferDuration.Observe(inferDuration.Seconds())
	m.Completed.WithLabelValues(metrics.OutcomeOK).Inc()
	inferTimeMs := inferDuration.Milliseconds()
	log.Printf("[%s] Processor %d — %s done: %d tokens, %dms inference",
		workerID, processorID, req.RequestID, result.TokenGenerated, inferTimeMs)
	req.RespCh <- &queue.QueuedResponse{
		OutputText:      result.Text,
		TokensGenerated: result.TokenGenerated,
		QueueWaitMs:     queueWaitMs, // measured at dequeue — accurate
		InferTimeMs:     inferTimeMs,
	}
}

func warmUp(mlClient mlpb.MLServiceClient, hs *health.Server) {
	const timeout = 180 * time.Second
	const retryDelay = 5 * time.Second
	for attempt := 1; ; attempt++ {
		start := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		resp, err := mlClient.InferBatch(ctx, &mlpb.InferBatchRequest{
			Prompts:   []string{"Hello"},
			MaxTokens: 1,
			BatchId:   "warmup",
		})
		cancel()
		took := time.Since(start).Round(time.Millisecond)

		switch {
		case err != nil:
			log.Printf("[warmup] attempt %d failed after %v: %v", attempt, took, err)
		case len(resp.Result) == 0 || resp.Result[0].Error != "":
			log.Printf("[warmup] attempt %d: model returned no usable result err:%v", attempt, resp.Result[0].Error)
		default:
			log.Printf("[warmup] done in %v (attempt %d) — marking ready", took, attempt)
			hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
			return
		}
		time.Sleep(retryDelay)
	}
}

/*func reverseString(s string) string {
	runes := []rune(s)
	for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
		runes[i], runes[j] = runes[j], runes[i]
	}
	return string(runes)
}*/

func main() {
	flag.Parse()

	mlClient := connectToMLservice(*pythonMLAddr)

	q := queue.NewBoundedQueue(*queueCap)
	log.Printf("[startup] Bounded queue ready (capacity: %d)", *queueCap)

	m := metrics.NewWorkerMetrics(*workerID)
	m.QueueCapacity.Set(float64(*queueCap))
	m.SetQueueDepthSource(q.Depth)
	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	processorCtx, cancelProcessors := context.WithCancel(context.Background())
	defer cancelProcessors()
	startProcessors(processorCtx, q, mlClient, *workerID, *numProcessors, m)
	log.Printf("[startup] %d processor goroutines started", *numProcessors)

	//TCP listen
	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		log.Fatalf("Failed to listen : %v", err)
	}

	grpcServer := grpc.NewServer(grpc.KeepaliveParams(keepalive.ServerParameters{
		MaxConnectionAge:      *maxConnAge,
		MaxConnectionAgeGrace: *maxConnAgeGrace,
	}))
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_NOT_SERVING)
	hs.SetServingStatus("liveness", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(grpcServer, hs)

	pb.RegisterInferenceServiceServer(grpcServer, &server{
		workerID: *workerID,
		mlClient: mlClient,
		queue:    q,
		metrics:  m,
	})

	go handleShutdown(grpcServer, hs, cancelProcessors, metricsSrv, q)

	log.Printf("[startup] Worker [%s] listening — port:%d  metrics:%d  ml:%s  queue:%d  processors:%d",
		*workerID, *port, *metricsPort, *pythonMLAddr, *queueCap, *numProcessors)

	go warmUp(mlClient, hs)
	if err := grpcServer.Serve(lis); err != nil {
		log.Fatalf("Failed to serve:% v", err)
	}
	log.Printf("[shutdown] Worker [%s] stopped", *workerID)
}

// handleShutdown drains in-flight work on SIGTERM/SIGINT instead of letting
// `docker compose down` kill requests mid-inference.
//
// Ordering matters: GracefulStop stops accepting new RPCs but waits for in-flight
// handlers, and those handlers are blocked on a response from a processor. So the
// processors must stay alive until GracefulStop returns — cancelling them first
// would strand every queued request and hang the drain until the timeout.
func handleShutdown(grpcServer *grpc.Server, hs *health.Server, cancelProcessors context.CancelFunc, metricsSrv *http.Server, q *queue.BoundedQueue) {
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	sig := <-sigCh

	// Report NOT_SERVING on every health service, and ignore later updates, so a
	// warm-up that finishes mid-shutdown cannot flip the pod back to ready.
	hs.Shutdown()
	log.Printf("[shutdown] %v received — refusing new requests, draining %d queued (timeout %v)",
		sig, q.Depth(), *drainTimeout)

	drained := make(chan struct{})
	go func() {
		grpcServer.GracefulStop()
		close(drained)
	}()

	select {
	case <-drained:
		log.Printf("[shutdown] all in-flight requests completed")
	case <-time.After(*drainTimeout):
		log.Printf("[shutdown] drain timed out after %v — forcing stop, %d requests dropped",
			*drainTimeout, q.Depth())
		grpcServer.Stop()
	}

	cancelProcessors()
	metrics.Shutdown(metricsSrv)
}
