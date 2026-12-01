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
	"github.com/montugol32/inference-system/internal/queue"
	"github.com/montugol32/inference-system/internal/tracing"
	pb "github.com/montugol32/inference-system/proto/inference"
	mlpb "github.com/montugol32/inference-system/proto/ml_service"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc/filters"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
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
	// In Kubernetes the frontend now finds new pods by polling DNS (dnspoll), and
	// the manifests set 10m: short ages reset least_request's in-flight counters on
	// every reconnect (Phase 7.4). 30s remains the default for clients using grpc's
	// plain dns resolver, which only re-resolves when a connection closes.
	maxConnAge = flag.Duration("max-conn-age", 30*time.Second, "Close client connections after this age; clients using grpc's dns resolver re-resolve then and find new pods")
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
	slog.Info("connecting to ML service", "ml_addr", addr)

	conn, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		// Client span per InferBatch call, and the traceparent header that links
		// the ML service's spans into the same trace.
		grpc.WithStatsHandler(otelgrpc.NewClientHandler()),
	)
	if err != nil {
		logging.Fatal("failed to create gRPC connection to ML service", "ml_addr", addr, "error", err)
	}

	client := mlpb.NewMLServiceClient(conn)

	const maxRetries = 5
	const retryDelay = 2 * time.Second

	for attempt := 1; attempt <= maxRetries; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)

		resp, err := client.Health(ctx, &mlpb.HealthRequest{})
		cancel()

		if err != nil {
			slog.Warn("ML health check failed", "attempt", attempt, "max_attempts", maxRetries, "error", err)
		} else {
			if resp.Status == "healthy" && resp.ModelLoaded {
				slog.Info("ML service healthy", "attempt", attempt, "model", resp.ModelName,
					"backend", resp.Backend)
				return client
			}
			slog.Warn("ML service not ready yet", "attempt", attempt, "max_attempts", maxRetries,
				"status", resp.Status, "model_loaded", resp.ModelLoaded)

			if attempt < maxRetries {
				time.Sleep(retryDelay)
			}

		}
	}

	logging.Fatal("ML service not healthy, refusing to start", "max_attempts", maxRetries)
	return nil
}

func (s *server) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	startTime := time.Now()

	// The prompt text itself is not logged: prompts can hold user data, and logs
	// are kept and copied far more widely than requests. Its length is enough.
	log := slog.With("request_id", req.RequestId)
	log.InfoContext(ctx, "request received", "input_chars", len(req.InputText))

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
		log.WarnContext(ctx, "queue full, rejecting",
			"queue_depth", s.queue.Depth(), "queue_capacity", s.queue.Capacity())
		return nil, status.Error(codes.ResourceExhausted, "worker queue full")
	}

	s.metrics.Enqueued.Inc()
	log.InfoContext(ctx, "enqueued",
		"queue_depth", s.queue.Depth(), "queue_capacity", s.queue.Capacity())

	select {
	case result := <-respCh:
		if result.Err != nil {
			return nil, result.Err
		}
		totalLatency := time.Since(startTime).Milliseconds()
		log.InfoContext(ctx, "request completed", "queue_wait_ms", result.QueueWaitMs,
			"compute_ms", result.InferTimeMs, "total_ms", totalLatency)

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
		log.WarnContext(ctx, "cancelled while in queue", "error", ctx.Err())
		return nil, status.Errorf(codes.Canceled, "request cancelled: %v", ctx.Err())
	}

}

func startProcessors(ctx context.Context, q *queue.BoundedQueue, mlClient mlpb.MLServiceClient, n int, m *metrics.WorkerMetrics) {
	for i := 0; i < n; i++ {
		id := i + 1
		go func() {
			for {
				req, err := q.Dequeue(ctx)
				if err != nil {
					slog.Info("processor stopping", "processor", id, "reason", err.Error())
					return
				}
				processRequest(req, mlClient, id, m)
			}
		}()
	}
}

// tracer names the worker's own spans (the gRPC ones come from otelgrpc).
var tracer = otel.Tracer("github.com/montugol32/inference-system/cmd/worker")

func processRequest(req *queue.QueuedRequest, mlClient mlpb.MLServiceClient, processorID int, m *metrics.WorkerMetrics) {
	queueWait := time.Since(req.EnqueuedAt)
	queueWaitMs := queueWait.Milliseconds()
	m.QueueWait.Observe(queueWait.Seconds())

	// queue.wait is recorded after the fact: the request was enqueued by Predict's
	// goroutine and is dequeued here, so instead of handing a span between them we
	// create it now with the enqueue time as its start. req.Ctx is Predict's
	// context, which holds the server span, so the parent is right.
	_, qspan := tracer.Start(req.Ctx, "queue.wait", trace.WithTimestamp(req.EnqueuedAt),
		trace.WithAttributes(attribute.Int64("queue_wait_ms", queueWaitMs)))
	qspan.End()

	// worker.process covers the processor's work; the InferBatch client span (and
	// so the whole ML side) hangs under it.
	ctx, span := tracer.Start(req.Ctx, "worker.process", trace.WithAttributes(
		attribute.String("request_id", req.RequestID), attribute.Int("processor", processorID)))
	defer span.End()

	log := slog.With("request_id", req.RequestID, "processor", processorID)
	log.InfoContext(ctx, "picked up", "queue_wait_ms", queueWaitMs)
	if ctx.Err() != nil {
		m.Completed.WithLabelValues(metrics.OutcomeCancelled).Inc()
		span.SetAttributes(attribute.Bool("cancelled", true))
		log.WarnContext(ctx, "skipped, client already cancelled")
		req.RespCh <- &queue.QueuedResponse{
			Err: status.Errorf(codes.Canceled, "cancelled before processing"),
		}
		return
	}

	m.ProcessorsBusy.Inc()
	defer m.ProcessorsBusy.Dec()

	computeStart := time.Now()

	mlCtx, mlCancel := context.WithTimeout(ctx, *mlTimeout)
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
		span.SetStatus(otelcodes.Error, outcome)
		span.SetAttributes(attribute.Bool("cancelled", outcome == metrics.OutcomeCancelled))
		log.ErrorContext(ctx, "inference failed", "outcome", outcome,
			"code", status.Code(err).String(), "inference_ms", inferDuration.Milliseconds(), "error", err)
		req.RespCh <- &queue.QueuedResponse{Err: fmt.Errorf("inference failed: %w", err)}
		return
	}

	if len(mlResp.Result) == 0 {
		m.Completed.WithLabelValues(metrics.OutcomeEmptyResult).Inc()
		span.SetStatus(otelcodes.Error, "empty result")
		req.RespCh <- &queue.QueuedResponse{
			Err: fmt.Errorf("ML service returned empty results for %s", req.RequestID),
		}
		return
	}

	result := mlResp.Result[0]
	if result.Error != "" {
		m.Completed.WithLabelValues(metrics.OutcomeModelError).Inc()
		span.SetStatus(otelcodes.Error, "model error")
		log.ErrorContext(ctx, "model error", "error", result.Error)
		req.RespCh <- &queue.QueuedResponse{Err: fmt.Errorf("model error: %s", result.Error)}
		return
	}

	// Only successful inferences are observed: a failed call is usually a 30s
	// timeout, which would drag the latency distribution toward an artefact
	// rather than describing real inference cost. Failures live in Completed.
	m.InferDuration.Observe(inferDuration.Seconds())
	m.Completed.WithLabelValues(metrics.OutcomeOK).Inc()
	inferTimeMs := inferDuration.Milliseconds()
	span.SetAttributes(attribute.Int("tokens", int(result.TokenGenerated)))
	log.InfoContext(ctx, "inference done", "tokens", result.TokenGenerated, "inference_ms", inferTimeMs)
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
			slog.Warn("warmup failed", "attempt", attempt, "took_ms", took.Milliseconds(), "error", err)
		case len(resp.Result) == 0:
			slog.Warn("warmup: ML service returned no results", "attempt", attempt)
		case resp.Result[0].Error != "":
			slog.Warn("warmup: model error", "attempt", attempt, "error", resp.Result[0].Error)
		default:
			slog.Info("warmup done, marking ready", "attempt", attempt, "took_ms", took.Milliseconds())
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
	logging.Setup("worker", "worker_id", *workerID)
	shutdownTracing := tracing.Setup(context.Background(), "worker",
		attribute.String("service.instance.id", *workerID))

	mlClient := connectToMLservice(*pythonMLAddr)

	q := queue.NewBoundedQueue(*queueCap)

	m := metrics.NewWorkerMetrics(*workerID)
	m.QueueCapacity.Set(float64(*queueCap))
	m.SetQueueDepthSource(q.Depth)
	metricsSrv := metrics.Serve(fmt.Sprintf(":%d", *metricsPort), m.Registry())

	processorCtx, cancelProcessors := context.WithCancel(context.Background())
	defer cancelProcessors()
	startProcessors(processorCtx, q, mlClient, *numProcessors, m)

	//TCP listen
	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		logging.Fatal("failed to listen", "port", *port, "error", err)
	}

	grpcServer := grpc.NewServer(
		grpc.KeepaliveParams(keepalive.ServerParameters{
			MaxConnectionAge:      *maxConnAge,
			MaxConnectionAgeGrace: *maxConnAgeGrace,
		}),
		// Server span per Predict call, continuing the frontend's trace. Health
		// checks are left out: the probes hit them every few seconds per pod and
		// would bury the real requests.
		grpc.StatsHandler(otelgrpc.NewServerHandler(
			otelgrpc.WithFilter(filters.Not(filters.HealthCheck())))),
	)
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

	slog.Info("worker listening", "port", *port, "metrics_port", *metricsPort,
		"ml_addr", *pythonMLAddr, "queue_capacity", *queueCap, "processors", *numProcessors,
		"max_tokens", *maxTokens)

	go warmUp(mlClient, hs)
	if err := grpcServer.Serve(lis); err != nil {
		logging.Fatal("failed to serve", "error", err)
	}
	// Serve returns after the drain: flush the spans still buffered for export.
	flushCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := shutdownTracing(flushCtx); err != nil {
		slog.Warn("tracing flush failed", "error", err)
	}
	slog.Info("worker stopped")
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
	slog.Info("shutdown: signal received, refusing new requests and draining",
		"signal", sig.String(), "queue_depth", q.Depth(), "drain_timeout", drainTimeout.String())

	drained := make(chan struct{})
	go func() {
		grpcServer.GracefulStop()
		close(drained)
	}()

	select {
	case <-drained:
		slog.Info("shutdown: all in-flight requests completed")
	case <-time.After(*drainTimeout):
		slog.Warn("shutdown: drain timed out, forcing stop",
			"drain_timeout", drainTimeout.String(), "dropped", q.Depth())
		grpcServer.Stop()
	}

	cancelProcessors()
	metrics.Shutdown(metricsSrv)
}
