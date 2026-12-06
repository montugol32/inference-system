package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"log/slog"
	"net/http"
	"strconv"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/attribute"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/status"
)

type gateway struct {
	client  pb.InferenceServiceClient
	metrics *metrics.GatewayMetrics
	// maxTokensLimit is --max-tokens-limit: the largest max_tokens accepted.
	maxTokensLimit int
}

type completionResponse struct {
	ID        string `json:"id"`
	Model     string `json:"model"`
	Text      string `json:"text"`
	Usage     usage  `json:"usage"`
	LatencyMs int64  `json:"latency_ms"`
	WorkerID  string `json:"worker_id"`
}

type usage struct {
	CompletionTokens int32 `json:"completion_tokens"`
}

func (g *gateway) routes() *http.ServeMux {
	mux := http.NewServeMux()
	// Only the API is traced; probes would flood Jaeger with one trace every few
	// seconds. The span is a new root even if the client sent a traceparent
	// header: a public client must not be able to join (or flood) our traces.
	// Its trace context, if any, is kept as a link, not as the parent.
	mux.Handle("POST /v1/completions", otelhttp.NewHandler(http.HandlerFunc(g.completions),
		"POST /v1/completions", otelhttp.WithPublicEndpointFn(func(*http.Request) bool { return true })))
	mux.HandleFunc("GET /healthz", healthz)
	mux.HandleFunc("GET /readyz", g.readyz)
	return mux
}

func (g *gateway) completions(w http.ResponseWriter, r *http.Request) {
	start := time.Now()

	reqID := newRequestID()
	w.Header().Set("X-Request-Id", reqID)
	log := slog.With("request_id", reqID)
	// Findable in Jaeger by request id (Tags: request_id=...), as in the frontend.
	trace.SpanFromContext(r.Context()).SetAttributes(attribute.String("request_id", reqID))

	req, rerr := decodeRequest(w, r)
	if rerr == nil {
		var v *validRequest
		if v, rerr = validate(req, g.maxTokensLimit); rerr == nil {
			g.forward(w, r, v, reqID, start, log)
			return
		}
	}
	log.InfoContext(r.Context(), "request rejected", "status", rerr.Status, "reason", rerr.Reason)
	g.metrics.Rejected.WithLabelValues(rerr.Reason).Inc()
	g.count(rerr.Status)
	writeError(w, rerr.apiError(), reqID)
}

func (g *gateway) forward(w http.ResponseWriter, r *http.Request, v *validRequest,
	reqID string, start time.Time, log *slog.Logger) {

	ctx, cancel := context.WithTimeout(r.Context(), v.Timeout)
	defer cancel()

	log.InfoContext(ctx, "request received", "input_chars", len(v.Prompt),
		"max_tokens", v.MaxTokens, "timeout_ms", v.Timeout.Milliseconds())

	resp, err := g.client.Predict(ctx, &pb.PredictRequest{
		RequestId: reqID,
		InputText: v.Prompt,
		MaxTokens: v.MaxTokens,
	})
	elapsed := time.Since(start)
	g.metrics.Latency.Observe(elapsed.Seconds())
	if err != nil {

		if r.Context().Err() != nil {
			log.WarnContext(ctx, "client went away", "status", statusClientClosedRequest,
				"total_ms", elapsed.Milliseconds())
			g.count(statusClientClosedRequest)
			// Nothing is written, so otelhttp would record a 200; say what happened.
			span := trace.SpanFromContext(r.Context())
			span.SetAttributes(attribute.Bool("cancelled", true))
			span.SetStatus(otelcodes.Error, "client went away")
			return
		}
		e := grpcError(err)
		level := slog.LevelWarn // 503, 504: the system's state, not a bug
		if e.Status == http.StatusInternalServerError {
			level = slog.LevelError
		}
		// The real error is logged here; the client gets only the id.
		log.Log(ctx, level, "request failed", "status", e.Status, "code", status.Code(err).String(),
			"total_ms", elapsed.Milliseconds(), "error", err)
		writeError(w, e, reqID)
		g.count(e.Status)
		return
	}

	writeJSON(w, http.StatusOK, completionResponse{
		ID:        reqID,
		Model:     v.Model,
		Text:      resp.OutputText,
		Usage:     usage{CompletionTokens: resp.TokensGenerated},
		LatencyMs: elapsed.Milliseconds(),
		WorkerID:  resp.WorkerId,
	})
	g.count(http.StatusOK)
	trace.SpanFromContext(r.Context()).SetAttributes(attribute.Int("tokens", int(resp.TokensGenerated)))
	log.InfoContext(ctx, "request completed", "status", http.StatusOK, "total_ms", elapsed.Milliseconds(),
		"tokens", resp.TokensGenerated, "worker_id", resp.WorkerId)
}

// count records a finished request by HTTP status (a bounded set of values).
func (g *gateway) count(status int) {
	g.metrics.Requests.WithLabelValues(strconv.Itoa(status)).Inc()
}

func healthz(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
}

// readyz: this gateway can serve. It deliberately does not check the frontend
// (Phase 8.1 step 7): when the frontend restarted, an unready gateway left the
// Service with no endpoints, and clients got "connection refused" for ~15s
// instead of a JSON 503. Taking a gateway out of rotation only helps if another
// one could do better, and every gateway shares the same frontend. Frontend
// trouble shows up as 503s in gateway_requests_total and the logs instead.
// Later checks of the gateway's own state (API keys loaded, 8.2) belong here.
func (g *gateway) readyz(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
}

func newRequestID() string {
	b := make([]byte, 3)
	_, _ = rand.Read(b)
	return time.Now().UTC().Format("20060102-150405.000") + "-" + hex.EncodeToString(b)
}
