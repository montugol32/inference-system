package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"strings"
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
	keys           *keyStore
	limiter        *limiter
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
	span := trace.SpanFromContext(r.Context())
	// Findable in Jaeger by request id (Tags: request_id=...), as in the frontend.
	span.SetAttributes(attribute.String("request_id", reqID))

	// Who is calling comes first: an unauthenticated caller learns nothing about
	// the validation rules, and costs us one hash.
	key, reason := g.authenticate(r)
	if key == nil {
		w.Header().Set("WWW-Authenticate", `Bearer realm="inference"`)
		g.reject(w, r, log, reqID, keyIDNone, reason, &apiError{Status: http.StatusUnauthorized,
			Type: "unauthorized", Message: "missing or invalid API key"})
		return
	}
	// From here on every log line, the span and the metrics carry the key's id,
	// never the key.
	log = log.With("key_id", key.ID)
	span.SetAttributes(attribute.String("key_id", key.ID))

	// The request rate comes before validation: invalid requests count too, so
	// a client cannot hammer the gateway with them for free.
	ri := g.limiter.allowRequest(key)
	setRateHeaders(w, ri)
	if ri.RetryAfter > 0 {
		g.reject(w, r, log, reqID, key.ID, "rate_limited", &apiError{Status: http.StatusTooManyRequests,
			Type: "rate_limited", RetryAfter: retryAfterSeconds(ri.RetryAfter),
			Message: fmt.Sprintf("this API key is limited to %d requests per minute", ri.Limit)})
		return
	}

	req, rerr := decodeRequest(w, r)
	var v *validRequest
	if rerr == nil {
		v, rerr = validate(req, g.maxTokensLimit)
	}
	if rerr != nil {
		g.reject(w, r, log, reqID, key.ID, rerr.Reason, rerr.apiError())
		return
	}

	// The daily token quota needs max_tokens, so it comes after validation.
	res, qi := g.limiter.reserveTokens(key, int64(v.MaxTokens))
	setQuotaHeaders(w, qi.Limit, qi.Remaining)
	if res == nil {
		g.reject(w, r, log, reqID, key.ID, "quota_exceeded", &apiError{Status: http.StatusTooManyRequests,
			Type: "quota_exceeded", RetryAfter: retryAfterSeconds(qi.RetryAfter),
			Message: fmt.Sprintf("daily token quota: %d of %d tokens left today (UTC), max_tokens is %d",
				qi.Remaining, qi.Limit, v.MaxTokens)})
		return
	}
	g.forward(w, r, v, key, res, reqID, start, log)
}

// authenticate returns the caller's key, or nil and the rejection reason
// (missing_key, invalid_key). A revoked key is just an invalid one: the client
// cannot tell them apart, and does not need to.
func (g *gateway) authenticate(r *http.Request) (*apiKey, string) {
	h := r.Header.Get("Authorization")
	if h == "" {
		return nil, "missing_key"
	}
	scheme, token, ok := strings.Cut(h, " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") || token == "" {
		return nil, "invalid_key"
	}
	if k := g.keys.lookup(token); k != nil {
		return k, ""
	}
	return nil, "invalid_key"
}

// reject answers a request refused at the edge (never forwarded).
func (g *gateway) reject(w http.ResponseWriter, r *http.Request, log *slog.Logger,
	reqID, keyID, reason string, e *apiError) {
	log.InfoContext(r.Context(), "request rejected", "status", e.Status, "reason", reason)
	g.metrics.Rejected.WithLabelValues(reason).Inc()
	g.count(e.Status, keyID)
	writeError(w, e, reqID)
}

func (g *gateway) forward(w http.ResponseWriter, r *http.Request, v *validRequest, key *apiKey,
	res *reservation, reqID string, start time.Time, log *slog.Logger) {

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
		// Nothing generated reached the client: give the reservation back.
		setQuotaHeaders(w, key.Limits.TokensPerDay, g.limiter.settle(res, 0))

		if r.Context().Err() != nil {
			log.WarnContext(ctx, "client went away", "status", statusClientClosedRequest,
				"total_ms", elapsed.Milliseconds())
			g.count(statusClientClosedRequest, key.ID)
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
		g.count(e.Status, key.ID)
		return
	}

	setQuotaHeaders(w, key.Limits.TokensPerDay, g.limiter.settle(res, int64(resp.TokensGenerated)))
	writeJSON(w, http.StatusOK, completionResponse{
		ID:        reqID,
		Model:     v.Model,
		Text:      resp.OutputText,
		Usage:     usage{CompletionTokens: resp.TokensGenerated},
		LatencyMs: elapsed.Milliseconds(),
		WorkerID:  resp.WorkerId,
	})
	g.count(http.StatusOK, key.ID)
	g.metrics.Tokens.WithLabelValues(key.ID).Add(float64(resp.TokensGenerated))
	trace.SpanFromContext(r.Context()).SetAttributes(attribute.Int("tokens", int(resp.TokensGenerated)))
	log.InfoContext(ctx, "request completed", "status", http.StatusOK, "total_ms", elapsed.Milliseconds(),
		"tokens", resp.TokensGenerated, "worker_id", resp.WorkerId)
}

// count records a finished request by HTTP status and key id. Both are bounded
// sets: a handful of codes, and the keys in keys.json ("none" for a 401).
func (g *gateway) count(status int, keyID string) {
	g.metrics.Requests.WithLabelValues(strconv.Itoa(status), keyID).Inc()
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
// API keys need no check here: the gateway does not start without a valid key
// file, and a failed reload keeps the last good keys.
func (g *gateway) readyz(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
}

func newRequestID() string {
	b := make([]byte, 3)
	_, _ = rand.Read(b)
	return time.Now().UTC().Format("20060102-150405.000") + "-" + hex.EncodeToString(b)
}

// setRateHeaders describes the key's request bucket: requests per minute, how
// many could be sent right now, and seconds until the bucket is full again.
func setRateHeaders(w http.ResponseWriter, ri rateInfo) {
	h := w.Header()
	h.Set("X-RateLimit-Limit", strconv.Itoa(ri.Limit))
	h.Set("X-RateLimit-Remaining", strconv.Itoa(ri.Remaining))
	h.Set("X-RateLimit-Reset", strconv.Itoa(retryAfterSeconds(ri.Reset)))
}

// setQuotaHeaders describes the key's daily token quota (resets at UTC midnight).
func setQuotaHeaders(w http.ResponseWriter, limit, remaining int64) {
	h := w.Header()
	h.Set("X-RateLimit-Limit-Tokens", strconv.FormatInt(limit, 10))
	h.Set("X-RateLimit-Remaining-Tokens", strconv.FormatInt(remaining, 10))
}

// retryAfterSeconds rounds up: a client that waits the advertised whole seconds
// must find the limit lifted.
func retryAfterSeconds(d time.Duration) int {
	return int(math.Ceil(d.Seconds()))
}
