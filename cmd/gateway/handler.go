package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"log/slog"
	"net/http"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc/connectivity"
	"google.golang.org/grpc/status"
)

type gateway struct {
	client    pb.InferenceServiceClient
	connState func() connectivity.State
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
	mux.HandleFunc("POST /v1/completions", g.completions)
	mux.HandleFunc("GET /healthz", healthz)
	mux.HandleFunc("GET /readyz", g.readyz)
	return mux
}

func (g *gateway) completions(w http.ResponseWriter, r *http.Request) {
	start := time.Now()

	reqID := newRequestID()
	w.Header().Set("X-Request-Id", reqID)
	log := slog.With("request_id", reqID)

	req, rerr := decodeRequest(w, r)
	if rerr == nil {
		var v *validRequest
		if v, rerr = validate(req); rerr == nil {
			g.forward(w, r, v, reqID, start, log)
			return
		}
	}
	log.InfoContext(r.Context(), "request rejected", "status", rerr.Status, "reason", rerr.Reason)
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
	if err != nil {

		if r.Context().Err() != nil {
			log.WarnContext(ctx, "client went away", "status", statusClientClosedRequest,
				"total_ms", elapsed.Milliseconds())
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
	log.InfoContext(ctx, "request completed", "status", http.StatusOK, "total_ms", elapsed.Milliseconds(),
		"tokens", resp.TokensGenerated, "worker_id", resp.WorkerId)
}

func healthz(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
}

func (g *gateway) readyz(w http.ResponseWriter, _ *http.Request) {
	switch s := g.connState(); s {
	case connectivity.Ready, connectivity.Idle:
		w.WriteHeader(http.StatusOK)
	default:
		http.Error(w, "frontend connection "+s.String(), http.StatusServiceUnavailable)
	}
}

func newRequestID() string {
	b := make([]byte, 3)
	_, _ = rand.Read(b)
	return time.Now().UTC().Format("20060102-150405.000") + "-" + hex.EncodeToString(b)
}
