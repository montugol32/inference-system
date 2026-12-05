package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestGRPCError(t *testing.T) {
	tests := []struct {
		name       string
		err        error
		wantStatus int
		wantType   string
		wantRetry  int
	}{
		{"overloaded", status.Error(codes.ResourceExhausted, "worker queue full"), 503, "overloaded", 2},
		{"no worker", status.Error(codes.Unavailable, "no healthy upstream"), 503, "unavailable", 0},
		{"timeout", status.Error(codes.DeadlineExceeded, "context deadline exceeded"), 504, "timeout", 0},
		{"client gone", status.Error(codes.Canceled, "context canceled"), 499, "cancelled", 0},
		{"internal", status.Error(codes.Internal, "boom"), 500, "internal", 0},
		{"unknown", status.Error(codes.Unknown, "model error: CUDA OOM"), 500, "internal", 0},
		{"invalid argument downstream", status.Error(codes.InvalidArgument, "bad"), 500, "internal", 0},
		{"not a grpc error", errors.New("dial tcp 10.244.0.7:8080: connection refused"), 500, "internal", 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := grpcError(tt.err)
			if got.Status != tt.wantStatus || got.Type != tt.wantType || got.RetryAfter != tt.wantRetry {
				t.Fatalf("want %d/%s/retry=%d, got %d/%s/retry=%d",
					tt.wantStatus, tt.wantType, tt.wantRetry, got.Status, got.Type, got.RetryAfter)
			}
			// The client never sees internal error text.
			if strings.Contains(got.Message, status.Convert(tt.err).Message()) {
				t.Fatalf("message %q leaks the internal error %q", got.Message, tt.err)
			}
		})
	}
}

func TestWriteError(t *testing.T) {
	tests := []struct {
		name      string
		err       *apiError
		wantRetry string
	}{
		{"with retry-after", grpcError(status.Error(codes.ResourceExhausted, "")), "2"},
		{"without retry-after", grpcError(status.Error(codes.Unavailable, "")), ""},
		{"request error", badRequest("max_tokens", "max_tokens must be 1-512 (got 0)").apiError(), ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			writeError(rec, tt.err, "req-123")

			if rec.Code != tt.err.Status {
				t.Fatalf("status: want %d, got %d", tt.err.Status, rec.Code)
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
				t.Fatalf("Content-Type: want application/json, got %q", ct)
			}
			if got := rec.Header().Get("Retry-After"); got != tt.wantRetry {
				t.Fatalf("Retry-After: want %q, got %q", tt.wantRetry, got)
			}
			var body errorResponse
			if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
				t.Fatalf("body is not JSON: %v: %s", err, rec.Body)
			}
			want := errorBody{Type: tt.err.Type, Message: tt.err.Message, RequestID: "req-123"}
			if body.Error != want {
				t.Fatalf("body: want %+v, got %+v", want, body.Error)
			}
		})
	}
}

func TestRequestErrorType(t *testing.T) {
	// 400 and 413 are both the client's input: same type, status kept.
	for _, e := range []*requestError{
		badRequest("prompt_empty", "prompt must not be empty"),
		{Status: http.StatusRequestEntityTooLarge, Reason: "body_too_large", Message: "too large"},
	} {
		got := e.apiError()
		if got.Type != "invalid_request" || got.Status != e.Status || got.Message != e.Message {
			t.Fatalf("%+v -> %+v", e, got)
		}
	}
}
