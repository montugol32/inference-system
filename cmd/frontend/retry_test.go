package main

import (
	"context"
	"testing"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// scriptedClient answers each Predict with the next error in errs.
type scriptedClient struct {
	errs  []error
	calls int
}

func (c *scriptedClient) Predict(context.Context, *pb.PredictRequest, ...grpc.CallOption) (*pb.PredictResponce, error) {
	err := c.errs[c.calls]
	c.calls++
	if err == nil {
		return &pb.PredictResponce{WorkerId: "w"}, nil
	}
	return nil, err
}

// Regression (Phase 8.1 step 7): with no worker reachable, the frontend
// reported ResourceExhausted, and the gateway told clients "all workers are
// busy, retry later". The code after the retries must say which it was.
func TestRetryOutcomeClassification(t *testing.T) {
	busy := status.Error(codes.ResourceExhausted, "worker queue full")
	gone := status.Error(codes.Unavailable, "connection refused")

	tests := []struct {
		name        string
		errs        []error
		wantCode    codes.Code
		wantOutcome string
	}{
		{"no worker reachable", []error{gone, gone, gone}, codes.Unavailable, "unavailable"},
		{"every worker busy", []error{busy, busy, busy}, codes.ResourceExhausted, "exhausted"},
		{"busy then gone", []error{busy, gone, gone}, codes.ResourceExhausted, "exhausted"},
		{"gone then busy", []error{gone, gone, busy}, codes.ResourceExhausted, "exhausted"},
		{"gone then ok", []error{gone, nil}, codes.OK, "ok"},
		{"not retried", []error{status.Error(codes.Internal, "boom")}, codes.Internal, "error"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := &scriptedClient{errs: tt.errs}
			f := &Frontend{client: client, metrics: metrics.NewFrontendMetrics()}

			_, err := f.Predict(context.Background(), &pb.PredictRequest{RequestId: "r"})
			if got := status.Code(err); got != tt.wantCode {
				t.Fatalf("code: want %v, got %v (%v)", tt.wantCode, got, err)
			}
			if got := testutil.ToFloat64(f.metrics.Requests.WithLabelValues(tt.wantOutcome)); got != 1 {
				t.Fatalf("frontend_requests_total{outcome=%q}: want 1, got %v", tt.wantOutcome, got)
			}
			if client.calls != len(tt.errs) {
				t.Fatalf("attempts: want %d, got %d", len(tt.errs), client.calls)
			}
		})
	}
}
