package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
)

func TestMetrics(t *testing.T) {
	var fail error
	f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
		if fail != nil {
			return nil, fail
		}
		return &pb.PredictResponce{TokensGenerated: 3}, nil
	}}
	g := newTestGateway(t, f)
	bg := context.Background()

	post(t, g, bg, validBody)                                            // 200
	post(t, g, bg, validBody)                                            // 200
	post(t, g, bg, `{"model":"tinyllama","prompt":""}`)                  // 400 prompt_empty
	post(t, g, bg, `{"model":"tinyllama","prompt":"x"}{}`)               // 400 trailing_data
	post(t, g, bg, `{"model":"tinyllama","prompt":"Hi","max_tokens":0}`) // 400 max_tokens
	fail = status.Error(codes.ResourceExhausted, "shed")
	post(t, g, bg, validBody) // 503

	for code, want := range map[string]float64{"200": 2, "400": 3, "503": 1} {
		if got := testutil.ToFloat64(g.metrics.Requests.WithLabelValues(code, testKey.id)); got != want {
			t.Errorf("gateway_requests_total{status=%q}: want %v, got %v", code, want, got)
		}
	}
	for reason, want := range map[string]float64{"prompt_empty": 1, "trailing_data": 1, "max_tokens": 1} {
		if got := testutil.ToFloat64(g.metrics.Rejected.WithLabelValues(reason)); got != want {
			t.Errorf("gateway_rejected_total{reason=%q}: want %v, got %v", reason, want, got)
		}
	}
	// Only the 3 forwarded requests are timed; the 3 rejections are not.
	if got := histogramCount(t, g.metrics); got != 3 {
		t.Errorf("gateway_request_duration_seconds count: want 3, got %d", got)
	}
}

func histogramCount(t *testing.T, m *metrics.GatewayMetrics) uint64 {
	t.Helper()
	families, err := m.Registry().Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range families {
		if mf.GetName() == "gateway_request_duration_seconds" {
			return mf.GetMetric()[0].GetHistogram().GetSampleCount()
		}
	}
	t.Fatal("histogram not registered")
	return 0
}

// recordSpans installs an in-memory tracer for the test and returns what it records.
func recordSpans(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()
	rec := tracetest.NewSpanRecorder()
	prevTP, prevProp := otel.GetTracerProvider(), otel.GetTextMapPropagator()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec)))
	otel.SetTextMapPropagator(propagation.TraceContext{}) // as tracing.Setup does
	t.Cleanup(func() { otel.SetTracerProvider(prevTP); otel.SetTextMapPropagator(prevProp) })
	return rec
}

func spanNamed(t *testing.T, rec *tracetest.SpanRecorder, name string) sdktrace.ReadOnlySpan {
	t.Helper()
	for _, s := range rec.Ended() {
		if s.Name() == name {
			return s
		}
	}
	t.Fatalf("no span %q", name)
	return nil
}

func attr(s sdktrace.ReadOnlySpan, key string) (attribute.Value, bool) {
	for _, kv := range s.Attributes() {
		if string(kv.Key) == key {
			return kv.Value, true
		}
	}
	return attribute.Value{}, false
}

func TestTraceStartsAtGateway(t *testing.T) {
	rec := recordSpans(t)
	var gotTraceparent string
	f := &fakeFrontend{predict: func(ctx context.Context, _ *pb.PredictRequest) (*pb.PredictResponce, error) {
		md, _ := metadata.FromIncomingContext(ctx)
		if v := md.Get("traceparent"); len(v) > 0 {
			gotTraceparent = v[0]
		}
		return &pb.PredictResponce{TokensGenerated: 3}, nil
	}}
	g := newTestGateway(t, f)

	// A client that sends its own trace context, as anyone on the internet can.
	const clientTrace = "0af7651916cd43dd8448eb211c80319c"
	r := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(validBody))
	r.Header.Set("traceparent", "00-"+clientTrace+"-b7ad6b7169203331-01")
	r.Header.Set("Authorization", "Bearer "+testKey.key)
	w := httptest.NewRecorder()
	g.routes().ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}

	server := spanNamed(t, rec, "POST /v1/completions")
	// A new root: not a child of the client's span, not in the client's trace.
	if server.Parent().IsValid() || server.SpanContext().TraceID().String() == clientTrace {
		t.Fatalf("gateway span joined the client's trace (parent %v)", server.Parent())
	}
	// ...but linked to it, so the client's trace can still be found.
	if l := server.Links(); len(l) != 1 || l[0].SpanContext.TraceID().String() != clientTrace {
		t.Fatalf("want one link to the client's trace, got %+v", l)
	}
	if v, ok := attr(server, "request_id"); !ok || v.AsString() != w.Header().Get("X-Request-Id") {
		t.Fatalf("request_id attribute: %v %v", v, ok)
	}
	if v, ok := attr(server, "key_id"); !ok || v.AsString() != testKey.id {
		t.Fatalf("key_id attribute: %v %v", v, ok)
	}
	if v, ok := attr(server, "tokens"); !ok || v.AsInt64() != 3 {
		t.Fatalf("tokens attribute: %v %v", v, ok)
	}

	// The gRPC client span is a child of the server span, and the frontend
	// receives the same trace id: its spans will join this trace.
	client := spanNamed(t, rec, "inference.InferenceService/Predict")
	if client.Parent().SpanID() != server.SpanContext().SpanID() {
		t.Fatal("gRPC client span is not a child of the gateway's server span")
	}
	if !strings.Contains(gotTraceparent, server.SpanContext().TraceID().String()) {
		t.Fatalf("frontend got traceparent %q, want trace %s", gotTraceparent, server.SpanContext().TraceID())
	}
}

func TestProbesNotTraced(t *testing.T) {
	rec := recordSpans(t)
	g := &gateway{}
	for _, path := range []string{"/healthz", "/readyz"} {
		g.routes().ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, path, nil))
	}
	if n := len(rec.Ended()); n != 0 {
		t.Fatalf("probes made %d spans, want 0", n)
	}
}

func TestClientGoneSpan(t *testing.T) {
	rec := recordSpans(t)
	f := &fakeFrontend{predict: func(ctx context.Context, _ *pb.PredictRequest) (*pb.PredictResponce, error) {
		<-ctx.Done()
		return nil, status.FromContextError(ctx.Err()).Err()
	}}
	g := newTestGateway(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	post(t, g, ctx, validBody)

	// Nothing was written, so otelhttp sees a 200; the span must still say error.
	server := spanNamed(t, rec, "POST /v1/completions")
	if server.Status().Code != otelcodes.Error {
		t.Fatalf("want span status Error for a client that went away, got %v", server.Status())
	}
	if got := testutil.ToFloat64(g.metrics.Requests.WithLabelValues("499", testKey.id)); got != 1 {
		t.Fatalf("gateway_requests_total{status=\"499\"}: want 1, got %v", got)
	}
}
