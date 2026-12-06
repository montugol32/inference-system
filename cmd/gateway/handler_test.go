package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/montugol32/inference-system/internal/metrics"
	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
)

// fakeFrontend is an in-process gRPC frontend. Each test sets predict; the fake
// records what reached it, so a test can assert a request never did.
type fakeFrontend struct {
	pb.UnimplementedInferenceServiceServer
	predict func(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error)

	mu       sync.Mutex
	calls    int
	last     *pb.PredictRequest
	deadline time.Duration // time left on the incoming context when the call arrived
}

func (f *fakeFrontend) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	f.mu.Lock()
	f.calls++
	f.last = req
	if d, ok := ctx.Deadline(); ok {
		f.deadline = time.Until(d)
	}
	f.mu.Unlock()
	return f.predict(ctx, req)
}

// newTestGateway connects a gateway to f over an in-memory listener (bufconn):
// real gRPC, real status codes and deadlines, no ports.
func newTestGateway(t *testing.T, f *fakeFrontend) *gateway {
	t.Helper()
	g, _ := newTestGatewayWithStop(t, f)
	return g
}

// newTestGatewayWithStop also returns a function that stops the fake frontend.
func newTestGatewayWithStop(t *testing.T, f *fakeFrontend) (*gateway, func()) {
	t.Helper()
	lis := bufconn.Listen(1 << 20)
	srv := grpc.NewServer()
	pb.RegisterInferenceServiceServer(srv, f)
	go srv.Serve(lis)
	t.Cleanup(srv.Stop)

	conn, err := grpc.NewClient("passthrough:///bufnet", append(frontendDialOptions(),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return lis.DialContext(ctx) }))...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	return &gateway{client: pb.NewInferenceServiceClient(conn), metrics: metrics.NewGatewayMetrics(),
		maxTokensLimit: 512, keys: testKeyStore(t, testKeys...), limiter: newLimiter(nil)}, srv.Stop
}

// Test API keys: two keys, so a test can show one key does not affect another.
var (
	testKey  = testKeyPair{id: "test-1", key: "isk_" + strings.Repeat("a1", 32), lim: generous}
	testKey2 = testKeyPair{id: "test-2", key: "isk_" + strings.Repeat("b2", 32), lim: generous}
	testKeys = []testKeyPair{testKey, testKey2}
	// generous limits keep tests that are not about limits away from them.
	generous = limits{RequestsPerMinute: 60_000, Burst: 1000, TokensPerDay: 1 << 40}
)

type testKeyPair struct {
	id, key string
	lim     limits
}

func (k testKeyPair) hash() string {
	sum := sha256.Sum256([]byte(k.key))
	return hex.EncodeToString(sum[:])
}

func (k testKeyPair) entry() string {
	return fmt.Sprintf(`{"id":%q,"sha256":%q,"requests_per_minute":%d,"burst":%d,"tokens_per_day":%d}`,
		k.id, k.hash(), k.lim.RequestsPerMinute, k.lim.Burst, k.lim.TokensPerDay)
}

// keysJSON is a keys.json holding keys.
func keysJSON(keys ...testKeyPair) string {
	entries := make([]string, len(keys))
	for i, k := range keys {
		entries[i] = k.entry()
	}
	return `{"keys":[` + strings.Join(entries, ",") + `]}`
}

func testKeyStore(t *testing.T, keys ...testKeyPair) *keyStore {
	t.Helper()
	path := filepath.Join(t.TempDir(), "keys.json")
	if err := os.WriteFile(path, []byte(keysJSON(keys...)), 0o600); err != nil {
		t.Fatal(err)
	}
	ks, err := newKeyStore(path, nil)
	if err != nil {
		t.Fatal(err)
	}
	return ks
}

// post sends body with testKey.
func post(t *testing.T, g *gateway, ctx context.Context, body string) *httptest.ResponseRecorder {
	t.Helper()
	return postAuth(t, g, ctx, body, "Bearer "+testKey.key)
}

// postAuth sends body with the given Authorization header ("" = none).
func postAuth(t *testing.T, g *gateway, ctx context.Context, body, auth string) *httptest.ResponseRecorder {
	t.Helper()
	r := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)).WithContext(ctx)
	if auth != "" {
		r.Header.Set("Authorization", auth)
	}
	rec := httptest.NewRecorder()
	g.routes().ServeHTTP(rec, r)
	return rec
}

const validBody = `{"model":"tinyllama","prompt":"Hello","max_tokens":16,"timeout_ms":5000}`

func TestCompletionsOK(t *testing.T) {
	f := &fakeFrontend{predict: func(_ context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{RequestId: req.RequestId, OutputText: "Hi there",
			TokensGenerated: 3, WorkerId: "inference-pair-0"}, nil
	}}
	g := newTestGateway(t, f)
	rec := post(t, g, context.Background(), validBody)

	if rec.Code != http.StatusOK {
		t.Fatalf("status: want 200, got %d: %s", rec.Code, rec.Body)
	}
	var resp completionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("body: %v: %s", err, rec.Body)
	}
	reqID := rec.Header().Get("X-Request-Id")
	if reqID == "" || resp.ID != reqID {
		t.Fatalf("X-Request-Id %q must be set and equal the body's id %q", reqID, resp.ID)
	}
	if resp.Text != "Hi there" || resp.Usage.CompletionTokens != 3 || resp.WorkerID != "inference-pair-0" || resp.Model != "tinyllama" {
		t.Fatalf("unexpected body: %+v", resp)
	}

	// What reached the frontend: our id, the prompt, max_tokens, and timeout_ms
	// as the gRPC deadline.
	if f.last.RequestId != reqID || f.last.InputText != "Hello" || f.last.MaxTokens != 16 {
		t.Fatalf("frontend got %+v", f.last)
	}
	if f.deadline <= 4*time.Second || f.deadline > 5*time.Second {
		t.Fatalf("frontend deadline: want just under 5s (timeout_ms), got %v", f.deadline)
	}
}

func TestCompletionsErrors(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		err        error // what the fake frontend returns
		wantStatus int
		wantType   string
		wantRetry  string
		wantCalls  int // 0: rejected at the edge, never forwarded
	}{
		{"invalid input", `{"model":"tinyllama","prompt":""}`, nil, 400, "invalid_request", "", 0},
		{"unknown field", `{"model":"tinyllama","prompt":"Hi","max_token":5}`, nil, 400, "invalid_request", "", 0},
		{"overloaded", validBody, status.Error(codes.ResourceExhausted, "all 3 attempts shed"), 503, "overloaded", "2", 1},
		{"no worker", validBody, status.Error(codes.Unavailable, "no healthy upstream"), 503, "unavailable", "", 1},
		{"timeout", validBody, status.Error(codes.DeadlineExceeded, "deadline"), 504, "timeout", "", 1},
		{"internal", validBody, status.Error(codes.Unknown, "model error: CUDA OOM"), 500, "internal", "", 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
				return nil, tt.err
			}}
			rec := post(t, newTestGateway(t, f), context.Background(), tt.body)

			if rec.Code != tt.wantStatus {
				t.Fatalf("status: want %d, got %d: %s", tt.wantStatus, rec.Code, rec.Body)
			}
			if got := rec.Header().Get("Retry-After"); got != tt.wantRetry {
				t.Fatalf("Retry-After: want %q, got %q", tt.wantRetry, got)
			}
			var body errorResponse
			if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
				t.Fatalf("body: %v: %s", err, rec.Body)
			}
			if body.Error.Type != tt.wantType || body.Error.RequestID != rec.Header().Get("X-Request-Id") {
				t.Fatalf("body %+v, X-Request-Id %q", body.Error, rec.Header().Get("X-Request-Id"))
			}
			if strings.Contains(rec.Body.String(), "CUDA") {
				t.Fatalf("internal error text leaked to the client: %s", rec.Body)
			}
			if f.calls != tt.wantCalls {
				t.Fatalf("frontend calls: want %d, got %d", tt.wantCalls, f.calls)
			}
		})
	}
}

func TestCompletionsRealDeadline(t *testing.T) {
	// The frontend hangs; timeout_ms (the minimum, 1s) must end the call with 504.
	f := &fakeFrontend{predict: func(ctx context.Context, _ *pb.PredictRequest) (*pb.PredictResponce, error) {
		<-ctx.Done()
		return nil, status.FromContextError(ctx.Err()).Err()
	}}
	start := time.Now()
	rec := post(t, newTestGateway(t, f), context.Background(),
		`{"model":"tinyllama","prompt":"Hi","timeout_ms":1000}`)
	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("status: want 504, got %d: %s", rec.Code, rec.Body)
	}
	if took := time.Since(start); took < time.Second || took > 2*time.Second {
		t.Fatalf("took %v, want about 1s", took)
	}
}

func TestCompletionsClientGone(t *testing.T) {
	// The client disconnects mid-request: the call downstream is cancelled and
	// nothing is written (nobody is there to read it).
	cancelled := make(chan struct{})
	f := &fakeFrontend{predict: func(ctx context.Context, _ *pb.PredictRequest) (*pb.PredictResponce, error) {
		<-ctx.Done()
		close(cancelled)
		return nil, status.FromContextError(ctx.Err()).Err()
	}}
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	rec := post(t, newTestGateway(t, f), ctx, validBody)

	select {
	case <-cancelled:
	case <-time.After(time.Second):
		t.Fatal("the frontend's call was not cancelled")
	}
	if rec.Body.Len() != 0 {
		t.Fatalf("want no body for a client that went away, got %d: %s", rec.Code, rec.Body)
	}
}

func TestMethodNotAllowed(t *testing.T) {
	g := &gateway{}
	rec := httptest.NewRecorder()
	g.routes().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/completions", nil))
	if rec.Code != http.StatusMethodNotAllowed || rec.Header().Get("Allow") != "POST" {
		t.Fatalf("want 405 with Allow: POST, got %d, Allow %q", rec.Code, rec.Header().Get("Allow"))
	}
}

// Regression (Phase 8.1 step 7): readiness must not follow the frontend. With the
// frontend gone, an unready gateway made clients get "connection refused"
// instead of a JSON 503.
func TestReadyzIgnoresFrontend(t *testing.T) {
	f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{}, nil
	}}
	g, stopFrontend := newTestGatewayWithStop(t, f)
	stopFrontend() // the frontend goes away

	rec := httptest.NewRecorder()
	g.routes().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/readyz with the frontend down: want 200, got %d", rec.Code)
	}
	// ...and the API still answers, with a JSON 503 rather than no connection.
	api := post(t, g, context.Background(), validBody)
	if api.Code != http.StatusServiceUnavailable {
		t.Fatalf("API with the frontend down: want 503, got %d: %s", api.Code, api.Body)
	}
}

// Regression (Phase 8.1 step 7): the edge enforces --max-tokens-limit, so a
// request the workers would silently cap is rejected with a clear 400 instead.
func TestMaxTokensLimitEnforced(t *testing.T) {
	f := &fakeFrontend{predict: func(_ context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{TokensGenerated: req.MaxTokens}, nil
	}}
	g := newTestGateway(t, f)
	g.maxTokensLimit = 128

	over := post(t, g, context.Background(), `{"model":"tinyllama","prompt":"Hi","max_tokens":300}`)
	if over.Code != http.StatusBadRequest || !strings.Contains(over.Body.String(), "max_tokens must be 1-128") {
		t.Fatalf("max_tokens 300 with limit 128: want 400 naming 1-128, got %d: %s", over.Code, over.Body)
	}
	if f.calls != 0 {
		t.Fatalf("a request over the limit reached the frontend (%d calls)", f.calls)
	}
	at := post(t, g, context.Background(), `{"model":"tinyllama","prompt":"Hi","max_tokens":128}`)
	if at.Code != http.StatusOK || f.last.MaxTokens != 128 {
		t.Fatalf("max_tokens 128 with limit 128: want 200 forwarding 128, got %d (forwarded %d)", at.Code, f.last.MaxTokens)
	}
}

func TestRequestIDsUnique(t *testing.T) {
	seen := map[string]bool{}
	for range 1000 {
		id := newRequestID()
		if seen[id] {
			t.Fatalf("duplicate request id %s", id)
		}
		seen[id] = true
	}
}
