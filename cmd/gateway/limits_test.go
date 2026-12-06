package main

import (
	"context"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// fakeClock is a settable clock for the limiter.
type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *fakeClock) add(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

func newFakeClock(s string) *fakeClock {
	t, err := time.Parse(time.RFC3339, s)
	if err != nil {
		panic(err)
	}
	return &fakeClock{t: t}
}

// The plan's burst check (8.3): burst 5, 6 per minute, 20 requests at once →
// exactly 5 allowed, 15 refused.
func TestRequestBucketExact(t *testing.T) {
	clock := newFakeClock("2026-12-06T12:00:00Z")
	l := newLimiter(clock.now)
	k := &apiKey{ID: "burst", Limits: limits{RequestsPerMinute: 6, Burst: 5, TokensPerDay: 1000}}

	allowed := 0
	var last rateInfo
	for range 20 {
		last = l.allowRequest(k)
		if last.RetryAfter == 0 {
			allowed++
		}
	}
	if allowed != 5 {
		t.Fatalf("burst 5: want exactly 5 allowed of 20, got %d", allowed)
	}
	// 6 per minute = one every 10s; the bucket is empty, so the next is 10s away
	// and a full refill (5 requests) is 50s away.
	if last.RetryAfter != 10*time.Second || last.Remaining != 0 || last.Reset != 50*time.Second || last.Limit != 6 {
		t.Fatalf("refused request info: %+v", last)
	}
	// Refusals take nothing from the bucket: after 10s exactly one more fits.
	clock.add(10 * time.Second)
	if l.allowRequest(k).RetryAfter != 0 {
		t.Fatal("after 10s one request should be allowed")
	}
	if l.allowRequest(k).RetryAfter == 0 {
		t.Fatal("...and only one")
	}
}

// The plan's quota check (8.3): tokens_per_day 200 is refused once the
// generated tokens reach 200; another key is unaffected.
func TestTokenQuota(t *testing.T) {
	clock := newFakeClock("2026-12-06T12:00:00Z")
	l := newLimiter(clock.now)
	k := &apiKey{ID: "quota", Limits: limits{RequestsPerMinute: 60, Burst: 60, TokensPerDay: 200}}
	other := &apiKey{ID: "other", Limits: limits{RequestsPerMinute: 60, Burst: 60, TokensPerDay: 200}}

	// Three requests reserve 64 each; two generate all 64, one stops early at 10.
	for _, gen := range []int64{64, 10, 64} {
		res, _ := l.reserveTokens(k, 64)
		if res == nil {
			t.Fatal("reservation refused with quota left")
		}
		l.settle(res, gen)
	}
	// 138 used, 62 left: 64 does not fit, 62 does.
	if res, qi := l.reserveTokens(k, 64); res != nil || qi.Remaining != 62 || qi.Limit != 200 {
		t.Fatalf("64 with 62 left: want refused showing 62 left, got res=%v %+v", res, qi)
	}
	res, _ := l.reserveTokens(k, 62)
	if res == nil {
		t.Fatal("62 with 62 left should fit")
	}
	if left := l.settle(res, 62); left != 0 {
		t.Fatalf("after reaching 200: want 0 left, got %d", left)
	}
	res, qi := l.reserveTokens(k, 1)
	if res != nil {
		t.Fatal("quota reached 200, yet 1 more token was allowed")
	}
	if qi.RetryAfter != 12*time.Hour {
		t.Fatalf("Retry-After: want 12h (until UTC midnight), got %v", qi.RetryAfter)
	}
	if res, _ := l.reserveTokens(other, 200); res == nil {
		t.Fatal("another key was affected by this key's quota")
	}
}

func TestTokenQuotaResetsAtUTCMidnight(t *testing.T) {
	// 23:59:50 in UTC; the local time zone must not matter.
	clock := newFakeClock("2026-12-07T05:29:50+05:30")
	l := newLimiter(clock.now)
	k := &apiKey{ID: "q", Limits: limits{RequestsPerMinute: 60, Burst: 60, TokensPerDay: 100}}

	res, _ := l.reserveTokens(k, 100)
	l.settle(res, 100)
	_, qi := l.reserveTokens(k, 1)
	if qi.RetryAfter != 10*time.Second {
		t.Fatalf("at 23:59:50 UTC: want Retry-After 10s, got %v", qi.RetryAfter)
	}
	clock.add(9 * time.Second)
	if res, _ := l.reserveTokens(k, 1); res != nil {
		t.Fatal("quota reset before midnight")
	}
	clock.add(2 * time.Second) // 00:00:01
	if res, _ := l.reserveTokens(k, 100); res == nil {
		t.Fatal("quota did not reset at UTC midnight")
	}
}

func TestReservationAcrossMidnightIsDropped(t *testing.T) {
	clock := newFakeClock("2026-12-06T23:59:59Z")
	l := newLimiter(clock.now)
	k := &apiKey{ID: "q", Limits: limits{RequestsPerMinute: 60, Burst: 60, TokensPerDay: 100}}
	res, _ := l.reserveTokens(k, 100) // reserved yesterday...
	clock.add(2 * time.Second)
	l.reserveTokens(k, 0) // (the new day starts at the next request)
	l.settle(res, 100)    // ...settled today: must not count against today
	if res, _ := l.reserveTokens(k, 100); res == nil {
		t.Fatal("yesterday's request was charged to today")
	}
}

// Reservations stop concurrent requests from one key overshooting together.
func TestConcurrentReservationsDoNotOvershoot(t *testing.T) {
	l := newLimiter(nil)
	k := &apiKey{ID: "c", Limits: limits{RequestsPerMinute: 60, Burst: 60, TokensPerDay: 200}}
	var ok atomic.Int32
	var wg sync.WaitGroup
	for range 50 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if res, _ := l.reserveTokens(k, 10); res != nil {
				ok.Add(1)
			}
		}()
	}
	wg.Wait()
	if ok.Load() != 20 {
		t.Fatalf("200 tokens / 10 each: want exactly 20 reservations, got %d", ok.Load())
	}
}

func TestLimitsChangeOnReload(t *testing.T) {
	clock := newFakeClock("2026-12-06T12:00:00Z")
	l := newLimiter(clock.now)
	k := &apiKey{ID: "r", Limits: limits{RequestsPerMinute: 6, Burst: 1, TokensPerDay: 10}}
	l.allowRequest(k)
	if l.allowRequest(k).RetryAfter == 0 {
		t.Fatal("burst 1: the second request should be refused")
	}
	// A reload raises the limits (a new *apiKey with the same id).
	k2 := &apiKey{ID: "r", Limits: limits{RequestsPerMinute: 6000, Burst: 10, TokensPerDay: 50}}
	// The new rate applies from the reload on: the second before it filled the
	// bucket at the old 0.1/s (0.1 tokens), so at 100/s the next token is 9ms away.
	clock.add(time.Second)
	if ri := l.allowRequest(k2); ri.Limit != 6000 || ri.RetryAfter != 9*time.Millisecond {
		t.Fatalf("at the reload: want limit 6000 and 9ms to wait, got %+v", ri)
	}
	clock.add(9 * time.Millisecond)
	if ri := l.allowRequest(k2); ri.RetryAfter != 0 {
		t.Fatalf("9ms after raising the limit: want allowed, got %+v", ri)
	}
	if res, _ := l.reserveTokens(k2, 50); res == nil {
		t.Fatal("raised token quota not applied")
	}
}

// Through the handler, with the real clock: the plan's burst check end to end.
func TestHandlerRateLimit(t *testing.T) {
	f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{TokensGenerated: 1}, nil
	}}
	g := newTestGateway(t, f)
	limited := testKeyPair{id: "burst", key: "isk_" + strings.Repeat("d4", 32),
		lim: limits{RequestsPerMinute: 6, Burst: 5, TokensPerDay: 1_000_000}}
	g.keys = testKeyStore(t, testKey, limited)

	codes := map[int]int{}
	var refused *strings.Builder
	for range 20 {
		rec := postAuth(t, g, context.Background(), validBody, "Bearer "+limited.key)
		codes[rec.Code]++
		if rec.Code == 429 && refused == nil {
			refused = &strings.Builder{}
			refused.WriteString(rec.Body.String())
			for _, h := range []string{"Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"} {
				refused.WriteString(" " + h + "=" + rec.Header().Get(h))
			}
		}
	}
	if codes[200] != 5 || codes[429] != 15 {
		t.Fatalf("burst 5: want 5×200 + 15×429, got %v", codes)
	}
	got := refused.String()
	for _, want := range []string{`"type":"rate_limited"`, "6 requests per minute",
		"Retry-After=10", "X-RateLimit-Limit=6", "X-RateLimit-Remaining=0", "X-RateLimit-Reset=50"} {
		if !strings.Contains(got, want) {
			t.Fatalf("429 response missing %q: %s", want, got)
		}
	}
	if f.calls != 5 {
		t.Fatalf("frontend calls: want 5, got %d", f.calls)
	}
	if n := testutil.ToFloat64(g.metrics.Rejected.WithLabelValues("rate_limited")); n != 15 {
		t.Fatalf(`gateway_rejected_total{reason="rate_limited"}: want 15, got %v`, n)
	}
	if n := testutil.ToFloat64(g.metrics.Requests.WithLabelValues("429", "burst")); n != 15 {
		t.Fatalf(`gateway_requests_total{status="429",key_id="burst"}: want 15, got %v`, n)
	}
	// Another key is unaffected.
	if rec := post(t, g, context.Background(), validBody); rec.Code != 200 {
		t.Fatalf("the other key: want 200, got %d", rec.Code)
	}
}

// Through the handler: the quota is charged with the real tokens_generated, a
// failed request costs nothing, and the refusal names what is left.
func TestHandlerTokenQuota(t *testing.T) {
	var fail error
	f := &fakeFrontend{predict: func(_ context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
		if fail != nil {
			return nil, fail
		}
		return &pb.PredictResponce{TokensGenerated: req.MaxTokens}, nil
	}}
	g := newTestGateway(t, f)
	q := testKeyPair{id: "quota", key: "isk_" + strings.Repeat("e5", 32),
		lim: limits{RequestsPerMinute: 6000, Burst: 100, TokensPerDay: 200}}
	g.keys = testKeyStore(t, testKey, q)
	send := func(maxTokens int) (int, string, string) {
		rec := postAuth(t, g, context.Background(),
			`{"model":"tinyllama","prompt":"Hi","max_tokens":`+strconv.Itoa(maxTokens)+`}`, "Bearer "+q.key)
		return rec.Code, rec.Header().Get("X-RateLimit-Remaining-Tokens"), rec.Body.String()
	}

	for range 3 {
		if code, _, body := send(64); code != 200 {
			t.Fatalf("within quota: want 200, got %d: %s", code, body)
		}
	}
	// A failure is not charged: still 8 left after it.
	fail = status.Error(codes.Unavailable, "down")
	if code, left, _ := send(8); code != 503 || left != "8" {
		t.Fatalf("failed request: want 503 with 8 tokens left, got %d, %s left", code, left)
	}
	fail = nil
	code, left, body := send(64)
	if code != 429 || left != "8" || !strings.Contains(body, `"type":"quota_exceeded"`) ||
		!strings.Contains(body, "8 of 200 tokens left") {
		t.Fatalf("64 with 8 left: want 429 quota_exceeded naming 8 of 200, got %d (%s left): %s", code, left, body)
	}
	if code, left, _ := send(8); code != 200 || left != "0" {
		t.Fatalf("8 with 8 left: want 200 and 0 left, got %d, %s left", code, left)
	}
	if code, _, _ := send(1); code != 429 {
		t.Fatalf("at 200 tokens: want 429, got %d", code)
	}
	if n := testutil.ToFloat64(g.metrics.Tokens.WithLabelValues("quota")); n != 200 {
		t.Fatalf(`gateway_tokens_total{key_id="quota"}: want 200, got %v`, n)
	}
	if rec := post(t, g, context.Background(), validBody); rec.Code != 200 {
		t.Fatalf("the other key: want 200, got %d", rec.Code)
	}
}
