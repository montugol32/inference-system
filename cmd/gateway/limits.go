package main

import (
	"math"
	"sync"
	"time"

	"golang.org/x/time/rate"
)

// Per-key limits (Phase 8.3, D5): requests per minute (a token bucket) and
// generated tokens per UTC day. The state lives in this process's memory: with
// N gateway replicas a key gets N× its limits (recorded in PHASE8_PLAN.md).
//
// The token quota uses a reservation: before forwarding, max_tokens is reserved
// out of what is left today; after the response, the reservation is replaced by
// the real tokens_generated (or released if the request failed). Checking
// "enough left?" without reserving would let concurrent requests from one key
// all pass the check and overshoot the quota together.

type limits struct {
	RequestsPerMinute int
	Burst             int
	TokensPerDay      int64
}

type limiter struct {
	now func() time.Time // injected in tests

	mu   sync.Mutex
	keys map[string]*keyState // by key id; kept when a key is revoked (ids are few)
}

type keyState struct {
	lim    limits
	bucket *rate.Limiter
	day    string // UTC date the token count belongs to
	used   int64  // tokens charged today, including open reservations
}

func newLimiter(now func() time.Time) *limiter {
	if now == nil {
		now = time.Now
	}
	return &limiter{now: now, keys: map[string]*keyState{}}
}

// state returns the key's state, created on first use and updated when its
// limits changed in a reload, with the day rolled over at UTC midnight.
// Caller holds l.mu.
func (l *limiter) state(k *apiKey, now time.Time) *keyState {
	st := l.keys[k.ID]
	if st == nil {
		st = &keyState{lim: k.Limits,
			bucket: rate.NewLimiter(perMinute(k.Limits.RequestsPerMinute), k.Limits.Burst)}
		l.keys[k.ID] = st
	}
	if st.lim.RequestsPerMinute != k.Limits.RequestsPerMinute {
		st.bucket.SetLimitAt(now, perMinute(k.Limits.RequestsPerMinute))
	}
	if st.lim.Burst != k.Limits.Burst {
		st.bucket.SetBurstAt(now, k.Limits.Burst)
	}
	st.lim = k.Limits
	if d := utcDay(now); d != st.day {
		st.day, st.used = d, 0
	}
	return st
}

func perMinute(n int) rate.Limit { return rate.Limit(float64(n) / 60) }

func utcDay(t time.Time) string { return t.UTC().Format(time.DateOnly) }

// untilUTCMidnight is how long until the daily quota resets.
func untilUTCMidnight(t time.Time) time.Duration {
	t = t.UTC()
	return time.Date(t.Year(), t.Month(), t.Day()+1, 0, 0, 0, 0, time.UTC).Sub(t)
}

// rateInfo is the request bucket's state, for the X-RateLimit-* headers.
type rateInfo struct {
	Limit      int           // requests per minute
	Remaining  int           // requests that could be made right now
	Reset      time.Duration // until the bucket is full again
	RetryAfter time.Duration // 0 if the request was allowed
}

// allowRequest takes one request from the key's bucket.
func (l *limiter) allowRequest(k *apiKey) rateInfo {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	st := l.state(k, now)

	info := rateInfo{Limit: st.lim.RequestsPerMinute}
	r := st.bucket.ReserveN(now, 1) // always OK: burst >= 1
	if d := r.DelayFrom(now); d > 0 {
		r.CancelAt(now) // not taken: give the token back
		info.RetryAfter = d
	}
	tokens := st.bucket.TokensAt(now)
	info.Remaining = max(0, int(math.Floor(tokens)))
	info.Reset = time.Duration((float64(st.lim.Burst) - tokens) / float64(st.bucket.Limit()) * float64(time.Second))
	return info
}

// quotaInfo is the key's daily token quota, for the X-RateLimit-*-Tokens headers.
type quotaInfo struct {
	Limit      int64
	Remaining  int64
	RetryAfter time.Duration // 0 if the reservation was made
}

// reservation is tokens set aside for one request; settle it exactly once.
type reservation struct {
	keyID string
	day   string
	n     int64
}

// reserveTokens sets aside n tokens of today's quota, or refuses if fewer than n
// are left.
func (l *limiter) reserveTokens(k *apiKey, n int64) (*reservation, quotaInfo) {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	st := l.state(k, now)
	left := max(0, st.lim.TokensPerDay-st.used)
	if n > left {
		return nil, quotaInfo{Limit: st.lim.TokensPerDay, Remaining: left, RetryAfter: untilUTCMidnight(now)}
	}
	st.used += n
	return &reservation{keyID: k.ID, day: st.day, n: n},
		quotaInfo{Limit: st.lim.TokensPerDay, Remaining: left - n}
}

// settle replaces the reservation with the tokens actually generated (0 for a
// failed request) and returns what is left today. A reservation from a day that
// has since ended is dropped: yesterday's count is gone.
func (l *limiter) settle(res *reservation, actual int64) (remaining int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	st := l.keys[res.keyID]
	if utcDay(l.now()) == st.day && st.day == res.day {
		st.used += actual - res.n
	}
	return max(0, st.lim.TokensPerDay-st.used)
}
