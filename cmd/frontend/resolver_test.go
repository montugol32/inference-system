package main

import (
	"context"
	"errors"
	"net/url"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc/resolver"
	"google.golang.org/grpc/serviceconfig"
)

// fakeCC records the worker lists the resolver hands to gRPC.
type fakeCC struct {
	mu      sync.Mutex
	updates [][]string
	errs    int
}

func (c *fakeCC) UpdateState(s resolver.State) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	var addrs []string
	for _, a := range s.Addresses {
		addrs = append(addrs, a.Addr)
	}
	c.updates = append(c.updates, addrs)
	return nil
}
func (c *fakeCC) ReportError(error)                                    { c.mu.Lock(); c.errs++; c.mu.Unlock() }
func (c *fakeCC) NewAddress([]resolver.Address)                        {}
func (c *fakeCC) ParseServiceConfig(string) *serviceconfig.ParseResult { return nil }

func (c *fakeCC) snapshot() ([][]string, int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([][]string(nil), c.updates...), c.errs
}

func TestDNSPollPicksUpNewPodsAndSkipsUnchangedLists(t *testing.T) {
	var mu sync.Mutex
	answers := [][]string{{"10.0.0.1"}, {"10.0.0.1"}, {"10.0.0.2", "10.0.0.1"}}
	call := 0
	b := &dnsPollBuilder{interval: 10 * time.Millisecond, lookup: func(context.Context, string) ([]string, error) {
		mu.Lock()
		defer mu.Unlock()
		a := answers[min(call, len(answers)-1)]
		call++
		return a, nil
	}}
	cc := &fakeCC{}
	r, err := b.Build(resolver.Target{URL: *mustURL(t, "dnspoll:///workers:50051")}, cc, resolver.BuildOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	time.Sleep(100 * time.Millisecond)

	updates, _ := cc.snapshot()
	// Three lookups (or more), but only two distinct lists: the repeat is not pushed.
	if len(updates) != 2 {
		t.Fatalf("got %d updates %v, want 2 (initial pod, then the scaled-up pair)", len(updates), updates)
	}
	if got := updates[1]; len(got) != 2 || got[0] != "10.0.0.1:50051" || got[1] != "10.0.0.2:50051" {
		t.Fatalf("second update %v, want both pods with the port, sorted", got)
	}
}

func TestDNSPollKeepsWorkersOnTransientError(t *testing.T) {
	var mu sync.Mutex
	call := 0
	b := &dnsPollBuilder{interval: 10 * time.Millisecond, lookup: func(context.Context, string) ([]string, error) {
		mu.Lock()
		defer mu.Unlock()
		call++
		if call == 1 {
			return []string{"10.0.0.1"}, nil
		}
		return nil, errors.New("temporary DNS failure")
	}}
	cc := &fakeCC{}
	r, _ := b.Build(resolver.Target{URL: *mustURL(t, "dnspoll:///workers:50051")}, cc, resolver.BuildOptions{})
	defer r.Close()
	time.Sleep(60 * time.Millisecond)

	updates, errs := cc.snapshot()
	// Later failures must not wipe the known worker or put the channel in error.
	if len(updates) != 1 || errs != 0 {
		t.Fatalf("updates %v, errors reported %d; want the one known worker kept and no error", updates, errs)
	}
}

func mustURL(t *testing.T, s string) *url.URL {
	t.Helper()
	u, err := url.Parse(s)
	if err != nil {
		t.Fatal(err)
	}
	return u
}
