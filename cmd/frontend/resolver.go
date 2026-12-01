package main

import (
	"context"
	"log/slog"
	"net"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc/resolver"
)

// dnsPollBuilder is a gRPC resolver for targets like dnspoll:///inference-pair:50051
// that re-resolves the name every interval and hands gRPC the current pod list.
//
// Why not grpc's built-in dns resolver: it re-resolves only when a connection
// breaks. Phase 5 worked around that by having workers close every connection
// after 30s (MaxConnectionAge, §9.20), so the frontend kept re-resolving and
// found scaled-up pods. But each forced reconnect briefly takes a worker out of
// the READY set, and least_request deletes that worker's in-flight counter when
// it does; the counter restarts at 0 while its old requests are still queued, so
// every 30s a busy worker looked idle (measured in Phase 7.4). Polling DNS here
// decouples discovery from connection lifetime: connections can live for minutes
// and the counters stay accurate.
type dnsPollBuilder struct {
	interval time.Duration
	// lookup is net.DefaultResolver.LookupHost; replaceable in tests.
	lookup func(ctx context.Context, host string) ([]string, error)
}

func (b *dnsPollBuilder) Scheme() string { return "dnspoll" }

func (b *dnsPollBuilder) Build(target resolver.Target, cc resolver.ClientConn, _ resolver.BuildOptions) (resolver.Resolver, error) {
	host, port, err := net.SplitHostPort(target.Endpoint())
	if err != nil {
		return nil, err
	}
	lookup := b.lookup
	if lookup == nil {
		lookup = net.DefaultResolver.LookupHost
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &dnsPollResolver{host: host, port: port, cc: cc, lookup: lookup, cancel: cancel,
		now: make(chan struct{}, 1)}
	go r.loop(ctx, b.interval)
	return r, nil
}

type dnsPollResolver struct {
	host, port string
	cc         resolver.ClientConn
	lookup     func(ctx context.Context, host string) ([]string, error)
	cancel     context.CancelFunc
	now        chan struct{}
}

func (r *dnsPollResolver) loop(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	last := ""
	for {
		lctx, lcancel := context.WithTimeout(ctx, 5*time.Second)
		ips, err := r.lookup(lctx, r.host)
		lcancel()
		switch {
		case err != nil && last == "":
			// Nothing known yet: tell gRPC, so calls fail fast instead of hanging.
			r.cc.ReportError(err)
		case err != nil:
			// A transient DNS error: keep using the workers we already know.
			slog.Warn("worker DNS lookup failed, keeping last known workers", "host", r.host, "error", err)
		default:
			sort.Strings(ips)
			if key := strings.Join(ips, ","); key != last {
				// Only on change: an unchanged list would just rebuild the picker.
				var state resolver.State
				for _, ip := range ips {
					addr := resolver.Address{Addr: net.JoinHostPort(ip, r.port)}
					state.Addresses = append(state.Addresses, addr)
					state.Endpoints = append(state.Endpoints, resolver.Endpoint{Addresses: []resolver.Address{addr}})
				}
				if err := r.cc.UpdateState(state); err != nil {
					slog.Warn("worker list rejected by gRPC", "error", err)
				}
				slog.Info("workers resolved", "host", r.host, "addresses", ips)
				last = key
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		case <-r.now:
		}
	}
}

// ResolveNow is gRPC asking for a fresh lookup (e.g. after a connection failed).
func (r *dnsPollResolver) ResolveNow(resolver.ResolveNowOptions) {
	select {
	case r.now <- struct{}{}:
	default: // a lookup is already pending
	}
}

func (r *dnsPollResolver) Close() { r.cancel() }
