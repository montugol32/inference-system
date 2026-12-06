package main

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"fmt"
	"log/slog"
	"sync/atomic"
	"time"
)

// TLS at the edge (Phase 8.4, D6). The certificate comes from the Secret
// gateway-tls, mounted as a directory like the API keys, and is re-read on the
// same schedule: a renewed certificate is picked up without a restart. New
// connections get the new certificate; open ones keep theirs.
//
// Only the public port is TLS. The metrics port and the gRPC connection to the
// frontend stay plaintext inside the cluster (mTLS there is out of scope).

type certReloader struct {
	certFile, keyFile string
	current           atomic.Pointer[tls.Certificate]
	fingerprint       atomic.Value // [32]byte of the leaf, to log changes only
	lastErr           string       // last reload error logged (reloads run in one goroutine)
}

// newCertReloader loads the pair once; a missing or invalid pair is an error
// (the gateway must not start without its certificate).
func newCertReloader(certFile, keyFile string) (*certReloader, error) {
	c := &certReloader{certFile: certFile, keyFile: keyFile}
	if err := c.reload(); err != nil {
		return nil, err
	}
	return c, nil
}

// reload re-reads the pair. On error the current certificate stays: a
// half-written or broken update must not take HTTPS down.
func (c *certReloader) reload() error {
	cert, err := tls.LoadX509KeyPair(c.certFile, c.keyFile)
	if err != nil {
		if c.current.Load() != nil && err.Error() != c.lastErr {
			slog.Error("TLS certificate reload failed; keeping the current one", "error", err)
		}
		c.lastErr = err.Error()
		return fmt.Errorf("load TLS certificate %s / %s: %w", c.certFile, c.keyFile, err)
	}
	c.lastErr = ""
	fp := sha256.Sum256(cert.Certificate[0])
	if old, _ := c.fingerprint.Load().([32]byte); old != fp {
		c.fingerprint.Store(fp)
		slog.Info("TLS certificate loaded", "subject", cert.Leaf.Subject.String(),
			"dns_names", cert.Leaf.DNSNames, "not_after", cert.Leaf.NotAfter.UTC().Format(time.RFC3339))
	}
	c.current.Store(&cert)
	return nil
}

func (c *certReloader) getCertificate(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	return c.current.Load(), nil
}

func (c *certReloader) run(ctx context.Context, interval time.Duration) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			_ = c.reload()
		}
	}
}

// serverTLSConfig is the public port's TLS configuration. TLS 1.2 is the
// floor; Go negotiates 1.3 with any client that offers it.
func serverTLSConfig(c *certReloader) *tls.Config {
	return &tls.Config{
		MinVersion:     tls.VersionTLS12,
		GetCertificate: c.getCertificate,
	}
}
