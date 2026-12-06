package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// testCA signs leaf certificates for the TLS tests, as scripts/make-dev-certs.sh
// does for the cluster.
type testCA struct {
	cert *x509.Certificate
	key  *ecdsa.PrivateKey
	pool *x509.CertPool
}

func newTestCA(t *testing.T) *testCA {
	t.Helper()
	key, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test CA"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	cert, _ := x509.ParseCertificate(der)
	pool := x509.NewCertPool()
	pool.AddCert(cert)
	return &testCA{cert: cert, key: key, pool: pool}
}

// writeLeaf writes a server certificate for localhost with the given serial
// into dir as tls.crt / tls.key, the names of a kubernetes.io/tls Secret.
func (ca *testCA) writeLeaf(t *testing.T, dir string, serial int64) {
	t.Helper()
	key, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: "gateway"},
		DNSNames: []string{"localhost"}, IPAddresses: []net.IP{net.ParseIP("127.0.0.1")},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, _ := x509.MarshalECPrivateKey(key)
	write := func(name, typ string, b []byte) {
		if err := os.WriteFile(filepath.Join(dir, name), pem.EncodeToMemory(&pem.Block{Type: typ, Bytes: b}), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("tls.crt", "CERTIFICATE", der)
	write("tls.key", "EC PRIVATE KEY", keyDER)
}

// serveTLS runs the gateway's routes behind the real TLS config, as main does.
func serveTLS(t *testing.T, certs *certReloader) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: (&gateway{}).routes(), TLSConfig: serverTLSConfig(certs)}
	go srv.ServeTLS(ln, "", "")
	t.Cleanup(func() { srv.Close() })
	return ln.Addr().String()
}

func httpsClient(pool *x509.CertPool) *http.Client {
	return &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{
		TLSClientConfig: &tls.Config{RootCAs: pool}, DisableKeepAlives: true}}
}

func TestHTTPSOnly(t *testing.T) {
	ca := newTestCA(t)
	dir := t.TempDir()
	ca.writeLeaf(t, dir, 100)
	certs, err := newCertReloader(filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key"))
	if err != nil {
		t.Fatal(err)
	}
	addr := serveTLS(t, certs)
	port := addr[strings.LastIndex(addr, ":"):]

	// A client that trusts our CA: works, over TLS 1.3.
	resp, err := httpsClient(ca.pool).Get("https://localhost" + port + "/healthz")
	if err != nil {
		t.Fatalf("HTTPS with the CA: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 || resp.TLS.Version != tls.VersionTLS13 {
		t.Fatalf("want 200 over TLS 1.3, got %d over %s", resp.StatusCode, tls.VersionName(resp.TLS.Version))
	}

	// A client that does not trust it: refused by the client.
	if _, err := httpsClient(x509.NewCertPool()).Get("https://localhost" + port + "/healthz"); err == nil ||
		!strings.Contains(err.Error(), "certificate") {
		t.Fatalf("HTTPS without the CA: want a certificate error, got %v", err)
	}

	// Plain HTTP: net/http answers 400 and closes; no request is served.
	resp, err = (&http.Client{Timeout: 5 * time.Second}).Post("http://"+addr+"/v1/completions",
		"application/json", strings.NewReader(validBody))
	if err != nil {
		t.Fatalf("plain HTTP: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 400 || !strings.Contains(string(body), "HTTP request to an HTTPS server") {
		t.Fatalf("plain HTTP: want net/http's 400, got %d: %s", resp.StatusCode, body)
	}

	// TLS 1.1 is refused.
	conn, err := tls.Dial("tcp", addr, &tls.Config{RootCAs: ca.pool, ServerName: "localhost",
		MaxVersion: tls.VersionTLS11})
	if err == nil {
		conn.Close()
		t.Fatal("a TLS 1.1 handshake succeeded")
	}
}

func TestCertReload(t *testing.T) {
	ca := newTestCA(t)
	dir := t.TempDir()
	ca.writeLeaf(t, dir, 100)
	certs, err := newCertReloader(filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key"))
	if err != nil {
		t.Fatal(err)
	}
	addr := serveTLS(t, certs)
	port := addr[strings.LastIndex(addr, ":"):]
	serial := func() int64 {
		t.Helper()
		resp, err := httpsClient(ca.pool).Get("https://localhost" + port + "/healthz")
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.TLS.PeerCertificates[0].SerialNumber.Int64()
	}
	if s := serial(); s != 100 {
		t.Fatalf("serial: want 100, got %d", s)
	}

	// Renewed: new connections get the new certificate, no restart.
	ca.writeLeaf(t, dir, 101)
	if err := certs.reload(); err != nil {
		t.Fatal(err)
	}
	if s := serial(); s != 101 {
		t.Fatalf("after reload: want serial 101, got %d", s)
	}

	// Broken (key and certificate do not match): the current one stays.
	os.WriteFile(filepath.Join(dir, "tls.key"), []byte("not a key"), 0o600)
	if err := certs.reload(); err == nil {
		t.Fatal("reload of a broken pair should fail")
	}
	if s := serial(); s != 101 {
		t.Fatalf("after a failed reload: want serial 101 still, got %d", s)
	}
}

func TestCertMissingAtStartup(t *testing.T) {
	dir := t.TempDir()
	if _, err := newCertReloader(filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")); err == nil {
		t.Fatal("a missing certificate must fail startup")
	}
}
