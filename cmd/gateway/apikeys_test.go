package main

import (
	"bytes"
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"github.com/prometheus/client_golang/prometheus/testutil"
)

func TestParseKeys(t *testing.T) {
	good := testKey.entry()
	hash := testKey.hash()
	const lim = `"requests_per_minute":6,"burst":5,"tokens_per_day":200`
	tests := []struct {
		name, json, wantErr string
	}{
		{"valid", keysJSON(testKey, testKey2), ""},
		{"empty list", `{"keys":[]}`, "no keys"},
		{"no keys field", `{}`, "no keys"},
		{"unknown field", `{"keys":[{"id":"a","sha256":"` + hash + `",` + lim + `,"tokens_per_dya":5}]}`, "unknown field"},
		{"limits missing", `{"keys":[{"id":"a","sha256":"` + hash + `"}]}`, "must all be set"},
		{"zero burst", `{"keys":[{"id":"a","sha256":"` + hash + `","requests_per_minute":6,"burst":0,"tokens_per_day":200}]}`, "must all be set"},
		{"negative quota", `{"keys":[{"id":"a","sha256":"` + hash + `","requests_per_minute":6,"burst":5,"tokens_per_day":-1}]}`, "must all be set"},
		{"trailing data", keysJSON(testKey) + `{}`, "trailing data"},
		{"duplicate id", `{"keys":[` + good + `,{"id":"test-1","sha256":"` + strings.Repeat("0", 64) + `",` + lim + `}]}`, "duplicate id"},
		{"duplicate hash", `{"keys":[` + good + `,{"id":"other","sha256":"` + hash + `",` + lim + `}]}`, "same sha256"},
		{"short hash", `{"keys":[{"id":"a","sha256":"abc",` + lim + `}]}`, "64 lowercase hex"},
		{"not hex", `{"keys":[{"id":"a","sha256":"` + strings.Repeat("z", 64) + `",` + lim + `}]}`, "64 lowercase hex"},
		{"upper-case hash", `{"keys":[{"id":"a","sha256":"` + strings.ToUpper(hash) + `",` + lim + `}]}`, "64 lowercase hex"},
		{"bad id", `{"keys":[{"id":"Dev 1","sha256":"` + hash + `",` + lim + `}]}`, "id"},
		{"reserved id", `{"keys":[{"id":"none","sha256":"` + hash + `",` + lim + `}]}`, "id"},
		{"not json", `keys: []`, "parse"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := parseKeys([]byte(tt.json))
			if tt.wantErr == "" && err != nil {
				t.Fatalf("want no error, got %v", err)
			}
			if tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
				t.Fatalf("want error containing %q, got %v", tt.wantErr, err)
			}
		})
	}
}

func TestKeyLookup(t *testing.T) {
	s, err := parseKeys([]byte(keysJSON(testKey, testKey2)))
	if err != nil {
		t.Fatal(err)
	}
	if k := s.lookup(testKey.key); k == nil || k.ID != testKey.id {
		t.Fatalf("lookup(testKey): got %+v", k)
	}
	if k := s.lookup(testKey2.key); k == nil || k.ID != testKey2.id {
		t.Fatalf("lookup(testKey2): got %+v", k)
	}
	for _, wrong := range []string{"", testKey.key + "x", testKey.key[:len(testKey.key)-1], strings.ToUpper(testKey.key)} {
		if k := s.lookup(wrong); k != nil {
			t.Fatalf("lookup(%q) found %s", wrong, k.ID)
		}
	}
}

func TestKeyStoreStartup(t *testing.T) {
	if _, err := newKeyStore(filepath.Join(t.TempDir(), "missing.json"), nil); err == nil {
		t.Fatal("a missing key file must fail startup")
	}
	bad := filepath.Join(t.TempDir(), "keys.json")
	os.WriteFile(bad, []byte(`{"keys":[]}`), 0o600)
	if _, err := newKeyStore(bad, nil); err == nil {
		t.Fatal("an invalid key file must fail startup")
	}
}

// kubeletDir mimics how the kubelet writes a Secret volume: the files live in a
// timestamped directory, ..data is a symlink to it, and keys.json is a symlink
// to ..data/keys.json. An update writes a new directory and swaps ..data.
type kubeletDir struct {
	t    *testing.T
	root string
	n    int
}

func newKubeletDir(t *testing.T, content string) *kubeletDir {
	d := &kubeletDir{t: t, root: t.TempDir()}
	d.update(content)
	if err := os.Symlink(filepath.Join("..data", "keys.json"), filepath.Join(d.root, "keys.json")); err != nil {
		t.Fatal(err)
	}
	return d
}

func (d *kubeletDir) path() string { return filepath.Join(d.root, "keys.json") }

func (d *kubeletDir) update(content string) {
	d.n++
	dir := filepath.Join(d.root, "..2026_12_06_"+strings.Repeat("0", d.n))
	if err := os.Mkdir(dir, 0o755); err != nil {
		d.t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "keys.json"), []byte(content), 0o600); err != nil {
		d.t.Fatal(err)
	}
	// Atomic swap: a new symlink renamed over the old one.
	tmp := filepath.Join(d.root, "..data_tmp")
	if err := os.Symlink(filepath.Base(dir), tmp); err != nil {
		d.t.Fatal(err)
	}
	if err := os.Rename(tmp, filepath.Join(d.root, "..data")); err != nil {
		d.t.Fatal(err)
	}
}

func TestKeyStoreReloadFollowsSymlinkSwap(t *testing.T) {
	d := newKubeletDir(t, keysJSON(testKey, testKey2))
	var loads, failures int
	ks, err := newKeyStore(d.path(), func(_ *keySet, err error) {
		if err != nil {
			failures++
		} else {
			loads++
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if ks.lookup(testKey2.key) == nil {
		t.Fatal("testKey2 should be valid at start")
	}

	// Revoke testKey2: the kubelet swaps in a file without it.
	d.update(keysJSON(testKey))
	if err := ks.reload(); err != nil {
		t.Fatal(err)
	}
	if ks.lookup(testKey2.key) != nil {
		t.Fatal("revoked testKey2 still valid after reload")
	}
	if ks.lookup(testKey.key) == nil {
		t.Fatal("testKey lost on reload")
	}

	// A broken update keeps the last good set: testKey still works, testKey2
	// stays revoked, and the failure is reported.
	d.update(`{"keys": [`)
	if err := ks.reload(); err == nil {
		t.Fatal("reload of a broken file should fail")
	}
	if ks.lookup(testKey.key) == nil || ks.lookup(testKey2.key) != nil {
		t.Fatal("a failed reload changed the key set")
	}
	if loads != 2 || failures != 1 {
		t.Fatalf("onReload: want 2 loads, 1 failure; got %d, %d", loads, failures)
	}
}

func TestKeyStoreRun(t *testing.T) {
	d := newKubeletDir(t, keysJSON(testKey, testKey2))
	ks, err := newKeyStore(d.path(), nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go ks.run(ctx, 10*time.Millisecond)

	d.update(keysJSON(testKey))
	deadline := time.Now().Add(2 * time.Second)
	for ks.lookup(testKey2.key) != nil {
		if time.Now().After(deadline) {
			t.Fatal("the reload loop did not pick up the revocation")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestAuth(t *testing.T) {
	tests := []struct {
		name, auth, wantReason string
		wantStatus             int
	}{
		{"no header", "", "missing_key", 401},
		{"wrong key", "Bearer isk_" + strings.Repeat("0", 64), "invalid_key", 401},
		{"key without Bearer", testKey.key, "invalid_key", 401},
		{"Basic scheme", "Basic " + testKey.key, "invalid_key", 401},
		{"empty token", "Bearer ", "invalid_key", 401},
		{"valid", "Bearer " + testKey.key, "", 200},
		{"scheme is case-insensitive", "bearer " + testKey.key, "", 200},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
				return &pb.PredictResponce{TokensGenerated: 1}, nil
			}}
			g := newTestGateway(t, f)
			// Invalid input too: a 401 must come before validation.
			body := validBody
			if tt.wantStatus == 401 {
				body = `{"model":"gpt-4"}`
			}
			rec := postAuth(t, g, context.Background(), body, tt.auth)
			if rec.Code != tt.wantStatus {
				t.Fatalf("status: want %d, got %d: %s", tt.wantStatus, rec.Code, rec.Body)
			}
			if tt.wantStatus != 401 {
				return
			}
			if got := rec.Header().Get("WWW-Authenticate"); !strings.HasPrefix(got, "Bearer") {
				t.Fatalf("WWW-Authenticate: got %q", got)
			}
			if !strings.Contains(rec.Body.String(), `"type":"unauthorized"`) ||
				!strings.Contains(rec.Body.String(), "missing or invalid API key") {
				t.Fatalf("body: %s", rec.Body)
			}
			if f.calls != 0 {
				t.Fatal("an unauthenticated request reached the frontend")
			}
			if got := testutil.ToFloat64(g.metrics.Rejected.WithLabelValues(tt.wantReason)); got != 1 {
				t.Fatalf("gateway_rejected_total{reason=%q}: want 1, got %v", tt.wantReason, got)
			}
			if got := testutil.ToFloat64(g.metrics.Requests.WithLabelValues("401", keyIDNone)); got != 1 {
				t.Fatalf(`gateway_requests_total{status="401",key_id="none"}: want 1, got %v`, got)
			}
		})
	}
}

// Revocation through the handler: the same request goes from 200 to 401 after a
// reload, without a new gateway.
func TestRevokedKeyGets401(t *testing.T) {
	f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{TokensGenerated: 1}, nil
	}}
	g := newTestGateway(t, f)
	d := newKubeletDir(t, keysJSON(testKey, testKey2))
	ks, err := newKeyStore(d.path(), nil)
	if err != nil {
		t.Fatal(err)
	}
	g.keys = ks
	auth2 := "Bearer " + testKey2.key

	if rec := postAuth(t, g, context.Background(), validBody, auth2); rec.Code != 200 {
		t.Fatalf("before revocation: want 200, got %d", rec.Code)
	}
	d.update(keysJSON(testKey))
	ks.reload()
	if rec := postAuth(t, g, context.Background(), validBody, auth2); rec.Code != 401 {
		t.Fatalf("after revocation: want 401, got %d", rec.Code)
	}
	if rec := post(t, g, context.Background(), validBody); rec.Code != 200 {
		t.Fatalf("the other key after revocation: want 200, got %d", rec.Code)
	}
}

// The key itself must never reach logs or spans; its id must.
func TestKeyNeverLogged(t *testing.T) {
	var logs bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewJSONHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { slog.SetDefault(prev) })
	spans := recordSpans(t)

	f := &fakeFrontend{predict: func(context.Context, *pb.PredictRequest) (*pb.PredictResponce, error) {
		return &pb.PredictResponce{TokensGenerated: 1}, nil
	}}
	g := newTestGateway(t, f)
	bg := context.Background()
	wrong := "isk_" + strings.Repeat("c3", 32)
	post(t, g, bg, validBody)                                    // 200
	post(t, g, bg, `{"model":"tinyllama","prompt":""}`)          // 400 with a valid key
	postAuth(t, g, bg, validBody, "Bearer "+wrong)               // 401 wrong key
	postAuth(t, g, bg, validBody, "Basic "+testKey.key)          // 401 malformed header
	postAuth(t, g, bg, validBody, "Bearer "+testKey.key+"trail") // 401 near-miss

	var all strings.Builder
	all.WriteString(logs.String())
	for _, s := range spans.Ended() {
		for _, kv := range s.Attributes() {
			all.WriteString(string(kv.Key) + "=" + kv.Value.Emit() + "\n")
		}
	}
	out := all.String()
	for _, secret := range []string{testKey.key, wrong, strings.TrimPrefix(testKey.key, keyPrefix)} {
		if strings.Contains(out, secret) {
			t.Fatalf("a key appears in logs or spans:\n%s", out)
		}
	}
	if !strings.Contains(logs.String(), `"key_id":"test-1"`) {
		t.Fatalf("key_id missing from the logs:\n%s", logs.String())
	}
	if strings.Contains(out, "Authorization") || strings.Contains(out, "authorization") {
		t.Fatalf("the Authorization header was recorded:\n%s", out)
	}
}

// A file that stays broken is logged once, not every interval; every failure is
// still reported to onReload (the metric).
func TestKeyReloadErrorLoggedOnce(t *testing.T) {
	var logs bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewJSONHandler(&logs, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	d := newKubeletDir(t, keysJSON(testKey))
	failures := 0
	ks, err := newKeyStore(d.path(), func(_ *keySet, err error) {
		if err != nil {
			failures++
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	d.update(`{"keys": [`)
	for range 5 {
		ks.reload()
	}
	d.update(keysJSON(testKey))
	ks.reload()
	if n := strings.Count(logs.String(), "reload failed"); n != 1 || failures != 5 {
		t.Fatalf("want 1 error log line and 5 counted failures, got %d and %d:\n%s", n, failures, logs.String())
	}
	if !strings.Contains(logs.String(), "reload recovered") {
		t.Fatalf("recovery not logged:\n%s", logs.String())
	}
}
