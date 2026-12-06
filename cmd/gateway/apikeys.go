package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"strings"
	"sync/atomic"
	"time"
)

// API keys (Phase 8.2, D4).
//
// The gateway never holds a plaintext key. keys.json (mounted from the Secret
// gateway-api-keys) lists each key's id and the SHA-256 of the key:
//
//	{"keys": [{"id": "dev-1", "sha256": "3f9a…(64 hex digits)",
//	           "requests_per_minute": 60, "burst": 10, "tokens_per_day": 100000}]}
//
// Every key states its limits (8.3); there are no defaults, so a key's limits
// are always visible in the file.
//
// A request's key is hashed and looked up in a map by hash. Plain SHA-256 is
// enough because keys are 32 random bytes: nobody can guess a 256-bit value,
// however fast the hash. (bcrypt's slowness protects low-entropy passwords; here
// it would only add milliseconds per request.) The lookup needs no separate
// constant-time compare: the map compares hashes, and an attacker cannot choose
// a key whose hash starts with chosen bytes, so timing reveals nothing usable
// about a valid key.

// keyPrefix marks our keys, so a leaked one is recognisable (secret scanners,
// grep). The script generates keys as keyPrefix + 64 hex digits.
const keyPrefix = "isk_"

// keyFile is the format of keys.json. Parsing is strict: an unknown field (a
// typo) fails the load instead of being silently ignored.
type keyFile struct {
	Keys []keyEntry `json:"keys"`
}

type keyEntry struct {
	ID                string `json:"id"`
	SHA256            string `json:"sha256"`
	RequestsPerMinute int    `json:"requests_per_minute"`
	Burst             int    `json:"burst"`
	TokensPerDay      int64  `json:"tokens_per_day"`
}

// apiKey is one loaded key. It never contains the key itself.
type apiKey struct {
	ID     string
	Limits limits
}

// keySet is an immutable set of keys, swapped as a whole on reload.
type keySet struct {
	byHash map[[sha256.Size]byte]*apiKey
}

func (s *keySet) lookup(key string) *apiKey {
	return s.byHash[sha256.Sum256([]byte(key))]
}

func (s *keySet) ids() []string {
	ids := make([]string, 0, len(s.byHash))
	for _, k := range s.byHash {
		ids = append(ids, k.ID)
	}
	return ids
}

// parseKeys validates and indexes keys.json.
func parseKeys(data []byte) (*keySet, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var f keyFile
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("parse: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("parse: trailing data after the JSON object")
	}
	// An empty list would lock every client out. If that is really wanted,
	// scale the gateway to zero instead.
	if len(f.Keys) == 0 {
		return nil, errors.New("no keys")
	}
	s := &keySet{byHash: make(map[[sha256.Size]byte]*apiKey, len(f.Keys))}
	seenID := map[string]bool{}
	for i, e := range f.Keys {
		if !validKeyID(e.ID) {
			return nil, fmt.Errorf("keys[%d]: id %q must be 1-64 chars of a-z, 0-9, '-', '_'", i, e.ID)
		}
		if seenID[e.ID] {
			return nil, fmt.Errorf("keys[%d]: duplicate id %q", i, e.ID)
		}
		seenID[e.ID] = true
		raw, err := hex.DecodeString(e.SHA256)
		if err != nil || len(raw) != sha256.Size || e.SHA256 != strings.ToLower(e.SHA256) {
			return nil, fmt.Errorf("keys[%d] (%s): sha256 must be 64 lowercase hex digits", i, e.ID)
		}
		var h [sha256.Size]byte
		copy(h[:], raw)
		if _, dup := s.byHash[h]; dup {
			return nil, fmt.Errorf("keys[%d] (%s): same sha256 as another key", i, e.ID)
		}
		if e.RequestsPerMinute < 1 || e.Burst < 1 || e.TokensPerDay < 1 {
			return nil, fmt.Errorf("keys[%d] (%s): requests_per_minute, burst and tokens_per_day must all be set and >= 1", i, e.ID)
		}
		s.byHash[h] = &apiKey{ID: e.ID, Limits: limits{RequestsPerMinute: e.RequestsPerMinute,
			Burst: e.Burst, TokensPerDay: e.TokensPerDay}}
	}
	return s, nil
}

// validKeyID keeps ids safe as log fields and metric labels: short, and from a
// small alphabet.
func validKeyID(id string) bool {
	if id == "" || len(id) > 64 || id == keyIDNone {
		return false
	}
	for _, c := range id {
		if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '-' || c == '_') {
			return false
		}
	}
	return true
}

// keyIDNone labels requests without a valid key in metrics and logs; parseKeys
// refuses it as a real id.
const keyIDNone = "none"

// keyStore holds the current key set and reloads it from path.
//
// The Secret is mounted as a directory (never with subPath: a subPath mount is
// never updated in a running pod). The kubelet updates it by writing a new
// timestamped directory and swapping the ..data symlink, so keys.json always
// points at a complete file. The store re-reads the path on every reload and
// never keeps the file open, so it follows the swap.
type keyStore struct {
	path    string
	current atomic.Pointer[keySet]
	// onReload is called after every reload attempt (nil error: success), for
	// metrics. May be nil.
	onReload func(s *keySet, err error)
	lastErr  string // last reload error logged; a file that stays broken logs once
}

// newKeyStore loads path once. A missing or invalid file at startup is an
// error: the gateway must not start without keys (fail fast).
func newKeyStore(path string, onReload func(*keySet, error)) (*keyStore, error) {
	ks := &keyStore{path: path, onReload: onReload}
	s, err := ks.read()
	if err != nil {
		return nil, err
	}
	ks.current.Store(s)
	if onReload != nil {
		onReload(s, nil)
	}
	return ks, nil
}

func (ks *keyStore) read() (*keySet, error) {
	data, err := os.ReadFile(ks.path)
	if err != nil {
		return nil, err
	}
	s, err := parseKeys(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", ks.path, err)
	}
	return s, nil
}

func (ks *keyStore) lookup(key string) *apiKey { return ks.current.Load().lookup(key) }

// reload re-reads the file. On error the last good set stays in place: a broken
// edit must neither lock every client out nor let anyone in.
func (ks *keyStore) reload() error {
	s, err := ks.read()
	if err == nil {
		old := ks.current.Swap(s)
		if added, removed := diffIDs(old, s); len(added)+len(removed) > 0 {
			slog.Info("api keys reloaded", "keys", len(s.byHash), "added", added, "removed", removed)
		}
		if ks.lastErr != "" {
			slog.Info("api keys reload recovered", "keys", len(s.byHash))
			ks.lastErr = ""
		}
	} else if err.Error() != ks.lastErr {
		// Every failure is counted (gateway_api_keys_reload_errors_total); the
		// log says it once instead of every interval.
		slog.Error("api keys reload failed; keeping the previous keys", "error", err)
		ks.lastErr = err.Error()
	}
	if ks.onReload != nil {
		ks.onReload(ks.current.Load(), err)
	}
	return err
}

// run reloads every interval until ctx ends.
func (ks *keyStore) run(ctx context.Context, interval time.Duration) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			_ = ks.reload()
		}
	}
}

func diffIDs(old, cur *keySet) (added, removed []string) {
	had := map[string]bool{}
	for _, id := range old.ids() {
		had[id] = true
	}
	for _, id := range cur.ids() {
		if !had[id] {
			added = append(added, id)
		}
		delete(had, id)
	}
	for id := range had {
		removed = append(removed, id)
	}
	return added, removed
}
