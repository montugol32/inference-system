package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func ptr(n int) *int { return &n }

func TestValidate(t *testing.T) {
	ok := func(r completionRequest) completionRequest { // a valid base, tweaked per row
		if r.Model == "" {
			r.Model = "tinyllama"
		}
		if r.Prompt == "" {
			r.Prompt = "Hello"
		}
		return r
	}

	tests := []struct {
		name       string
		req        completionRequest
		wantReason string // "" = valid
		wantTokens int32
		wantTO     time.Duration
	}{
		{"defaults", ok(completionRequest{}), "", 128, 60 * time.Second},
		{"model missing", completionRequest{Prompt: "Hi"}, "model", 0, 0},
		{"model unknown", ok(completionRequest{Model: "gpt-4"}), "model", 0, 0},
		{"prompt missing", completionRequest{Model: "tinyllama"}, "prompt_empty", 0, 0},
		{"prompt whitespace", completionRequest{Model: "tinyllama", Prompt: " \n\t"}, "prompt_empty", 0, 0},
		{"prompt at limit", ok(completionRequest{Prompt: strings.Repeat("a", 8000)}), "", 128, 60 * time.Second},
		{"prompt over limit", ok(completionRequest{Prompt: strings.Repeat("a", 8001)}), "prompt_too_long", 0, 0},
		// 8000 two-byte runes = 16000 bytes: must pass, it's 8000 characters.
		{"prompt multibyte at limit", ok(completionRequest{Prompt: strings.Repeat("é", 8000)}), "", 128, 60 * time.Second},
		{"max_tokens 0", ok(completionRequest{MaxTokens: ptr(0)}), "max_tokens", 0, 0},
		{"max_tokens 1", ok(completionRequest{MaxTokens: ptr(1)}), "", 1, 60 * time.Second},
		{"max_tokens 512", ok(completionRequest{MaxTokens: ptr(512)}), "", 512, 60 * time.Second},
		{"max_tokens 513", ok(completionRequest{MaxTokens: ptr(513)}), "max_tokens", 0, 0},
		{"max_tokens negative", ok(completionRequest{MaxTokens: ptr(-1)}), "max_tokens", 0, 0},
		{"timeout 999", ok(completionRequest{TimeoutMs: ptr(999)}), "timeout_ms", 0, 0},
		{"timeout 1000", ok(completionRequest{TimeoutMs: ptr(1000)}), "", 128, time.Second},
		{"timeout 90000", ok(completionRequest{TimeoutMs: ptr(90000)}), "", 128, 90 * time.Second},
		{"timeout 90001", ok(completionRequest{TimeoutMs: ptr(90001)}), "timeout_ms", 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := validate(&tt.req, 512)
			if tt.wantReason != "" {
				if err == nil {
					t.Fatalf("want error %q, got valid %+v", tt.wantReason, got)
				}
				if err.Reason != tt.wantReason || err.Status != http.StatusBadRequest {
					t.Fatalf("want %d/%q, got %d/%q (%s)", http.StatusBadRequest, tt.wantReason, err.Status, err.Reason, err.Message)
				}
				return
			}
			if err != nil {
				t.Fatalf("want valid, got %q: %s", err.Reason, err.Message)
			}
			if got.MaxTokens != tt.wantTokens || got.Timeout != tt.wantTO {
				t.Fatalf("want max_tokens=%d timeout=%v, got %d %v", tt.wantTokens, tt.wantTO, got.MaxTokens, got.Timeout)
			}
		})
	}
}

// Regression (Phase 8.1 step 7): the limit comes from --max-tokens-limit, not a
// constant, and the default never exceeds it.
func TestValidateMaxTokensLimit(t *testing.T) {
	base := func(mt *int) *completionRequest {
		return &completionRequest{Model: "tinyllama", Prompt: "Hi", MaxTokens: mt}
	}
	tests := []struct {
		name       string
		limit      int
		maxTokens  *int
		wantTokens int32  // when valid
		wantErr    string // message, when invalid
	}{
		{"at limit 128", 128, ptr(128), 128, ""},
		{"over limit 128", 128, ptr(129), 0, "max_tokens must be 1-128 (got 129)"},
		{"300 with limit 128", 128, ptr(300), 0, "max_tokens must be 1-128 (got 300)"},
		{"default under a high limit", 512, nil, 128, ""},
		{"default lowered to a small limit", 64, nil, 64, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := validate(base(tt.maxTokens), tt.limit)
			if tt.wantErr != "" {
				if err == nil || err.Message != tt.wantErr || err.Reason != "max_tokens" {
					t.Fatalf("want error %q, got %+v (valid %+v)", tt.wantErr, err, got)
				}
				return
			}
			if err != nil || got.MaxTokens != tt.wantTokens {
				t.Fatalf("want max_tokens %d, got %+v err %+v", tt.wantTokens, got, err)
			}
		})
	}
}

func TestDecodeRequest(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		wantStatus int // 0 = decodes fine
		wantReason string
	}{
		{"valid", `{"model":"tinyllama","prompt":"Hi","max_tokens":8}`, 0, ""},
		{"trailing whitespace", "{\"prompt\":\"Hi\"}\n  ", 0, ""},
		{"empty body", ``, 400, "empty_body"},
		{"not json", `hello`, 400, "invalid_json"},
		{"truncated", `{"prompt":"Hi"`, 400, "invalid_json"},
		{"unknown field", `{"prompt":"Hi","max_token":8}`, 400, "unknown_field"},
		{"wrong type", `{"prompt":"Hi","max_tokens":"8"}`, 400, "wrong_type"},
		{"two objects", `{"prompt":"a"}{"prompt":"b"}`, 400, "trailing_data"},
		{"trailing junk", `{"prompt":"a"} junk`, 400, "trailing_data"},
		{"too large", `{"prompt":"` + strings.Repeat("a", maxBodyBytes) + `"}`, 413, "body_too_large"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(tt.body))
			_, err := decodeRequest(httptest.NewRecorder(), r)
			if tt.wantStatus == 0 {
				if err != nil {
					t.Fatalf("want ok, got %d/%q: %s", err.Status, err.Reason, err.Message)
				}
				return
			}
			if err == nil {
				t.Fatalf("want %d/%q, got ok", tt.wantStatus, tt.wantReason)
			}
			if err.Status != tt.wantStatus || err.Reason != tt.wantReason {
				t.Fatalf("want %d/%q, got %d/%q (%s)", tt.wantStatus, tt.wantReason, err.Status, err.Reason, err.Message)
			}
		})
	}
}
