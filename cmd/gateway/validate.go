package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

// Limits of the public API (PHASE8_PLAN.md §4).
const (
	maxBodyBytes     = 64 << 10 // 64 KiB: a full 8000-char prompt is far below this
	maxPromptChars   = 8000     // characters, not tokens: no tokenizer at the edge
	supportedModel   = "tinyllama"
	defaultMaxTokens = 128 // lowered to the limit when --max-tokens-limit is smaller
	defaultTimeoutMs = 60_000
	minTimeoutMs     = 1_000
	maxTimeoutMs     = 90_000 // the frontend's --request-timeout
)

// completionRequest is the JSON body as the client sent it. MaxTokens and
// TimeoutMs are pointers so a missing field (nil: use the default) can be told
// apart from an explicit 0 (an error).
type completionRequest struct {
	Model     string `json:"model"`
	Prompt    string `json:"prompt"`
	MaxTokens *int   `json:"max_tokens"`
	TimeoutMs *int   `json:"timeout_ms"`
}

// validRequest is a checked request with defaults applied: the rest of the
// gateway only ever sees this type, so it cannot forget a check or a default.
type validRequest struct {
	Model     string
	Prompt    string
	MaxTokens int32
	Timeout   time.Duration
}

// requestError is a client mistake. Message goes to the client; Reason is a
// fixed, short value for the gateway_rejected_total{reason} label (never the
// message: that would make a new time series per distinct error text).
type requestError struct {
	Status  int
	Reason  string
	Message string
}

func (e *requestError) Error() string { return e.Message }

func badRequest(reason, format string, args ...any) *requestError {
	return &requestError{Status: http.StatusBadRequest, Reason: reason, Message: fmt.Sprintf(format, args...)}
}

// decodeRequest reads exactly one JSON object of at most maxBodyBytes, with no
// unknown fields.
func decodeRequest(w http.ResponseWriter, r *http.Request) (*completionRequest, *requestError) {
	// Without this limit a client could stream gigabytes into our memory.
	r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
	dec := json.NewDecoder(r.Body)
	// A typo like "max_token" would otherwise be ignored silently, and the client
	// would get the default without knowing.
	dec.DisallowUnknownFields()

	var req completionRequest
	if err := dec.Decode(&req); err != nil {
		var maxErr *http.MaxBytesError
		var syntaxErr *json.SyntaxError
		var typeErr *json.UnmarshalTypeError
		switch {
		case errors.As(err, &maxErr):
			return nil, &requestError{Status: http.StatusRequestEntityTooLarge, Reason: "body_too_large",
				Message: fmt.Sprintf("request body must be at most %d bytes", maxBodyBytes)}
		case errors.Is(err, io.EOF):
			return nil, badRequest("empty_body", "request body must be a JSON object")
		case errors.As(err, &syntaxErr), errors.Is(err, io.ErrUnexpectedEOF):
			return nil, badRequest("invalid_json", "request body is not valid JSON")
		case errors.As(err, &typeErr):
			return nil, badRequest("wrong_type", "field %q must be a %s", typeErr.Field, typeErr.Type)
		case strings.HasPrefix(err.Error(), "json: unknown field "):
			// encoding/json has no typed error for this; the message is stable.
			field := strings.TrimPrefix(err.Error(), "json: unknown field ")
			return nil, badRequest("unknown_field", "unknown field %s", field)
		default:
			return nil, badRequest("invalid_json", "request body is not valid JSON")
		}
	}
	// Decode stops after the first value: reject `{...}{...}` or `{...} junk`.
	// Trailing whitespace is fine (Decode returns io.EOF).
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, badRequest("trailing_data", "request body must contain a single JSON object")
	}
	return &req, nil
}

// validate checks field values and applies defaults. It returns the first
// error, naming the field. maxTokensLimit is --max-tokens-limit: it must match
// the workers' --max-tokens, or the worker silently caps what the edge accepted
// (Phase 8.1 step 7: the edge allowed 512 while the workers ran with 128).
func validate(req *completionRequest, maxTokensLimit int) (*validRequest, *requestError) {
	if req.Model == "" {
		return nil, badRequest("model", "model is required (supported: %s)", supportedModel)
	}
	if req.Model != supportedModel {
		return nil, badRequest("model", "model %q is not supported (supported: %s)", req.Model, supportedModel)
	}

	if strings.TrimSpace(req.Prompt) == "" {
		return nil, badRequest("prompt_empty", "prompt must not be empty")
	}
	// Characters, not bytes: len() would count "é" as 2 and reject valid prompts.
	if n := utf8.RuneCountInString(req.Prompt); n > maxPromptChars {
		return nil, badRequest("prompt_too_long", "prompt must be at most %d characters (got %d)", maxPromptChars, n)
	}

	maxTokens := min(defaultMaxTokens, maxTokensLimit)
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
		if maxTokens < 1 || maxTokens > maxTokensLimit {
			return nil, badRequest("max_tokens", "max_tokens must be 1-%d (got %d)", maxTokensLimit, maxTokens)
		}
	}

	timeoutMs := defaultTimeoutMs
	if req.TimeoutMs != nil {
		timeoutMs = *req.TimeoutMs
		if timeoutMs < minTimeoutMs || timeoutMs > maxTimeoutMs {
			return nil, badRequest("timeout_ms", "timeout_ms must be %d-%d (got %d)", minTimeoutMs, maxTimeoutMs, timeoutMs)
		}
	}

	return &validRequest{
		Model:     req.Model,
		Prompt:    req.Prompt,
		MaxTokens: int32(maxTokens),
		Timeout:   time.Duration(timeoutMs) * time.Millisecond,
	}, nil
}
