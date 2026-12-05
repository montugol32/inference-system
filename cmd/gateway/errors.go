package main

import (
	"encoding/json"
	"net/http"
	"strconv"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// statusClientClosedRequest is nginx's convention for "the client went away
// before we answered". net/http has no constant for it. It is never sent (there
// is nobody to send it to); it exists for logs and metrics.
const statusClientClosedRequest = 499

// overloadRetryAfter is the Retry-After, in seconds, when every worker shed the
// request. A generation takes a few seconds, so queues drain on that scale.
const overloadRetryAfter = 2

// apiError is an error as the client sees it. Message is always safe to show:
// it never contains internal error text (addresses, hostnames, Go errors).
type apiError struct {
	Status     int
	Type       string // stable and machine-readable: invalid_request, overloaded, ...
	Message    string
	RetryAfter int // seconds; 0 = no Retry-After header
}

// errorResponse is the JSON body of every error:
// {"error": {"type": ..., "message": ..., "request_id": ...}}
type errorResponse struct {
	Error errorBody `json:"error"`
}

type errorBody struct {
	Type      string `json:"type"`
	Message   string `json:"message"`
	RequestID string `json:"request_id"`
}

// apiError converts a client mistake found at the edge (400, 413).
func (e *requestError) apiError() *apiError {
	return &apiError{Status: e.Status, Type: "invalid_request", Message: e.Message}
}

// grpcError maps an error from the frontend to what the client sees (D7 in
// PHASE8_PLAN.md): who is at fault decides the status. Overload and a missing
// worker are the server's problem (503), not the client's (429 is kept for a
// key over its own limit, 8.3).
func grpcError(err error) *apiError {
	switch status.Code(err) {
	case codes.ResourceExhausted: // every worker's queue was full, even after retries
		return &apiError{Status: http.StatusServiceUnavailable, Type: "overloaded",
			Message: "all inference workers are busy; retry later", RetryAfter: overloadRetryAfter}
	case codes.Unavailable: // no worker reachable, or every one failed
		return &apiError{Status: http.StatusServiceUnavailable, Type: "unavailable",
			Message: "no inference worker is available"}
	case codes.DeadlineExceeded: // the request's timeout_ms passed
		return &apiError{Status: http.StatusGatewayTimeout, Type: "timeout",
			Message: "the request did not complete within timeout_ms"}
	case codes.Canceled: // the client went away; see statusClientClosedRequest
		return &apiError{Status: statusClientClosedRequest, Type: "cancelled",
			Message: "request cancelled by the client"}
	default:
		// Includes InvalidArgument: the edge validated the request, so a
		// downstream rejection is our bug, not the client's. The real error goes
		// to the log with the request_id; the client gets only the id.
		return &apiError{Status: http.StatusInternalServerError, Type: "internal",
			Message: "internal error"}
	}
}

// writeError writes e as the JSON error body. The caller sets X-Request-Id
// first (every response carries it), and skips this for 499.
func writeError(w http.ResponseWriter, e *apiError, requestID string) {
	if e.RetryAfter > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(e.RetryAfter))
	}
	writeJSON(w, e.Status, errorResponse{Error: errorBody{
		Type: e.Type, Message: e.Message, RequestID: requestID}})
}

// writeJSON writes v with the given status. Headers must be set before
// WriteHeader: anything set after it is silently dropped.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	// An encode error here means the client went away mid-write; the status is
	// already sent, so there is nothing left to tell it.
	_ = json.NewEncoder(w).Encode(v)
}
