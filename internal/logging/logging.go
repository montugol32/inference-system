// Package logging sets up structured JSON logs for the Go services (Phase 7.1).
//
// Every line is one JSON object with time, level, msg and service, plus the
// fields a call adds. Field names are shared across services so one jq filter
// follows a request end to end; see PHASE7_PLAN.md §4.1 for the list.
package logging

import (
	"log/slog"
	"os"
)

// Setup makes a JSON logger with service=<name> the default for slog and for the
// standard log package, so any remaining log.Printf calls come out as JSON too.
// Extra key/value pairs (e.g. "worker_id", id) are added to every line.
func Setup(service string, attrs ...any) *slog.Logger {
	h := slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo})
	l := slog.New(h).With("service", service).With(attrs...)
	slog.SetDefault(l)
	return l
}

// Fatal logs at error level and exits with status 1. slog has no Fatal; this
// replaces log.Fatalf.
func Fatal(msg string, args ...any) {
	slog.Error(msg, args...)
	os.Exit(1)
}
