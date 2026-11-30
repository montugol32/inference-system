// Package tracing sets up OpenTelemetry tracing for the Go services (Phase 7.2).
//
// Spans go over OTLP/gRPC to the endpoint in OTEL_EXPORTER_OTLP_ENDPOINT (in kind:
// Jaeger, k8s/observability/jaeger.yaml). With that variable unset, tracing is off
// and every span call is a no-op, so local runs and Docker Compose are unaffected.
package tracing

import (
	"context"
	"log/slog"
	"os"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

// Setup installs a global tracer provider for service and returns a function that
// flushes and stops it. Call that function on shutdown, after draining: the batch
// processor holds the last few seconds of spans in memory, and they are lost if
// the process exits without it.
func Setup(ctx context.Context, service string, attrs ...attribute.KeyValue) func(context.Context) error {
	// The propagator is what writes and reads the W3C `traceparent` gRPC header.
	// Without it the default is a no-op, and each service would start its own,
	// disconnected trace for every request.
	otel.SetTextMapPropagator(propagation.TraceContext{})

	noop := func(context.Context) error { return nil }
	endpoint := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
	if endpoint == "" {
		slog.Info("tracing off (OTEL_EXPORTER_OTLP_ENDPOINT not set)")
		return noop
	}

	// Reads OTEL_EXPORTER_OTLP_ENDPOINT and OTEL_EXPORTER_OTLP_INSECURE itself.
	exporter, err := otlptracegrpc.New(ctx)
	if err != nil {
		slog.Warn("tracing off: cannot create exporter", "error", err)
		return noop
	}

	res, err := resource.Merge(resource.Default(), resource.NewSchemaless(
		append([]attribute.KeyValue{attribute.String("service.name", service)}, attrs...)...))
	if err != nil {
		slog.Warn("tracing: resource merge failed, using defaults", "error", err)
		res = resource.Default()
	}

	tp := sdktrace.NewTracerProvider(
		// Batches spans and sends them every few seconds, instead of one network
		// call per span on the request path.
		sdktrace.WithBatcher(exporter),
		sdktrace.WithResource(res),
	)
	otel.SetTracerProvider(tp)
	slog.Info("tracing on", "endpoint", endpoint)
	return tp.Shutdown
}
