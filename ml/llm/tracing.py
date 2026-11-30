"""
OpenTelemetry tracing for the ML service (Phase 7.2).

Spans go over OTLP/HTTP to OTEL_EXPORTER_OTLP_ENDPOINT (in kind: Jaeger's port
4318). HTTP rather than gRPC, because the gRPC exporter pins its own grpcio range.
With the variable unset, tracing is off and every span call is a no-op.

Incoming trace context is read by hand from the gRPC metadata (`traceparent`,
W3C Trace Context) instead of through the beta grpc auto-instrumentation: it is
a few lines and shows exactly how the trace crosses from Go into Python.
"""
import logging
import os

from opentelemetry import propagate, trace

logger = logging.getLogger(__name__)

_provider = None


def setup(service: str) -> None:
    global _provider
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        logger.info("tracing off (OTEL_EXPORTER_OTLP_ENDPOINT not set)")
        return

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # Resource.create also reads OTEL_RESOURCE_ATTRIBUTES, if set.
    _provider = TracerProvider(resource=Resource.create({"service.name": service}))
    # Batches spans and exports them every few seconds, off the request path.
    # The exporter appends /v1/traces to the endpoint itself.
    _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(_provider)
    logger.info("tracing on", extra={"endpoint": endpoint})


def shutdown() -> None:
    """Flush buffered spans. Call on exit, after the server has stopped."""
    if _provider is not None:
        _provider.shutdown()


def extract_context(invocation_metadata):
    """The caller's trace context from gRPC metadata (the `traceparent` header the
    Go worker's otelgrpc client sends). The default global propagator is W3C
    Trace Context + Baggage, the same format the Go services use."""
    return propagate.extract({k: v for k, v in invocation_metadata})
