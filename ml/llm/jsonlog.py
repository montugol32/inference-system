"""
JSON logs for the ML service (Phase 7.1), in the same shape as the Go services'
log/slog output, so one jq filter can follow a request across all three:

    {"time": "2026-11-30T23:18:53.796412+05:30", "level": "INFO", "msg": "request received",
     "service": "ml", "logger": "__main__", "request_id": "20261130-231853.796-000", ...}

Fields are passed with `extra=`:

    logger.info("request received", extra={"request_id": rid, "prompts": 1})

Field names follow PHASE7_PLAN.md §4.1. Lives in llm/ only because the Dockerfile
copies that package into the image.
"""
import json
import logging
import sys
from datetime import datetime

try:
    from opentelemetry import trace as _trace
except ImportError:  # tracing not installed: logs simply have no trace_id
    _trace = None

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}

# slog's level names, so all three services agree.
_LEVELS = {"WARNING": "WARN", "CRITICAL": "ERROR"}


class JSONFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        out = {
            # Microseconds: closer to Go's nanosecond timestamps. Even so, don't sort
            # lines from different services by this string (Go trims trailing zeros);
            # cross-service ordering is what tracing (7.2) is for.
            "time": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="microseconds"),
            "level": _LEVELS.get(record.levelname, record.levelname),
            "msg": record.getMessage(),
            "service": self.service,
            "logger": record.name,
        }
        # trace_id/span_id of the span current where the log call ran (the same
        # fields the Go services add), so a log line leads to its trace in Jaeger.
        if _trace is not None:
            sc = _trace.get_current_span().get_span_context()
            if sc.is_valid:
                out["trace_id"] = format(sc.trace_id, "032x")
                out["span_id"] = format(sc.span_id, "016x")
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                out[key] = value
        if record.exc_info:
            out["error"] = repr(record.exc_info[1])
            out["traceback"] = self.formatException(record.exc_info)
        # default=str: an unexpected value type (an exception, a Path) must never
        # make a log call itself raise.
        return json.dumps(out, default=str, ensure_ascii=False)


def setup(service: str, level: int = logging.INFO) -> None:
    """Send every logger through one JSON handler on stdout, like the Go services."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter(service))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
