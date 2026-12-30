"""
Structured JSON Logging with Async Request Correlation IDs.

AI Engineering Concept — Distributed Tracing via ContextVar:
Because ClauseDuel AI spawns N dynamic parallel `Send` workers AND runs multi-turn
critic loops concurrently across multiple HTTP users, every log line automatically
carries the `request_id` from Python's async-safe `ContextVar`. This lets you grep
or filter logs in Cloud Logging / Datadog for a single user's entire graph trace.
"""

# contextvars.ContextVar: Async-aware context storage isolated per concurrent coroutine tree
from contextvars import ContextVar
# datetime & timezone: Stamps every structured log record with an unambiguous UTC ISO timestamp
from datetime import datetime, timezone
# json: Serializes structured log dictionaries into single-line NDJSON strings
import json
# logging: Python standard logging module
import logging
# sys: Sends logs to stdout (standard 12-factor container logging stream)
import sys
# typing.Any: Generic type annotation for flexible structured metadata payloads
from typing import Any

# Automatically propagated into all `asyncio.gather` / LangGraph `Send` child tasks
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Formats every LogRecord as machine-parseable JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": record.getMessage(),
        }
        meta = getattr(record, "meta", None)
        if isinstance(meta, dict):
            payload["meta"] = meta
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Installs our JSON formatter once on the root logger."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Silence noisy transport-level HTTP logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)