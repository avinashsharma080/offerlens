"""Optional tracing: see every graph step, LLM call and tool call in a local web UI.

Off by default. To turn it on:
    pip install -e ".[trace]"          # once
    phoenix serve                      # in a second terminal; UI at http://localhost:6006
    OBSERVABILITY=phoenix              # in .env

How it works: OpenInference's LangChain instrumentor hooks into LangChain/LangGraph and
records each step as an OpenTelemetry "span" (name, inputs, outputs, tokens, timing,
errors). Spans are sent to Phoenix over HTTP. Agent code doesn't change at all.

OpenTelemetry is an open standard, so another backend that accepts it (e.g. Langfuse) can
replace Phoenix later by changing the endpoint - the same idea as providers.py.

Privacy: traces contain the prompts, i.e. the full offer-letter text. Phoenix runs on this
machine, so they stay here.
"""

import logging
import urllib.request
from urllib.parse import urlparse

from offerlens.config import get_settings

log = logging.getLogger(__name__)
_status: str | None = None  # set once per process
_provider = None  # our OpenTelemetry TracerProvider, once tracing is on


def setup_tracing() -> str:
    """Turn tracing on if configured. Safe to call many times (e.g. on every Streamlit rerun).
    Returns a short status for the UI/console. Never raises: tracing must not break the app."""
    global _status
    if _status is not None:
        return _status
    s = get_settings()
    if s.observability == "off":
        _status = "Tracing off (set OBSERVABILITY=phoenix in .env to turn it on)"
        return _status
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
    except ImportError:
        _status = 'Tracing unavailable: run  pip install -e ".[trace]"'
        log.warning(_status)
        return _status

    if not _server_up(s.phoenix_endpoint):
        # Don't latch: if the user starts Phoenix later, the next call can still connect.
        msg = (f"Tracing on, but Phoenix isn't running at {_base(s.phoenix_endpoint)}: "
               "run  phoenix serve")
        log.warning(msg)
        return msg

    global _provider
    _provider = _make_provider(s.phoenix_endpoint, s.trace_project)
    LangChainInstrumentor().instrument(tracer_provider=_provider)
    _status = f"Tracing to Phoenix: {_base(s.phoenix_endpoint)} (project '{s.trace_project}')"
    log.info(_status)
    return _status


def _make_provider(endpoint: str, project: str):
    """Plain OpenTelemetry: collect spans, send them in batches over HTTP to `endpoint`.
    Deliberately NOT phoenix.otel.register(): importing that loads the whole Phoenix server
    package into the app. This way the app only needs the small OpenTelemetry sender, and any
    OpenTelemetry backend (Phoenix, Langfuse, ...) can receive the spans."""
    from openinference.semconv.resource import ResourceAttributes
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource({ResourceAttributes.PROJECT_NAME: project}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    return provider


def flush() -> None:
    """Send any buffered spans now (useful at the end of a short script)."""
    if _provider is not None:
        _provider.force_flush()


def _base(endpoint: str) -> str:
    u = urlparse(endpoint)
    return f"{u.scheme}://{u.netloc}"


def _server_up(endpoint: str) -> bool:
    try:
        with urllib.request.urlopen(_base(endpoint), timeout=1.5):
            return True
    except OSError:
        return False
