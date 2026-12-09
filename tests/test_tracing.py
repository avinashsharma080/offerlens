"""Tracing must be optional and must never break the app."""

import pytest

from offerlens import tracing
from offerlens.config import Settings


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(tracing, "_status", None)


def use(monkeypatch, **kw):
    monkeypatch.setattr(tracing, "get_settings", lambda: Settings(_env_file=None, **kw))


def test_off_by_default_does_nothing(monkeypatch):
    use(monkeypatch)
    assert tracing.setup_tracing().startswith("Tracing off")


def test_on_but_server_not_running_warns_and_retries_later(monkeypatch):
    use(monkeypatch, observability="phoenix")
    monkeypatch.setattr(tracing, "_server_up", lambda endpoint: False)
    assert "isn't running" in tracing.setup_tracing()
    assert tracing._status is None  # not latched: starting Phoenix later still works


def test_on_and_server_running_registers_once(monkeypatch):
    use(monkeypatch, observability="phoenix")
    monkeypatch.setattr(tracing, "_server_up", lambda endpoint: True)
    calls = []

    import openinference.instrumentation.langchain as oi

    monkeypatch.setattr(tracing, "_make_provider",
                        lambda endpoint, project: calls.append((endpoint, project)) or object())
    monkeypatch.setattr(oi.LangChainInstrumentor, "instrument", lambda self, **kw: None)
    first = tracing.setup_tracing()
    second = tracing.setup_tracing()  # e.g. a second server start in the same process
    assert first == second and first.startswith("Tracing to Phoenix")
    assert calls == [("http://localhost:6006/v1/traces", "offerlens")]


def test_provider_tags_spans_with_the_project():
    provider = tracing._make_provider("http://localhost:9/v1/traces", "offerlens")
    assert provider.resource.attributes["openinference.project.name"] == "offerlens"
    provider.shutdown()


def test_tracing_never_loads_the_phoenix_server_into_the_app():
    # Checked in a fresh interpreter: Phoenix's own pytest plugin loads the server into the
    # TEST process, which would hide the answer here.
    import subprocess
    import sys

    code = ("import sys, offerlens.tracing as t; "
            "t._make_provider('http://localhost:9/v1/traces', 'x').shutdown(); "
            "print('phoenix.server.app' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True,
                         text=True, timeout=60)
    assert out.stdout.strip() == "False", out.stderr
