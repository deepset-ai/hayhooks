import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace

import haystack.tracing
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from haystack.tracing import disable_tracing, is_tracing_enabled, tracer as haystack_tracer
from starlette.applications import Starlette

from hayhooks.server.app import create_app
from hayhooks.server.logger import normalize_trace_correlation_data
from hayhooks.server.pipelines.registry import registry
from hayhooks.server.tracing import (
    SPAN_DURABLE_ATTEMPT,
    SPAN_OPENAI_RUN,
    SPAN_PIPELINE_DEPLOY,
    SPAN_PIPELINE_DEPLOY_COMMIT,
    SPAN_PIPELINE_DEPLOY_PREPARE,
    SPAN_PIPELINE_RUN,
    SPAN_PIPELINE_STARTUP_DEPLOY,
    SPAN_PIPELINE_UNDEPLOY,
    _OTLP_HTTP_PROTOBUF,
    _build_otlp_span_exporter,
    _normalize_otlp_protocol,
    _resolve_otel_tracer_class,
    configure_tracing,
    instrument_fastapi_app,
    instrument_starlette_app,
    trace_durable_runner,
    trace_operation,
)
from hayhooks.server.utils.live_trace_buffer import clear_live_traces, get_recent_traces
from hayhooks.server.utils.deploy_utils import deploy_pipeline_yaml, undeploy_pipeline
from hayhooks.settings import StartupDeployStrategy, settings

SAMPLE_YAML = (Path(__file__).parent / "test_files/yaml/sample_calc_pipeline.yml").read_text()

CHAT_PIPELINE_DIR = Path(__file__).parent / "test_files/files/chat_with_website"
CHAT_PIPELINE_FILES = {
    "pipeline_wrapper.py": (CHAT_PIPELINE_DIR / "pipeline_wrapper.py").read_text(),
    "chat_with_website.yml": (CHAT_PIPELINE_DIR / "chat_with_website.yml").read_text(),
}

CHAT_STREAMING_PIPELINE_DIR = Path(__file__).parent / "test_files/files/chat_with_website_streaming"
CHAT_STREAMING_PIPELINE_FILES = {
    "pipeline_wrapper.py": (CHAT_STREAMING_PIPELINE_DIR / "pipeline_wrapper.py").read_text(),
    "chat_with_website.yml": (CHAT_STREAMING_PIPELINE_DIR / "chat_with_website.yml").read_text(),
}

RUN_API_STREAMING_PIPELINE_DIR = Path(__file__).parent / "test_files/files/run_api_streaming"
RUN_API_STREAMING_PIPELINE_FILES = {
    "pipeline_wrapper.py": (RUN_API_STREAMING_PIPELINE_DIR / "pipeline_wrapper.py").read_text(),
}

BROKEN_STREAMING_PIPELINE_FILES = {
    "pipeline_wrapper.py": """
from collections.abc import Generator

from haystack.dataclasses import StreamingChunk

from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        self.pipeline = None

    def run_api(self, query: str) -> Generator[StreamingChunk, None, None]:
        def stream() -> Generator[StreamingChunk, None, None]:
            yield StreamingChunk(content=f"{query} ")
            raise RuntimeError("run_api stream exploded")

        return stream()

    def run_chat_completion(
        self, model: str, messages: list[dict], body: dict
    ) -> Generator[StreamingChunk, None, None]:
        def stream() -> Generator[StreamingChunk, None, None]:
            yield StreamingChunk(content="first ")
            raise RuntimeError("chat stream exploded")

        return stream()
""",
}


def test_normalize_trace_correlation_data_formats_identifiers():
    normalized = normalize_trace_correlation_data({"trace_id": 10, "span_id": 11, "custom": "value"})
    assert normalized == {
        "trace_id": "0000000000000000000000000000000a",
        "span_id": "000000000000000b",
        "custom": "value",
    }


def test_instrument_fastapi_app_is_idempotent(monkeypatch):
    class FakeFastAPIInstrumentor:
        calls = 0

        @classmethod
        def instrument_app(cls, app):  # noqa: ARG003
            cls.calls += 1

    monkeypatch.setattr("hayhooks.server.tracing._load_fastapi_instrumentor", lambda: FakeFastAPIInstrumentor)

    app = FastAPI()
    assert instrument_fastapi_app(app) is True
    assert instrument_fastapi_app(app) is True
    assert FakeFastAPIInstrumentor.calls == 1


def test_instrument_fastapi_app_passes_excluded_spans(monkeypatch):
    recorded: dict[str, object] = {}

    class FakeFastAPIInstrumentor:
        @classmethod
        def instrument_app(cls, app, **kwargs):  # noqa: ARG003
            recorded["kwargs"] = kwargs

    monkeypatch.setattr("hayhooks.server.tracing._load_fastapi_instrumentor", lambda: FakeFastAPIInstrumentor)
    monkeypatch.setattr(settings, "tracing_excluded_spans", ["send"])

    app = FastAPI()
    assert instrument_fastapi_app(app) is True
    assert recorded["kwargs"] == {"exclude_spans": ["send"]}


def test_instrument_starlette_app_noop_when_dependency_missing(monkeypatch):
    monkeypatch.setattr("hayhooks.server.tracing._load_starlette_instrumentor", lambda: None)
    app = Starlette()
    assert instrument_starlette_app(app) is False


def test_instrument_starlette_app_passes_excluded_spans(monkeypatch):
    recorded: dict[str, object] = {}

    class FakeStarletteInstrumentor:
        @classmethod
        def instrument_app(cls, app, **kwargs):  # noqa: ARG003
            recorded["kwargs"] = kwargs

    monkeypatch.setattr("hayhooks.server.tracing._load_starlette_instrumentor", lambda: FakeStarletteInstrumentor)
    monkeypatch.setattr(settings, "tracing_excluded_spans", ["send", "receive"])

    app = Starlette()
    assert instrument_starlette_app(app) is True
    assert recorded["kwargs"] == {"exclude_spans": ["send", "receive"]}


def test_normalize_otlp_protocol():
    assert _normalize_otlp_protocol(None) == "http/protobuf"
    assert _normalize_otlp_protocol("http") == "http/protobuf"
    assert _normalize_otlp_protocol("http/protobuf") == "http/protobuf"
    assert _normalize_otlp_protocol("grpc") == "grpc"
    assert _normalize_otlp_protocol("unsupported") is None


def test_build_otlp_http_exporter_uses_env_endpoint_resolution(monkeypatch):
    class _FakeLazyImport:
        @staticmethod
        def check() -> None:
            return None

    class _FakeExporter:
        kwargs: dict = {}

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr("hayhooks.server.tracing.otlp_http_exporter_import", _FakeLazyImport())
    monkeypatch.setattr("hayhooks.server.tracing.OTLPHTTPSpanExporter", _FakeExporter, raising=False)

    exporter = _build_otlp_span_exporter(_OTLP_HTTP_PROTOBUF)

    assert isinstance(exporter, _FakeExporter)
    assert exporter.kwargs == {}


def test_resolve_otel_tracer_class_prefers_integration_package(monkeypatch):
    class _FakeLazyImport:
        @staticmethod
        def check() -> None:
            return None

    integration_tracer = type("FakeIntegrationTracer", (), {})
    monkeypatch.setattr("hayhooks.server.tracing.otel_haystack_tracer_import", _FakeLazyImport())
    monkeypatch.setattr("hayhooks.server.tracing.OpenTelemetryTracer", integration_tracer, raising=False)

    assert _resolve_otel_tracer_class() is integration_tracer


def test_resolve_otel_tracer_class_falls_back_to_haystack_v2_core(monkeypatch):
    # When the opentelemetry-haystack integration package is missing, fall back to the
    # tracer bundled in Haystack v2 core so pre-existing v2 tracing setups keep working.
    class _FailingLazyImport:
        @staticmethod
        def check() -> None:
            raise ImportError("opentelemetry-haystack not installed")

    core_tracer = type("FakeCoreTracer", (), {})
    monkeypatch.setattr("hayhooks.server.tracing.otel_haystack_tracer_import", _FailingLazyImport())
    monkeypatch.setattr(haystack.tracing, "OpenTelemetryTracer", core_tracer, raising=False)

    assert _resolve_otel_tracer_class() is core_tracer


def test_resolve_otel_tracer_class_none_when_unavailable(monkeypatch):
    # Haystack v3 without the opentelemetry-haystack integration package: no tracer anywhere.
    class _FailingLazyImport:
        @staticmethod
        def check() -> None:
            raise ImportError("opentelemetry-haystack not installed")

    monkeypatch.setattr("hayhooks.server.tracing.otel_haystack_tracer_import", _FailingLazyImport())
    monkeypatch.delattr(haystack.tracing, "OpenTelemetryTracer", raising=False)

    assert _resolve_otel_tracer_class() is None


def test_configure_tracing_noop_when_already_enabled(monkeypatch):
    # When tracing is already enabled externally (e.g. by a Haystack tracing connector
    # such as OpenTelemetryConnector/LangfuseConnector), configure_tracing is a no-op
    # and does not attempt the OTLP env bootstrap.
    calls = {"bootstrap": 0}
    monkeypatch.setattr("hayhooks.server.tracing.is_tracing_enabled", lambda: True)

    def fake_bootstrap():
        calls["bootstrap"] += 1
        return True

    monkeypatch.setattr("hayhooks.server.tracing._configure_otel_tracer_from_env", fake_bootstrap)

    assert configure_tracing() is True
    assert calls == {"bootstrap": 0}


def test_configure_tracing_falls_back_to_otlp_bootstrap(monkeypatch):
    # On Haystack v3 the auto_enable_tracing shim is None, so when tracing isn't already
    # enabled configure_tracing falls straight back to the Hayhooks OTLP env bootstrap.
    calls = {"bootstrap": 0}

    monkeypatch.setattr("hayhooks.server.tracing.is_tracing_enabled", lambda: False)
    monkeypatch.setattr("hayhooks.server.tracing._auto_enable_tracing", None)

    def fake_bootstrap():
        calls["bootstrap"] += 1
        return True

    monkeypatch.setattr("hayhooks.server.tracing._configure_otel_tracer_from_env", fake_bootstrap)

    assert configure_tracing() is True
    assert calls == {"bootstrap": 1}


def test_configure_tracing_uses_v2_auto_enable_shim(monkeypatch):
    # On Haystack v2 auto_enable_tracing exists; when it enables tracing, configure_tracing
    # must not also run the OTLP bootstrap fallback.
    calls = {"auto_enable": 0, "bootstrap": 0, "enabled": False}

    monkeypatch.setattr("hayhooks.server.tracing.is_tracing_enabled", lambda: calls["enabled"])

    def fake_auto_enable():
        calls["auto_enable"] += 1
        calls["enabled"] = True

    def fake_bootstrap():
        calls["bootstrap"] += 1
        return True

    monkeypatch.setattr("hayhooks.server.tracing._auto_enable_tracing", fake_auto_enable)
    monkeypatch.setattr("hayhooks.server.tracing._configure_otel_tracer_from_env", fake_bootstrap)

    assert configure_tracing() is True
    assert calls["auto_enable"] == 1
    assert calls["bootstrap"] == 0


def test_configure_tracing_v2_auto_enable_then_otlp_fallback(monkeypatch):
    # When the v2 auto_enable shim does not enable tracing, configure_tracing still falls
    # back to the OTLP env bootstrap.
    calls = {"auto_enable": 0, "bootstrap": 0}

    monkeypatch.setattr("hayhooks.server.tracing.is_tracing_enabled", lambda: False)

    def fake_auto_enable():
        calls["auto_enable"] += 1

    def fake_bootstrap():
        calls["bootstrap"] += 1
        return True

    monkeypatch.setattr("hayhooks.server.tracing._auto_enable_tracing", fake_auto_enable)
    monkeypatch.setattr("hayhooks.server.tracing._configure_otel_tracer_from_env", fake_bootstrap)

    assert configure_tracing() is True
    assert calls == {"auto_enable": 1, "bootstrap": 1}


def test_deploy_and_undeploy_emit_lifecycle_spans(recording_tracer):
    registry.clear()

    deploy_pipeline_yaml(
        pipeline_name="trace_lifecycle_pipeline",
        source_code=SAMPLE_YAML,
        options={"save_file": False},
    )
    undeploy_pipeline("trace_lifecycle_pipeline")

    span_names = [span.operation_name for span in recording_tracer.spans]

    assert SPAN_PIPELINE_DEPLOY in span_names
    assert SPAN_PIPELINE_DEPLOY_PREPARE in span_names
    assert SPAN_PIPELINE_DEPLOY_COMMIT in span_names
    assert SPAN_PIPELINE_UNDEPLOY in span_names


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_durable_runner_attempt_emits_one_tagged_span(recording_tracer, is_async: bool):
    def run(_context, request):
        return request * 2

    async def run_async(context, request):
        return run(context, request)

    traced = trace_durable_runner("demo", "v1", "pipeline", run_async if is_async else run)
    context = SimpleNamespace(execution_id="run_1", attempt=2)
    result = traced(context, 21)

    assert inspect.iscoroutinefunction(traced) is is_async
    assert (asyncio.run(result) if is_async else result) == 42
    [span] = [span for span in recording_tracer.spans if span.operation_name == SPAN_DURABLE_ATTEMPT]
    expected_tags = {
        "hayhooks.transport": "durable",
        "hayhooks.pipeline.name": "demo",
        "hayhooks.durable.execution_id": "run_1",
        "hayhooks.durable.attempt": 2,
        "hayhooks.durable.kind": "pipeline",
        "hayhooks.durable.definition_revision": "v1",
        "hayhooks.success": True,
    }
    assert expected_tags.items() <= span.tags.items()


def test_run_endpoint_emits_pipeline_run_span(client, deploy_yaml_pipeline, recording_tracer):
    registry.clear()
    pipeline_name = "trace_run_pipeline"

    deploy_response = deploy_yaml_pipeline(client, pipeline_name, SAMPLE_YAML)
    assert deploy_response.status_code == 200

    run_response = client.post(f"/{pipeline_name}/run", json={"value": 3})
    assert run_response.status_code == 200

    run_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_PIPELINE_RUN]
    assert run_spans
    assert any(
        span.tags.get("hayhooks.pipeline.name") == pipeline_name
        and span.tags.get("hayhooks.payload.values") == ["value=int"]
        for span in run_spans
    )

    client.post(f"/undeploy/{pipeline_name}")


def test_openai_chat_completion_emits_openai_run_span(client, deploy_files, recording_tracer):
    registry.clear()
    pipeline_name = "trace_openai_pipeline"

    deploy_response = deploy_files(client, pipeline_name, CHAT_PIPELINE_FILES)
    assert deploy_response.status_code == 200

    response = client.post(
        "/chat/completions",
        json={
            "model": pipeline_name,
            "messages": [{"role": "user", "content": "What is Redis?"}],
            "stream": False,
        },
    )
    assert response.status_code == 200

    openai_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_OPENAI_RUN]
    assert openai_spans
    assert any(
        span.tags.get("hayhooks.pipeline.name") == pipeline_name
        and span.tags.get("hayhooks.openai.operation") == "run_chat_completion"
        for span in openai_spans
    )

    client.post(f"/undeploy/{pipeline_name}")


def test_run_endpoint_streaming_span_tags_reflect_actual_streaming(
    client, deploy_yaml_pipeline, deploy_files, recording_tracer
):
    registry.clear()

    non_streaming_pipeline = "trace_run_non_streaming"
    streaming_pipeline = "trace_run_streaming"

    assert deploy_yaml_pipeline(client, non_streaming_pipeline, SAMPLE_YAML).status_code == 200
    assert deploy_files(client, streaming_pipeline, RUN_API_STREAMING_PIPELINE_FILES).status_code == 200

    non_streaming_response = client.post(f"/{non_streaming_pipeline}/run", json={"value": 3})
    assert non_streaming_response.status_code == 200

    with client.stream("POST", f"/{streaming_pipeline}/run", json={"query": "stream me"}) as stream_response:
        assert stream_response.status_code == 200
        list(stream_response.iter_text())

    run_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_PIPELINE_RUN]
    assert len(run_spans) >= 2

    non_streaming_span = next(
        span for span in run_spans if span.tags.get("hayhooks.pipeline.name") == non_streaming_pipeline
    )
    streaming_span = next(span for span in run_spans if span.tags.get("hayhooks.pipeline.name") == streaming_pipeline)

    assert "hayhooks.response.streaming" not in non_streaming_span.tags
    assert "hayhooks.response.stream_type" not in non_streaming_span.tags
    assert streaming_span.tags["hayhooks.response.streaming"] is True
    assert streaming_span.tags["hayhooks.response.stream_type"] == "plain"


def test_openai_streaming_span_tags_reflect_actual_streaming(client, deploy_files, recording_tracer):
    registry.clear()

    non_streaming_pipeline = "trace_openai_non_streaming"
    streaming_pipeline = "trace_openai_streaming"

    assert deploy_files(client, non_streaming_pipeline, CHAT_PIPELINE_FILES).status_code == 200
    assert deploy_files(client, streaming_pipeline, CHAT_STREAMING_PIPELINE_FILES).status_code == 200

    non_streaming_response = client.post(
        "/chat/completions",
        json={
            "model": non_streaming_pipeline,
            "messages": [{"role": "user", "content": "What is Redis?"}],
            "stream": False,
        },
    )
    assert non_streaming_response.status_code == 200

    with client.stream(
        "POST",
        "/chat/completions",
        json={
            "model": streaming_pipeline,
            "messages": [{"role": "user", "content": "What is Redis?"}],
            "stream": True,
        },
    ) as stream_response:
        assert stream_response.status_code == 200
        list(stream_response.iter_lines())

    openai_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_OPENAI_RUN]
    assert len(openai_spans) >= 2

    non_streaming_span = next(
        span for span in openai_spans if span.tags.get("hayhooks.pipeline.name") == non_streaming_pipeline
    )
    streaming_span = next(
        span for span in openai_spans if span.tags.get("hayhooks.pipeline.name") == streaming_pipeline
    )

    assert "hayhooks.response.streaming" not in non_streaming_span.tags
    assert "hayhooks.response.stream_type" not in non_streaming_span.tags
    assert streaming_span.tags["hayhooks.response.streaming"] is True
    assert streaming_span.tags["hayhooks.response.stream_type"] == "sse"


def test_run_endpoint_streaming_error_marks_span_failure(client, deploy_files, recording_tracer):
    registry.clear()
    pipeline_name = "trace_run_streaming_failure"

    deploy_response = deploy_files(client, pipeline_name, BROKEN_STREAMING_PIPELINE_FILES)
    assert deploy_response.status_code == 200

    with pytest.raises(RuntimeError, match="run_api stream exploded"):
        with client.stream("POST", f"/{pipeline_name}/run", json={"query": "stream"}) as stream_response:
            assert stream_response.status_code == 200
            list(stream_response.iter_text())

    run_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_PIPELINE_RUN]
    assert run_spans
    assert run_spans[-1].tags["hayhooks.success"] is False
    assert run_spans[-1].tags["hayhooks.error.type"] == "RuntimeError"


def test_openai_streaming_error_marks_span_failure(client, deploy_files, recording_tracer):
    registry.clear()
    pipeline_name = "trace_openai_streaming_failure"

    deploy_response = deploy_files(client, pipeline_name, BROKEN_STREAMING_PIPELINE_FILES)
    assert deploy_response.status_code == 200

    with pytest.raises(RuntimeError, match="chat stream exploded"):
        with client.stream(
            "POST",
            "/chat/completions",
            json={
                "model": pipeline_name,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        ) as stream_response:
            assert stream_response.status_code == 200
            list(stream_response.iter_lines())

    openai_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_OPENAI_RUN]
    assert openai_spans
    assert openai_spans[-1].tags["hayhooks.success"] is False
    assert openai_spans[-1].tags["hayhooks.error.type"] == "RuntimeError"


def test_openai_http_4xx_marks_span_failure(client, recording_tracer):
    response = client.post(
        "/chat/completions",
        json={
            "model": "non_existent_pipeline",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        },
    )
    assert response.status_code == 404

    openai_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_OPENAI_RUN]
    assert openai_spans
    assert openai_spans[-1].tags["hayhooks.success"] is False
    assert openai_spans[-1].tags["hayhooks.http.status_code"] == 404


def test_parallel_startup_prepare_spans_keep_startup_parent(monkeypatch, recording_tracer, tmp_path):
    registry.clear()

    (tmp_path / "startup_one.yml").write_text(SAMPLE_YAML)
    (tmp_path / "startup_two.yml").write_text(SAMPLE_YAML)

    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    monkeypatch.setattr(settings, "startup_deploy_strategy", StartupDeployStrategy.PARALLEL)
    monkeypatch.setattr(settings, "startup_deploy_workers", 2)

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/status")
        assert response.status_code == 200

    startup_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_PIPELINE_STARTUP_DEPLOY]
    prepare_spans = [span for span in recording_tracer.spans if span.operation_name == SPAN_PIPELINE_DEPLOY_PREPARE]

    assert len(startup_spans) == 1
    assert len(prepare_spans) == 2
    assert all(span.parent_span_id == startup_spans[0].span_id for span in prepare_spans)


def test_trace_operation_records_spans_for_dashboard_live_buffer(recording_tracer):
    clear_live_traces()

    with trace_operation("hayhooks.pipeline.run", tags={"hayhooks.pipeline.name": "demo"}):
        with trace_operation("hayhooks.openai.run"):
            pass

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1
    assert traces[0]["entrypoint"] == "demo"
    assert traces[0]["root_span"]["name"] == "hayhooks.pipeline.run"
    assert traces[0]["root_span"]["children"][0]["name"] == "hayhooks.openai.run"


def test_trace_operation_records_spans_without_tracer_context(monkeypatch):
    clear_live_traces()
    monkeypatch.setattr("hayhooks.server.tracing.get_trace_log_context", lambda: {})

    with trace_operation("hayhooks.pipeline.run", tags={"hayhooks.pipeline.name": "demo"}):
        with trace_operation("hayhooks.openai.run"):
            pass

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1
    assert traces[0]["trace_id"]
    assert traces[0]["entrypoint"] == "demo"
    assert traces[0]["root_span"]["name"] == "hayhooks.pipeline.run"
    assert traces[0]["root_span"]["children"][0]["name"] == "hayhooks.openai.run"


def test_haystack_component_spans_are_not_mirrored_by_default(recording_tracer, monkeypatch):
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", False)

    with haystack_tracer.trace("haystack.component.run", tags={"haystack.component.name": "prompt_builder"}):
        pass

    traces = get_recent_traces(limit=10)
    assert traces == []


def test_haystack_component_spans_are_mirrored_when_flag_enabled(recording_tracer, monkeypatch):
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)
    assert configure_tracing() is True

    with trace_operation("hayhooks.pipeline.run", tags={"hayhooks.pipeline.name": "demo"}):
        with haystack_tracer.trace("haystack.component.run", tags={"haystack.component.name": "prompt_builder"}):
            pass

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1
    assert traces[0]["span_count"] == 2
    assert traces[0]["root_span"]["name"] == "hayhooks.pipeline.run"
    child_span = traces[0]["root_span"]["children"][0]
    assert child_span["name"] == "haystack.component.run"
    assert {"key": "haystack.component.name", "value": "prompt_builder"} in child_span["tags"]


def test_haystack_breakpoint_is_a_checkpoint_not_a_dashboard_error(recording_tracer, monkeypatch):
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)
    assert configure_tracing() is True
    checkpoint_exception = type("BreakpointException", (Exception,), {"__module__": "haystack.core.errors"})

    with (
        trace_operation("hayhooks.durable.attempt", tags={"hayhooks.pipeline.name": "demo"}),
        pytest.raises(checkpoint_exception),
        haystack_tracer.trace("haystack.component.run", tags={"haystack.component.name": "work"}),
    ):
        raise checkpoint_exception("Breaking at component work")

    trace = get_recent_traces(limit=10)[0]
    child_tags = trace["root_span"]["children"][0]["tags"]
    assert {"key": "hayhooks.checkpoint", "value": "true"} in child_tags
    assert {"key": "hayhooks.success", "value": "true"} in child_tags
    assert not any(tag["key"].startswith("hayhooks.error.") for tag in trace["tags"])


def test_haystack_component_spans_are_mirrored_without_external_tracing(monkeypatch):
    clear_live_traces()
    disable_tracing()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)

    try:
        assert is_tracing_enabled() is False
        assert configure_tracing() is False
        assert is_tracing_enabled() is False

        with haystack_tracer.trace("haystack.component.run", tags={"haystack.component.name": "prompt_builder"}):
            pass

        traces = get_recent_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["root_span"]["name"] == "haystack.component.run"
        assert {"key": "haystack.component.name", "value": "prompt_builder"} in traces[0]["root_span"]["tags"]
    finally:
        disable_tracing()


def test_haystack_component_spans_are_nested_under_hayhooks_span_without_external_tracing(monkeypatch):
    clear_live_traces()
    disable_tracing()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)

    try:
        assert is_tracing_enabled() is False
        assert configure_tracing() is False
        assert is_tracing_enabled() is False

        with trace_operation("hayhooks.pipeline.run", tags={"hayhooks.pipeline.name": "demo"}):
            with haystack_tracer.trace("haystack.component.run", tags={"haystack.component.name": "prompt_builder"}):
                pass

        traces = get_recent_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["root_span"]["name"] == "hayhooks.pipeline.run"
        children = traces[0]["root_span"]["children"]
        assert len(children) == 1
        assert children[0]["name"] == "haystack.component.run"
        assert {"key": "haystack.component.name", "value": "prompt_builder"} in children[0]["tags"]
    finally:
        disable_tracing()


@pytest.mark.parametrize("mirror", [False, True], ids=["operation-capture", "tracer-capture"])
@pytest.mark.parametrize("outcome", ["success", "failure", "http", "checkpoint"])
def test_shared_capture_records_operation_outcomes_once(recording_tracer, monkeypatch, mirror, outcome):
    clear_live_traces()
    monkeypatch.setattr(settings, "show_tracebacks", False)
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", mirror)
    if mirror:
        configure_tracing()
    checkpoint = type("BreakpointException", (Exception,), {"__module__": "haystack.core.errors"})
    error = {
        "success": None,
        "failure": ValueError("broken"),
        "http": HTTPException(404, "missing"),
        "checkpoint": checkpoint("pause"),
    }[outcome]
    try:
        with trace_operation("hayhooks.pipeline.run"):
            if error is not None:
                raise error
    except Exception as caught:
        assert caught is error

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1 and traces[0]["span_count"] == 1
    assert traces[0]["root_span"]["running"] is False
    tags = {tag["key"]: tag["value"] for tag in traces[0]["root_span"]["tags"]}
    assert tags["hayhooks.success"] == ("true" if outcome in {"success", "checkpoint"} else "false")
    assert "hayhooks.error.stack" not in tags
    if outcome in {"failure", "http"}:
        assert tags["hayhooks.error.type"] == type(error).__name__
    if outcome == "http":
        assert tags["hayhooks.http.status_code"] == "404"
    if outcome == "checkpoint":
        assert tags["hayhooks.checkpoint"] == "true"


@pytest.mark.parametrize("mirror", [False, True], ids=["operation-capture", "tracer-capture"])
def test_live_trace_buffer_captures_dynamic_span_tags(recording_tracer, monkeypatch, mirror):
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", mirror)
    if mirror:
        configure_tracing()

    with trace_operation(SPAN_OPENAI_RUN, tags={"hayhooks.transport": "openai"}) as span:
        span.set_tag("hayhooks.pipeline.name", "demo-agent")
        span.set_tag("hayhooks.openai.execution_mode", "async")
        span.set_tags({"hayhooks.custom.tag": "hello"})
        span.set_content_tag("hayhooks.content.secret", "hidden-by-default")

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1
    trace = traces[0]
    assert trace["entrypoint"] == "demo-agent"
    root_tags = {tag["key"]: tag["value"] for tag in trace["root_span"]["tags"]}
    trace_tags = {tag["key"]: tag["value"] for tag in trace["tags"]}
    assert root_tags["hayhooks.pipeline.name"] == "demo-agent"
    assert root_tags["hayhooks.openai.execution_mode"] == "async"
    assert trace_tags["hayhooks.custom.tag"] == "hello"
    assert "hayhooks.content.secret" not in trace_tags
    assert recording_tracer.spans[0].tags["hayhooks.pipeline.name"] == "demo-agent"
    assert recording_tracer.spans[0].tags["hayhooks.openai.execution_mode"] == "async"
    assert recording_tracer.spans[0].tags["hayhooks.custom.tag"] == "hello"


def test_live_buffer_proxy_tracer_unwraps_parent_span_for_delegate(recording_tracer, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)
    configure_tracing()

    with haystack_tracer.trace("outer") as outer_span:
        with ThreadPoolExecutor(max_workers=1) as pool:
            def run_child() -> None:
                with haystack_tracer.trace("inner", parent_span=outer_span):
                    pass

            pool.submit(run_child).result()

    outer_recorded = next(s for s in recording_tracer.spans if s.operation_name == "outer")
    inner_recorded = next(s for s in recording_tracer.spans if s.operation_name == "inner")
    assert inner_recorded.parent_span_id == outer_recorded.span_id


def test_live_trace_buffer_captures_content_tags_when_enabled(recording_tracer, monkeypatch):
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_haystack_spans", True)
    monkeypatch.setattr(haystack_tracer, "is_content_tracing_enabled", True)
    configure_tracing()

    with trace_operation("hayhooks.pipeline.run") as span:
        span.set_content_tag("hayhooks.content.query", "visible-when-enabled")

    traces = get_recent_traces(limit=10)
    assert len(traces) == 1
    trace_tags = {tag["key"]: tag["value"] for tag in traces[0]["tags"]}
    assert trace_tags["hayhooks.content.query"] == "visible-when-enabled"
