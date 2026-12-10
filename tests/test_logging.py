from pathlib import Path

from hayhooks.server.logger import log
from hayhooks.server.pipelines.registry import registry

TEST_FILES_DIR = Path(__file__).parent / "test_files/files"
RUN_API_ERROR_DIR = TEST_FILES_DIR / "run_api_error"


def test_pipeline_execution_error_logs_traceback(client, deploy_files, caplog):
    registry.clear()

    pipeline_files = {
        "pipeline_wrapper.py": (RUN_API_ERROR_DIR / "pipeline_wrapper.py").read_text(),
    }

    response = deploy_files(client, pipeline_name="error_pipeline", pipeline_files=pipeline_files)
    assert response.status_code == 200

    response = client.post("/error_pipeline/run", json={"test_param": "test_value"})
    assert response.status_code == 500
    assert "Pipeline execution error: " in caplog.text
    assert "Traceback" in caplog.text
    assert "ValueError: This is a test error" in caplog.text


def test_run_endpoint_redacts_sensitive_payload_keys_in_info_logs(client, deploy_files):
    registry.clear()
    wrapper_code = """
from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        self.pipeline = None

    def run_api(self, query: str, api_key: str, metadata: dict) -> str:
        return f"{query}:{len(api_key)}:{len(metadata)}"
"""
    response = deploy_files(client, pipeline_name="redact_pipeline", pipeline_files={"pipeline_wrapper.py": wrapper_code})
    assert response.status_code == 200

    logged_params: list[dict] = []
    sink_id = log.add(
        lambda message: logged_params.append(message.record["extra"]["params"])
        if "params" in message.record["extra"]
        else None,
        level="INFO",
    )
    try:
        response = client.post(
            "/redact_pipeline/run",
            json={
                "query": "hello",
                "api_key": "sk-top-secret",
                "metadata": {"auth_token": "tok-secret", "nested": [{"password": "pw-secret"}], "safe": "ok"},
            },
        )
    finally:
        log.remove(sink_id)

    assert response.status_code == 200
    assert response.json() == {"result": "hello:13:3"}
    assert logged_params == [
        {
            "query": "hello",
            "api_key": "[redacted]",
            "metadata": {"auth_token": "[redacted]", "nested": [{"password": "[redacted]"}], "safe": "ok"},
        }
    ]


def test_run_endpoint_redacts_nested_sensitive_keys_in_trace_tags(client, deploy_files, monkeypatch):
    from hayhooks.server.utils.live_trace_buffer import clear_live_traces, get_recent_traces
    from hayhooks.settings import settings

    registry.clear()
    clear_live_traces()
    monkeypatch.setattr(settings, "tracing_include_payload_values", True)
    wrapper_code = """
from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        self.pipeline = None

    def run_api(self, metadata: dict) -> str:
        return "ok"
"""
    response = deploy_files(client, pipeline_name="redact_trace", pipeline_files={"pipeline_wrapper.py": wrapper_code})
    assert response.status_code == 200

    response = client.post(
        "/redact_trace/run",
        json={"metadata": {"auth_token": "tok-secret", "safe": "ok"}},
    )
    assert response.status_code == 200

    traces = get_recent_traces(limit=10)
    run_trace = next(t for t in traces if t["entrypoint"] == "redact_trace")
    payload_tag = next(tag["value"] for tag in run_trace["tags"] if tag["key"] == "hayhooks.payload.values")
    assert "tok-secret" not in payload_tag
    assert "[redacted]" in payload_tag
