import pytest
from typer.testing import CliRunner

import hayhooks.cli.base as base_module
from hayhooks.cli.base import hayhooks_cli
from hayhooks.settings import settings

runner = CliRunner()


@pytest.fixture(autouse=True)
def set_default_settings():
    """
    Ensure that settings always have default values for tests.
    The callback in our CLI reads these values.
    """
    settings.host = "localhost"
    settings.port = 1416
    settings.disable_ssl = False
    settings.pipelines_dir = "dummy_pipelines"
    settings.root_path = "/"
    settings.tracing_enabled = False


def test_run_command_with_reload(monkeypatch):
    """
    With --reload, the CLI must use uvicorn.run with a string import path
    and factory=True (uvicorn requirement for reload/multi-worker).
    """
    import uvicorn

    calls = []

    def fake_uvicorn_run(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)

    result = runner.invoke(
        hayhooks_cli,
        ["run", "--host", "localhost", "--port", "1416", "--reload"],
    )
    assert result.exit_code == 0, result.output
    assert calls, "uvicorn.run was not called"

    args, kwargs = calls[0]
    assert args[0] == "hayhooks.server.app:create_app"
    assert kwargs.get("host") == "localhost"
    assert kwargs.get("port") == 1416
    assert kwargs.get("reload") is True
    assert kwargs.get("factory") is True


def test_run_command_with_workers(monkeypatch):
    """
    With --workers > 1, the CLI must use the string import path (same as reload).
    """
    import uvicorn

    calls = []

    def fake_uvicorn_run(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)

    result = runner.invoke(
        hayhooks_cli,
        ["run", "--host", "localhost", "--port", "1416", "--workers", "4"],
    )
    assert result.exit_code == 0, result.output
    assert calls, "uvicorn.run was not called"

    args, kwargs = calls[0]
    assert args[0] == "hayhooks.server.app:create_app"
    assert kwargs.get("workers") == 4
    assert kwargs.get("factory") is True


def test_run_command_single_worker(monkeypatch):
    """
    Without --reload or --workers > 1, the CLI uses run_app() which passes
    the app object directly to uvicorn.run.
    """
    import uvicorn
    from fastapi import FastAPI

    calls = []

    def fake_uvicorn_run(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)

    result = runner.invoke(
        hayhooks_cli,
        ["run", "--host", "localhost", "--port", "1416"],
    )
    assert result.exit_code == 0, result.output
    assert calls, "uvicorn.run was not called"

    args, kwargs = calls[0]
    assert isinstance(args[0], FastAPI), "run_app should pass a FastAPI object, not a string"
    assert kwargs.get("host") == "localhost"
    assert kwargs.get("port") == 1416


def test_run_command_with_tracing_flag(monkeypatch):
    import os
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = runner.invoke(hayhooks_cli, ["run", "--reload", "--with-tracing"])
    assert result.exit_code == 0, result.output
    assert calls and settings.tracing_enabled is True
    assert os.environ["HAYHOOKS_TRACING_ENABLED"] == "true"


@pytest.mark.parametrize("option", ["--with-tracing-dashboard", "--with-dashboard", "--tracing-dashboard", "--dashboard-path"])
def test_removed_browser_options_are_rejected(option):
    result = runner.invoke(hayhooks_cli, ["run", option])
    assert result.exit_code == 2


def test_a2a_run_debug_enables_tracebacks(monkeypatch):
    import uvicorn

    from hayhooks.server.utils import a2a_utils, deploy_utils
    from hayhooks.settings import settings

    calls = []

    def fake_uvicorn_run(*args, **kwargs):
        calls.append((args, kwargs))

    def fake_create_a2a_app(*, debug: bool = False):
        return object()

    def fake_deploy_pipelines() -> None:
        return None

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)
    monkeypatch.setattr(deploy_utils, "deploy_pipelines", fake_deploy_pipelines)
    monkeypatch.setattr(a2a_utils, "create_a2a_app", fake_create_a2a_app)
    # Neutralize the optional-dependency guard so this CLI-plumbing test runs
    # even when the optional 'a2a' package isn't installed.
    monkeypatch.setattr(a2a_utils.a2a_import, "check", lambda: None)

    settings.show_tracebacks = False
    with pytest.warns(DeprecationWarning, match="hayhooks run --with-a2a"):
        result = runner.invoke(hayhooks_cli, ["a2a", "run", "--debug", "--pipelines-dir", "dummy_pipelines"])

    assert result.exit_code == 0, result.output
    assert settings.show_tracebacks is True
    assert calls, "uvicorn.run was not called"


def test_mcp_run_emits_deprecation_warning(monkeypatch):
    import uvicorn

    from hayhooks.cli import mcp as mcp_cli
    from hayhooks.server.utils import deploy_utils, mcp_utils

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy_utils, "deploy_pipelines", lambda: None)
    monkeypatch.setattr(mcp_utils, "create_mcp_server", lambda: object())
    monkeypatch.setattr(mcp_utils, "create_starlette_app", lambda *args, **kwargs: object())
    monkeypatch.setattr(mcp_cli.mcp_import, "check", lambda: None)

    with pytest.warns(DeprecationWarning, match="hayhooks run --with-mcp"):
        result = runner.invoke(hayhooks_cli, ["mcp", "run", "--pipelines-dir", "dummy_pipelines"])

    assert result.exit_code == 0, result.output


def test_status_command(monkeypatch):
    """
    Test the status command. We patch make_request (used in the status command)
    to return a dummy response.
    """
    from hayhooks.cli import base

    fake_response = {"pipelines": ["test_pipeline"]}

    def fake_make_request(*args, **kwargs):
        return fake_response

    monkeypatch.setattr(base, "make_request", fake_make_request)

    # Invoke the status command.
    result = runner.invoke(hayhooks_cli, ["status"])
    assert result.exit_code == 0, result.output
    assert "Hayhooks server is up and running" in result.output
    assert "test_pipeline" in result.output


def test_deploy_files_command_name_options(monkeypatch, tmp_path):
    from hayhooks.cli import pipeline

    # Create a dummy pipeline directory with a file
    pipeline_dir = tmp_path / "test_pipeline"
    pipeline_dir.mkdir()
    (pipeline_dir / "main.py").write_text("print('test')")

    calls = []

    def fake_deploy_with_progress(*args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(pipeline, "_deploy_with_progress", fake_deploy_with_progress)

    # Test long form --name
    result = runner.invoke(
        hayhooks_cli,
        ["pipeline", "deploy-files", "--name", "test-long", str(pipeline_dir)],
    )
    assert result.exit_code == 0
    assert calls[0]["name"] == "test-long"

    # Test short form -n
    result = runner.invoke(
        hayhooks_cli,
        ["pipeline", "deploy-files", "-n", "test-short", str(pipeline_dir)],
    )
    assert result.exit_code == 0
    assert calls[1]["name"] == "test-short"


def test_cli_undeploy_command(monkeypatch):
    from typer.testing import CliRunner

    import hayhooks.cli.pipeline as pipeline_module
    from hayhooks.cli.base import hayhooks_cli

    runner = CliRunner()

    # Mock the make_request function to return a successful response
    def mock_make_request(*args, **kwargs):
        return {"success": True, "name": "test_pipeline"}

    monkeypatch.setattr(pipeline_module, "make_request", mock_make_request)

    # Test the undeploy command
    result = runner.invoke(hayhooks_cli, ["pipeline", "undeploy", "test_pipeline"])
    assert result.exit_code == 0
    assert "successfully undeployed" in result.stdout.lower()

    # Mock the make_request function to return an error response
    def mock_make_request_error(*args, **kwargs):
        return None

    monkeypatch.setattr(pipeline_module, "make_request", mock_make_request_error)

    # Test the undeploy command with an error
    result = runner.invoke(hayhooks_cli, ["pipeline", "undeploy", "nonexistent_pipeline"])
    assert result.exit_code != 0
    assert "error" in result.stdout.lower()


def test_pipeline_run_with_dir_uploads(monkeypatch, tmp_path):
    import hayhooks.cli.utils as utils_module
    from hayhooks.cli.base import hayhooks_cli

    # Create directory and files
    upload_dir = tmp_path / "files_to_index"
    (upload_dir / "nested").mkdir(parents=True)
    contents = {"a.txt": b"hello A", "b.md": b"hello B", "nested/c.log": b"hello C"}
    for rel_path, data in contents.items():
        p = upload_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    expected_by_name = {rel.split("/")[-1]: data for rel, data in contents.items()}
    expected_names = set(expected_by_name.keys())
    received_names: list[str] = []

    def fake_post(url, data=None, files=None, verify=True, **kwargs):
        assert url.endswith("/indexing/run")
        assert verify is True
        received_names.clear()
        for _, (filename, file_obj, _ctype) in files:
            assert file_obj.read() == expected_by_name[filename]
            received_names.append(filename)

        class _R:
            def raise_for_status(self):
                return None

            def json(self):
                return {"result": {"files": received_names}}

        return _R()

    monkeypatch.setattr(utils_module.requests, "post", fake_post)

    result = runner.invoke(hayhooks_cli, ["pipeline", "run", "indexing", "--dir", str(upload_dir)])
    assert result.exit_code == 0
    assert set(received_names) == expected_names
    assert "executed successfully" in result.stdout.lower()


def test_run_command_refuses_workers_in_durable_mode(monkeypatch, caplog):
    import uvicorn

    monkeypatch.setattr(settings, "durable_mode", True)
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: pytest.fail("uvicorn.run was called"))

    result = runner.invoke(hayhooks_cli, ["run", "--workers", "2"])

    assert result.exit_code == 1
    assert "--workers 2 is not supported" in caplog.text
    assert "replicas" in caplog.text


def test_run_with_monitoring_propagates_server_setting_and_environment(monkeypatch):
    import os
    from unittest.mock import Mock
    from typer.testing import CliRunner
    from hayhooks.cli import hayhooks_cli
    from hayhooks.settings import settings

    monkeypatch.setattr(settings, "monitoring_enabled", False)
    monkeypatch.delenv("HAYHOOKS_MONITORING_ENABLED", raising=False)
    monkeypatch.setattr("hayhooks.cli.base.get_app", Mock())
    monkeypatch.setattr("hayhooks.server.app.run_app", Mock())
    result = CliRunner().invoke(hayhooks_cli, ["run", "--with-monitoring"])
    assert result.exit_code == 0, result.output
    assert settings.monitoring_enabled is True
    assert os.environ["HAYHOOKS_MONITORING_ENABLED"] == "true"


@pytest.mark.parametrize("setting,flag,variable", [
    ("tracing_enabled", "--without-tracing", "HAYHOOKS_TRACING_ENABLED"),
    ("monitoring_enabled", "--without-monitoring", "HAYHOOKS_MONITORING_ENABLED"),
])
def test_monitoring_opt_out_propagates_to_reloaded_workers(monkeypatch, setting, flag, variable):
    import os
    import uvicorn

    monkeypatch.setattr(settings, setting, True)
    monkeypatch.setenv(variable, "true")
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    result = runner.invoke(hayhooks_cli, ["run", "--reload", flag])
    assert result.exit_code == 0, result.output
    assert getattr(settings, setting) is False
    assert os.environ[variable] == "false"


@pytest.mark.parametrize("setting,flag,variable", [
    ("mcp_enabled", "--with-mcp", "HAYHOOKS_MCP_ENABLED"),
    ("a2a_enabled", "--with-a2a", "HAYHOOKS_A2A_ENABLED"),
])
def test_protocol_flags_propagate_to_reloaded_workers(monkeypatch, setting, flag, variable):
    import os
    import uvicorn

    monkeypatch.setattr(settings, setting, False)
    monkeypatch.setenv(variable, "false")
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    result = runner.invoke(hayhooks_cli, ["run", "--reload", flag])
    assert result.exit_code == 0, result.output
    assert getattr(settings, setting) is True
    assert os.environ[variable] == "true"


@pytest.mark.parametrize("setting", ["mcp_enabled", "a2a_enabled"])
def test_multiple_workers_warn_when_a_protocol_is_enabled_by_setting(monkeypatch, caplog, setting):
    import uvicorn

    monkeypatch.setattr(settings, setting, True)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    result = runner.invoke(hayhooks_cli, ["run", "--workers", "2"])
    assert result.exit_code == 0, result.output
    assert "MCP SSE sessions and A2A tasks live in one worker process" in caplog.text


def test_mcp_run_debug_and_short_pipelines_dir_flag(monkeypatch):
    import uvicorn

    from hayhooks.cli import mcp as mcp_cli
    from hayhooks.server.utils import deploy_utils, mcp_utils

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy_utils, "deploy_pipelines", lambda: None)
    monkeypatch.setattr(mcp_utils, "create_mcp_server", lambda: object())
    monkeypatch.setattr(mcp_utils, "create_starlette_app", lambda *args, **kwargs: object())
    monkeypatch.setattr(mcp_cli.mcp_import, "check", lambda: None)

    settings.show_tracebacks = False
    with pytest.warns(DeprecationWarning, match="hayhooks run --with-mcp"):
        result = runner.invoke(hayhooks_cli, ["mcp", "run", "-d", "custom_dir", "--debug"])

    assert result.exit_code == 0, result.output
    assert settings.pipelines_dir == "custom_dir"
    assert settings.show_tracebacks is True


def test_deploy_files_defaults_name_to_directory_stem(monkeypatch, tmp_path):
    from hayhooks.cli import pipeline as pipeline_cli

    pipeline_dir = tmp_path / "my_wrapper_dir"
    pipeline_dir.mkdir()
    (pipeline_dir / "pipeline_wrapper.py").write_text("class PipelineWrapper: pass\n")

    captured: dict[str, object] = {}

    def fake_deploy_with_progress(*, ctx, name, endpoint, payload):
        captured["name"] = name
        captured["endpoint"] = endpoint
        captured["payload"] = payload

    monkeypatch.setattr(pipeline_cli, "_deploy_with_progress", fake_deploy_with_progress)

    result = runner.invoke(hayhooks_cli, ["pipeline", "deploy-files", str(pipeline_dir)])
    assert result.exit_code == 0, result.output
    assert captured["name"] == "my_wrapper_dir"
    assert captured["endpoint"] == "deploy_files"
    assert captured["payload"]["name"] == "my_wrapper_dir"

    captured.clear()
    monkeypatch.chdir(pipeline_dir)
    dot_result = runner.invoke(hayhooks_cli, ["pipeline", "deploy-files", "."])
    assert dot_result.exit_code == 0, dot_result.output
    assert captured["name"] == "my_wrapper_dir"
    assert captured["payload"]["name"] == "my_wrapper_dir"


def test_mcp_run_without_debug_preserves_show_tracebacks_setting(monkeypatch):
    import uvicorn

    from hayhooks.cli import mcp as mcp_cli
    from hayhooks.server.utils import deploy_utils, mcp_utils

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy_utils, "deploy_pipelines", lambda: None)
    monkeypatch.setattr(mcp_utils, "create_mcp_server", lambda: object())
    monkeypatch.setattr(mcp_utils, "create_starlette_app", lambda *args, **kwargs: object())
    monkeypatch.setattr(mcp_cli.mcp_import, "check", lambda: None)

    settings.show_tracebacks = True
    with pytest.warns(DeprecationWarning, match="hayhooks run --with-mcp"):
        result = runner.invoke(hayhooks_cli, ["mcp", "run", "-d", "custom_dir"])

    assert result.exit_code == 0, result.output
    assert settings.show_tracebacks is True
