"""Applications can declare wrapper classes from an installed Python package."""

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hayhooks import BasePipelineWrapper, create_app
from hayhooks.server.exceptions import PipelineModeError, PipelineModuleLoadError
from hayhooks.server.pipelines.registry import registry
from hayhooks.settings import settings
from tests.pipeline_sources import DURABLE_WRAPPER, HAYSTACK_V3, ORDINARY_WRAPPER, write_tree


class Greeting(BasePipelineWrapper):
    label = "hello"

    def setup(self) -> None:
        self.calls = 0

    def run_api(self, value: int) -> str:
        self.calls += 1
        return f"{self.label} {value} ({self.calls})"

    def run_chat_completion(self, model: str, messages: list[dict], body: dict) -> str:
        return self.label


class OtherGreeting(Greeting):
    label = "bonjour"


def test_declarations_belong_to_one_app(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    monkeypatch.setattr(settings, "runtime_deploy_enabled", False)
    apps = [create_app(pipelines={"greet": cls}) for cls in (Greeting, OtherGreeting)]
    with TestClient(apps[0]) as first, TestClient(apps[1]) as second:
        for client, label in ((first, "hello"), (second, "bonjour")):
            assert client.post("/greet/run", json={"value": "bad"}).status_code == 422
            assert client.post("/greet/run", json={"value": 7}).json() == {"result": f"{label} 7 (1)"}
            assert client.get("/status").json()["pipelines"] == ["greet"]
            assert [m["id"] for m in client.get("/models").json()["data"]] == ["greet"]
            chat = client.post("/chat/completions", json={"model": "greet", "messages": []})
            assert chat.json()["choices"][0]["message"]["content"] == label
            assert "/greet/run" in client.get("/openapi.json").json()["paths"]
            assert client.post("/undeploy/greet").status_code == 404
    assert registry.get("greet") is None
    assert list(tmp_path.iterdir()) == []


def test_imported_package_coexists_with_directory_and_live_pipelines(tmp_path, monkeypatch):
    definitions = tmp_path / "definitions"
    write_tree(definitions, {"double/pipeline_wrapper.py": ORDINARY_WRAPPER})
    package = "hayhooks_test_package"
    write_tree(
        tmp_path / package,
        {
            "__init__.py": "",
            "answer.py": "VALUE = 42",
            "service.py": (
                "from hayhooks import BasePipelineWrapper\n"
                "class Packaged(BasePipelineWrapper):\n"
                "    def setup(self): pass\n"
                "    def run_api(self) -> int:\n"
                "        from .answer import VALUE\n"
                "        return VALUE\n"
            ),
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(settings, "pipelines_dir", str(definitions))
    module = importlib.import_module(f"{package}.service")
    try:
        with TestClient(create_app(pipelines={"support": module.Packaged})) as client:
            assert client.post("/double/run", json={"value": 3}).json() == {"result": 6}
            files = {"name": "support", "files": {"pipeline_wrapper.py": ORDINARY_WRAPPER}, "overwrite": True}
            assert client.post("/deploy_files", json=files).status_code == 409
            assert client.post("/deploy-yaml", json={"name": "support", "source_code": "x"}).status_code == 409
            assert client.post("/undeploy/support").status_code == 409
            assert not (definitions / "support").exists()
            assert client.post("/support/run", json={}).json() == {"result": 42}

            assert client.post("/deploy_files", json={**files, "name": "live", "save_files": False}).status_code == 200
            assert client.post("/live/run", json={"value": 2}).json() == {"result": 4}
            assert registry.get("live") is None
            assert client.post("/undeploy/live").status_code == 200
            assert client.post("/support/run", json={}).json() == {"result": 42}
    finally:
        for name in (f"{package}.service", f"{package}.answer", package):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("strategy", ["sequential", "parallel"])
def test_file_collision_fails_before_import(tmp_path, monkeypatch, strategy):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    monkeypatch.setattr(settings, "startup_deploy_strategy", strategy)
    marker = tmp_path / "imported"
    write_tree(tmp_path, {"greet/pipeline_wrapper.py": f"from pathlib import Path\nPath({str(marker)!r}).touch()"})
    with pytest.raises(PipelineModeError, match=r"greet.*both"), TestClient(create_app(pipelines={"greet": Greeting})):
        pass
    assert not marker.exists()


def test_durable_mode_rejects_duplicate_and_hosts_mixed_definitions(durable_pipelines_dir: Path):
    write_tree(durable_pipelines_dir, {"double/pipeline_wrapper.py": ORDINARY_WRAPPER})
    with pytest.raises(PipelineModuleLoadError, match=r"double.*both"):
        create_app(pipelines={"double": Greeting})
    with TestClient(create_app(pipelines={"greet": Greeting})) as client:
        assert set(client.get("/status").json()["pipelines"]) == {"greet", "double"}
        assert client.post("/greet/run", json={"value": 3}).json() == {"result": "hello 3 (1)"}
        assert client.post("/double/run", json={"value": 3}).json() == {"result": 6}
        assert client.post("/undeploy/greet").status_code == 404


def test_durable_declarations_do_not_hide_an_invalid_directory(durable_pipelines_dir, monkeypatch):
    not_a_directory = durable_pipelines_dir / "file"
    not_a_directory.touch()
    monkeypatch.setattr(settings, "pipelines_dir", str(not_a_directory))
    with pytest.raises(PipelineModuleLoadError, match="not a readable directory"):
        create_app(pipelines={"greet": Greeting})


def test_empty_mapping_still_requires_a_durable_directory(durable_pipelines_dir):
    durable_pipelines_dir.rmdir()
    with pytest.raises(PipelineModuleLoadError, match="not a readable directory"):
        create_app(pipelines={})


def test_blank_durable_directory_does_not_scan_the_working_directory(durable_pipelines_dir, monkeypatch):
    monkeypatch.chdir(durable_pipelines_dir.parent)
    monkeypatch.setattr(settings, "pipelines_dir", "")
    with TestClient(create_app(pipelines={"greet": Greeting})) as client:
        assert client.get("/status").json()["pipelines"] == ["greet"]


@pytest.mark.skipif(not HAYSTACK_V3, reason="durable adapters require Haystack 3.1+")
def test_declared_durable_wrapper_without_directory(durable_pipelines_dir, monkeypatch, wait_for_execution):
    durable_pipelines_dir.rmdir()
    root = durable_pipelines_dir.parent
    write_tree(root, {"packaged_durable_test.py": DURABLE_WRAPPER})
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(settings, "durable_store", "memory")
    module = importlib.import_module("packaged_durable_test")
    try:
        with TestClient(create_app(pipelines={"jobs": module.PipelineWrapper})) as client:
            assert not durable_pipelines_dir.exists()
            submitted = client.post("/jobs/run-durable", json={"value": 4, "wait": True})
            assert submitted.status_code == 202
            path = submitted.headers["Location"]
            wait_for_execution(client, path, "waiting")
            assert client.post(f"{path}/resume", json={"approved": True}).status_code == 202
            completed = wait_for_execution(client, path, "completed")
            assert completed["execution_id"] == submitted.json()["execution_id"]
            assert completed["result"] == {"value": 40}
    finally:
        sys.modules.pop("packaged_durable_test", None)


@pytest.mark.parametrize(("pipelines", "error"), [({"bad/name": Greeting}, ValueError), ({"bad": object}, TypeError)])
def test_invalid_declarations(pipelines, error):
    with pytest.raises(error, match=r"pipeline name|BasePipelineWrapper"):
        create_app(pipelines=pipelines)
