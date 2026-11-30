"""Applications can declare wrapper classes from an installed Python package."""

import asyncio
import gc
import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import ModuleType

import httpx
import pytest
from fastapi.testclient import TestClient

from hayhooks import BasePipelineWrapper, create_app
from hayhooks.server.exceptions import PipelineModeError, PipelineModuleLoadError
from hayhooks.server.pipelines.registry import registry
from hayhooks.settings import DeployConcurrencyPolicy, settings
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


def test_python_package_survives_deploy_and_undeploy(tmp_path, monkeypatch):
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
            # A same-name file appearing after startup belongs to its author.
            source = definitions / "support.yaml"
            source.write_text("keep this source", encoding="utf-8")
            files = {"name": "support", "files": {"pipeline_wrapper.py": ORDINARY_WRAPPER}, "overwrite": True}
            assert client.post("/deploy_files", json=files).status_code == 409
            assert (
                client.post("/deploy-yaml", json={"name": "support", "source_code": "x", "overwrite": True}).status_code
                == 409
            )
            assert client.post("/undeploy/support").status_code == 409
            assert sys.modules[f"{package}.service"] is module
            assert source.read_text(encoding="utf-8") == "keep this source"
            assert not (definitions / "support").exists()
            # A public deployment name can also match the real application package.
            assert client.post("/deploy_files", json={**files, "name": package}).status_code == 200
            assert client.post(f"/{package}/run", json={"value": 2}).json() == {"result": 4}
            assert client.post("/support/run", json={}).json() == {"result": 42}
            assert client.post(f"/undeploy/{package}").status_code == 200
            assert client.post(f"/{package}/run", json={"value": 2}).status_code == 404
            assert sys.modules[f"{package}.service"] is module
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


@pytest.mark.skipif(not HAYSTACK_V3, reason="durable adapters require Haystack 3.1+")
def test_declared_durable_wrapper_can_suspend_and_resume(durable_pipelines_dir, monkeypatch, wait_for_execution):
    root = durable_pipelines_dir.parent
    write_tree(root, {"packaged_durable_test.py": DURABLE_WRAPPER})
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(settings, "durable_store", "memory")
    module = importlib.import_module("packaged_durable_test")
    try:
        with TestClient(create_app(pipelines={"jobs": module.PipelineWrapper})) as client:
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


def test_apps_with_the_same_deployment_name_keep_their_modules_and_saved_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))

    def deploy(client, value, *, save=True, overwrite=False):
        source = ORDINARY_WRAPPER.replace("return value * 2", "from .answer import VALUE\n        return VALUE")
        return client.post(
            "/deploy_files",
            json={
                "name": "emitter",
                "files": {"pipeline_wrapper.py": source, "answer.py": f"VALUE = {value}"},
                "save_files": save,
                "overwrite": overwrite,
            },
        )

    with TestClient(create_app(pipelines={})) as a, TestClient(create_app(pipelines={})) as b:
        assert deploy(a, 11).status_code == 200
        assert deploy(b, 22).status_code == 409
        assert deploy(b, 22, save=False).status_code == 200
        assert b.post("/emitter/run", json={"value": 0}).json() == {"result": 22}
        assert b.post("/undeploy/emitter").status_code == 200
        assert (tmp_path / "emitter/answer.py").read_text() == "VALUE = 11"

        assert deploy(b, 33, overwrite=True).status_code == 200
        # A first imports its helper after B has replaced the persisted definition.
        assert a.post("/emitter/run", json={"value": 0}).json() == {"result": 11}
        assert a.post("/undeploy/emitter").status_code == 200
        assert b.post("/emitter/run", json={"value": 0}).json() == {"result": 33}
        assert (tmp_path / "emitter/answer.py").read_text() == "VALUE = 33"
        assert b.post("/undeploy/emitter").status_code == 200
        assert not (tmp_path / "emitter").exists()


def test_failed_replacement_restores_route_and_releases_retired_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    app = create_app(pipelines={})
    payload = {"name": "calc", "files": {"pipeline_wrapper.py": ORDINARY_WRAPPER}}
    with TestClient(app) as client:
        assert client.post("/deploy_files", json=payload).status_code == 200
        registry_for_app = app.state.pipeline_registry
        module = type(registry_for_app.get("calc")).__module__
        snapshot = Path(sys.modules[module].__file__).parent
        add_route = app.add_api_route

        def fail_once(*args, **kwargs):
            monkeypatch.setattr(app, "add_api_route", add_route)
            msg = "route publication failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(app, "add_api_route", fail_once)
        replacement = {"pipeline_wrapper.py": ORDINARY_WRAPPER.replace("value * 2", "value * 3")}
        assert (
            client.post("/deploy_files", json={**payload, "files": replacement, "overwrite": True}).status_code == 500
        )
        assert client.post("/calc/run", json={"value": 4}).json() == {"result": 8}
        assert (tmp_path / "calc/pipeline_wrapper.py").read_text() == ORDINARY_WRAPPER
        assert client.post("/undeploy/calc").status_code == 200
        assert not (tmp_path / "calc").exists()
    gc.collect()
    assert not snapshot.exists()
    assert module not in sys.modules


@pytest.mark.parametrize(("pipelines", "error"), [({"bad/name": Greeting}, ValueError), ({"bad": object}, TypeError)])
def test_invalid_declarations(pipelines, error):
    with pytest.raises(error, match=r"pipeline name|BasePipelineWrapper"):
        create_app(pipelines=pipelines)


def test_concurrent_first_saves_do_not_overwrite_each_other(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    monkeypatch.setattr(settings, "deploy_concurrency", DeployConcurrencyPolicy.PARALLEL)
    gates = ModuleType("hayhooks_test_write_gate")
    gates.barrier = Barrier(2)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)

    def deploy(client, value):
        source = ORDINARY_WRAPPER.replace(
            "self.pipeline = None", "from hayhooks_test_write_gate import barrier\n        barrier.wait(5)"
        ).replace("return value * 2", f"return {value}")
        return client.post("/deploy_files", json={"name": "shared", "files": {"pipeline_wrapper.py": source}})

    with (
        TestClient(create_app(pipelines={})) as a,
        TestClient(create_app(pipelines={})) as b,
        ThreadPoolExecutor(2) as pool,
    ):
        first, second = pool.submit(deploy, a, 11), pool.submit(deploy, b, 22)
        codes = (first.result(timeout=8).status_code, second.result(timeout=8).status_code)
        assert sorted(codes) == [200, 409]
        winner, loser, value = (a, b, 11) if codes[0] == 200 else (b, a, 22)
        assert winner.post("/shared/run", json={"value": 0}).json() == {"result": value}
        assert loser.post("/shared/run", json={"value": 0}).status_code == 404
        assert f"return {value}" in (tmp_path / "shared/pipeline_wrapper.py").read_text()


@pytest.mark.asyncio
async def test_chat_stream_finishes_on_its_own_file_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pipelines_dir", str(tmp_path))
    gates = ModuleType("hayhooks_test_stream_gate")
    gates.started, gates.resume = asyncio.Event(), asyncio.Event()
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    source = """
from hayhooks import BasePipelineWrapper
from haystack.dataclasses import StreamingChunk
from hayhooks_test_stream_gate import started, resume

async def chunks():
    yield StreamingChunk(content="ready")
    started.set()
    await resume.wait()
    from .answer import VALUE
    yield StreamingChunk(content=VALUE)

class PipelineWrapper(BasePipelineWrapper):
    def setup(self): pass
    async def run_chat_completion_async(self, model, messages, body):
        return chunks()
"""
    app = create_app(pipelines={})
    body = {"model": "chat", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):

        async def deploy(value, *, overwrite=False):
            files = {"pipeline_wrapper.py": source, "answer.py": f"VALUE = {value!r}"}
            response = await client.post(
                "/deploy_files", json={"name": "chat", "files": files, "save_files": False, "overwrite": overwrite}
            )
            assert response.status_code == 200

        await deploy("old-generation")
        old = asyncio.create_task(client.post("/v1/chat/completions", json=body))
        try:
            await asyncio.wait_for(gates.started.wait(), timeout=5)
            await deploy("new-generation", overwrite=True)
        finally:
            gates.resume.set()
        assert "old-generation" in (await asyncio.wait_for(old, timeout=5)).text
        assert "new-generation" in (await client.post("/v1/chat/completions", json=body)).text
