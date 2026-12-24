import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hayhooks.server.app import create_app
from hayhooks.server.exceptions import PipelineModeError
from hayhooks.server.pipelines.registry import registry
from hayhooks.settings import settings
from tests.pipeline_sources import CHAT_WRAPPER, DURABLE_WRAPPER, HAYSTACK_V3, ORDINARY_WRAPPER, write_tree

pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="'mcp' package not installed"),
    pytest.mark.skipif(importlib.util.find_spec("a2a") is None, reason="'a2a-sdk' package not installed"),
    pytest.mark.mcp,
    pytest.mark.a2a,
]

CHAT_AND_API_WRAPPER = '''
from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        self.pipeline = None

    def run_api(self, value: int) -> int:
        """Double a value."""
        return value * 2

    def run_chat_completion(self, model: str, messages: list[dict], body: dict) -> str:
        return "hello from " + model
'''


@pytest.fixture(autouse=True)
def clear_registry():
    registry.clear()
    yield
    registry.clear()


@pytest.fixture
def protocols_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "mcp_enabled", True)
    monkeypatch.setattr(settings, "a2a_enabled", True)


def mcp_rpc(client: TestClient, method: str, params: dict | None = None, *, path: str = "/mcp") -> dict:
    response = client.post(
        path,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        headers={"Accept": "application/json, text/event-stream"},
        follow_redirects=False,
    )
    assert response.status_code == 200, response.text
    events = [json.loads(line[len("data:") :]) for line in response.text.splitlines() if line.startswith("data:")]
    return events[-1]["result"]


def mcp_tool_names(client: TestClient) -> set[str]:
    return {tool["name"] for tool in mcp_rpc(client, "tools/list")["tools"]}


def a2a_send(client: TestClient, agent: str, text: str) -> dict:
    payload = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "SendMessage",
        "params": {"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": text}]}},
    }
    response = client.post(f"/a2a/{agent}/", json=payload, headers={"A2A-Version": "1.0"})
    assert response.status_code == 200
    return response.json()["result"]["task"]


def deploy(client: TestClient, name: str, wrapper: str) -> None:
    response = client.post(
        "/deploy_files", json={"name": name, "files": {"pipeline_wrapper.py": wrapper}, "save_files": False}
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("root_path", "path"),
    [("", "/mcp"), ("", "/mcp/"), ("/", "/mcp/"), ("/api", "/api/mcp"), ("/api", "/api/mcp/")],
)
def test_mcp_on_main_server_lists_and_calls_pipelines(
    protocols_enabled, monkeypatch: pytest.MonkeyPatch, root_path: str, path: str
) -> None:
    monkeypatch.setattr(settings, "root_path", root_path)
    with TestClient(create_app()) as client:
        deploy(client, "double", ORDINARY_WRAPPER)

        init = mcp_rpc(
            client,
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            path=path,
        )
        assert init["serverInfo"]["name"] == "hayhooks-mcp-server"
        assert "double" in {tool["name"] for tool in mcp_rpc(client, "tools/list", path=path)["tools"]}

        result = mcp_rpc(client, "tools/call", {"name": "double", "arguments": {"value": 21}}, path=path)
        assert result["content"] == [{"type": "text", "text": "42"}]


def test_a2a_on_main_server_serves_chat_pipelines(protocols_enabled) -> None:
    with TestClient(create_app(), base_url="http://hayhooks.test:1416") as client:
        deploy(client, "chat", CHAT_WRAPPER)
        deploy(client, "double", ORDINARY_WRAPPER)

        assert client.get("/a2a/status").json() == {"status": "ok", "agents": ["chat"]}

        card = client.get("/a2a/chat/.well-known/agent-card.json").json()
        assert card["supportedInterfaces"][0]["url"] == "http://hayhooks.test:1416/a2a/chat/"

        task = a2a_send(client, "chat", "hi")
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert "".join(part["text"] for part in task["artifacts"][0]["parts"]) == "hello from chat"


def test_a2a_shares_one_agent_across_request_hosts(protocols_enabled) -> None:
    app = create_app()
    with TestClient(app) as client:
        deploy(client, "chat", CHAT_WRAPPER)
        task_id = a2a_send(client, "chat", "hi")["id"]

        for i in range(20):
            host = f"host{i}.test"
            card = client.get("/a2a/chat/.well-known/agent-card.json", headers={"Host": host}).json()
            assert card["supportedInterfaces"][0]["url"] == f"http://{host}/a2a/chat/"
            response = client.post(
                "/a2a/chat/",
                json={"jsonrpc": "2.0", "id": "1", "method": "GetTask", "params": {"id": task_id}},
                headers={"A2A-Version": "1.0", "Host": host},
            )
            assert response.json()["result"]["id"] == task_id, "task visible from every host"

        dispatcher = next(route for route in app.routes if getattr(route, "name", None) == "a2a").app.routes[0].app
        assert len(dispatcher._rpc_routes) == 1, "per-host requests must not grow dispatcher state"


def test_a2a_external_url_is_the_public_origin(protocols_enabled, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "a2a_external_url", "https://agents.example.com/")
    monkeypatch.setattr(settings, "root_path", "/api")
    with TestClient(create_app()) as client:
        deploy(client, "chat", CHAT_WRAPPER)

        card = client.get("/api/a2a/chat/.well-known/agent-card.json").json()
        assert card["supportedInterfaces"][0]["url"] == "https://agents.example.com/api/a2a/chat/"
        assert client.head("/api/a2a/status").status_code == 200


def test_runtime_deploy_and_undeploy_reach_both_protocols(protocols_enabled) -> None:
    with TestClient(create_app()) as client:
        assert "chat" not in mcp_tool_names(client)
        assert client.get("/a2a/status").json()["agents"] == []

        deploy(client, "chat", CHAT_AND_API_WRAPPER)

        assert "chat" in mcp_tool_names(client)
        assert client.get("/a2a/status").json()["agents"] == ["chat"]

        assert client.post("/undeploy/chat").status_code == 200

        assert "chat" not in mcp_tool_names(client)
        assert client.get("/a2a/status").json()["agents"] == []
        assert client.get("/a2a/chat/.well-known/agent-card.json").status_code == 404


def test_mcp_deploy_and_undeploy_tools_update_http_and_a2a_routes(protocols_enabled) -> None:
    with TestClient(create_app()) as client:
        deploy_result = mcp_rpc(
            client,
            "tools/call",
            {
                "name": "deploy_pipeline",
                "arguments": {
                    "name": "chat",
                    "files": {"pipeline_wrapper.py": CHAT_AND_API_WRAPPER},
                    "save_files": False,
                    "overwrite": False,
                },
            },
        )
        assert not deploy_result.get("isError")
        assert client.post("/chat/run", json={"value": 7}).json() == {"result": 14}
        assert client.get("/a2a/status").json()["agents"] == ["chat"]

        undeploy_result = mcp_rpc(
            client,
            "tools/call",
            {"name": "undeploy_pipeline", "arguments": {"pipeline_name": "chat"}},
        )
        assert not undeploy_result.get("isError")
        assert client.post("/chat/run", json={"value": 7}).status_code == 404
        assert client.get("/a2a/status").json()["agents"] == []


def test_mounts_match_behind_a_proxy_that_strips_the_root_path(
    protocols_enabled, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "root_path", "/api")
    with TestClient(create_app()) as client:
        for path in ["/status", "/mcp/status", "/a2a/status", "/api/status", "/api/mcp/status", "/api/a2a/status"]:
            assert client.get(path).status_code == 200, path


@pytest.mark.parametrize("name", ["mcp", "a2a"])
def test_runtime_deploy_rejects_a_name_taken_by_a_mount(protocols_enabled, name: str) -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/deploy_files",
            json={"name": name, "files": {"pipeline_wrapper.py": ORDINARY_WRAPPER}, "save_files": False},
        )
        assert response.status_code == 422, response.text
        assert name not in registry.get_names()


def test_runtime_deploy_rejects_a_mount_name_before_running_setup(protocols_enabled, tmp_path: Path) -> None:
    marker = tmp_path / "setup-ran"
    wrapper = f"""
from pathlib import Path

from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        Path({str(marker)!r}).touch()

    def run_api(self, value: int) -> int:
        return value
"""
    with TestClient(create_app()) as client:
        response = client.post(
            "/deploy_files", json={"name": "mcp", "files": {"pipeline_wrapper.py": wrapper}, "save_files": False}
        )
    assert response.status_code == 422, response.text
    assert not marker.exists(), "setup() must not run for a rejected name"


def test_protocols_are_not_served_by_default(client: TestClient) -> None:
    assert client.post("/mcp", json={}).status_code == 404
    assert client.get("/mcp/status").status_code == 404
    assert client.get("/a2a/status").status_code == 404
    caps = client.get("/status").json()["capabilities"]
    assert caps["mcp"] is False
    assert caps["a2a"] is False


def test_status_reports_enabled_protocol_capabilities(protocols_enabled) -> None:
    with TestClient(create_app()) as client:
        caps = client.get("/status").json()["capabilities"]
        assert caps["mcp"] is True
        assert caps["a2a"] is True


@pytest.mark.skipif(not HAYSTACK_V3, reason="durable adapters require Haystack 3.1+")
def test_durable_mode_serves_both_protocols(
    protocols_enabled, durable_pipelines_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "durable_store", "memory")
    write_tree(
        durable_pipelines_dir,
        {"jobs/pipeline_wrapper.py": DURABLE_WRAPPER, "assistant/pipeline_wrapper.py": CHAT_WRAPPER},
    )

    with TestClient(create_app()) as client:
        result = mcp_rpc(client, "tools/call", {"name": "jobs", "arguments": {"value": 1}})
        assert result["content"] == [{"type": "text", "text": "2"}]

        assert client.get("/a2a/status").json() == {"status": "ok", "agents": ["assistant"]}
        assert a2a_send(client, "assistant", "hi")["status"]["state"] == "TASK_STATE_COMPLETED"


@pytest.mark.parametrize("name", ["mcp", "a2a"])
def test_durable_mode_rejects_pipeline_named_after_a_protocol_path(
    protocols_enabled, durable_pipelines_dir: Path, name: str
) -> None:
    write_tree(durable_pipelines_dir, {f"{name}/pipeline_wrapper.py": ORDINARY_WRAPPER})

    with pytest.raises(PipelineModeError, match=rf"\['{name}'\] conflict"):
        create_app()
