import asyncio
import os
import tempfile
from pathlib import Path

import pytest
from haystack import Pipeline

from hayhooks.server.pipelines import registry
from hayhooks.server.utils.base_pipeline_wrapper import BasePipelineWrapper


@pytest.mark.skip(reason="Requests to https://mermaid.ink seem to be failing")
def test_draw_pipeline(client, deploy_pipeline, draw_pipeline):
    pipeline_file = Path(__file__).parent / "test_files/yaml" / "working_pipelines/test_pipeline_01.yml"
    pipeline_data = {"name": pipeline_file.stem, "source_code": pipeline_file.read_text()}

    deploy_pipeline(client, pipeline_data["name"], pipeline_data["source_code"])

    draw_response = draw_pipeline(client, pipeline_data["name"])
    assert draw_response.status_code == 200

    assert draw_response.headers["Content-Type"] == "image/png"
    assert len(draw_response.content) > 0


def test_draw_non_existent_pipeline(client, draw_pipeline):
    draw_response = draw_pipeline(client, "non_existent_pipeline")
    assert draw_response.status_code == 404


@pytest.mark.skip(reason="Requests to https://mermaid.ink seem to be failing")
def test_draw_pipeline_wrapper(client, deploy_pipeline, draw_pipeline):
    class TestPipelineWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            pipeline_file = Path(__file__).parent / "test_files/yaml" / "working_pipelines/test_pipeline_01.yml"
            self.pipeline = Pipeline.loads(pipeline_file.read_text())

        def run_api(self, urls: list[str], question: str) -> dict:
            return {}

        def run_chat_completion(self, model: str, messages: list[dict], body: dict) -> dict:
            return {}

    wrapper = TestPipelineWrapper()
    wrapper.setup()
    registry.add("test_wrapper", wrapper)

    draw_response = draw_pipeline(client, "test_wrapper")
    assert draw_response.status_code == 200
    assert draw_response.headers["Content-Type"] == "image/png"
    assert len(draw_response.content) > 0


def test_draw_closes_fd_cleans_temp_file_and_runs_in_threadpool(client, draw_pipeline, monkeypatch):
    png_bytes = b"\x89PNG\r\n\x1a\nfakedata"
    ran_on_event_loop: list[bool] = []
    closed_fds: list[int] = []
    closed_before_draw: list[bool] = []
    created: list[tuple[int, str]] = []
    real_mkstemp = tempfile.mkstemp
    real_close = os.close

    def tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.append((fd, path))
        return fd, path

    def tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    class DrawablePipeline:
        def draw(self, path: Path) -> None:
            try:
                asyncio.get_running_loop()
                ran_on_event_loop.append(True)
            except RuntimeError:
                ran_on_event_loop.append(False)
            closed_before_draw.append(bool(created) and created[0][0] in closed_fds)
            Path(path).write_bytes(png_bytes)

    class DrawableWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            self.pipeline = DrawablePipeline()

        def run_api(self, query: str) -> str:
            return query

    monkeypatch.setattr(tempfile, "mkstemp", tracking_mkstemp)
    monkeypatch.setattr(os, "close", tracking_close)

    wrapper = DrawableWrapper()
    wrapper.setup()
    registry.add("drawable_test", wrapper)
    try:
        response = draw_pipeline(client, "drawable_test")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == png_bytes
        assert len(created) == 1
        fd, fpath = created[0]
        assert not Path(fpath).exists(), "temporary PNG file was leaked on disk"
        assert fd in closed_fds
        assert closed_before_draw == [True]
        assert ran_on_event_loop == [False]
    finally:
        registry.remove("drawable_test")
        for fd, fpath in created:
            if fd not in closed_fds:
                try:
                    real_close(fd)
                except OSError:
                    pass
            Path(fpath).unlink(missing_ok=True)


def test_draw_cleans_temp_file_when_drawing_fails(client, draw_pipeline, monkeypatch):
    class FailingDrawable:
        def draw(self, path: Path) -> None:
            msg = "mermaid render failed"
            raise RuntimeError(msg)

    class FailingWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            self.pipeline = FailingDrawable()

        def run_api(self, query: str) -> str:
            return query

    created: list[tuple[int, str]] = []
    closed_fds: list[int] = []
    real_mkstemp = tempfile.mkstemp
    real_close = os.close

    def tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.append((fd, path))
        return fd, path

    def tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(tempfile, "mkstemp", tracking_mkstemp)
    monkeypatch.setattr(os, "close", tracking_close)

    wrapper = FailingWrapper()
    wrapper.setup()
    registry.add("failing_drawable_test", wrapper)
    try:
        with pytest.raises(RuntimeError, match="mermaid render failed"):
            draw_pipeline(client, "failing_drawable_test")
        assert len(created) == 1
        fd, fpath = created[0]
        assert not Path(fpath).exists(), "temporary PNG file leaked after draw failure"
        assert fd in closed_fds
    finally:
        registry.remove("failing_drawable_test")
        for fd, fpath in created:
            if fd not in closed_fds:
                try:
                    real_close(fd)
                except OSError:
                    pass
            Path(fpath).unlink(missing_ok=True)


def test_draw_returns_501_for_non_drawable_pipeline(client, draw_pipeline):
    class AgentLikeWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            self.pipeline = object()

        def run_api(self, query: str) -> str:
            return query

    wrapper = AgentLikeWrapper()
    wrapper.setup()
    registry.add("non_drawable_test", wrapper)
    try:
        response = draw_pipeline(client, "non_drawable_test")
        assert response.status_code == 501
    finally:
        registry.remove("non_drawable_test")


def test_draw_returns_501_for_wrapper_with_none_pipeline(client, draw_pipeline):
    class CustomAgentWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            self.pipeline = None

        def run_api(self, query: str) -> str:
            return query

    wrapper = CustomAgentWrapper()
    wrapper.setup()
    registry.add("none_pipeline_test", wrapper)
    try:
        response = draw_pipeline(client, "none_pipeline_test")
        assert response.status_code == 501
    finally:
        registry.remove("none_pipeline_test")


def test_draw_does_not_leak_temp_file_on_invalid_range_header(client, monkeypatch):
    png_bytes = b"\x89PNG\r\n\x1a\nfakedata"
    created: list[str] = []
    real_mkstemp = tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.append(path)
        return fd, path

    class DrawablePipeline:
        def draw(self, path: Path) -> None:
            Path(path).write_bytes(png_bytes)

    class DrawableWrapper(BasePipelineWrapper):
        def setup(self) -> None:
            self.pipeline = DrawablePipeline()

        def run_api(self, query: str) -> str:
            return query

    monkeypatch.setattr(tempfile, "mkstemp", tracking_mkstemp)
    wrapper = DrawableWrapper()
    wrapper.setup()
    registry.add("range_draw_test", wrapper)
    try:
        response = client.get("/draw/range_draw_test", headers={"Range": "bytes=invalid"})
        assert response.status_code == 200
        assert response.content == png_bytes
        assert len(created) == 1
        assert not Path(created[0]).exists(), "temporary PNG file leaked on malformed Range header"
    finally:
        registry.remove("range_draw_test")
        for fpath in created:
            Path(fpath).unlink(missing_ok=True)
