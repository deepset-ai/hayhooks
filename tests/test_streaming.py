import asyncio
import contextvars
import os
import time
from collections.abc import AsyncGenerator, Generator
from typing import Any

import pytest
from haystack import Pipeline, component
from haystack.components.agents import Agent
from haystack.components.builders import ChatPromptBuilder, PromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, StreamingChunk
from haystack.dataclasses.streaming_chunk import ToolCallDelta
from haystack.utils import Secret
from haystack.utils.callable_serialization import serialize_callable

from hayhooks.events import PipelineEvent
from hayhooks.server.pipelines.streaming import (
    _process_reasoning,
    _process_tool_call_start,
    async_streaming_generator,
    streaming_generator,
)
from hayhooks.server.utils.haystack_compat import AsyncPipeline

QUESTION = "Is Haystack a framework for developing AI applications? Answer Yes or No"

# skip decorator for tests requiring OpenAI API key
requires_openai_api_key = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="Export an env var called OPENAI_API_KEY containing the OpenAI API key to run this test.",
)


@component
class MockSyncOnlyGenerator:
    """
    Sync-only generator: defines ``run`` but NOT ``run_async``.

    Replaces the Haystack v2 ``OpenAIGenerator`` (removed in v3) in tests that exercise
    the sync-only / hybrid streaming code paths. Requires no API key.
    """

    @component.output_types(replies=list[str])
    def run(self, prompt: str, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            streaming_callback(StreamingChunk(content="Yes", index=0))
            streaming_callback(StreamingChunk(content=", it is.", index=1))
        return {"replies": ["Yes, it is."]}


@component
class MockSlowGenerator:
    """Mock generator that takes a long time to complete (for testing early termination)."""

    @component.output_types(replies=list[str])
    def run(self, prompt: str, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            streaming_callback(StreamingChunk(content="First chunk", index=0))
        time.sleep(5)
        if streaming_callback:
            streaming_callback(StreamingChunk(content="Second chunk", index=1))
        return {"replies": ["Done"]}


@component
class MockFailingGenerator:
    """Mock generator that raises an exception during execution."""

    def __init__(self, fail_after_chunks: int = 0):
        self.fail_after_chunks = fail_after_chunks
        # Set output types in constructor to satisfy Haystack's requirement
        component.set_output_types(self, replies=list[str])

    def run(self, prompt: str, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            for i in range(self.fail_after_chunks):
                streaming_callback(StreamingChunk(content=f"Chunk {i}", index=i))
        msg = "Pipeline execution failed"
        raise RuntimeError(msg)

    async def run_async(self, prompt: str, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            for i in range(self.fail_after_chunks):
                await streaming_callback(StreamingChunk(content=f"Chunk {i}", index=i))
        msg = "Async pipeline execution failed"
        raise RuntimeError(msg)


@pytest.fixture
def pipeline_with_sync_only_generator():
    """
    Pipeline with a sync-only generator (defines run but not run_async).
    Uses a mock component so no API key is required.
    """
    pipe = Pipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockSyncOnlyGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")
    return pipe


@pytest.fixture
def async_pipeline_with_sync_only_generator():
    """
    Pipeline with a sync-only generator (defines run but not run_async).
    Exercises the case where a pipeline run through run_async contains sync-only
    streaming components. Uses a mock component so no API key is required.
    """
    pipe = AsyncPipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockSyncOnlyGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")
    return pipe


@pytest.fixture
def pipeline_with_slow_generator():
    """Pipeline with MockSlowGenerator for testing early termination behavior."""
    pipe = Pipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockSlowGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")
    return pipe


@pytest.fixture
def async_pipeline_with_async_capable_generator():
    """
    Pipeline with OpenAIChatGenerator - supports both sync and async streaming callbacks.
    This is a real integration test fixture requiring OPENAI_API_KEY.
    """
    pipe = AsyncPipeline()
    pipe.add_component("prompt_builder", ChatPromptBuilder(template=[ChatMessage.from_user(QUESTION)]))
    pipe.add_component("llm", OpenAIChatGenerator(api_key=Secret.from_env_var("OPENAI_API_KEY"), model="gpt-4o-mini"))
    pipe.connect("prompt_builder.prompt", "llm.messages")
    return pipe


@pytest.fixture
def create_mock_agent(mocker):  # noqa: C901
    def _factory(  # noqa: C901
        chunks: list[StreamingChunk] | None = None,
        result: dict[str, Any] | None = None,
        raise_exception: Exception | None = None,
    ):
        if chunks is None:
            chunks = [
                StreamingChunk(content="Agent ", index=0),
                StreamingChunk(content="response ", index=1),
                StreamingChunk(content="here.", index=2),
            ]
        if result is None:
            result = {"messages": ["Agent response here."]}

        mock_agent = mocker.Mock(spec=Agent)

        def mock_run(messages=None, streaming_callback=None, **kwargs):
            if raise_exception:
                raise raise_exception
            if streaming_callback:
                for chunk in chunks:
                    streaming_callback(chunk)
            return result

        async def mock_run_async(messages=None, streaming_callback=None, **kwargs):
            if raise_exception:
                raise raise_exception
            if streaming_callback:
                for chunk in chunks:
                    await streaming_callback(chunk)
            return result

        mock_agent.run.side_effect = mock_run
        mock_agent.run_async = mocker.AsyncMock(side_effect=mock_run_async)
        return mock_agent

    return _factory


@pytest.fixture
def blocking_mock_agent(mocker):
    release = asyncio.Event()
    cancelled = asyncio.Event()
    completed = asyncio.Event()
    mock_agent = mocker.Mock(spec=Agent)
    assert isinstance(mock_agent, Agent)

    async def mock_run_async(messages=None, streaming_callback=None, **kwargs):
        await streaming_callback(StreamingChunk(content="First chunk", index=0))
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        completed.set()
        return {"messages": ["Done"]}

    mock_agent.run_async = mocker.AsyncMock(side_effect=mock_run_async)
    return mock_agent, release, cancelled, completed


def test_streaming_generator_with_sync_only_generator(pipeline_with_sync_only_generator):
    generator = streaming_generator(pipeline_with_sync_only_generator, pipeline_run_args={})

    assert isinstance(generator, Generator)
    chunks = list(generator)
    streaming_chunks = [c for c in chunks if isinstance(c, StreamingChunk)]

    assert len(streaming_chunks) > 0
    # Content should contain Yes or No as per the question
    full_content = "".join(c.content for c in streaming_chunks)
    assert "Yes" in full_content or "No" in full_content


async def test_async_streaming_rejects_sync_only_components(async_pipeline_with_sync_only_generator):
    with pytest.raises(ValueError, match="seems to not support async streaming callbacks"):
        async_gen = async_streaming_generator(async_pipeline_with_sync_only_generator, pipeline_run_args={})
        _ = [chunk async for chunk in async_gen]


async def test_async_streaming_hybrid_mode(async_pipeline_with_sync_only_generator):
    async_gen = async_streaming_generator(
        async_pipeline_with_sync_only_generator,
        pipeline_run_args={},
        allow_sync_streaming_callbacks=True,
    )

    assert isinstance(async_gen, AsyncGenerator)
    chunks = [chunk async for chunk in async_gen]
    streaming_chunks = [c for c in chunks if isinstance(c, StreamingChunk)]

    assert len(streaming_chunks) > 0


@requires_openai_api_key
@pytest.mark.integration
async def test_async_streaming_async_pipeline_emits_chunks(async_pipeline_with_async_capable_generator):
    async_gen = async_streaming_generator(async_pipeline_with_async_capable_generator, pipeline_run_args={})

    chunks = [chunk async for chunk in async_gen]
    streaming_chunks = [c for c in chunks if isinstance(c, StreamingChunk)]

    # Real OpenAI response will have multiple chunks
    assert len(streaming_chunks) > 0
    # Content should contain Yes or No as per the question
    full_content = "".join(c.content for c in streaming_chunks)
    assert "Yes" in full_content or "No" in full_content


async def test_async_streaming_does_not_mutate_args(async_pipeline_with_sync_only_generator):
    original_args: dict[str, Any] = {}

    async_gen = async_streaming_generator(
        async_pipeline_with_sync_only_generator,
        pipeline_run_args=original_args,
        allow_sync_streaming_callbacks=True,
    )
    _ = [chunk async for chunk in async_gen]

    assert original_args == {}


def test_streaming_generator_early_termination(pipeline_with_slow_generator):
    start_time = time.time()
    generator = streaming_generator(pipeline_with_slow_generator, pipeline_run_args={})

    for _chunk in generator:
        break  # Stop after first chunk

    generator.close()
    elapsed = time.time() - start_time

    assert elapsed < 2.0, f"Early termination took {elapsed:.2f}s, should be < 2s"


def test_streaming_generator_pipeline_exception():
    from haystack.core.errors import PipelineRuntimeError

    pipe = Pipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockFailingGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")

    generator = streaming_generator(pipe, pipeline_run_args={})

    with pytest.raises(PipelineRuntimeError, match="Pipeline execution failed"):
        list(generator)


async def test_async_streaming_generator_pipeline_exception():
    from haystack.core.errors import PipelineRuntimeError

    pipe = AsyncPipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockFailingGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")

    async_gen = async_streaming_generator(pipe, pipeline_run_args={})

    with pytest.raises(PipelineRuntimeError, match="Async pipeline execution failed"):
        _ = [chunk async for chunk in async_gen]


async def test_async_streaming_exception_after_chunks():
    from haystack.core.errors import PipelineRuntimeError

    pipe = AsyncPipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockFailingGenerator(fail_after_chunks=2))
    pipe.connect("prompt_builder.prompt", "llm.prompt")

    async_gen = async_streaming_generator(pipe, pipeline_run_args={})
    received_chunks = []

    with pytest.raises(PipelineRuntimeError, match="Async pipeline execution failed"):
        async for chunk in async_gen:
            if isinstance(chunk, StreamingChunk):
                received_chunks.append(chunk)  # noqa: PERF401

    # Should have received some chunks before the exception
    assert len(received_chunks) == 2


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_streaming(create_mock_agent, use_async):
    mock_agent = create_mock_agent()

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = list(gen)

    streaming_chunks = [c for c in chunks if isinstance(c, StreamingChunk)]
    assert len(streaming_chunks) == 3
    assert streaming_chunks[0].content == "Agent "


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_streaming_callback_is_serializable(create_mock_agent, use_async):
    mock_agent = create_mock_agent()

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        _ = [chunk async for chunk in gen]
        callback = mock_agent.run_async.call_args.kwargs["streaming_callback"]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        list(gen)
        callback = mock_agent.run.call_args.kwargs["streaming_callback"]

    assert "<locals>" not in callback.__qualname__
    assert serialize_callable(callback)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_streaming_empty(create_mock_agent, use_async):
    mock_agent = create_mock_agent(chunks=[])

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = list(gen)

    assert chunks == []


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_on_pipeline_end(create_mock_agent, use_async):
    mock_agent = create_mock_agent()
    captured_result = {}

    def on_pipeline_end(result: dict[str, Any]) -> str:
        captured_result.update(result)
        return "Final output"

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []}, on_pipeline_end=on_pipeline_end)
        chunks = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []}, on_pipeline_end=on_pipeline_end)
        chunks = list(gen)

    assert len(chunks) == 4
    assert chunks[-1].content == "Final output"
    assert captured_result == {"messages": ["Agent response here."]}


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_does_not_mutate_args(create_mock_agent, use_async):
    mock_agent = create_mock_agent()
    original_args = {"messages": [{"role": "user", "content": "Hello"}]}
    expected = {"messages": [{"role": "user", "content": "Hello"}]}

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args=original_args)
        _ = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args=original_args)
        list(gen)

    assert original_args == expected


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_agent_exception(create_mock_agent, use_async):
    mock_agent = create_mock_agent(raise_exception=RuntimeError("Agent failed"))

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        with pytest.raises(RuntimeError, match="Agent failed"):
            _ = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        with pytest.raises(RuntimeError, match="Agent failed"):
            list(gen)


@requires_openai_api_key
@pytest.mark.integration
async def test_async_streaming_cancellation(async_pipeline_with_async_capable_generator):
    async def consume_with_cancel():
        gen = async_streaming_generator(async_pipeline_with_async_capable_generator, pipeline_run_args={})
        chunks_received = []
        async for chunk in gen:
            chunks_received.append(chunk)
            if len(chunks_received) >= 1:
                # Cancel after receiving first chunk
                break
        return chunks_received

    chunks = await consume_with_cancel()
    assert len(chunks) >= 1


@pytest.mark.parametrize("shield_pipeline_task", [False, True], ids=["cancel", "shield"])
async def test_async_streaming_generator_close_pipeline_task(blocking_mock_agent, shield_pipeline_task):
    mock_agent, release, cancelled, completed = blocking_mock_agent
    gen = async_streaming_generator(
        mock_agent,
        pipeline_run_args={"messages": []},
        shield_pipeline_task=shield_pipeline_task,
    )

    assert (await anext(gen)).content == "First chunk"
    await gen.aclose()

    if shield_pipeline_task:
        assert not cancelled.is_set()
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=1.0)
    else:
        assert cancelled.is_set()
        assert not completed.is_set()

    mock_agent.run_async.assert_awaited_once()


@pytest.mark.parametrize("shield_pipeline_task", [False, True], ids=["cancel", "shield"])
async def test_async_streaming_consumer_cancellation_pipeline_task(blocking_mock_agent, shield_pipeline_task):
    mock_agent, release, cancelled, completed = blocking_mock_agent
    gen = async_streaming_generator(
        mock_agent,
        pipeline_run_args={"messages": []},
        shield_pipeline_task=shield_pipeline_task,
    )
    first_chunk_received = asyncio.Event()

    async def consume():
        assert (await anext(gen)).content == "First chunk"
        first_chunk_received.set()
        await anext(gen)

    consumer_task = asyncio.create_task(consume())
    await first_chunk_received.wait()
    consumer_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await consumer_task

    if shield_pipeline_task:
        assert not cancelled.is_set()
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=1.0)
    else:
        assert cancelled.is_set()
        assert not completed.is_set()

    mock_agent.run_async.assert_awaited_once()


# ContextVar used to verify context propagation into the streaming thread
_test_context_var: contextvars.ContextVar[str] = contextvars.ContextVar("_test_context_var")


@component
class MockContextAwareGenerator:
    """Mock generator that reads a ContextVar during execution to verify propagation."""

    @component.output_types(replies=list[str])
    def run(self, prompt: str, streaming_callback: Any | None = None) -> dict[str, Any]:
        value = _test_context_var.get("NOT_SET")
        if streaming_callback:
            streaming_callback(StreamingChunk(content=value, index=0))
        return {"replies": [value]}


def test_streaming_generator_propagates_context_vars():
    pipe = Pipeline()
    pipe.add_component("prompt_builder", PromptBuilder(template=QUESTION))
    pipe.add_component("llm", MockContextAwareGenerator())
    pipe.connect("prompt_builder.prompt", "llm.prompt")

    _test_context_var.set("propagated_value")

    gen = streaming_generator(pipe, pipeline_run_args={})
    chunks = [c for c in gen if isinstance(c, StreamingChunk)]

    assert len(chunks) > 0
    assert chunks[0].content == "propagated_value"


def _make_tool_call_chunk(
    tool_name: str | None = "get_weather",
    arguments: str | None = '{"location": "Berlin"}',
    call_id: str | None = "call_1",
) -> StreamingChunk:
    return StreamingChunk(
        content="",
        index=0,
        tool_calls=[ToolCallDelta(index=0, tool_name=tool_name, arguments=arguments, id=call_id)],
    )


class TestProcessToolCallStart:
    def test_parses_json_arguments_to_dict(self):
        captured: list[tuple] = []

        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            captured.append((name, args, call_id))

        chunk = _make_tool_call_chunk(arguments='{"location": "Berlin"}')
        list(_process_tool_call_start(chunk, callback))

        assert len(captured) == 1
        assert captured[0] == ("get_weather", {"location": "Berlin"}, "call_1")

    def test_none_arguments_become_empty_dict(self):
        captured: list[tuple] = []

        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            captured.append((name, args, call_id))

        chunk = _make_tool_call_chunk(arguments=None)
        list(_process_tool_call_start(chunk, callback))

        assert len(captured) == 1
        assert captured[0] == ("get_weather", {}, "call_1")

    def test_empty_string_arguments_become_empty_dict(self):
        captured: list[tuple] = []

        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            captured.append((name, args, call_id))

        chunk = _make_tool_call_chunk(arguments="")
        list(_process_tool_call_start(chunk, callback))

        assert len(captured) == 1
        assert captured[0] == ("get_weather", {}, "call_1")

    def test_invalid_json_arguments_become_empty_dict(self):
        captured: list[tuple] = []

        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            captured.append((name, args, call_id))

        chunk = _make_tool_call_chunk(arguments='{"location": ')
        list(_process_tool_call_start(chunk, callback))

        assert len(captured) == 1
        assert captured[0] == ("get_weather", {}, "call_1")

    def test_skips_tool_calls_without_tool_name(self):
        captured: list[tuple] = []

        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            captured.append((name, args, call_id))

        chunk = _make_tool_call_chunk(tool_name=None)
        list(_process_tool_call_start(chunk, callback))

        assert len(captured) == 0

    def test_callback_returning_events(self):
        def callback(name: str, args: dict[str, Any], call_id: str | None) -> list[PipelineEvent]:
            return [
                PipelineEvent(type="status", data={"description": f"Calling {name}"}),
            ]

        chunk = _make_tool_call_chunk()
        results = list(_process_tool_call_start(chunk, callback))

        assert len(results) == 1
        assert results[0].type == "status"

    def test_callback_error_is_swallowed(self):
        def callback(name: str, args: dict[str, Any], call_id: str | None) -> None:
            msg = "callback boom"
            raise ValueError(msg)

        chunk = _make_tool_call_chunk()
        results = list(_process_tool_call_start(chunk, callback))
        assert results == []

    def test_no_callback_yields_nothing(self):
        chunk = _make_tool_call_chunk()
        results = list(_process_tool_call_start(chunk, None))
        assert results == []


def _make_reasoning_chunk(reasoning_text: str = "Let me think...", extra: dict | None = None) -> StreamingChunk:
    from haystack.dataclasses.chat_message import ReasoningContent

    return StreamingChunk(
        content="",
        index=0,
        reasoning=ReasoningContent(reasoning_text=reasoning_text, extra=extra or {}),
    )


class TestProcessReasoning:
    @pytest.mark.parametrize(
        ("reasoning_text", "extra", "expected"),
        [
            ("Step 1: analyze", {"key": "value"}, ("Step 1: analyze", {"key": "value"})),
            ("Thinking...", None, ("Thinking...", {})),
            ("", None, ("", {})),
        ],
        ids=[
            "extracts_reasoning_text_and_extra",
            "empty_extra_is_passed",
            "empty_reasoning_text_is_preserved",
        ],
    )
    def test_reasoning_text_and_extra_variants(
        self, reasoning_text: str, extra: dict[str, Any] | None, expected: tuple[str, dict[str, Any]]
    ):
        captured: list[tuple] = []

        def callback(text: str, extra: dict[str, Any] | None) -> None:
            captured.append((text, extra))

        chunk = _make_reasoning_chunk(reasoning_text, extra=extra)
        list(_process_reasoning(chunk, callback))

        assert len(captured) == 1
        assert captured[0] == expected

    def test_callback_returning_events(self):
        def callback(text: str, extra: dict[str, Any] | None) -> list[PipelineEvent]:
            return [PipelineEvent(type="status", data={"description": f"Reasoning: {text}"})]

        chunk = _make_reasoning_chunk("analyzing")
        results = list(_process_reasoning(chunk, callback))

        assert len(results) == 1
        assert results[0].type == "status"

    def test_callback_error_is_swallowed(self):
        def callback(text: str, extra: dict[str, Any] | None) -> None:
            msg = "callback boom"
            raise ValueError(msg)

        chunk = _make_reasoning_chunk()
        results = list(_process_reasoning(chunk, callback))
        assert results == []

    def test_no_callback_yields_nothing(self):
        chunk = _make_reasoning_chunk()
        results = list(_process_reasoning(chunk, None))
        assert results == []

    def test_non_reasoning_chunk_yields_nothing(self):
        captured: list[tuple] = []

        def callback(text: str, extra: dict[str, Any] | None) -> None:
            captured.append((text, extra))

        chunk = StreamingChunk(content="Hello", index=0)
        list(_process_reasoning(chunk, callback))
        assert captured == []


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_reasoning_chunks_pass_through(create_mock_agent, use_async):
    from haystack.dataclasses.chat_message import ReasoningContent

    reasoning_chunk = StreamingChunk(
        content="",
        index=0,
        reasoning=ReasoningContent(reasoning_text="thinking hard"),
    )
    text_chunk = StreamingChunk(content="result", index=0)
    mock_agent = create_mock_agent(chunks=[reasoning_chunk, text_chunk])

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []})
        chunks = list(gen)

    streaming_chunks = [c for c in chunks if isinstance(c, StreamingChunk)]
    assert len(streaming_chunks) == 2
    assert streaming_chunks[0].reasoning is not None
    assert streaming_chunks[0].reasoning.reasoning_text == "thinking hard"
    assert streaming_chunks[1].content == "result"


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_on_reasoning_callback_invoked(create_mock_agent, use_async):
    from haystack.dataclasses.chat_message import ReasoningContent

    reasoning_chunk = StreamingChunk(
        content="",
        index=0,
        reasoning=ReasoningContent(reasoning_text="deep thought", extra={"model": "o3"}),
    )
    text_chunk = StreamingChunk(content="42", index=0)
    mock_agent = create_mock_agent(chunks=[reasoning_chunk, text_chunk])

    captured: list[tuple] = []

    def on_reasoning(text: str, extra: dict[str, Any] | None) -> PipelineEvent:
        captured.append((text, extra))
        return PipelineEvent(type="status", data={"description": f"Reasoning: {text}"})

    if use_async:
        gen = async_streaming_generator(mock_agent, pipeline_run_args={"messages": []}, on_reasoning=on_reasoning)
        chunks = [chunk async for chunk in gen]
    else:
        gen = streaming_generator(mock_agent, pipeline_run_args={"messages": []}, on_reasoning=on_reasoning)
        chunks = list(gen)

    assert len(captured) == 1
    assert captured[0] == ("deep thought", {"model": "o3"})

    events = [c for c in chunks if isinstance(c, PipelineEvent)]
    assert len(events) == 1
    assert events[0].type == "status"


@component
class _AsyncCallbackTestComponent:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        component.set_output_types(self, result=str)

    def run(self, streaming_callback: Any | None = None) -> dict[str, str]:
        msg = "expected run_async"
        raise AssertionError(msg)

    async def run_async(self, streaming_callback: Any | None = None) -> dict[str, str]:
        return await self._handler(streaming_callback)


async def test_async_streaming_chunk_from_a_tool_thread_arrives_while_the_tool_blocks():
    # ToolInvoker.run_async with streaming passthrough runs tools in a thread pool under a copied context.
    def tool(streaming_callback: Any) -> None:
        time.sleep(0.2)
        asyncio.run(streaming_callback(StreamingChunk(content="from_tool", index=0)))
        time.sleep(1.0)

    async def handler(streaming_callback: Any) -> dict[str, str]:
        context = contextvars.copy_context()
        await asyncio.get_running_loop().run_in_executor(None, context.run, tool, streaming_callback)
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))
    gen = async_streaming_generator(pipe)

    started = time.monotonic()
    # A short wait_for timeout would itself wake the loop, so time the delivery instead.
    first = await asyncio.wait_for(anext(gen), timeout=5)
    assert time.monotonic() - started < 0.6
    assert isinstance(first, StreamingChunk)
    assert first.content == "from_tool"
    assert [item async for item in gen] == []


async def test_async_streaming_external_queue_drains_trailing_events():
    external_queue: asyncio.Queue[Any] = asyncio.Queue()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        await streaming_callback(StreamingChunk(content="last", index=0))
        await asyncio.sleep(0)
        await external_queue.put({"type": "trailing"})
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    items = [item async for item in async_streaming_generator(pipe, external_event_queue=external_queue)]

    assert any(isinstance(i, StreamingChunk) and i.content == "last" for i in items)
    assert {"type": "trailing"} in items


async def test_async_streaming_external_queue_zero_chunks():
    external_queue: asyncio.Queue[Any] = asyncio.Queue()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        await external_queue.put({"type": "only_external"})
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    items = [item async for item in async_streaming_generator(pipe, external_event_queue=external_queue)]

    assert items == [{"type": "only_external"}]


async def test_async_streaming_external_queue_yields_during_idle_wait():
    external_queue: asyncio.Queue[Any] = asyncio.Queue()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        entered.set()
        await release.wait()
        await streaming_callback(StreamingChunk(content="after_wait", index=0))
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    gen = async_streaming_generator(pipe, external_event_queue=external_queue)
    first_item_task = asyncio.create_task(anext(gen))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    await asyncio.sleep(0)

    await external_queue.put({"type": "status", "step": 1})
    await external_queue.put({"type": "status", "step": 2})

    assert await asyncio.wait_for(first_item_task, timeout=1.0) == {"type": "status", "step": 1}
    assert await asyncio.wait_for(anext(gen), timeout=1.0) == {"type": "status", "step": 2}

    release.set()
    remaining = [item async for item in gen]
    assert len(remaining) == 1
    assert isinstance(remaining[0], StreamingChunk)
    assert remaining[0].content == "after_wait"


@component
class _AnnouncesFromWorkerThreadThenBlocks:
    def __init__(self, queue: asyncio.Queue[Any]) -> None:
        self._queue = queue

    @component.output_types(result=str)
    def run(self, streaming_callback: Any | None = None) -> dict[str, str]:
        time.sleep(0.2)
        self._queue.put_nowait({"type": "approval_request"})
        time.sleep(1.0)
        return {"result": "ok"}


async def test_async_streaming_external_event_from_a_worker_thread_arrives_while_the_pipeline_blocks():
    external_queue: asyncio.Queue[Any] = asyncio.Queue()
    pipe = AsyncPipeline()
    pipe.add_component("strategy", _AnnouncesFromWorkerThreadThenBlocks(external_queue))
    gen = async_streaming_generator(pipe, external_event_queue=external_queue, allow_sync_streaming_callbacks=True)

    started = time.monotonic()
    assert await asyncio.wait_for(anext(gen), timeout=5) == {"type": "approval_request"}
    assert time.monotonic() - started < 0.6
    assert [item async for item in gen] == []


@pytest.mark.parametrize("shield_pipeline_task", [False, True], ids=["cancel", "shield"])
async def test_async_streaming_external_queue_early_close_stops_draining(blocking_mock_agent, shield_pipeline_task):
    mock_agent, release, cancelled, completed = blocking_mock_agent
    external_queue: asyncio.Queue[Any] = asyncio.Queue()

    gen = async_streaming_generator(
        mock_agent,
        pipeline_run_args={"messages": []},
        external_event_queue=external_queue,
        shield_pipeline_task=shield_pipeline_task,
    )

    first = await anext(gen)
    assert isinstance(first, StreamingChunk)
    assert first.content == "First chunk"

    await gen.aclose()
    await external_queue.put("after_close")
    await asyncio.sleep(0)
    assert external_queue.qsize() == 1

    if shield_pipeline_task:
        assert not cancelled.is_set()
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=1.0)
    else:
        assert cancelled.is_set()
        assert not completed.is_set()


async def test_async_streaming_external_queue_drains_before_raising_exception():
    from haystack.core.errors import PipelineRuntimeError

    external_queue: asyncio.Queue[Any] = asyncio.Queue()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        await streaming_callback(StreamingChunk(content="before_error", index=0))
        await external_queue.put({"type": "before_error_event"})
        msg = "boom"
        raise RuntimeError(msg)

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    received: list[Any] = []
    with pytest.raises(PipelineRuntimeError, match="boom"):
        async for item in async_streaming_generator(pipe, external_event_queue=external_queue):
            received.append(item)  # noqa: PERF401

    assert any(isinstance(i, StreamingChunk) and i.content == "before_error" for i in received)
    assert {"type": "before_error_event"} in received


@component
class _BurstSyncOnlyGenerator:
    @component.output_types(replies=list[str])
    def run(self, stream_id: int, count: int, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            for idx in range(count):
                streaming_callback(StreamingChunk(content=f"{stream_id}:{idx}", index=idx))
        return {"replies": [f"done-{stream_id}"]}


async def test_async_streaming_hybrid_mode_preserves_all_chunks_under_concurrency():
    chunk_count = 20

    async def run_one(stream_id: int) -> list[str]:
        pipe = AsyncPipeline()
        pipe.add_component("llm", _BurstSyncOnlyGenerator())
        gen = async_streaming_generator(
            pipe,
            pipeline_run_args={"llm": {"stream_id": stream_id, "count": chunk_count}},
            allow_sync_streaming_callbacks=True,
        )
        return [item.content async for item in gen if isinstance(item, StreamingChunk)]

    results = await asyncio.gather(*(run_one(i) for i in range(20)))
    for stream_id, contents in enumerate(results):
        assert contents == [f"{stream_id}:{idx}" for idx in range(chunk_count)]


async def test_async_streaming_concurrent_external_queues_isolated():
    async def run_one(stream_id: int) -> tuple[list[str], list[dict[str, Any]]]:
        external_queue: asyncio.Queue[Any] = asyncio.Queue()

        async def handler(streaming_callback: Any) -> dict[str, str]:
            for idx in range(10):
                if idx % 2 == 0:
                    await external_queue.put({"stream": stream_id, "ev": idx // 2})
                await streaming_callback(StreamingChunk(content=f"s{stream_id}:c{idx}", index=idx))
                await asyncio.sleep(0)
            return {"result": "ok"}

        pipe = AsyncPipeline()
        pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

        chunks: list[str] = []
        events: list[dict[str, Any]] = []
        async for item in async_streaming_generator(pipe, external_event_queue=external_queue):
            if isinstance(item, StreamingChunk):
                chunks.append(item.content)
            else:
                events.append(item)
        return chunks, events

    results = await asyncio.gather(*(run_one(i) for i in range(20)))
    for stream_id, (chunks, events) in enumerate(results):
        assert chunks == [f"s{stream_id}:c{idx}" for idx in range(10)]
        assert events == [{"stream": stream_id, "ev": idx} for idx in range(5)]


@pytest.mark.parametrize("shield_pipeline_task", [False, True], ids=["cancel", "shield"])
async def test_async_streaming_external_queue_consumer_cancellation(blocking_mock_agent, shield_pipeline_task):
    mock_agent, release, cancelled, completed = blocking_mock_agent
    external_queue: asyncio.Queue[Any] = asyncio.Queue()
    gen = async_streaming_generator(
        mock_agent,
        pipeline_run_args={"messages": []},
        external_event_queue=external_queue,
        shield_pipeline_task=shield_pipeline_task,
    )
    first_chunk_received = asyncio.Event()

    async def consume():
        assert (await anext(gen)).content == "First chunk"
        first_chunk_received.set()
        await anext(gen)

    consumer_task = asyncio.create_task(consume())
    await asyncio.wait_for(first_chunk_received.wait(), timeout=1.0)
    consumer_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await consumer_task

    await external_queue.put("after_cancel")
    await asyncio.sleep(0)
    assert external_queue.qsize() == 1

    if shield_pipeline_task:
        assert not cancelled.is_set()
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=1.0)
    else:
        assert cancelled.is_set()
        assert not completed.is_set()


async def test_async_streaming_external_queue_preserves_backpressure():
    bounded_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    release = asyncio.Event()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        await streaming_callback(StreamingChunk(content="first", index=0))
        await release.wait()
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    gen = async_streaming_generator(pipe, external_event_queue=bounded_queue)
    first = await anext(gen)
    assert isinstance(first, StreamingChunk)
    assert first.content == "first"

    # Consumer is paused at yield; bounded_queue should not be eagerly drained beyond one slot.
    await bounded_queue.put({"step": 1})
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # The paused stream takes nothing more, so two more items without consuming must hit QueueFull.
    with pytest.raises(asyncio.QueueFull):
        bounded_queue.put_nowait({"step": 2})
        bounded_queue.put_nowait({"step": 3})

    release.set()
    rest = [item async for item in gen]
    assert {"step": 1} in rest


@pytest.mark.skipif(not hasattr(asyncio, "QueueShutDown"), reason="asyncio.QueueShutDown requires Python 3.13+")
async def test_async_streaming_external_queue_shutdown_handled_cleanly():
    external_queue: asyncio.Queue[Any] = asyncio.Queue()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(streaming_callback: Any) -> dict[str, str]:
        entered.set()
        await release.wait()
        await streaming_callback(StreamingChunk(content="done", index=0))
        return {"result": "ok"}

    pipe = AsyncPipeline()
    pipe.add_component("llm", _AsyncCallbackTestComponent(handler))

    gen = async_streaming_generator(pipe, external_event_queue=external_queue)
    next_task = asyncio.create_task(anext(gen))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    await asyncio.sleep(0)

    external_queue.shutdown()  # type: ignore[attr-defined]
    await asyncio.sleep(0)
    release.set()

    first = await asyncio.wait_for(next_task, timeout=1.0)
    assert isinstance(first, StreamingChunk)
    assert first.content == "done"
    assert [item async for item in gen] == []


@component
class _SyncFailingAfterChunksGenerator:
    @component.output_types(replies=list[str])
    def run(self, streaming_callback: Any | None = None) -> dict[str, Any]:
        if streaming_callback:
            streaming_callback(StreamingChunk(content="sync-0", index=0))
            streaming_callback(StreamingChunk(content="sync-1", index=1))
        msg = "sync boom"
        raise RuntimeError(msg)


async def test_async_streaming_hybrid_mode_drains_chunks_before_exception():
    from haystack.core.errors import PipelineRuntimeError

    pipe = AsyncPipeline()
    pipe.add_component("llm", _SyncFailingAfterChunksGenerator())

    received: list[str] = []
    with pytest.raises(PipelineRuntimeError, match="sync boom"):
        async for item in async_streaming_generator(pipe, allow_sync_streaming_callbacks=True):
            if isinstance(item, StreamingChunk):
                received.append(item.content)  # noqa: PERF401

    assert received == ["sync-0", "sync-1"]
