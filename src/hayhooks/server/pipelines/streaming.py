import asyncio
import contextlib
import contextvars
import inspect
import json
import threading
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from enum import Enum, auto
from queue import Empty, Queue
from typing import Any, Literal, cast

from haystack import Pipeline
from haystack.components.agents import Agent
from haystack.core.component import Component
from haystack.dataclasses import StreamingChunk

from hayhooks.events import PipelineEvent
from hayhooks.server.logger import log
from hayhooks.server.utils.haystack_compat import AsyncPipeline
from hayhooks.settings import settings

# Timeout for thread cleanup when generator is terminated early (e.g., consumer breaks out of loop)
# The thread continues running after this timeout - this just controls how long we block
_THREAD_JOIN_TIMEOUT_SECONDS = 1.0

# Timeout for sync queue polling so external_event_queue is checked while waiting on a thread queue
_QUEUE_POLL_TIMEOUT_SECONDS = 0.01


class _StreamSentinel(Enum):
    DONE = auto()
    EXTERNAL_WAKE = auto()


_ExternalEvent = StreamingChunk | PipelineEvent | str | dict[str, Any]

_queue_shutdown_error = getattr(asyncio, "QueueShutDown", None)
_QUEUE_SHUTDOWN_ERRORS: tuple[type[BaseException], ...] = (
    (_queue_shutdown_error,) if isinstance(_queue_shutdown_error, type) else ()
)

_SYNC_STREAMING_QUEUE: contextvars.ContextVar[Queue[StreamingChunk | Exception | None]] = contextvars.ContextVar(
    "_hayhooks_sync_streaming_queue"
)
_ASYNC_STREAMING_QUEUE: contextvars.ContextVar[asyncio.Queue[StreamingChunk | _StreamSentinel]] = (
    contextvars.ContextVar("_hayhooks_async_streaming_queue")
)
_ASYNC_STREAMING_LOOP: contextvars.ContextVar[asyncio.AbstractEventLoop] = contextvars.ContextVar(
    "_hayhooks_async_streaming_loop"
)
_SHIELDED_PIPELINE_TASKS: set[asyncio.Task[Any]] = set()

# Streaming callbacks are module-level so Haystack can serialize snapshot inputs.
# The active queues live in ContextVars and are set around pipeline execution, so
# callbacks should be invoked from the pipeline's execution task/thread.
ToolCallbackReturn = PipelineEvent | str | list[PipelineEvent | str] | None
OnToolCallStart = Callable[[str, dict[str, Any], str | None], ToolCallbackReturn] | None
OnToolCallEnd = Callable[[str, dict[str, Any], str, bool], ToolCallbackReturn] | None
OnReasoning = Callable[[str, dict[str, Any] | None], ToolCallbackReturn] | None
OnPipelineEnd = Callable[[Any], str | None] | None
StreamingCallback = Callable[[StreamingChunk], None] | Callable[[StreamingChunk], Awaitable[None]]


def _streaming_callback(chunk: StreamingChunk) -> None:
    _SYNC_STREAMING_QUEUE.get().put(chunk)


async def _async_streaming_callback(chunk: StreamingChunk) -> None:
    _ASYNC_STREAMING_QUEUE.get().put_nowait(chunk)


def _sync_to_async_streaming_callback(chunk: StreamingChunk) -> None:
    loop = _ASYNC_STREAMING_LOOP.get()
    queue = _ASYNC_STREAMING_QUEUE.get()
    try:
        loop.call_soon_threadsafe(queue.put_nowait, chunk)
    except RuntimeError as e:
        log.opt(exception=True).error("Error in hybrid streaming callback: {}", e)


def is_streaming_component(component: Component) -> bool:
    """
    Checks whether a component supports streaming via a ``streaming_callback`` parameter.

    Detection strategy:
      1. Inspect the ``run()`` method signature for a ``streaming_callback`` parameter.
      2. Fallback: check Haystack input sockets (``__haystack_input__._sockets_dict``).
         This handles wrapper components (e.g. ``CodeComponent``) that expose inner-component
         sockets without reflecting them in their own ``run()`` signature.

    Args:
        component: The Haystack component to check.

    Returns:
        True if the component accepts a streaming callback, False otherwise.
    """
    if hasattr(component, "run"):
        sig = inspect.signature(component.run)
        if "streaming_callback" in sig.parameters:
            return True

        sockets_dict = getattr(getattr(component, "__haystack_input__", None), "_sockets_dict", None)
        if sockets_dict is not None and "streaming_callback" in sockets_dict:
            return True

    return False


def find_all_streaming_components(pipeline: Pipeline) -> list[tuple[Component, str]]:
    """
    Finds all components in the pipeline that support streaming_callback.

    Returns:
        A list of tuples containing (component, component_name) for all streaming components
    """
    streaming_components = []

    for name, component in pipeline.walk():
        if is_streaming_component(component):
            log.trace("streaming_callback found in '{}'", name)
            streaming_components.append((component, name))

    if not streaming_components:
        msg = "No streaming-capable components found in the pipeline"
        raise ValueError(msg)

    return streaming_components


def parse_streaming_components_setting(setting_value: str) -> list[str] | Literal["all"] | None:
    """
    Parse the HAYHOOKS_STREAMING_COMPONENTS environment variable.

    Args:
        setting_value: The raw setting value from environment variable

    Returns:
        - None if empty string (use default behavior)
        - "all" if the value is "all"
        - list[str] if it's a comma-separated list of component names
    """
    if not setting_value or setting_value.strip() == "":
        return None

    setting_value = setting_value.strip()

    # Check for "all" keyword
    if setting_value.lower() == "all":
        return "all"

    # Parse as comma-separated list
    components = [c.strip() for c in setting_value.split(",") if c.strip()]
    if components:
        return components

    return None


def _setup_streaming_callback_for_pipeline(
    pipeline: Pipeline,
    pipeline_run_args: dict[str, Any],
    streaming_callback: StreamingCallback,
    streaming_components: list[str] | Literal["all"] | None = None,
) -> dict[str, Any]:
    """
    Sets up streaming callbacks for streaming-capable components in the pipeline.

    By default, only the last streaming-capable component will stream. You can customize this
    behavior using the streaming_components parameter or HAYHOOKS_STREAMING_COMPONENTS env var.

    Args:
        pipeline: The pipeline to configure
        pipeline_run_args: Arguments for pipeline execution
        streaming_callback: The callback function to set
        streaming_components: Optional config for which components should stream.
                             Can be:
                             - None: use HAYHOOKS_STREAMING_COMPONENTS or default (last only)
                             - "all": stream all capable components
                             - list[str]: ["llm_1", "llm_2"] to enable specific components

    Returns:
        Updated pipeline run arguments
    """
    all_streaming_components = find_all_streaming_components(pipeline)

    # If streaming_components not provided, check environment variable
    if streaming_components is None:
        streaming_components = parse_streaming_components_setting(settings.streaming_components)

    # Determine which components should stream
    components_to_stream = []

    # Stream all capable components
    if streaming_components == "all":
        components_to_stream = all_streaming_components
        log.trace("Streaming enabled for all components via 'all' keyword '{}'", components_to_stream)

    # Default behavior: stream only the last capable component
    elif streaming_components is None:
        if all_streaming_components:
            components_to_stream = [all_streaming_components[-1]]
            log.trace("Streaming enabled for last component only '{}'", components_to_stream)

    # Use explicit list of component names
    elif isinstance(streaming_components, list):
        enabled_component_names = set(streaming_components)
        for component, component_name in all_streaming_components:
            if component_name in enabled_component_names:
                components_to_stream.append((component, component_name))
        log.trace("Streaming enabled for components '{}'", [name for _, name in components_to_stream])

    for _, component_name in components_to_stream:
        # Ensure component args exist and make a copy to avoid mutating original
        if component_name not in pipeline_run_args:
            pipeline_run_args[component_name] = {}
        else:
            # Create a copy of the existing component args to avoid modifying the original
            pipeline_run_args[component_name] = pipeline_run_args[component_name].copy()

        pipeline_run_args[component_name]["streaming_callback"] = streaming_callback
        log.trace("Streaming callback set for component '{}'", component_name)

    return pipeline_run_args


def _setup_streaming_callback_for_agent(
    pipeline_run_args: dict[str, Any], streaming_callback: StreamingCallback
) -> dict[str, Any]:
    """
    Sets up streaming callback for agent execution.

    Args:
        pipeline_run_args: Arguments for agent execution
        streaming_callback: The callback function to set

    Returns:
        Updated pipeline run arguments
    """
    pipeline_run_args["streaming_callback"] = streaming_callback
    return pipeline_run_args


def _setup_streaming_callback(
    pipeline: Pipeline | Agent,
    pipeline_run_args: dict[str, Any],
    streaming_callback: StreamingCallback,
    streaming_components: list[str] | Literal["all"] | None = None,
) -> dict[str, Any]:
    """
    Configures streaming callback for the given pipeline or agent.

    Args:
        pipeline: The pipeline or agent to configure
        pipeline_run_args: Execution arguments
        streaming_callback: The callback function
        streaming_components: Optional config - list[str], "all", or None (pipelines only)

    Returns:
        Updated pipeline run arguments
    """
    pipeline_run_args = pipeline_run_args.copy()

    if isinstance(pipeline, (Pipeline, AsyncPipeline)):
        return _setup_streaming_callback_for_pipeline(
            pipeline, pipeline_run_args, streaming_callback, streaming_components
        )

    if isinstance(pipeline, Agent):
        return _setup_streaming_callback_for_agent(pipeline_run_args, streaming_callback)

    msg = f"Unsupported pipeline type: {type(pipeline)}"
    raise ValueError(msg)


def _yield_callback_results(result: ToolCallbackReturn) -> Generator[PipelineEvent | str, None, None]:
    """
    Yields callback results, handling both single values and lists.

    Args:
        result: The callback result to yield (can be None, single value, or list)

    Yields:
        PipelineEvent or str: The callback results
    """
    if result:
        if isinstance(result, list):
            yield from result
        else:
            yield result


def _process_tool_call_start(
    chunk: StreamingChunk, on_tool_call_start: OnToolCallStart
) -> Generator[PipelineEvent | str, None, None]:
    """
    Process tool call start events from a streaming chunk.

    ToolCallDelta.arguments is Optional[str] (a JSON fragment or None) because arguments
    arrive incrementally during streaming. We parse it into a dict here so that callbacks
    receive a consistent dict[str, Any], matching the on_tool_call_end contract.

    Args:
        chunk: The streaming chunk that may contain tool calls
        on_tool_call_start: Callback function for tool call start

    Yields:
        PipelineEvent or str: Results from the callback
    """
    if on_tool_call_start and hasattr(chunk, "tool_calls") and chunk.tool_calls:
        for tool_call in chunk.tool_calls:
            if tool_call.tool_name:
                try:
                    arguments: dict[str, Any] = {}
                    if tool_call.arguments:
                        with contextlib.suppress(json.JSONDecodeError, TypeError):
                            arguments = json.loads(tool_call.arguments)
                    result = on_tool_call_start(tool_call.tool_name, arguments, tool_call.id)
                    yield from _yield_callback_results(result)
                except Exception as e:
                    log.opt(exception=True).error("Error in on_tool_call_start callback: {}", e)


def _process_tool_call_end(
    chunk: StreamingChunk, on_tool_call_end: OnToolCallEnd
) -> Generator[PipelineEvent | str, None, None]:
    """
    Process tool call end events from a streaming chunk.

    Args:
        chunk: The streaming chunk that may contain tool call results
        on_tool_call_end: Callback function for tool call end

    Yields:
        PipelineEvent or str: Results from the callback
    """
    if on_tool_call_end and hasattr(chunk, "tool_call_result") and chunk.tool_call_result:
        try:
            tool_result = chunk.tool_call_result.result
            result = on_tool_call_end(
                chunk.tool_call_result.origin.tool_name,
                chunk.tool_call_result.origin.arguments,
                str(tool_result) if not isinstance(tool_result, str) else tool_result,
                bool(chunk.tool_call_result.error),
            )
            yield from _yield_callback_results(result)
        except Exception as e:
            # Don't re-raise - callback errors shouldn't break the streaming flow
            log.opt(exception=True).error("Error in on_tool_call_end callback: {}", e)


def _process_reasoning(chunk: StreamingChunk, on_reasoning: OnReasoning) -> Generator[PipelineEvent | str, None, None]:
    """
    Process reasoning events from a streaming chunk.

    Args:
        chunk: The streaming chunk that may contain reasoning content
        on_reasoning: Callback function for reasoning content

    Yields:
        PipelineEvent or str: Results from the callback
    """
    reasoning = getattr(chunk, "reasoning", None)
    if on_reasoning and reasoning is not None:
        try:
            text = getattr(reasoning, "reasoning_text", None)
            reasoning_text = text if isinstance(text, str) else str(reasoning)
            extra = getattr(reasoning, "extra", None)
            result = on_reasoning(reasoning_text, extra)
            yield from _yield_callback_results(result)
        except Exception as e:
            log.opt(exception=True).error("Error in on_reasoning callback: {}", e)


def _process_pipeline_end(result: dict[str, Any], on_pipeline_end: OnPipelineEnd) -> StreamingChunk | None:
    """
    Process pipeline end callback and return a StreamingChunk if there's content.

    Args:
        result: The pipeline execution result
        on_pipeline_end: Optional callback function for pipeline end

    Returns:
        StreamingChunk with content from callback, or None
    """
    if on_pipeline_end:
        try:
            on_pipeline_end_result = on_pipeline_end(result)
            if on_pipeline_end_result:
                return StreamingChunk(content=on_pipeline_end_result)
        except Exception as e:
            # Don't re-raise - callback errors shouldn't break the streaming flow
            log.opt(exception=True).error("Error in on_pipeline_end callback: {}", e)
    return None


def _execute_pipeline_sync(
    pipeline: Pipeline | Agent,
    pipeline_run_args: dict[str, Any],
    include_outputs_from: set[str] | None = None,
) -> dict[str, Any]:
    """
    Executes pipeline synchronously based on its type.

    Args:
        pipeline: The pipeline or agent to execute
        pipeline_run_args: Execution arguments
        include_outputs_from: Optional set of component names to include outputs from (Pipeline only)
    """
    if isinstance(pipeline, Agent):
        return pipeline.run(**pipeline_run_args)

    kwargs: dict[str, Any] = {"data": pipeline_run_args}
    if include_outputs_from is not None:
        kwargs["include_outputs_from"] = include_outputs_from

    return pipeline.run(**kwargs)


def _execute_pipeline_in_thread(
    pipeline: Pipeline | Agent,
    configured_args: dict[str, Any],
    include_outputs_from: set[str] | None,
    on_pipeline_end: OnPipelineEnd,
    internal_queue: Queue[StreamingChunk | Exception | None],
) -> None:
    """
    Runs the pipeline in a thread and puts results in the queue.

    Args:
        pipeline: The pipeline or agent to execute
        configured_args: Configured execution arguments with streaming callback
        include_outputs_from: Optional set of component names to include outputs from
        on_pipeline_end: Callback for pipeline end
        internal_queue: Queue to put chunks and signals into
    """
    token = _SYNC_STREAMING_QUEUE.set(internal_queue)

    try:
        result = _execute_pipeline_sync(pipeline, configured_args, include_outputs_from)
        final_chunk = _process_pipeline_end(result, on_pipeline_end)
        if final_chunk:
            internal_queue.put(final_chunk)
        internal_queue.put(None)  # Signal completion
    except Exception as e:
        log.opt(exception=True).error("Error in pipeline execution thread for streaming_generator: {}", e)
        internal_queue.put(e)  # Signal error
    finally:
        _SYNC_STREAMING_QUEUE.reset(token)


def _stream_chunks_from_queue_sync(
    internal_queue: Queue[StreamingChunk | Exception | None],
    external_event_queue: Queue[StreamingChunk | PipelineEvent | str | dict[str, Any]] | None = None,
) -> Generator[StreamingChunk | PipelineEvent | str | dict[str, Any], None, None]:
    """
    Streams chunks from the sync queue while the pipeline is running.

    Args:
        internal_queue: Queue containing streaming chunks and signals
        external_event_queue: Optional external queue to merge with internal events

    Yields:
        StreamingChunk: Individual chunks from the pipeline
        PipelineEvent: Events from external queue
        str: String events from external queue
        dict: Custom events from external queue
    """
    pipeline_done = False
    while not pipeline_done:
        # Process items from external queue first (non-blocking)
        if external_event_queue is not None:
            while True:
                try:
                    external_item = external_event_queue.get_nowait()
                    yield external_item
                except Empty:
                    break

        # Process items from internal queue (with small timeout to allow checking external queue)
        try:
            item = internal_queue.get(timeout=_QUEUE_POLL_TIMEOUT_SECONDS)
            if isinstance(item, Exception):
                raise item
            if item is None:
                pipeline_done = True
                continue
            yield item
        except Empty:
            # No item available, continue polling
            # The queue.get timeout already prevents CPU spinning
            pass


def _cleanup_pipeline_sync(thread: threading.Thread) -> None:
    """
    Cleans up the pipeline thread if it's still running.

    Args:
        thread: The thread to clean up
    """
    thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
    if thread.is_alive():
        log.warning("Pipeline thread still running after timeout - generator was likely terminated early")


def streaming_generator(  # noqa: PLR0913
    pipeline: Pipeline | Agent,
    *,
    pipeline_run_args: dict[str, Any] | None = None,
    on_tool_call_start: OnToolCallStart = None,
    on_tool_call_end: OnToolCallEnd = None,
    on_reasoning: OnReasoning = None,
    on_pipeline_end: OnPipelineEnd = None,
    streaming_components: list[str] | Literal["all"] | None = None,
    include_outputs_from: set[str] | None = None,
    external_event_queue: Queue[StreamingChunk | PipelineEvent | str | dict[str, Any]] | None = None,
) -> Generator[StreamingChunk | PipelineEvent | str | dict[str, Any], None, None]:
    """
    Creates a generator that yields streaming chunks from a pipeline or agent execution.

    By default, only the last streaming-capable component in pipelines will stream.
    You can control which components stream using streaming_components or HAYHOOKS_STREAMING_COMPONENTS.

    Args:
        pipeline: The Pipeline or Agent to execute
        pipeline_run_args: Arguments for execution
        on_tool_call_start: Callback for tool call start
        on_tool_call_end: Callback for tool call end
        on_reasoning: Callback for reasoning content chunks (receives reasoning_text and extra dict)
        on_pipeline_end: Callback for pipeline end
        streaming_components: Optional config for which components should stream.
                             Can be:
                             - None: use HAYHOOKS_STREAMING_COMPONENTS or default (last only)
                             - "all": stream all capable components
                             - list[str]: ["llm_1", "llm_2"] to enable specific components
        include_outputs_from: Optional set of component names to include outputs from (Pipeline only)
        external_event_queue: Optional external queue to merge with internal events. Events from this queue
                             will be yielded alongside streaming chunks from the pipeline. Supports
                             StreamingChunk, PipelineEvent, str, or custom dict events.

    Yields:
        StreamingChunk: Individual chunks from the streaming execution
        PipelineEvent: Event for tool call
        str: Tool name or stream content
        dict: Custom events from external queue

    NOTE: This generator works with sync/async pipelines and agents. Pipeline components
          which support streaming must have a _sync_ `streaming_callback`. By default,
          only the last streaming-capable component will stream.
    """
    if pipeline_run_args is None:
        pipeline_run_args = {}

    internal_queue: Queue[StreamingChunk | Exception | None] = Queue()

    configured_args = _setup_streaming_callback(pipeline, pipeline_run_args, _streaming_callback, streaming_components)
    log.trace("Streaming pipeline run args '{}'", configured_args)

    def generator() -> Generator[StreamingChunk | PipelineEvent | str | dict[str, Any], None, None]:
        ctx = contextvars.copy_context()
        thread = threading.Thread(
            target=ctx.run,
            args=(
                _execute_pipeline_in_thread,
                pipeline,
                configured_args,
                include_outputs_from,
                on_pipeline_end,
                internal_queue,
            ),
        )
        thread.start()

        try:
            for chunk in _stream_chunks_from_queue_sync(internal_queue, external_event_queue):
                # External events are yielded directly without processing
                if not isinstance(chunk, StreamingChunk):
                    yield chunk
                    continue

                yield from _process_tool_call_start(chunk, on_tool_call_start)
                yield from _process_tool_call_end(chunk, on_tool_call_end)
                yield from _process_reasoning(chunk, on_reasoning)
                yield chunk
        finally:
            _cleanup_pipeline_sync(thread)

    return generator()


def _create_hybrid_streaming_callback(
    component: Component,
    component_name: str,
    *,
    force_sync_callbacks: bool = False,
) -> Callable:
    """
    Selects a module-level streaming callback based on component capabilities.

    For components without run_async (sync-only), uses a sync callback that bridges to asyncio.
    For components with run_async (async-capable), returns an async callback.
    The callback reads its request-local queue and loop from ContextVars during execution.

    When ``force_sync_callbacks`` is True, always returns a sync callback that bridges to the
    async queue via ``loop.call_soon_threadsafe``, regardless of component capabilities.

    Args:
        component: The component to check for async support
        component_name: Name of the component (for logging)
        force_sync_callbacks: When True, always create a sync callback

    Returns:
        A streaming callback function (sync or async) appropriate for the component
    """
    has_async_support = hasattr(component, "run_async")

    if has_async_support and not force_sync_callbacks:
        log.trace("Using async streaming callback for component '{}'", component_name)
        return _async_streaming_callback
    else:
        log.trace("Using sync streaming callback (hybrid mode) for component '{}'", component_name)
        return _sync_to_async_streaming_callback


def _validate_async_streaming_support(
    pipeline: Pipeline,
    allow_sync_streaming_callbacks: bool = False,
) -> tuple[bool, list[tuple[Component, str]]]:
    """
    Validates that all streaming components in the pipeline support async streaming callbacks.

    Args:
        pipeline: The pipeline to validate
        allow_sync_streaming_callbacks: Controls validation behavior:
            - False (default): Strict mode - all components must support async, raises error otherwise
            - True: Automatically detect and enable hybrid mode only if needed

    Returns:
        A tuple of (use_hybrid_mode, streaming_components):
            - use_hybrid_mode: True if hybrid mode should be used, False otherwise
            - streaming_components: List of (component, component_name) tuples

    Raises:
        ValueError: If any streaming component doesn't support async streaming and
                   allow_sync_streaming_callbacks is False
    """
    # Get all streaming components once to avoid multiple pipeline walks
    streaming_components = find_all_streaming_components(pipeline)

    if allow_sync_streaming_callbacks:
        needs_hybrid = any(not hasattr(component, "run_async") for component, _ in streaming_components)
        return (needs_hybrid, streaming_components)

    for streaming_component, streaming_component_name in streaming_components:
        if not hasattr(streaming_component, "run_async"):
            component_type = type(streaming_component).__name__
            msg = (
                f"Component '{streaming_component_name}' of type '{component_type}' seems to not support async "
                "streaming callbacks. Use the sync 'streaming_generator' function instead, switch to a component "
                "that implements 'run_async', or set allow_sync_streaming_callbacks=True to enable hybrid mode."
            )
            raise ValueError(msg)

    return (False, streaming_components)


def _setup_hybrid_streaming_callbacks_for_pipeline(
    pipeline_run_args: dict[str, Any],
    all_streaming_components: list[tuple[Component, str]],
    streaming_components: list[str] | Literal["all"] | None = None,
    *,
    force_sync_callbacks: bool = False,
) -> dict[str, Any]:
    """
    Sets up hybrid streaming callbacks (sync or async) for pipeline components.

    This function creates appropriate callbacks based on each component's capabilities:
    - For async-capable components: uses async callbacks
    - For sync-only components: wraps sync callbacks for async context

    When ``force_sync_callbacks`` is True, all callbacks are created as sync callbacks
    that bridge to the async queue. This is required when running a sync ``Pipeline``
    in the async streaming generator, because ``Pipeline.run()`` calls components'
    ``run()`` methods which reject coroutine callbacks.

    Args:
        pipeline_run_args: Arguments for pipeline execution
        all_streaming_components: Pre-computed list of all streaming components
        streaming_components: Optional config for which components should stream
        force_sync_callbacks: When True, always create sync callbacks

    Returns:
        Updated pipeline run arguments
    """
    pipeline_run_args = pipeline_run_args.copy()

    if streaming_components is None:
        streaming_components = parse_streaming_components_setting(settings.streaming_components)

    components_to_stream = []

    if streaming_components == "all":
        components_to_stream = all_streaming_components
        log.trace(
            "Hybrid streaming enabled for all components via 'all' keyword '{}'",
            components_to_stream,
        )
    elif streaming_components is None:
        if all_streaming_components:
            components_to_stream = [all_streaming_components[-1]]
            log.trace(
                "Hybrid streaming enabled for last component only '{}'",
                components_to_stream,
            )
    elif isinstance(streaming_components, list):
        enabled_component_names = set(streaming_components)
        for component, component_name in all_streaming_components:
            if component_name in enabled_component_names:
                components_to_stream.append((component, component_name))
        log.trace(
            "Hybrid streaming enabled for components '{}'",
            [name for _, name in components_to_stream],
        )

    for component, component_name in components_to_stream:
        streaming_callback = _create_hybrid_streaming_callback(
            component, component_name, force_sync_callbacks=force_sync_callbacks
        )

        # Copy component args to avoid mutating the original
        if component_name not in pipeline_run_args:
            pipeline_run_args[component_name] = {}
        else:
            pipeline_run_args[component_name] = pipeline_run_args[component_name].copy()

        pipeline_run_args[component_name]["streaming_callback"] = streaming_callback
        log.trace("Hybrid streaming callback set for component '{}'", component_name)

    return pipeline_run_args


async def _execute_pipeline_async(
    pipeline: Pipeline | Agent,
    pipeline_run_args: dict[str, Any],
    queue: asyncio.Queue[StreamingChunk | _StreamSentinel],
    loop: asyncio.AbstractEventLoop,
    include_outputs_from: set[str] | None = None,
) -> asyncio.Task:
    """
    Creates and returns an async task for pipeline execution.

    Args:
        pipeline: The pipeline or agent to execute
        pipeline_run_args: Execution arguments
        queue: Queue made available to module-level streaming callbacks during execution
        loop: Event loop made available to sync-to-async streaming callbacks during execution
        include_outputs_from: Optional set of component names to include outputs from (Pipeline only)

    Returns:
        Async task for pipeline execution
    """
    queue_token = _ASYNC_STREAMING_QUEUE.set(queue)
    loop_token = _ASYNC_STREAMING_LOOP.set(loop)

    try:
        if isinstance(pipeline, Agent):
            return asyncio.create_task(pipeline.run_async(**pipeline_run_args))

        kwargs: dict[str, Any] = {"data": pipeline_run_args}
        if include_outputs_from is not None:
            kwargs["include_outputs_from"] = include_outputs_from

        # Haystack v3 Pipeline and Haystack v2 AsyncPipeline both expose run_async().
        # A Haystack v2 sync Pipeline does not, so run it in a thread instead.
        # cast: the Haystack v2 Pipeline type has no run_async attribute (only AsyncPipeline does).
        if hasattr(pipeline, "run_async"):
            return asyncio.create_task(cast("Any", pipeline).run_async(**kwargs))
        return asyncio.create_task(asyncio.to_thread(pipeline.run, **kwargs))
    finally:
        _ASYNC_STREAMING_LOOP.reset(loop_token)
        _ASYNC_STREAMING_QUEUE.reset(queue_token)


def _check_pipeline_task_exception(pipeline_task: asyncio.Task) -> None:
    """
    Checks if a pipeline task has completed with an exception and raises it.

    Args:
        pipeline_task: The async task to check

    Raises:
        Exception: The exception from the pipeline task if one occurred
    """
    if pipeline_task.done():
        exception = pipeline_task.exception()
        if exception is not None:
            raise exception


def _handle_shielded_pipeline_task_done(pipeline_task: asyncio.Task) -> None:
    """Keep shielded tasks alive until completion and retrieve detached exceptions."""
    _SHIELDED_PIPELINE_TASKS.discard(pipeline_task)
    with contextlib.suppress(asyncio.CancelledError):
        if error := pipeline_task.exception():
            log.opt(exception=error).error("Error in shielded pipeline task")


def _detach_pipeline_task(pipeline_task: asyncio.Task) -> None:
    """Keep an unfinished pipeline task alive after its stream closes."""
    if pipeline_task.done():
        with contextlib.suppress(asyncio.CancelledError):
            pipeline_task.exception()
        return

    _SHIELDED_PIPELINE_TASKS.add(pipeline_task)
    pipeline_task.add_done_callback(_handle_shielded_pipeline_task_done)


async def _forward_external_events(
    external_event_queue: asyncio.Queue[_ExternalEvent],
    pending_external: deque[_ExternalEvent],
    queue: asyncio.Queue[StreamingChunk | _StreamSentinel],
    need_next: asyncio.Event,
) -> None:
    while True:
        await need_next.wait()
        try:
            item = await external_event_queue.get()
        except _QUEUE_SHUTDOWN_ERRORS:
            return
        need_next.clear()
        pending_external.append(item)
        queue.put_nowait(_StreamSentinel.EXTERNAL_WAKE)


def _pop_external_nowait(
    external_event_queue: asyncio.Queue[_ExternalEvent],
    pending_external: deque[_ExternalEvent] | None = None,
) -> Generator[_ExternalEvent, None, None]:
    while True:
        if pending_external:
            yield pending_external.popleft()
            continue
        if external_event_queue.empty():
            return
        try:
            yield external_event_queue.get_nowait()
        except (asyncio.QueueEmpty, *_QUEUE_SHUTDOWN_ERRORS):
            return


async def _cancel_bridge_task(bridge_task: asyncio.Task[None]) -> None:
    bridge_task.cancel()
    try:
        await bridge_task
    except asyncio.CancelledError:
        current_task = asyncio.current_task()
        cancelling = getattr(current_task, "cancelling", None)
        if not bridge_task.cancelled() or (callable(cancelling) and cancelling() > 0):
            raise


async def _stream_single_queue(
    queue: asyncio.Queue[StreamingChunk | _StreamSentinel],
    pipeline_task: asyncio.Task,
) -> AsyncGenerator[StreamingChunk, None]:
    def _signal_done(_task: asyncio.Task) -> None:
        queue.put_nowait(_StreamSentinel.DONE)

    pipeline_task.add_done_callback(_signal_done)
    try:
        while True:
            item = await queue.get()
            if isinstance(item, _StreamSentinel):
                break
            yield item
    finally:
        pipeline_task.remove_done_callback(_signal_done)

    _check_pipeline_task_exception(pipeline_task)


async def _stream_with_external_queue(
    queue: asyncio.Queue[StreamingChunk | _StreamSentinel],
    pipeline_task: asyncio.Task,
    external_event_queue: asyncio.Queue[_ExternalEvent],
) -> AsyncGenerator[_ExternalEvent, None]:
    def _signal_done(_task: asyncio.Task) -> None:
        queue.put_nowait(_StreamSentinel.DONE)

    pipeline_task.add_done_callback(_signal_done)
    pending_external: deque[_ExternalEvent] = deque()
    need_next = asyncio.Event()
    bridge_task: asyncio.Task[None] | None = None
    try:
        for external_item in _pop_external_nowait(external_event_queue):
            yield external_item

        bridge_task = asyncio.create_task(
            _forward_external_events(external_event_queue, pending_external, queue, need_next)
        )

        while True:
            for external_item in _pop_external_nowait(external_event_queue, pending_external):
                yield external_item

            need_next.set()
            item = await queue.get()
            need_next.clear()
            if item is _StreamSentinel.EXTERNAL_WAKE:
                continue
            if item is _StreamSentinel.DONE:
                break
            yield item
    finally:
        pipeline_task.remove_done_callback(_signal_done)
        if bridge_task is not None:
            await _cancel_bridge_task(bridge_task)

    for external_item in _pop_external_nowait(external_event_queue, pending_external):
        yield external_item

    _check_pipeline_task_exception(pipeline_task)


def _stream_chunks_from_queue(
    queue: asyncio.Queue[StreamingChunk | _StreamSentinel],
    pipeline_task: asyncio.Task,
    external_event_queue: asyncio.Queue[_ExternalEvent] | None = None,
) -> AsyncGenerator[_ExternalEvent, None]:
    if external_event_queue is None:
        return _stream_single_queue(queue, pipeline_task)
    return _stream_with_external_queue(queue, pipeline_task, external_event_queue)


async def _cleanup_pipeline_async(pipeline_task: asyncio.Task, *, shield_pipeline_task: bool = False) -> None:
    """
    Cleans up the pipeline task if it's still running.

    Args:
        pipeline_task: The task to clean up
        shield_pipeline_task: Keep the task running after the stream closes instead of cancelling it
    """
    if shield_pipeline_task:
        _detach_pipeline_task(pipeline_task)
        return

    if pipeline_task.done():
        return

    pipeline_task.cancel()
    try:
        await asyncio.wait_for(pipeline_task, timeout=1.0)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    except Exception as e:
        # Don't re-raise - this runs in finally block, so we don't want to mask original errors
        log.opt(exception=True).warning("Error during pipeline task cleanup: {}", e)


def async_streaming_generator(  # noqa: PLR0913, C901
    pipeline: Pipeline | Agent,
    *,
    pipeline_run_args: dict[str, Any] | None = None,
    on_tool_call_start: OnToolCallStart = None,
    on_tool_call_end: OnToolCallEnd = None,
    on_reasoning: OnReasoning = None,
    on_pipeline_end: OnPipelineEnd = None,
    streaming_components: list[str] | Literal["all"] | None = None,
    include_outputs_from: set[str] | None = None,
    allow_sync_streaming_callbacks: bool = False,
    external_event_queue: asyncio.Queue[StreamingChunk | PipelineEvent | str | dict[str, Any]] | None = None,
    shield_pipeline_task: bool = False,
) -> AsyncGenerator[StreamingChunk | PipelineEvent | str | dict[str, Any], None]:
    """
    Creates an async generator that yields streaming chunks from a pipeline or agent execution.

    By default, only the last streaming-capable component in pipelines will stream.
    You can control which components stream using streaming_components or HAYHOOKS_STREAMING_COMPONENTS.

    Args:
        pipeline: The Pipeline or Agent to execute
        pipeline_run_args: Arguments for execution
        on_tool_call_start: Callback for tool call start
        on_tool_call_end: Callback for tool call end
        on_reasoning: Callback for reasoning content chunks (receives reasoning_text and extra dict)
        on_pipeline_end: Callback for pipeline end
        streaming_components: Optional config for which components should stream.
                             Can be:
                             - None: use HAYHOOKS_STREAMING_COMPONENTS or default (last only)
                             - "all": stream all capable components
                             - list[str]: ["llm_1", "llm_2"] to enable specific components
        include_outputs_from: Optional set of component names to include outputs from (Pipeline only)
        allow_sync_streaming_callbacks: Controls hybrid streaming mode:
                                       - False (default): Strict mode - all components must support async callbacks
                                       - True: Automatically detect and enable hybrid mode only if needed
                                       When True, the system automatically detects components with sync-only
                                       streaming callbacks (components without run_async) and enables hybrid mode
                                       to bridge them to work in async pipelines. If all components support async,
                                       no bridging is applied (pure async mode).
        external_event_queue: Optional external asyncio queue to merge with internal events. Events from this
                             queue will be yielded alongside streaming chunks from the pipeline. Supports
                             StreamingChunk, PipelineEvent, str, or custom dict events.
        shield_pipeline_task: Keep the pipeline task running if the stream closes or its consumer is cancelled.
                              Defaults to False, preserving the existing behavior of cancelling the task.

    Yields:
        StreamingChunk: Individual chunks from the streaming execution
        PipelineEvent: Event for tool call
        str: Tool name or stream content
        dict: Custom events from external queue

    NOTE: This generator works with pipelines and agents. For pipelines, the streaming components
          should support an _async_ `streaming_callback`. However, if allow_sync_streaming_callbacks=True,
          components with only sync callbacks (components without run_async) will also work by automatically
          enabling hybrid mode when needed. Agents have built-in async streaming support. By default, only
          the last streaming-capable component will stream.
    """
    if pipeline_run_args is None:
        pipeline_run_args = {}

    use_hybrid_mode = False
    all_streaming_components: list[tuple[Component, str]] = []
    force_sync_callbacks = False

    if isinstance(pipeline, (Pipeline, AsyncPipeline)):
        if hasattr(pipeline, "run_async"):
            # Haystack v3 Pipeline / v2 AsyncPipeline: run_async() accepts async callbacks
            # natively. Hybrid mode is only needed when some components lack run_async
            # (sync-only), where their sync callbacks bridge to the async queue.
            use_hybrid_mode, all_streaming_components = _validate_async_streaming_support(
                pipeline, allow_sync_streaming_callbacks
            )
        else:
            # Haystack v2 sync Pipeline: run() calls components' run() synchronously,
            # which rejects coroutine callbacks. Force hybrid mode with sync callbacks.
            use_hybrid_mode = True
            force_sync_callbacks = True
            all_streaming_components = find_all_streaming_components(pipeline)
    # else: Agent — run_async() natively accepts async callbacks, pure async path below.

    queue: asyncio.Queue[StreamingChunk | _StreamSentinel] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    if use_hybrid_mode:
        configured_args = _setup_hybrid_streaming_callbacks_for_pipeline(
            pipeline_run_args,
            all_streaming_components,
            streaming_components,
            force_sync_callbacks=force_sync_callbacks,
        )
    else:
        configured_args = _setup_streaming_callback(
            pipeline, pipeline_run_args, _async_streaming_callback, streaming_components
        )

    async def generator() -> AsyncGenerator[StreamingChunk | PipelineEvent | str | dict[str, Any], None]:
        pipeline_task = await _execute_pipeline_async(pipeline, configured_args, queue, loop, include_outputs_from)

        try:
            async with contextlib.aclosing(
                _stream_chunks_from_queue(queue, pipeline_task, external_event_queue)
            ) as stream:
                async for chunk in stream:
                    # External events are yielded directly without processing
                    if not isinstance(chunk, StreamingChunk):
                        yield chunk
                        continue

                    for result in _process_tool_call_start(chunk, on_tool_call_start):
                        yield result
                    for result in _process_tool_call_end(chunk, on_tool_call_end):
                        yield result
                    for result in _process_reasoning(chunk, on_reasoning):
                        yield result
                    yield chunk

            await (asyncio.shield(pipeline_task) if shield_pipeline_task else pipeline_task)
            final_chunk = _process_pipeline_end(pipeline_task.result(), on_pipeline_end)
            if final_chunk:
                yield final_chunk

        except Exception as e:
            log.opt(exception=True).error("Unexpected error in async streaming generator: {}", e)
            raise
        finally:
            await _cleanup_pipeline_async(pipeline_task, shield_pipeline_task=shield_pipeline_task)

    return generator()
