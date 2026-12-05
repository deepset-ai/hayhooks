import importlib.util
import json
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

from haystack.lazy_imports import LazyImport
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.types import Receive, Scope, Send

from hayhooks.server.exceptions import PipelineModeError
from hayhooks.server.logger import log
from hayhooks.server.pipelines.registry import (
    ImmutablePipelineRegistry,
    PipelineRegistry,
    require_ordinary_pipelines,
    resolve_registry,
)
from hayhooks.server.routers.deploy import PipelineFilesRequest
from hayhooks.server.tracing import (
    SPAN_MCP_CALL_TOOL,
    SPAN_MCP_LIST_TOOLS,
    SPAN_MCP_RUN_PIPELINE_TOOL,
    build_trace_tags,
    configure_tracing,
    instrument_starlette_app,
    trace_operation,
)
from hayhooks.server.utils.base_pipeline_wrapper import BasePipelineWrapper
from hayhooks.server.utils.deploy_utils import (
    _execute_pipeline_run,
    deploy_pipeline_files_async,
    deploy_pipelines,  # noqa: F401  (re-exported; historically lived in this module)
    undeploy_pipeline_async,
)
from hayhooks.settings import settings

PIPELINE_NAME_SCHEMA = {
    "type": "object",
    "properties": {"pipeline_name": {"type": "string", "description": "Name of the pipeline"}},
    "required": ["pipeline_name"],
}


class CoreTools(str, Enum):
    GET_ALL_PIPELINE_STATUSES = "get_all_pipeline_statuses"
    GET_PIPELINE_STATUS = "get_pipeline_status"
    UNDEPLOY_PIPELINE = "undeploy_pipeline"
    DEPLOY_PIPELINE = "deploy_pipeline"


# Lazily import MCP modules so the optional dependency is only required when used
with LazyImport("Run 'pip install \"mcp\"' to install MCP.") as mcp_import:
    from mcp.server import Server
    from mcp.server.sse import SseServerTransport
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.types import TextContent, Tool


async def list_core_tools() -> list["Tool"]:
    """List available Hayhooks core tools"""
    mcp_import.check()
    return _core_tools()


def _core_tools() -> list["Tool"]:
    return [
        Tool(
            name=CoreTools.GET_ALL_PIPELINE_STATUSES,
            description="Get the status of all pipelines and list available pipeline names.",
            inputSchema={
                "type": "object",
            },
        ),
        Tool(
            name=CoreTools.GET_PIPELINE_STATUS,
            description="Get status of a specific pipeline.",
            inputSchema=PIPELINE_NAME_SCHEMA,
        ),
        Tool(
            name=CoreTools.UNDEPLOY_PIPELINE,
            description=(
                "Undeploy a pipeline. Removes a pipeline from the registry, its API routes, and deletes its files."
            ),
            inputSchema=PIPELINE_NAME_SCHEMA,
        ),
        Tool(
            name=CoreTools.DEPLOY_PIPELINE,
            description="Deploy a pipeline from files (pipeline_wrapper.py and other files).",
            inputSchema=PipelineFilesRequest.model_json_schema(),
        ),
    ]


async def list_pipelines_as_tools(pipeline_registry: PipelineRegistry) -> list["Tool"]:
    """List available pipelines as MCP tools"""
    mcp_import.check()
    return _pipeline_tools(pipeline_registry)


def _pipeline_tools(pipeline_registry: PipelineRegistry) -> list["Tool"]:
    tools = []

    for pipeline_name in pipeline_registry.get_names():
        metadata = pipeline_registry.get_metadata(name=pipeline_name) or {}
        log.trace("Metadata for pipeline '{}': {}", pipeline_name, metadata)

        if not metadata.get("request_model"):
            log.debug("Skipping pipeline '{}' as it has no request model", pipeline_name)
            continue

        if metadata.get("skip_mcp"):
            log.debug("Skipping pipeline '{}' as it has skip_mcp set to True", pipeline_name)
            continue

        tools.append(
            Tool(
                name=pipeline_name,
                description=metadata.get("description", ""),
                inputSchema=metadata["request_model"].model_json_schema(),
            )
        )
        log.debug("Added pipeline as MCP tool '{}' with description: '{}'", pipeline_name, metadata["description"])

    log.debug("Pipelines listed as MCP tools: {}", [tool.name for tool in tools])

    return tools


async def run_pipeline_as_tool(
    pipeline_registry: PipelineRegistry, name: str, arguments: dict[str, Any]
) -> list["TextContent"]:
    mcp_import.check()

    with trace_operation(
        SPAN_MCP_RUN_PIPELINE_TOOL,
        tags=build_trace_tags(
            {
                "hayhooks.transport": "mcp",
                "hayhooks.pipeline.name": name,
                "hayhooks.mcp.arguments.count": len(arguments),
            }
        ),
    ):
        log.debug("Calling pipeline as tool '{}' with arguments: {}", name, arguments)
        pipeline_wrapper: BasePipelineWrapper | None = pipeline_registry.get(name)

        if not pipeline_wrapper:
            msg = f"Pipeline '{name}' not found"
            raise ValueError(msg)

        result = await _execute_pipeline_run(pipeline_wrapper, arguments)

        log.trace("Pipeline '{}' returned result: {}", name, result)

        # Format result: if it's a dict (from YAML pipeline), convert to JSON string
        if isinstance(result, dict):
            return [TextContent(text=json.dumps(result), type="text")]
        return [TextContent(text=str(result), type="text")]


async def notify_client(server: "Server") -> None:
    await server.request_context.session.send_tool_list_changed()


async def _handle_deploy_pipeline(
    _pipeline_registry: PipelineRegistry, arguments: dict[str, Any], span: Any, fastapi_app: "FastAPI | None" = None
) -> list["TextContent"]:
    span.set_tag("hayhooks.pipeline.name", arguments.get("name"))
    result = await deploy_pipeline_files_async(
        pipeline_name=arguments["name"],
        files=arguments["files"],
        app=fastapi_app,
        save_files=arguments["save_files"],
        overwrite=arguments["overwrite"],
    )
    return [TextContent(type="text", text=f"Pipeline '{result['name']}' deployed successfully")]


async def _handle_get_all_pipeline_statuses(
    pipeline_registry: PipelineRegistry,
    _arguments: dict[str, Any],
    _span: Any,
    _fastapi_app: "FastAPI | None" = None,
) -> list["TextContent"]:
    pipelines_str = "\n".join(pipeline_registry.get_names())
    return [TextContent(type="text", text=f"Available pipelines:\n{pipelines_str}")]


async def _handle_get_pipeline_status(
    pipeline_registry: PipelineRegistry,
    arguments: dict[str, Any],
    span: Any,
    _fastapi_app: "FastAPI | None" = None,
) -> list["TextContent"]:
    pipeline_name = arguments["pipeline_name"]
    span.set_tag("hayhooks.pipeline.name", pipeline_name)
    is_deployed = pipeline_name in pipeline_registry.get_names()
    return [TextContent(type="text", text=f"Pipeline '{pipeline_name}' is deployed: {is_deployed}")]


async def _handle_undeploy_pipeline(
    _pipeline_registry: PipelineRegistry, arguments: dict[str, Any], span: Any, fastapi_app: "FastAPI | None" = None
) -> list["TextContent"]:
    pipeline_name = arguments["pipeline_name"]
    span.set_tag("hayhooks.pipeline.name", pipeline_name)
    await undeploy_pipeline_async(pipeline_name=pipeline_name, app=fastapi_app)
    return [TextContent(type="text", text=f"Pipeline '{pipeline_name}' undeployed")]


# Core tools that trigger a ``tools/list_changed`` notification after execution.
_MUTATING_CORE_TOOLS: frozenset[str] = frozenset({CoreTools.DEPLOY_PIPELINE.value, CoreTools.UNDEPLOY_PIPELINE.value})

_CoreToolHandler = Callable[[PipelineRegistry, dict[str, Any], Any, "FastAPI | None"], Awaitable[list["TextContent"]]]

_CORE_TOOL_HANDLERS: dict[str, _CoreToolHandler] = {
    CoreTools.DEPLOY_PIPELINE.value: _handle_deploy_pipeline,
    CoreTools.GET_ALL_PIPELINE_STATUSES.value: _handle_get_all_pipeline_statuses,
    CoreTools.GET_PIPELINE_STATUS.value: _handle_get_pipeline_status,
    CoreTools.UNDEPLOY_PIPELINE.value: _handle_undeploy_pipeline,
}


async def _run_pipeline_tool(
    pipeline_registry: PipelineRegistry, name: str, arguments: dict[str, Any], span: Any
) -> list["TextContent"]:
    log.debug("Attempting to run pipeline '{}' as MCP Tool with arguments: {}", name, arguments)
    span.set_tag("hayhooks.pipeline.name", name)

    try:
        return await run_pipeline_as_tool(pipeline_registry, name, arguments)
    except Exception as exc:
        msg = f"Error calling pipeline as MCP Tool '{name}': {exc}"
        log.opt(exception=True).error(msg)
        raise Exception(msg) from exc


async def _reject_runtime_mutation(
    pipeline_registry: PipelineRegistry,
    _arguments: dict[str, Any],
    _span: Any,
    _fastapi_app: "FastAPI | None" = None,
) -> list["TextContent"]:
    if isinstance(pipeline_registry, ImmutablePipelineRegistry):
        msg = "Pipelines cannot be deployed or undeployed in durable mode, where the pipeline set is fixed at startup"
    else:
        msg = "Runtime deployment is disabled (HAYHOOKS_RUNTIME_DEPLOY_ENABLED=false)"
    raise PipelineModeError(msg)


def _fixed_tools(pipeline_registry: ImmutablePipelineRegistry, *, allow_durable: bool = False) -> list["Tool"]:
    """Build the tool list of an immutable registry once: read-only core tools, then its pipelines."""
    if not allow_durable:
        require_ordinary_pipelines(pipeline_registry, "MCP")
    if reserved := sorted({tool.value for tool in CoreTools}.intersection(pipeline_registry.get_names())):
        msg = f"Pipeline names {reserved} conflict with MCP core tools; rename their definitions"
        raise PipelineModeError(msg)
    read_only_tools = [tool for tool in _core_tools() if tool.name not in _MUTATING_CORE_TOOLS]
    return read_only_tools + _pipeline_tools(pipeline_registry)


def create_mcp_server(
    name: str = "hayhooks-mcp-server",
    registry: PipelineRegistry | None = None,
    *,
    fastapi_app: "FastAPI | None" = None,
    allow_durable: bool = False,
) -> "Server":
    """
    Create the MCP server exposing *registry*, the mutable singleton by default outside durable mode.

    An immutable registry is served with a tool list built once and without the deploy/undeploy tools.
    Disabling runtime deployment also removes and rejects deploy/undeploy tools on mutable registries.

    Raises:
        PipelineModeError: If a standalone immutable registry has a durable pipeline or a pipeline named
            after a core tool.
    """
    mcp_import.check()

    pipeline_registry = resolve_registry(registry)
    runtime_deploy_enabled = settings.runtime_deploy_enabled and not isinstance(
        pipeline_registry, ImmutablePipelineRegistry
    )
    handlers = (
        _CORE_TOOL_HANDLERS
        if runtime_deploy_enabled
        else {**_CORE_TOOL_HANDLERS, **dict.fromkeys(_MUTATING_CORE_TOOLS, _reject_runtime_mutation)}
    )
    fixed_tools: list[Tool] | None = None
    if isinstance(pipeline_registry, ImmutablePipelineRegistry):
        fixed_tools = _fixed_tools(pipeline_registry, allow_durable=allow_durable)

    server: Server = Server(name)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        with trace_operation(
            SPAN_MCP_LIST_TOOLS,
            tags=build_trace_tags(
                {
                    "hayhooks.transport": "mcp",
                    "hayhooks.action": "list_tools",
                }
            ),
        ):
            if fixed_tools is not None:
                return fixed_tools
            try:
                core_tools = [
                    tool
                    for tool in await list_core_tools()
                    if runtime_deploy_enabled or tool.name not in _MUTATING_CORE_TOOLS
                ]
                log.debug("Listing {} core tools", len(core_tools))

                pipelines_tools = await list_pipelines_as_tools(pipeline_registry)
                log.debug("Listing {} pipelines as tools", len(pipelines_tools))

                return core_tools + pipelines_tools
            except Exception as e:
                log.error("Error listing tools: {}", e)
                return []

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list["TextContent"]:
        handler = handlers.get(name)
        is_core_tool = handler is not None

        with trace_operation(
            SPAN_MCP_CALL_TOOL,
            tags=build_trace_tags(
                {
                    "hayhooks.transport": "mcp",
                    "hayhooks.tool.name": name,
                    "hayhooks.tool.is_core": is_core_tool,
                    "hayhooks.action": name if is_core_tool else "run_pipeline_tool",
                }
            ),
        ) as span:
            try:
                if handler is not None:
                    return await handler(pipeline_registry, arguments, span, fastapi_app)
                return await _run_pipeline_tool(pipeline_registry, name, arguments, span)
            except Exception as exc:
                msg = f"General unhandled error in call_tool for tool '{name}': {exc}"
                if settings.show_tracebacks:
                    msg += f"\n{traceback.format_exc()}"
                log.opt(exception=True).error(msg)
                raise Exception(msg) from exc
            finally:
                if runtime_deploy_enabled and name in _MUTATING_CORE_TOOLS:
                    log.debug("Sending 'tools/list_changed' notification after deploy/undeploy")
                    await notify_client(server)

    return server


def create_starlette_app(server: "Server", *, debug: bool = False, json_response: bool = False) -> "Starlette":
    """
    Create a Starlette app for the MCP server.
    """
    mcp_import.check()

    # Setup the Streamable HTTP session manager
    session_manager = StreamableHTTPSessionManager(
        app=server,
        event_store=None,
        json_response=json_response,
        stateless=True,
    )

    # Setup the SSE server
    sse = SseServerTransport("/messages/")

    async def handle_streamable_http(scope: Scope, receive: Receive, send: Send) -> None:
        await session_manager.handle_request(scope, receive, send)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None, None]:  # noqa: ARG001
        async with session_manager.run():
            log.info("Hayhooks MCP server started")
            try:
                yield
            finally:
                log.info("Hayhooks MCP server shutting down...")

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await server.run(streams[0], streams[1], server.create_initialization_options())
        return Response()

    async def handle_status(request):  # noqa: ARG001
        return JSONResponse({"status": "ok"})

    app = Starlette(
        debug=debug,
        routes=[
            Route("/sse", endpoint=handle_sse),
            Route("/status", endpoint=handle_status),
            Mount("/messages/", app=sse.handle_post_message),
            Mount("/mcp", app=handle_streamable_http),
        ],
        lifespan=lifespan,
    )

    configure_tracing()
    instrument_starlette_app(app)
    return app


class _ASGIHandler:
    """Wrap an async ASGI callable as a non-function endpoint so Starlette Route passes raw ASGI scopes."""

    def __init__(self, handler: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self._handler = handler

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._handler(scope, receive, send)


def is_mcp_available() -> bool:
    """Whether the optional ``mcp`` package is installed."""
    return importlib.util.find_spec("mcp") is not None


def mount_mcp_app(
    app: "FastAPI",
    pipeline_registry: PipelineRegistry,
    *,
    path: str = "/mcp",
) -> "StreamableHTTPSessionManager | None":
    """
    Mount the MCP server onto *app* at *path* and return its session manager for *app*'s lifespan.

    Streamable HTTP is served directly at both ``{path}`` and ``{path}/``, legacy SSE at
    ``{path}/sse`` and ``{path}/messages/``, and health at ``{path}/status``.
    """
    if not is_mcp_available():
        msg = "MCP is enabled but not installed. Install with: pip install 'hayhooks[mcp]'"
        if isinstance(pipeline_registry, ImmutablePipelineRegistry):
            raise PipelineModeError(msg)
        log.warning(msg)
        return None

    mcp_import.check()
    server = create_mcp_server(registry=pipeline_registry, fastapi_app=app, allow_durable=True)
    session_manager = StreamableHTTPSessionManager(
        app=server,
        event_store=None,
        json_response=False,
        stateless=True,
    )
    sse = SseServerTransport("/messages/")
    streamable_endpoint = _ASGIHandler(session_manager.handle_request)

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await server.run(streams[0], streams[1], server.create_initialization_options())
        return Response()

    async def handle_status(_request):
        return JSONResponse({"status": "ok"})

    sub_app = Starlette(
        routes=[
            Route("/", endpoint=streamable_endpoint),
            Route("/sse", endpoint=handle_sse),
            Route("/status", endpoint=handle_status),
            Mount("/messages/", app=sse.handle_post_message),
        ]
    )
    app.router.routes.append(Route(path, endpoint=streamable_endpoint, include_in_schema=False))
    app.mount(path, sub_app, name="mcp")
    log.info("Mounted MCP server at '{}'", path)
    return session_manager
