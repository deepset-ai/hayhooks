import sys
import warnings
from typing import Annotated

import typer
from haystack.lazy_imports import LazyImport

mcp = typer.Typer(rich_markup_mode="rich")

with LazyImport("Run 'pip install \"mcp\"' to install MCP.") as mcp_import:
    from mcp.server import Server


@mcp.command()
def run(  # noqa: PLR0913
    host: Annotated[str | None, typer.Option("--host", "-h", help="Host to run the MCP server on")] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", help="Port to run the MCP server on")] = None,
    pipelines_dir: Annotated[
        str | None, typer.Option("--pipelines-dir", "-d", help="Directory containing the pipelines")
    ] = None,
    additional_python_path: Annotated[
        str | None, typer.Option(help="Additional Python path to add to sys.path")
    ] = None,
    json_response: Annotated[
        bool, typer.Option("--json-response", "-j", help="Enable JSON responses instead of SSE streams")
    ] = False,
    debug: Annotated[bool, typer.Option("--debug", help="If true, tracebacks should be returned on errors")] = False,
) -> None:
    """
    Run the standalone MCP server (deprecated: use 'hayhooks run --with-mcp').
    """
    # Lazy imports of settings, logger and uvicorn
    import uvicorn

    from hayhooks.server.logger import intercept_stdlib_logging, log
    from hayhooks.server.pipelines.loader import build_immutable_host
    from hayhooks.server.utils.deploy_utils import deploy_pipelines
    from hayhooks.server.utils.mcp_utils import create_mcp_server, create_starlette_app
    from hayhooks.settings import settings

    deprecation_msg = "'hayhooks mcp run' is deprecated; use 'hayhooks run --with-mcp' instead."
    warnings.warn(deprecation_msg, DeprecationWarning, stacklevel=2)
    log.warning(deprecation_msg)

    mcp_import.check()

    # Fill defaults from settings when command executes
    host = host or settings.mcp_host
    port = port or settings.mcp_port
    pipelines_dir = pipelines_dir or settings.pipelines_dir

    settings.mcp_host = host
    settings.mcp_port = port
    settings.pipelines_dir = pipelines_dir
    if debug:
        settings.show_tracebacks = True

    if additional_python_path:
        settings.additional_python_path = additional_python_path
        sys.path.append(additional_python_path)
        log.trace("Added '{}' to sys.path", additional_python_path)

    if settings.durable_mode:
        # The pipeline set is fixed at startup; any loading or tool validation error stops the server
        app = build_immutable_host(
            pipelines_dir,
            lambda registry: create_starlette_app(
                create_mcp_server(registry=registry), debug=debug, json_response=json_response
            ),
        )
    else:
        # Deploy the pipelines
        deploy_pipelines()

        # Setup the MCP server
        server: Server = create_mcp_server()

        # Setup the Starlette app
        app = create_starlette_app(server, debug=debug, json_response=json_response)

    # Run the MCP server
    # NOTE: reload and workers options are not supported in this context
    intercept_stdlib_logging(
        settings.intercepted_loggers,
        access_log_excluded_path_prefixes=settings.access_log_excluded_path_prefixes,
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_config=None,
        timeout_graceful_shutdown=settings.graceful_shutdown_timeout,
    )
