import os
import sys
from typing import Annotated

import typer
from fastapi import FastAPI

from hayhooks.cli.a2a import a2a
from hayhooks.cli.chat import chat
from hayhooks.cli.dashboard import dashboard
from hayhooks.cli.mcp import mcp
from hayhooks.cli.pipeline import pipeline
from hayhooks.cli.theme import apply_typer_theme
from hayhooks.cli.utils import get_console, get_server_url, make_request, padded_output, show_success

apply_typer_theme()

hayhooks_cli = typer.Typer(name="hayhooks", rich_markup_mode="rich")
hayhooks_cli.add_typer(pipeline, name="pipeline")
hayhooks_cli.add_typer(mcp, name="mcp")
hayhooks_cli.add_typer(a2a, name="a2a")
hayhooks_cli.command()(dashboard)
hayhooks_cli.command()(chat)


def _set_env(key: str, value: str | None) -> None:
    """Set an environment variable if the value is truthy, so worker child processes inherit it."""
    if value:
        os.environ[key] = value


def get_app() -> FastAPI:
    """
    Factory function to create the FastAPI app.
    """
    # Lazy import to avoid importing FastAPI and related dependencies on CLI startup
    from hayhooks.server.app import create_app

    return create_app()


@hayhooks_cli.command()
def run(  # noqa: C901, PLR0912, PLR0913, PLR0915
    host: Annotated[str | None, typer.Option("--host", "-h", help="Host to run the server on")] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", help="Port to run the server on")] = None,
    pipelines_dir: Annotated[
        str | None, typer.Option("--pipelines-dir", "-d", help="Directory containing the pipelines")
    ] = None,
    root_path: Annotated[str | None, typer.Option(help="Root path of the server")] = None,
    additional_python_path: Annotated[
        str | None, typer.Option(help="Additional Python path to add to sys.path")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", "-w", help="Number of workers to run the server with")] = 1,
    reload: Annotated[
        bool, typer.Option("--reload", "-r", help="Whether to reload the server on file changes")
    ] = False,
    with_chainlit: Annotated[
        bool, typer.Option("--with-chainlit", help="Enable embedded Chainlit UI (requires hayhooks[chainlit])")
    ] = False,
    with_mcp: Annotated[
        bool, typer.Option("--with-mcp", help="Serve MCP at /mcp on this server (requires hayhooks[mcp])")
    ] = False,
    with_a2a: Annotated[
        bool, typer.Option("--with-a2a", help="Serve A2A at /a2a on this server (requires hayhooks[a2a])")
    ] = False,
    with_monitoring: Annotated[
        bool | None,
        typer.Option(
            "--with-monitoring/--without-monitoring", help="Durable execution enumeration (enabled by default)"
        ),
    ] = None,
    with_tracing: Annotated[
        bool | None,
        typer.Option("--with-tracing/--without-tracing", help="Local dashboard capture API (enabled by default)"),
    ] = None,
    chainlit_path: Annotated[
        str | None, typer.Option("--chainlit-path", help="URL path for the Chainlit UI (default: /chat)")
    ] = None,
    chainlit_custom_elements_dir: Annotated[
        str | None,
        typer.Option(
            "--chainlit-custom-elements-dir",
            help="Directory with custom .jsx element files for the Chainlit UI",
        ),
    ] = None,
) -> None:
    """
    Run the Hayhooks server.
    """
    from hayhooks.server.logger import log
    from hayhooks.settings import settings

    if settings.durable_mode and workers > 1:
        log.error(
            "Durable mode serves one process per server: --workers {} is not supported. "
            "Run more replicas of 'hayhooks run' instead; they share the durable Redis store.",
            workers,
        )
        raise typer.Exit(code=1)

    # Fill defaults from settings only when command is executed
    host = host or settings.host
    port = port or settings.port
    pipelines_dir = pipelines_dir or settings.pipelines_dir
    root_path = root_path or settings.root_path

    # Propagate CLI overrides via env vars so that worker child processes
    # (spawned by uvicorn when workers > 1) pick them up when they create
    # their own AppSettings instance.
    _set_env("HAYHOOKS_HOST", host)
    _set_env("HAYHOOKS_PORT", str(port))
    _set_env("HAYHOOKS_PIPELINES_DIR", pipelines_dir)
    _set_env("HAYHOOKS_ROOT_PATH", root_path)

    settings.host = host
    settings.port = port
    settings.pipelines_dir = pipelines_dir
    settings.root_path = root_path
    if with_monitoring is not None:
        _set_env("HAYHOOKS_MONITORING_ENABLED", str(with_monitoring).lower())
        settings.monitoring_enabled = with_monitoring

    if additional_python_path:
        _set_env("HAYHOOKS_ADDITIONAL_PYTHON_PATH", additional_python_path)
        settings.additional_python_path = additional_python_path
        sys.path.append(additional_python_path)
        log.trace("Added '{}' to sys.path", additional_python_path)

    # Handling Chainlit CLI flags
    if chainlit_path and not with_chainlit:
        log.warning("--chainlit-path was provided but --with-chainlit is not set. The UI will not be mounted.")

    if chainlit_custom_elements_dir and not with_chainlit:
        log.warning(
            "--chainlit-custom-elements-dir was provided but --with-chainlit is not set. "
            "Custom elements will not be loaded."
        )

    if with_chainlit:
        if workers > 1:
            log.warning(
                "Chainlit UI uses WebSockets (socket.io) which requires sticky sessions. "
                "With --workers {}, requests may hit different worker processes, causing WebSocket failures. "
                "Use --workers 1 when running with --with-chainlit, "
                "or place a reverse proxy with sticky sessions in front.",
                workers,
            )
        _set_env("HAYHOOKS_CHAINLIT_ENABLED", "true")
        settings.chainlit_enabled = True

        if chainlit_path:
            _set_env("HAYHOOKS_CHAINLIT_PATH", chainlit_path)
            settings.chainlit_path = chainlit_path

        if chainlit_custom_elements_dir:
            _set_env("HAYHOOKS_CHAINLIT_CUSTOM_ELEMENTS_DIR", chainlit_custom_elements_dir)
            settings.chainlit_custom_elements_dir = chainlit_custom_elements_dir

    if with_mcp:
        _set_env("HAYHOOKS_MCP_ENABLED", "true")
        settings.mcp_enabled = True

    if with_a2a:
        _set_env("HAYHOOKS_A2A_ENABLED", "true")
        settings.a2a_enabled = True

    if (settings.mcp_enabled or settings.a2a_enabled) and workers > 1:
        log.warning(
            "MCP SSE sessions and A2A tasks live in one worker process. With --workers {}, a follow-up request "
            "can reach another worker and fail. Use --workers 1, or sticky sessions and MCP streamable HTTP.",
            workers,
        )

    if with_tracing is not None:
        _set_env("HAYHOOKS_TRACING_ENABLED", str(with_tracing).lower())
        settings.tracing_enabled = with_tracing

    if workers > 1 or reload:
        # Multi-worker and auto-reload require a string import path so each
        # uvicorn worker/subprocess re-imports the app module independently.
        import uvicorn

        uvicorn.run(
            "hayhooks.server.app:create_app",
            host=host,
            port=port,
            workers=workers,
            reload=reload,
            factory=True,
            log_config=None,
            timeout_graceful_shutdown=settings.graceful_shutdown_timeout,
        )
    else:
        from hayhooks.server.app import run_app

        run_app(get_app(), host=host, port=port)


@hayhooks_cli.command()
def status(ctx: typer.Context) -> None:
    """Get the status of the Hayhooks server."""
    with padded_output():
        response = make_request(
            host=ctx.obj["host"],
            port=ctx.obj["port"],
            endpoint="status",
            use_https=ctx.obj["use_https"],
            disable_ssl=ctx.obj["disable_ssl"],
        )

        server_url = get_server_url(host=ctx.obj["host"], port=ctx.obj["port"], https=ctx.obj["use_https"])
        show_success(f"Hayhooks server is up and running at: [accent.bold]{server_url}[/accent.bold]")

        assert isinstance(response, dict), "Status endpoint must return JSON"

        if pipes := response.get("pipelines"):
            from rich import box
            from rich.table import Table

            console = get_console()
            console.print()
            console.print("[heading]Pipelines:[/heading]")

            table = Table(
                box=box.SIMPLE_HEAVY,
                show_header=True,
                header_style="table.header",
                padding=(0, 2),
                show_edge=False,
            )
            table.add_column("№", style="muted", width=4)
            table.add_column("Name", style="pipeline.name")
            table.add_column("Status", style="pipeline.status")

            for idx, pipeline_name in enumerate(pipes, 1):
                table.add_row(str(idx), pipeline_name, "Active")

            console.print(table)
        else:
            get_console().print("[warning]  No pipelines currently deployed[/warning]")


@hayhooks_cli.callback()
def callback(ctx: typer.Context) -> None:
    # Lazy import settings so it's only loaded on actual CLI invocation
    from hayhooks.settings import settings

    ctx.obj = {
        "host": settings.host,
        "port": settings.port,
        "disable_ssl": settings.disable_ssl,
        "use_https": settings.use_https,
    }
