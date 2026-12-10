# MCP Support

Hayhooks supports the [Model Context Protocol](https://modelcontextprotocol.io/) and can act as an [MCP Server](https://modelcontextprotocol.io/docs/concepts/architecture), exposing pipelines and agents as MCP tools for use in AI development environments.

## Overview

The Hayhooks MCP Server:

- Exposes [Core Tools](#core-mcp-tools) for controlling Hayhooks directly from IDEs
- Exposes deployed Haystack pipelines as usable [MCP Tools](#pipeline-tools)
- Supports both [Server-Sent Events (SSE)](#sse-transport) and [Streamable HTTP](#streamable-http-transport) transports
- Integrates with AI development environments like [Cursor](https://cursor.com) and [Claude Desktop](https://claude.ai/download)

## Requirements

- Python 3.10+ for MCP support
- Install with `pip install "hayhooks[mcp]"`

## Getting Started

### Install with MCP Support

```
pip install "hayhooks[mcp]"
```

### Serve from the main server (Recommended)

`hayhooks run` can serve MCP on the same port as the REST and OpenAI-compatible routes:

```
hayhooks run --with-mcp
```

With the default port, the endpoints are:

- Streamable HTTP at `http://localhost:1416/mcp`
- SSE at `http://localhost:1416/mcp/sse`
- Health at `http://localhost:1416/mcp/status`

Set `HAYHOOKS_MCP_ENABLED=true` instead of the flag, and `HAYHOOKS_MCP_PATH` to change `/mcp` (see [Environment Variables](https://deepset-ai.github.io/hayhooks/reference/environment-variables/#mcp)). Pipelines that the `deploy_pipeline` and `undeploy_pipeline` tools add or remove also get or lose their HTTP routes on the main server. In [durable mode](https://deepset-ai.github.io/hayhooks/features/durable-execution/#durable-mode), durable wrappers are listed as tools too, and a tool call runs their `run_api` method in the request.

### Standalone MCP Server (Deprecated)

`hayhooks mcp run` is deprecated in favor of `hayhooks run --with-mcp`, but remains available for backwards compatibility:

```
hayhooks mcp run
```

This starts a standalone MCP server on `HAYHOOKS_MCP_HOST:HAYHOOKS_MCP_PORT` (default: `localhost:1417`).

```
HAYHOOKS_MCP_HOST=localhost    # Standalone MCP server host
HAYHOOKS_MCP_PORT=1417         # Standalone MCP server port
```

## Transports

### Streamable HTTP (Recommended)

With the server running, save this as `mcp_client.py` and run `python mcp_client.py` in a second terminal:

```
import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def main():
    async with streamablehttp_client("http://localhost:1417/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool("get_all_pipeline_statuses")
            print(result.model_dump_json(indent=2))


asyncio.run(main())
```

The response lists pipeline names in a text content block. If none are deployed, only the heading appears.

### Server-Sent Events (SSE)

For clients that require the legacy SSE transport, use this complete script instead:

```
import asyncio

from mcp import ClientSession
from mcp.client.sse import sse_client


async def main():
    async with sse_client("http://localhost:1417/sse") as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool("get_all_pipeline_statuses")
            print(result.model_dump_json(indent=2))


asyncio.run(main())
```

## Core MCP Tools

Hayhooks provides core tools for managing pipelines. With `HAYHOOKS_DURABLE_MODE=true`, `hayhooks mcp run` loads its pipelines once at startup like the main server's [durable mode](https://deepset-ai.github.io/hayhooks/features/durable-execution/#durable-mode): `deploy_pipeline` and `undeploy_pipeline` are neither listed nor callable, no pipeline may be named after a core tool, and a durable wrapper fails startup, since only the main HTTP server runs durable workers.

Run the following calls inside the initialized `ClientSession` block above. Replace example pipeline names and file contents with your own.

### get_all_pipeline_statuses

Get status of all deployed pipelines:

```
result = await client.call_tool("get_all_pipeline_statuses")
```

### get_pipeline_status

Get status of a specific pipeline:

```
result = await client.call_tool("get_pipeline_status", {"pipeline_name": "my_pipeline"})
```

### deploy_pipeline

After creating the wrapper in the [quick start](https://deepset-ai.github.io/hayhooks/getting-started/quick-start/index.md), deploy it to the MCP server as `my_pipeline`:

Set `OPENAI_API_KEY` in the MCP server's environment before starting it. Run the client from the directory containing `my_agent_dir`.

```
from pathlib import Path

result = await client.call_tool("deploy_pipeline", {
    "name": "my_pipeline",
    "files": {
        "pipeline_wrapper.py": Path("my_agent_dir/pipeline_wrapper.py").read_text(),
    },
    "save_files": True,
    "overwrite": False
})
```

### undeploy_pipeline

Undeploy a pipeline:

```
result = await client.call_tool("undeploy_pipeline", {"pipeline_name": "my_pipeline"})
```

## Pipeline Tools

### PipelineWrapper as MCP Tool

When you deploy a pipeline with `PipelineWrapper`, it's automatically exposed as an MCP tool.

**MCP Tool Requirements:**

A [MCP Tool](https://modelcontextprotocol.io/docs/concepts/tools) requires:

- `name`: The name of the tool
- `description`: The description of the tool
- `inputSchema`: JSON Schema describing the tool's input parameters

**How Hayhooks Creates MCP Tools:**

For each deployed pipeline, Hayhooks will:

- Use the pipeline wrapper `name` as MCP Tool `name` (always present)
- Parse **`run_api` method docstring**:
- If you use Google-style or reStructuredText-style docstrings, use the first line as MCP Tool `description` and the rest as `parameters` (if present)
- Each parameter description will be used as the `description` of the corresponding Pydantic model field (if present)
- Generate the `inputSchema` from the **`run_api` method arguments**, excluding the optional typed [`headers` parameter](https://deepset-ai.github.io/hayhooks/concepts/pipeline-wrapper/#request-headers)

MCP calls leave the typed `headers` parameter at `None`, including over HTTP transports. Supplying it as a tool argument is rejected. Ordinary application fields named `headers` (for example, `headers: dict[str, str]`) remain normal tool arguments.

**Example:**

```
from pathlib import Path
from haystack import Pipeline
from hayhooks import BasePipelineWrapper


class PipelineWrapper(BasePipelineWrapper):
    def setup(self) -> None:
        pipeline_yaml = (Path(__file__).parent / "chat_with_website.yml").read_text()
        self.pipeline = Pipeline.loads(pipeline_yaml)

    def run_api(self, urls: list[str], question: str) -> str:
        #
        # NOTE: The following docstring will be used as MCP Tool description
        #
        """
        Ask a question about one or more websites using a Haystack pipeline.
        """
        result = self.pipeline.run({"fetcher": {"urls": urls}, "prompt": {"query": question}})
        return result["llm"]["replies"][0].text
```

### YAML Pipeline as MCP Tool

YAML-deployed pipelines are also automatically exposed as MCP tools. When you deploy via `hayhooks pipeline deploy-yaml`, the pipeline becomes available as an MCP tool with its input schema derived from the YAML `inputs` section.

For complete examples and detailed information, see [YAML Pipeline Deployment](https://deepset-ai.github.io/hayhooks/concepts/yaml-pipeline-deployment/index.md).

### Skip MCP Tool Listing

To prevent a pipeline from being listed as an MCP tool:

```
class PipelineWrapper(BasePipelineWrapper):
    skip_mcp = True  # This pipeline won't be listed as an MCP tool

    def setup(self) -> None:
        ...

    def run_api(self, query: str) -> str:
        ...
```

## IDE Integration

### Cursor Integration

Add Hayhooks MCP Server in Cursor Settings → MCP:

```
{
  "mcpServers": {
    "hayhooks": {
      "url": "http://localhost:1417/mcp"
    }
  }
}
```

Once configured, you can deploy, manage, and run pipelines directly from Cursor chat using the Core MCP Tools.

For more information about MCP in Cursor, see the [Cursor MCP Documentation](https://cursor.com/docs/context/mcp).

### Claude Desktop Integration

Configure Claude Desktop to connect to Hayhooks MCP Server:

For a local Hayhooks HTTP server, configure a stdio bridge in Claude Desktop's MCP configuration. This requires Node.js and `npx`:

```
{
  "mcpServers": {
    "hayhooks": {
      "command": "npx",
      "args": ["-y", "supergateway", "--streamableHttp", "http://localhost:1417/mcp"]
    }
  }
}
```

See the [Supergateway transport documentation](https://github.com/supercorp-ai/supergateway) and [Claude Desktop local MCP setup](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop).

## Development Workflow

**Basic workflow:**

1. Start the MCP server: `hayhooks mcp run`.
1. Configure your IDE to connect to the MCP server.
1. Deploy and manage pipelines through your IDE using the core tools.

The HTTP and MCP servers are separate processes with separate in-memory registries. Starting `hayhooks run` is optional for MCP use. Deploying to its HTTP API does not update an already-running MCP server; load the same startup directory or deploy through MCP tools.

## Tracing MCP Operations

To emit OpenTelemetry traces for MCP requests and tool calls, install tracing extras:

```
pip install "hayhooks[tracing]"
```

With tracing enabled, Hayhooks emits:

- Request-level spans for MCP transport endpoints (`/mcp`, `/sse`) via Starlette instrumentation
- Domain spans for MCP actions such as `list_tools`, `call_tool`, pipeline deploy/undeploy, and pipeline-as-tool execution

This allows dashboards to distinguish REST-triggered vs MCP-triggered pipeline operations.

## Tool Development

### Custom Tool Descriptions

Use docstrings to provide better tool descriptions:

```
def run_api(self, urls: list[str], question: str) -> str:
    """
    Ask questions about website content using AI.

    This tool analyzes website content and provides answers to user questions.
    It's perfect for research, content analysis, and information extraction.

    Args:
        urls: List of website URLs to analyze
        question: Question to ask about the content

    Returns:
        Answer to the question based on the website content
    """
    result = self.pipeline.run({"fetcher": {"urls": urls}, "prompt": {"query": question}})
    return result["llm"]["replies"][0].text
```

### Input Validation

Hayhooks automatically validates inputs based on your method signature:

```
def run_api(
    self,
    urls: list[str],           # Required: List of URLs
    question: str,             # Required: User question
    max_tokens: int = 1000     # Optional: Max tokens
) -> str:
    ...
```

## Security Considerations

### Authentication

Set `HAYHOOKS_RUNTIME_DEPLOY_ENABLED=false` to remove and reject the `deploy_pipeline` and `undeploy_pipeline` tools. Pipelines still load at startup and can be called as tools. Runtime deployment is enabled by default; it accepts executable code and must be restricted to trusted operators.

Currently, Hayhooks MCP server doesn't include built-in authentication. Consider:

- Running behind a reverse proxy with authentication
- Using network-level security (firewalls, VPNs)
- Implementing custom middleware for authentication

### Resource Management

- Monitor tool execution for resource usage
- Implement timeouts for long-running operations
- Consider rate limiting for production deployments

## Troubleshooting

### Common Issues

#### Connection Refused

If you cannot connect to the MCP server, ensure the MCP server is running with `hayhooks mcp run`. Check that the port configuration matches (default is `1417`), and verify network connectivity between the client and server.

#### Tool Not Found

If an MCP tool is not showing up, verify that the pipeline is properly deployed using `hayhooks status`. Check if the `skip_mcp` class attribute is set to `True` in your `PipelineWrapper`, which would prevent it from being listed. Ensure the `run_api` method is properly implemented with correct type hints.

#### Input Validation Errors

If you're getting validation errors when calling tools, check that your method signatures match the expected input types. Verify that all required parameters are being passed and that data types match the type hints in your `run_api` method signature. Review the MCP tool's `inputSchema` to ensure parameter names and types are correct.

### Debug Commands

The MCP server exposes the following endpoints:

- **Streamable HTTP endpoint**: `http://localhost:1417/mcp` - Main MCP protocol endpoint
- **SSE endpoint**: `http://localhost:1417/sse` - Server-Sent Events transport (deprecated)
- **Status/Health Check**: `http://localhost:1417/status` - Returns `{"status": "ok"}` for health monitoring

#### Testing the health endpoint

```
# Check if MCP server is running
curl http://localhost:1417/status

# Expected response:
# {"status":"ok"}
```

This status endpoint is useful for:

- Container health checks in Docker/Kubernetes deployments
- Load balancer health probes
- Monitoring and alerting systems
- Verifying the MCP server is running before connecting clients

Use an MCP-capable client like [supergateway](https://github.com/supercorp-ai/supergateway), [Cursor](https://cursor.com), or [Claude Desktop](https://claude.ai/download) to list and call tools. Example supergateway usage is shown above.

## Next Steps

- [PipelineWrapper Guide](https://deepset-ai.github.io/hayhooks/concepts/pipeline-wrapper/index.md) - Learn how to create MCP-compatible pipeline wrappers
- [Examples](https://deepset-ai.github.io/hayhooks/examples/overview/index.md) - See working examples of deployed pipelines
