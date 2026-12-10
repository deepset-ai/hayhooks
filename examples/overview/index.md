# Examples Overview

This page lists all maintained Hayhooks examples with detailed descriptions and links to the source code.

## Pipeline wrapper examples

| Example                                      | Docs                                                                                                                                                                                          | Code                                                                                                                 | Description                                                                                           |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Chat with Website (Streaming)                | [chat-with-website.md](https://deepset-ai.github.io/hayhooks/examples/chat-with-website/index.md)                                                                                             | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/chat_with_website_streaming)    | Website Q&A with streaming                                                                            |
| Chat with Website (basic)                    | —                                                                                                                                                                                             | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/chat_with_website)              | Minimal website Q&A wrapper                                                                           |
| Chat with Website (MCP)                      | —                                                                                                                                                                                             | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/chat_with_website_mcp)          | Exposes website Q&A as MCP Tool                                                                       |
| Async Question Answer (Streaming)            | [async-operations.md](https://deepset-ai.github.io/hayhooks/examples/async-operations/index.md)                                                                                               | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/async_question_answer)          | Async pipeline and streaming patterns                                                                 |
| Custom Tracing                               | [tracing.md](https://deepset-ai.github.io/hayhooks/reference/tracing/index.md)                                                                                                                | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/custom_tracing)                 | Direct OpenAI-based YAML classifier (`io_bound` vs `cpu_bound`) with nested custom tracing spans      |
| Open WebUI Agent Events                      | [openwebui-events.md](https://deepset-ai.github.io/hayhooks/examples/openwebui-events/index.md)                                                                                               | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/open_webui_agent_events)        | UI events and status updates                                                                          |
| Open WebUI Agent on Tool Calls               | [openwebui-events.md](https://deepset-ai.github.io/hayhooks/examples/openwebui-events/index.md)                                                                                               | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/open_webui_agent_on_tool_calls) | Tool call interception & feedback                                                                     |
| Open WebUI Reasoning Agent (GPT-5.4 mini)    | [openai-compatibility.md](https://deepset-ai.github.io/hayhooks/features/openai-compatibility/index.md)                                                                                       | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/reasoning_agent)                | Streams reasoning summaries to Open WebUI "Thinking" blocks using `OpenAIResponsesChatGenerator`      |
| Responses File Upload (Server-side tools)    | [openai-compatibility.md](https://deepset-ai.github.io/hayhooks/features/openai-compatibility/index.md)                                                                                       | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/responses_with_file_upload)     | Responses API file reading/upload via server-side agent tools                                         |
| Agent Codex (Client-Side Tools)              | [openai-compatibility.md](https://deepset-ai.github.io/hayhooks/features/openai-compatibility/index.md)                                                                                       | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/agent_codex)                    | Hybrid Responses API demo: server weather tool + Codex client-side tools (`exec_command`)             |
| Image Generation (File Response)             | [file-response-support.md](https://deepset-ai.github.io/hayhooks/features/file-response-support/index.md)                                                                                     | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/image_generation)               | Returning binary files (images) from `run_api`                                                        |
| Shared Code Between Wrappers                 | —                                                                                                                                                                                             | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/shared_code_between_wrappers)                     | Reusing code across wrappers                                                                          |
| Unified Support Agent (REST, Chat, MCP, A2A) | [MCP](https://deepset-ai.github.io/hayhooks/features/mcp-support/#serve-from-the-main-server) · [A2A](https://deepset-ai.github.io/hayhooks/features/a2a-support/#serve-from-the-main-server) | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/pipeline_wrappers/support_agent)                  | One backend Agent with order/policy tools served across REST, terminal chat, MCP, and A2A on one port |

## End-to-end examples & patterns

| Example                                    | Docs                                                                                                        | Code                                                                                          | Description                                                                |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Standalone FastAPI durable engine          | [durable-fastapi.md](https://deepset-ai.github.io/hayhooks/examples/durable-fastapi/index.md)               | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/durable_fastapi)           | Redis-backed durable Pipeline embedded in another FastAPI app              |
| RAG: Indexing and Query with Elasticsearch | [rag-system.md](https://deepset-ai.github.io/hayhooks/examples/rag-system/index.md)                         | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/rag_indexing_query)        | Full indexing/query pipelines with Elasticsearch                           |
| API Key Authentication                     | [advanced-configuration.md](https://deepset-ai.github.io/hayhooks/advanced/advanced-configuration/index.md) | [GitHub](https://github.com/deepset-ai/hayhooks/tree/main/examples/programmatic/api_key_auth) | Middleware-based API key auth with multi-key support and Swagger Authorize |

## How to use examples

**Prerequisites:**

- Install Hayhooks: `pip install hayhooks` (additional deps per example may apply)

**Deployment:**

- Pipeline wrappers: deploy directly with `hayhooks pipeline deploy-files -n <name> <example_dir>` and run via API (`POST /<name>/run`) or OpenAI-compatible chat endpoints if implemented
- End-to-end examples: follow the example's documentation for full setup (services like Elasticsearch, multi-pipeline deployment, datasets, etc.)

For general usage and CLI commands, see the [Getting Started Guide](https://deepset-ai.github.io/hayhooks/getting-started/quick-start/index.md).

## Try all examples with Docker Compose

The repository includes a `compose.yml` file that automatically deploys all pipeline wrapper examples:

```
# Clone the repository
git clone https://github.com/deepset-ai/hayhooks.git
cd hayhooks

# Set your API key (required for most examples)
export OPENAI_API_KEY=your-api-key

# Start Hayhooks with all examples
docker compose up -d
```

This will:

- Start the HTTP server on port `1416`. The Compose file publishes port `1417`, but does not start an MCP server
- Attempt to auto-deploy wrappers from `examples/pipeline_wrappers/`. Examples that need additional packages, credentials, or services can fail to load; inspect the logs and `/status`
- Install required dependencies like `trafilatura`

Check deployed pipelines:

```
curl localhost:1416/status
```

Access the API documentation at <http://localhost:1416/docs>.
