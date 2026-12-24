# Unified Support Agent (REST, Chat, MCP, A2A)

Deploy one Haystack `Agent` with server-side tools (`lookup_order`, `search_policy`) and call the exact same running deployment over REST, OpenAI/`hayhooks chat`, MCP, and A2A on a single port.

## Start and deploy

```bash
pip install "hayhooks[mcp,a2a,chat]"
export OPENAI_API_KEY="your-api-key"
hayhooks run --with-mcp --with-a2a
```

In a second terminal, deploy the wrapper once:

```bash
hayhooks pipeline deploy-files -n support_agent examples/pipeline_wrappers/support_agent
```

## Call it four ways

**1. REST API**

```bash
curl -s http://localhost:1416/support_agent/run \
  -H "Content-Type: application/json" \
  -d '{"question": "Order #4821 arrived damaged. What are my options?"}'
```

**2. Terminal Chat (OpenAI streaming + tool cards)**

```bash
hayhooks chat support_agent
```

**3. MCP (Streamable HTTP at `http://localhost:1416/mcp`)**

Point Cursor, Claude Desktop, or an MCP client at `http://localhost:1416/mcp` and call the `support_agent` tool with `{"question": "Check order 4821"}`.

**4. A2A (Agent Card + JSON-RPC at `http://localhost:1416/a2a/support_agent/`)**

```bash
curl -s http://localhost:1416/a2a/support_agent/.well-known/agent-card.json
curl -s http://localhost:1416/a2a/support_agent/ \
  -H "Content-Type: application/json" -H "A2A-Version: 1.0" \
  -d '{"jsonrpc":"2.0","id":"1","method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"Check order #4821"}]}}}'
```

Open `hayhooks dashboard` (`pip install "hayhooks[tui]"`) to see REST, OpenAI, MCP, and A2A traces together in one view.
