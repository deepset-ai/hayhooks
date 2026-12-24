# Advanced Configuration

This guide covers programmatic customization, custom routes, and middleware for advanced Hayhooks usage.

For basic configuration, see [Configuration](../getting-started/configuration.md). For deployment and performance tuning, see [Deployment Guidelines](../deployment/deployment_guidelines.md).

## Custom Routes and Middleware

### When to add custom routes

- Add specialized endpoints for application-specific logic
- Provide admin/operations endpoints (restart, status, maintenance tasks)
- Expose health checks, metrics, and webhook handlers for integrations
- Implement authentication/authorization flows
- Offer file management or other utility endpoints

### When to add middleware

- Apply cross-cutting concerns (logging/tracing, correlation IDs)
- Enforce security controls (authn/z, rate limiting, quotas)
- Control headers, CORS, compression, and caching
- Normalize inputs/outputs and error handling consistently

## Programmatic Customization

You can create a custom Hayhooks app instance to add routes or middleware:

```python
from fastapi import Request
from hayhooks import create_app, run_app

# Create the Hayhooks app
hayhooks = create_app()

# Add a custom route
@hayhooks.get("/custom")
async def custom_route():
    return {"message": "Custom route"}

# Add custom middleware
@hayhooks.middleware("http")
async def custom_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Custom-Header"] = "value"
    return response

if __name__ == "__main__":
    run_app(hayhooks)
```

This allows you to build custom applications with Hayhooks as the core engine while adding your own business logic and integrations.

### Register wrappers from your Python package

An application that ships its agents or pipelines as a Python package can pass imported
`BasePipelineWrapper` classes to `create_app`. The mapping keys are the deployment names.
For example, if your package already defines a `SupportAgent` wrapper:

```python
from hayhooks import create_app, run_app
from my_assistant.agents import SupportAgent

app = create_app(pipelines={"support": SupportAgent})

if __name__ == "__main__":
    run_app(app)
```

Hayhooks creates one instance per name and calls its `setup()` in the original Python
package. A wrapper implementing `run_api` or `run_api_async` gets a
typed `POST /support/run` endpoint. Chat wrappers are available through the existing
OpenAI-compatible endpoints under the same model name. An application can register the
same class under another name to get a separate instance.

Passing a mapping gives the app its own registry. Use distinct names for directory
pipelines and Python declarations. In live mode, file wrappers use their deployment
names as Python module names, so avoid names that shadow your application packages.
The deploy and undeploy endpoints return HTTP 409 for names declared in Python.
To change a declaration, edit the mapping and restart the app.

In durable mode, a nonempty mapping can stand alone without a pipelines directory.
If the directory exists, Hayhooks loads both sources into one fixed registry at
startup. An unreadable directory or an invalid definition still fails startup.

### Example: API Key Authentication

For a complete, production-oriented example that adds middleware-based API key authentication (multiple keys, Swagger Authorize button, timing-safe validation), see the [API Key Auth example](https://github.com/deepset-ai/hayhooks/tree/main/examples/programmatic/api_key_auth).

## Next Steps

- [Deployment Guidelines](../deployment/deployment_guidelines.md) - Performance tuning, workers, scaling, and deployment strategies
- [Code Sharing](code-sharing.md) - Reusable components across pipelines
