# The Model Context Protocol, as used by DevOps MCP

This document explains MCP through this server's real traffic. Every JSON message below was recorded
on 2026-12-10 by putting a logging proxy between the official SDK client (`mcp` 2.3.0) and
`devops-mcp serve` over stdio. Long strings are shortened with `...`; nothing else was edited.

## What MCP is

MCP is an open protocol that lets an AI application (the **host**, such as Claude Desktop or an IDE)
connect to programs that provide context and actions (**servers**). Inside the host, one **client**
object holds the connection to one server.

```text
Host application
 ├── client ──▶ devops-mcp      (this project)
 ├── client ──▶ another server
 └── language model (decides what to call; never talks to servers directly)
```

The model never runs code itself. It sees the descriptions and schemas the host collected from
servers, asks for a call, and the host performs it (often after asking the user) and gives the model
the result. MCP standardizes the host-to-server half of that loop, so one server works with any host.

MCP messages are [JSON-RPC 2.0](https://www.jsonrpc.org/specification): requests with an `id` and a
`method`, responses with the same `id` and a `result` or an `error`, and notifications without an
`id`.

## The three server primitives

| Primitive | Who decides to use it | This server |
| --- | --- | --- |
| **Tools** | The model | 10 actions such as `get_git_status` and `run_project_tests` |
| **Resources** | The application or user | `project://overview`, `project://health`, `project://config` |
| **Prompts** | The user (for example from a slash-command menu) | `review_project`, `investigate_failing_tests` |

The distinction is about control. Tools are invoked by the model, so they need tight input
validation and clear annotations. Resources are read-only context that the host can attach.
Prompts are reusable templates a user picks on purpose.

## Transports

| Transport | Framing | Used for |
| --- | --- | --- |
| stdio | One JSON-RPC message per line on the child's stdin and stdout | Local servers launched by the host (default here) |
| Streamable HTTP | HTTP POST to one endpoint, responses as JSON or a server-sent event stream | Remote or shared servers |

With stdio, **anything printed to stdout that is not a protocol message corrupts the stream**. That
is why `devops-mcp` sends all logs to stderr.

## Connecting: two protocol generations

### Protocol 2026-07-28: `server/discover` and per-request metadata

The current protocol has no stateful handshake. Every request carries the protocol version and the
client's identity and capabilities in `_meta`, and a client that wants to know what the server offers
sends `server/discover`:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "server/discover",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {
        "name": "mcp",
        "version": "0.1.0"
      },
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "cacheScope": "private",
    "capabilities": {
      "prompts": { "listChanged": true },
      "resources": { "listChanged": true, "subscribe": true },
      "tools": { "listChanged": true }
    },
    "instructions": "DevOps MCP exposes one local project, fixed when the server ...",
    "resultType": "complete",
    "supportedVersions": ["2026-07-28"],
    "ttlMs": 0,
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {
        "name": "devops-mcp",
        "title": "DevOps MCP",
        "version": "0.1.0",
        "description": "Local-first developer-environment tools for AI assistants."
      }
    }
  }
}
```

Points worth knowing:

- `instructions` is the `SERVER_INSTRUCTIONS` text from `server.py`. Hosts may add it to the model's
  context, so it explains the root restriction and that tool output is untrusted data.
- `cacheScope: "private"` means the response must not be shared across users by a caching proxy.
  It describes one user's project.
- The capability flags are the SDK's defaults. This server's tool, resource, and prompt lists are
  fixed at startup and never change.

Because state travels with each request, a request without the version metadata and without a prior
handshake is rejected:

```json
{"jsonrpc":"2.0","id":9,"error":{"code":-32602,"message":"Invalid request parameters","data":""}}
```

### Earlier protocols: `initialize`

Many hosts still use the handshake from earlier protocol versions: an `initialize` request, then an
`notifications/initialized` notification. The SDK server supports it. Sending
`"protocolVersion": "2025-06-18"` produced:

```json
{
  "capabilities": {
    "prompts": { "listChanged": false },
    "resources": { "listChanged": false, "subscribe": false },
    "tools": { "listChanged": false }
  },
  "instructions": "...",
  "protocolVersion": "2025-06-18",
  "serverInfo": {
    "description": "Local-first developer-environment tools for AI assistants.",
    "name": "devops-mcp",
    "title": "DevOps MCP",
    "version": "0.1.0"
  }
}
```

`2024-11-05` was accepted the same way. After that handshake, a plain `tools/call` without `_meta`
returned a normal result. This is what makes the server usable from hosts that have not moved to the
2026 protocol, although no host application was tested directly.

## Listing tools

`tools/list` returns each tool's name, title, description, annotations, and two JSON Schemas. The SDK
generates them from the Python function signature and return type:

```json
{
  "name": "get_recent_commits",
  "title": "Get recent commits",
  "annotations": {
    "destructiveHint": false,
    "idempotentHint": true,
    "openWorldHint": false,
    "readOnlyHint": true
  },
  "inputSchema": {
    "type": "object",
    "properties": {
      "limit": { "default": 10, "maximum": 50, "minimum": 1, "title": "Limit", "type": "integer" }
    },
    "title": "get_recent_commitsArguments"
  },
  "outputSchema": {
    "title": "CommitHistory",
    "type": "object",
    "properties": {
      "commits": { "items": { "$ref": "#/$defs/CommitInfo" }, "title": "Commits", "type": "array" },
      "requested_limit": { "title": "Requested Limit", "type": "integer" }
    },
    "required": ["commits", "requested_limit"],
    "$defs": { "CommitInfo": { "...": "hash, short_hash, author_name, authored_at, subject" } }
  }
}
```

The Python that produced it:

```python
@server.tool(title="Get recent commits", annotations=READ_ONLY)
def get_recent_commits(
    limit: Annotated[int, Field(ge=1, le=git_service.MAX_COMMITS)] = 10,
) -> CommitHistory:
    """List recent commits with hash, author name, date, and subject. Emails are omitted."""
    with tool_errors():
        return git_service.get_recent_commits(context, limit)
```

- The **docstring is the description** the model reads, which is why it states what is omitted.
- `Field(ge=1, le=git_service.MAX_COMMITS)` (50) becomes `minimum` and `maximum`, so a well-behaved host can validate before
  sending, and the server validates again either way.
- The return annotation `CommitHistory` becomes `outputSchema`, so clients can rely on the shape.

### Annotations are hints, not security

`readOnlyHint`, `destructiveHint`, `idempotentHint`, and `openWorldHint` help a host decide whether to
ask the user before a call. `run_project_tests` and `generate_project_health_report` are marked
`readOnlyHint: false, destructiveHint: true` because they can execute project code. A host is free to
ignore annotations, so the server enforces its own limits regardless.

## Calling a tool

Request:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "get_recent_commits",
    "arguments": { "limit": 1 },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": { "name": "mcp", "version": "0.1.0" },
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

Result:

```json
{
  "content": [
    { "text": "{\n  \"commits\": [\n    {\n      \"hash\": \"e8...", "type": "text" }
  ],
  "isError": false,
  "resultType": "complete",
  "structuredContent": {
    "commits": [
      {
        "hash": "e8a75579a7eee0353a6ba296102cbad3f4d8e5b1",
        "short_hash": "e8a7557",
        "author_name": "Praveen Chourasia",
        "authored_at": "2026-12-10T23:05:29+05:30",
        "subject": "Add sample project, demo command, and client configuration"
      }
    ],
    "requested_limit": 1
  },
  "_meta": { "io.modelcontextprotocol/serverInfo": { "name": "devops-mcp", "...": "..." } }
}
```

The same data appears twice on purpose. `structuredContent` matches the `outputSchema` and is for
programs; `content` is a text rendering for hosts and models that only handle text.

## Two kinds of failure

MCP separates **protocol errors** (the request itself was wrong) from **tool execution errors** (the
request was fine, the operation failed). The distinction matters because tool errors are shown to
the model, which can then correct itself.

### Tool execution error: a normal result with `isError: true`

`read_project_file` with `{"path": "../x"}`:

```json
{
  "content": [
    {
      "text": "Error executing tool read_project_file: PATH_OUTSIDE_ROOT: Path '../x' resolves outside the project root.",
      "type": "text"
    }
  ],
  "isError": true,
  "resultType": "complete"
}
```

The service raised `DevOpsMCPError(ErrorCode.PATH_OUTSIDE_ROOT, ...)`; `tool_errors()` converted it
to the SDK's `ToolError`. The stable code at the start of the message lets both people and models
tell failure types apart.

### Input validation failure

`get_recent_commits` with `{"limit": 999}` never reached the function. The SDK validated the
arguments against the schema and returned another `isError: true` result:

```text
Error executing tool get_recent_commits: 1 validation error for get_recent_commitsArguments
limit
  Input should be less than or equal to 50 [type=less_than_equal, input_value=999, input_type=int]
```

### Protocol error: a JSON-RPC `error`

Unknown methods, malformed parameters, and failed resource reads come back as JSON-RPC errors. A
failed `resources/read` arrives as code `-32603` with the server's message, which is asserted in
`test_resource_failure_becomes_protocol_error_with_code` in `tests/integration/test_mcp_server.py`.

## Resources

A resource is addressed by URI and returns `contents`:

```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "result": {
    "cacheScope": "private",
    "contents": [
      {
        "mimeType": "application/json",
        "text": "{\n  \"project_name\": \"devops-mcp\",\n  \"python_executable_name\": \"python\",\n  \"limits\": {...",
        "uri": "project://config"
      }
    ]
  }
}
```

`project://config` deliberately contains the project's **name**, not its absolute path, and the
interpreter's file name, not its location. Resources may be attached to a conversation without the
user looking at them, so they should contain no more than needed.

## Prompts

`prompts/get` renders a template into messages the host inserts into the conversation:

```json
{
  "description": "Guide a structured review of the project using this server's tools.",
  "messages": [
    {
      "content": {
        "text": "Review the software project exposed by the DevOps MCP server.\n\nSteps:\n1. Call generate_project_health_report with include_tests=false for an overview.\n...",
        "type": "text"
      },
      "role": "user"
    }
  ]
}
```

A prompt is a starting point, not a command: the user chooses it, and the model still decides which
tools to call.

## The SDK in this project

| Concept | Where |
| --- | --- |
| Server class | `mcp.server.MCPServer` (named `FastMCP` in SDK 1.x) |
| Registering a tool | `@server.tool(title=..., annotations=...)` in `tools/*.py` |
| Resource | `@server.resource(...)` in `resources/project_resources.py` |
| Prompt | `@server.prompt(...)` in `prompts/templates.py` |
| Tool error | `mcp.server.mcpserver.exceptions.ToolError` |
| Resource error | `mcp.server.mcpserver.exceptions.ResourceError` |
| Wire types | the `mcp-types` package, imported as `mcp.types` |
| Client (demo and tests) | `mcp.Client` with `StdioServerParameters` or an in-process server |

Synchronous tool functions run on a worker thread, so a slow Git command does not block other
requests.

## Reproducing the capture

The capture used a proxy that copies each line between client and server to a log file. To look at
traffic interactively, use the MCP Inspector (needs Node.js; commands in the demo guide), or send lines by
hand:

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"1"}}}' | uv run devops-mcp serve --project-root "$PWD" --log-level ERROR
```

## Further reading

- Specification: <https://modelcontextprotocol.io/specification>
- Python SDK: <https://github.com/modelcontextprotocol/python-sdk>
