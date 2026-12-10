# Engineering report

This report explains DevOps MCP end to end: the problem, the design, how it works inside, why it was
built this way, and what it cannot do. Where another document covers a topic in depth, this report
summarizes and links to it.

## A. Project overview

### Problem statement

AI coding assistants need context about the project they are helping with. Today that context
arrives in one of two ways, and both are poor:

- **Pasted snippets.** The assistant sees a fragment and guesses the rest: which files exist, what
  changed recently, whether the tests pass.
- **A general shell or filesystem tool.** The assistant can see everything the user can, including
  SSH keys and other projects, and can run any command. A prompt injection hidden in a README can
  turn that into data theft.

### Why MCP

The Model Context Protocol lets a separate program offer an assistant a precise list of
capabilities, each with a name, a description, and JSON Schemas for input and output. The host
application discovers them at connection time and asks the user before risky calls. Because MCP is an
open standard, the same server works in Claude Desktop, VS Code, and any other MCP host, without
writing a plugin for each.

### Goals

1. Give an assistant enough project context to answer real questions: structure, code, Git history
   and changes, dependencies, quality signals, and test results.
2. Restrict it to one project directory and to a fixed set of programs, and make the restrictions
   testable.
3. Return structured, honest results: limits and truncation are visible, facts and opinions are
   separate, and failures have stable codes.
4. Be easy to run and demonstrate: one command to install, one to demo, fully offline.
5. Be small enough for one person to understand completely (about 2,900 lines of source, 2,500 of them non-blank).

### Non-goals

- Editing files, committing, or pushing.
- Running arbitrary commands, installing packages, or accessing the network.
- Being an autonomous agent. Planning belongs to the host's model.
- Multi-user or multi-project serving, authentication, or remote deployment.
- Security scanning. The quality checks are presence heuristics.

## B. Architecture

The layered architecture, module responsibilities, request flows for `read_project_file` and
`run_project_tests`, concurrency, transports, and test levels are in
[ARCHITECTURE.md](ARCHITECTURE.md). Trust boundaries are drawn in [SECURITY.md](SECURITY.md).

### Module dependencies

Arrows point from a module to what it imports. Nothing in `services/` imports MCP, and only
`process.py` imports `subprocess`.

```mermaid
flowchart TD
    cli["cli.py"] --> server["server.py"]
    cli --> demo["demo.py"]
    cli --> client_config["client_config.py"]
    cli --> config["config.py"]
    server --> tools["tools/*"]
    server --> resources["resources/*"]
    server --> prompts["prompts/*"]
    server --> context["services/context.py"]
    tools --> services["services/* (filesystem, git_service,<br/>test_runner, dependency_service,<br/>quality_analyzer, health)"]
    resources --> services
    services --> paths["services/paths.py<br/>PathGuard"]
    services --> process["services/process.py<br/>ProcessRunner"]
    services --> models["models.py"]
    services --> errors["errors.py"]
    context --> paths
    context --> process
    context --> config
    demo --> process
    tools --> mcp(["mcp SDK"])
    resources --> mcp
    prompts --> mcp
    server --> mcp
    demo --> mcp
```

### Tool invocation lifecycle

1. **Startup.** `cli.serve` validates settings, `create_server` builds a `ServiceContext` and an
   `MCPServer`, and each `register_*` function attaches decorated closures. The SDK generates each
   tool's schemas from its signature at this point.
2. **Discovery.** The host sends `server/discover` (or `initialize` on older protocols), then
   `tools/list`. The SDK answers from its registry; no project code runs.
3. **Invocation.** The host sends `tools/call` with a name and arguments. The SDK validates the
   arguments against the input schema, then runs the function on a worker thread.
4. **Execution.** The adapter calls one service function inside `tool_errors()`. The service uses
   `PathGuard` and `ProcessRunner` and returns a Pydantic model.
5. **Response.** The SDK serializes the model into `structuredContent` and a JSON text block. A
   `DevOpsMCPError` becomes a result with `isError: true` and a message starting with its code.

### Resource lifecycle

Resources are registered with fixed URIs and listed by `resources/list`. A read
(`resources/read`) calls the function at that moment, so content is always current; nothing is cached
on the server. `project://overview` and `project://health` call the same services as the tools. A
failed read becomes a JSON-RPC error (code -32603) rather than an `isError` result, because resources
have no result-level error field.

### Prompt lifecycle

Prompts are listed by `prompts/list` with their arguments. `prompts/get` renders the template with
the given arguments and returns messages that the host inserts into the conversation, usually after
the user picks the prompt from a menu. Rendering runs no tools; the model then decides which tools to
call, guided by the text.

### Transport architecture

stdio is the default: the host starts `devops-mcp serve` as a child process and exchanges one JSON
message per line. Streamable HTTP is optional, bound to loopback, with the SDK's `Host` header check.
Both use the same server object; only `cli.serve` differs. Details in
[MCP_PROTOCOL.md](MCP_PROTOCOL.md#transports).

## C. MCP fundamentals

[MCP_PROTOCOL.md](MCP_PROTOCOL.md) covers what MCP is; host, client, and server; JSON-RPC; the
2026-07-28 discovery model and the older `initialize` handshake and capability negotiation;
`tools/list` and `tools/call`; structured results; error types; stdio; and how the SDK maps Python
to protocol messages. Every message in it was recorded from this server.

## D. Internal implementation

### Configuration

`ServerSettings` in `config.py` is a frozen Pydantic model. `load_settings` collects values from
`DEVOPS_MCP_<FIELD>` environment variables and the `--project-root` flag, then validates them once at
startup:

- The project root is resolved to its canonical path and must be an existing directory that is not
  the filesystem root, the home directory, or a parent of the home directory.
- The Python interpreter must be an executable file.
- Every numeric limit has a lower and upper bound; the default test timeout may not exceed the
  maximum.
- Pattern lists may not contain path separators. The secret blocklist is not configurable; excluded
  directories can only be added to.

A validation failure raises `DevOpsMCPError(INVALID_CONFIGURATION)` and the CLI exits with code 2.
`project://config` publishes the active limits without the absolute root path.

### Path validation

`PathGuard.resolve` in `services/paths.py`: reject empty, NUL, over-long, absolute, and `~` input;
resolve `root / path` to its canonical form; require it to be inside the root; reject any component
matching the blocklist, case-insensitively; then require it to exist. File reads go through
`read_regular_file_bytes`, which opens with `O_NOFOLLOW` and reads at most one byte past the limit.
Directory walks never follow symlinks. See [ARCHITECTURE.md](ARCHITECTURE.md#servicespathspy).

### Subprocess handling

`ProcessRunner.run` in `services/process.py` accepts only `git` or `python`, an argument list, and a
working directory. It starts the process with `shell=False`, stdin closed, a minimal environment, and
a new session. Reader threads fill bounded buffers. On timeout the process group is killed. Git calls
add options that disable repository-configured programs. See
[ARCHITECTURE.md](ARCHITECTURE.md#servicesprocesspy) and [SECURITY.md](SECURITY.md#controls).

### Error handling

One exception type, `DevOpsMCPError`, carries an `ErrorCode` and a safe message. Services raise it
for every anticipated failure; nothing is silently swallowed. Adapters convert it with
`tool_errors()` or `resource_errors()`. Messages use project-relative paths, and Git error text has the
absolute root replaced with `<project>`. Partial failures inside the health report are recorded in
`unavailable` rather than raised. Unexpected exceptions still reach the client as an error result
with the SDK's generic message.

### Testing strategy

Unit tests per service using real temporary directories and real Git repositories; in-process MCP
client tests for discovery, schemas, annotations, and error mapping; a real stdio subprocess test;
and an end-to-end demo test. Security tests are written as attacks. The suite has 217 tests with
94% branch coverage, measured with coverage.py after the dashboard was added. See [ARCHITECTURE.md](ARCHITECTURE.md#testing-strategy).

### Security decisions

[SECURITY.md](SECURITY.md) has the threat model, a table linking each threat to its control and
test, the eight findings of the security audit, and the residual risks.

## E. Engineering decisions

The full list with alternatives is in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md). The most common
questions about the design:

| Question | Answer |
| --- | --- |
| Why Python? | The official MCP SDK is mature in Python, Pydantic gives validation and JSON Schema from one definition, and the target projects (pytest, `pyproject.toml`) are Python. |
| Why the official SDK? | It implements transports, version negotiation, schema generation, and validation correctly and tracks the specification. Re-implementing them would add risk without benefit. |
| Why stdio? | Only the parent process can talk to the server, so no port, no network exposure, and no authentication are needed. Desktop hosts launch servers this way. |
| Why uv? | One tool installs Python, creates the environment, resolves dependencies, and maintains a lockfile; `uv sync --locked` makes CI and the demo reproducible. |
| Why local-first? | The data is a local project. Keeping the server local avoids uploading code, needs no accounts, and works offline. |
| Why no database? | Every answer is computed from the project at request time. There is no state worth persisting, and a cache would risk returning stale facts. |
| Why no LLM API? | The server provides context and actions; the language model is in the host. Calling a model from the server would add cost, keys, network access, and nondeterminism for no gain. |

### Trade-offs accepted

| Choice | Benefit | Cost |
| --- | --- | --- |
| Narrow tools instead of a shell | Nothing to bypass; good descriptions | Each new capability needs code |
| pytest only | Fixed, reviewable command | No tests for other languages |
| Git hooks and filters disabled | Cloned repositories cannot run code through Git | LFS content shows as pointer files |
| Name-based secret blocking | Simple, predictable, testable | Secrets in ordinary file names are readable |
| Bounded output everywhere | Protects memory and the model's context | Very large results need narrower requests |
| One project per process | Clear boundary | Several servers for several projects |
| POSIX process groups and `O_NOFOLLOW` | Reliable cleanup and safer reads | No Windows support |

## F. Limitations

### What the project cannot do

- Run tests in isolation. `run_project_tests` executes project code with the user's permissions.
- Detect secrets by content, or hardlinks that point outside the project.
- Support Windows, or test frameworks other than pytest.
- Parse dependency files other than `pyproject.toml` and `requirements*.txt`.
- Search with regular expressions or by meaning.
- Authenticate HTTP clients.

### Implemented versus future

Everything in the README's tool, resource, and prompt tables is implemented and tested. Everything in
the README's roadmap is not implemented. Host integrations (Claude Desktop, VS Code, Claude Code) and the
MCP Inspector's browser UI are documented but **not verified**. The verified clients are the official
SDK client over real stdio and the MCP Inspector in command-line mode.

### What production or enterprise use would require

- Sandboxed test execution: a container or VM with the project mounted read-only, no network, and
  resource limits.
- For any remote deployment: authentication (OAuth 2.1 as described by the MCP authorization
  specification, or mTLS), per-user authorization to specific project roots, TLS, and rate limits.
- Audit logging of every tool call with caller identity, arguments, and outcome, kept separate from
  application logs and free of file contents.
- Content-based secret scanning and organization-specific blocklists.
- Resource limits per call (CPU, memory) and timeouts on filesystem operations for network mounts.
- Packaging and signed releases, plus Windows support if required.
- Verified compatibility testing against the specific hosts in use.

[SECURITY.md](SECURITY.md#what-production-use-would-require) lists the security-specific items.

## G. Setup and execution

| Task | Where |
| --- | --- |
| Installation and environment setup | [README: Quick start](../README.md#quick-start) |
| Running the server | [README: Quick start](../README.md#quick-start), [README: Streamable HTTP](../README.md#streamable-http-optional) |
| Connecting an MCP client | [README: Connecting an MCP host](../README.md#connecting-an-mcp-host), [DEMO_GUIDE.md](DEMO_GUIDE.md) |
| Executing tools | [DEMO_GUIDE.md](DEMO_GUIDE.md), [TOOL_REFERENCE.md](TOOL_REFERENCE.md) |
| Running tests | [CONTRIBUTING.md](../CONTRIBUTING.md#checks) |
| Troubleshooting | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
