# DevOps MCP

A local-first [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server that gives an AI
assistant structured, policy-restricted access to **one** local software project: its files, Git
state, dependencies, quality signals, and pytest suite.

It is built with the official MCP Python SDK, Pydantic, and uv. It runs offline, needs no API keys,
and works with any MCP host. Nothing in it is specific to one AI vendor.

```text
AI host (Claude Desktop, VS Code, ...)  ──MCP over stdio──▶  devops-mcp  ──▶  one project directory
```

It also ships a local **web dashboard** that runs the real server and shows every tool, resource,
prompt, and JSON-RPC message in a browser, with no terminal needed after setup.

![DevOps MCP dashboard](docs/images/dashboard-overview.jpg)

## Contents

- [Why this exists](#why-this-exists)
- [Scope and non-goals](#scope-and-non-goals)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [What it exposes](#what-it-exposes)
- [Quick start](#quick-start)
- [Dashboard](#dashboard)
- [Example tool calls](#example-tool-calls)
- [Connecting an MCP host](#connecting-an-mcp-host)
- [Configuration](#configuration)
- [Security model in one minute](#security-model-in-one-minute)
- [Project layout](#project-layout)
- [Development](#development)
- [What has and has not been verified](#what-has-and-has-not-been-verified)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Documentation](#documentation)

## Why this exists

An assistant that can only see pasted snippets guesses about the rest of the project. An assistant
with an unrestricted shell can see everything, including `~/.ssh`, and can run anything. DevOps MCP
sits between those extremes:

- **Typed tools instead of a shell.** Each capability is a named tool with a JSON Schema for its
  input and output. The assistant cannot compose arbitrary commands.
- **One project, fixed at startup.** Every path is resolved and checked against the project root.
  Secrets such as `.env` and private keys are refused by name.
- **Read-only by default.** Only two tools execute code, and they are annotated as such so hosts can
  ask for confirmation. Only `git` and `python -m pytest` are ever started, never through a shell.
- **Facts separate from opinions.** The health report lists observed facts and heuristic
  recommendations in separate fields, so a model cannot pass off a guess as a measurement.

## Scope and non-goals

In scope: reading and analysing one Python-oriented project, inspecting its Git state, and running
its pytest suite under controls.

Not in scope, by design:

- Editing files, committing, or pushing. The server cannot change the project.
- Running arbitrary commands, installing packages, or making network requests.
- Acting as an autonomous agent. The host's model decides what to call; this server only answers.
- Serving several projects or several users from one process.

## Architecture

```mermaid
flowchart LR
    Host["MCP host<br/>Claude Desktop, VS Code,<br/>or the demo client"]
    subgraph Server["devops-mcp (one process, one project)"]
        SDK["MCP Python SDK<br/>MCPServer"]
        Adapters["tools / resources / prompts"]
        Services["services"]
        Guard["PathGuard"]
        Runner["ProcessRunner<br/>git, python -m pytest"]
    end
    Project[("Project directory")]

    Host <-->|"JSON-RPC over stdio"| SDK
    SDK --> Adapters --> Services
    Services --> Guard --> Project
    Services --> Runner --> Project
```

The SDK handles the protocol. Adapters declare bounded inputs and convert errors. Services hold the
logic and never import MCP. Every path from a caller goes through `PathGuard`, and every subprocess
through `ProcessRunner`. Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology stack

| Component | Used for |
| --- | --- |
| Python 3.11+ | Language; tested on 3.11, 3.12, 3.13 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) 2.3 | Protocol, transports, schema generation |
| Pydantic 2 | Settings validation, tool input bounds, output models |
| `packaging` | Parsing requirement strings (PEP 508) |
| `tomllib` (standard library) | Reading `pyproject.toml` |
| Git CLI | Status, log, and diff, run through `ProcessRunner` |
| pytest | The test runner the server can execute, and this project's own tests |
| uv | Python installation, environments, lockfile |
| Ruff, mypy (strict) | Linting, formatting, type checking |
| GitHub Actions | CI on Ubuntu and macOS |

No database, cache, container, cloud service, or LLM API is involved. The language model lives in
the host application.

## What it exposes

### Tools (10)

| Tool | What it does | Executes project code? |
| --- | --- | --- |
| `inspect_project` | File tree, counts, and language breakdown | No |
| `read_project_file` | Read a text file or a line range | No |
| `search_codebase` | Literal text search with line numbers | No |
| `get_git_status` | Branch, upstream, staged/modified/untracked files | No |
| `get_recent_commits` | Recent commits (no author emails) | No |
| `inspect_git_diff` | Per-file stats and a size-limited unified diff | No |
| `run_project_tests` | Run `python -m pytest` with a timeout | **Yes** |
| `inspect_dependencies` | Parse `pyproject.toml` and `requirements*.txt` | No |
| `analyze_project_quality` | 10 heuristic checks with evidence | No |
| `generate_project_health_report` | Combined report; runs tests only if asked | Only with `include_tests=true` |

Full inputs, outputs, limits, and errors: [docs/TOOL_REFERENCE.md](docs/TOOL_REFERENCE.md).

### Resources (3)

| URI | Content |
| --- | --- |
| `project://overview` | Project summary: counts, languages, skipped directories |
| `project://health` | Health report without running tests |
| `project://config` | Active limits and policies (no absolute paths) |

### Prompts (2)

| Prompt | Purpose |
| --- | --- |
| `review_project` | Guided review using the tools, with an optional focus |
| `investigate_failing_tests` | Run tests, read failures and the diff, propose a cause |

Both prompts tell the model to treat file contents and tool output as untrusted data.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and `git`. uv installs a suitable Python (3.11+) if
you do not have one.

```bash
git clone https://github.com/PRAVEENCHOURASIA01/Devops-MCP.git devops-mcp
cd devops-mcp
uv sync
uv run devops-mcp demo
```

The demo copies a bundled sample project to a temporary directory, gives it a Git history, introduces
a bug, then starts the server **as a subprocess** and calls every capability over real MCP stdio. It
prints each result and checks it, and exits `0` when everything behaves as expected. Its full output
is in [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

To serve your own project over stdio:

```bash
uv run devops-mcp serve --project-root /path/to/your/project
```

The process then waits for an MCP client on stdin. Logs go to stderr, because stdout carries the
protocol.

## Dashboard

A browser page to see and control the server, for demos and for people who do not use a terminal.

- **macOS:** double-click `Open Dashboard.command`.
- **Linux:** run `./open-dashboard.sh`.
- **Any terminal:** `uv run devops-mcp ui` (add `--project-root /path/to/project` to open your own).

It opens `http://127.0.0.1:8765/` with a disposable copy of the sample project. The dashboard is an
MCP client: it starts `devops-mcp serve` as a subprocess and speaks MCP to it over stdio, exactly as
an AI app would.

| Page | What you can do |
| --- | --- |
| Overview | See the project's health: files, languages, Git, tests, quality, dependencies |
| Tools | Run any of the ten tools from forms generated from their JSON Schemas |
| Resources, Prompts | Read the resources and render the prompts |
| Live protocol | Watch every JSON-RPC message between the dashboard and the server |
| Security lab | Fire eight hostile requests and watch each one get refused |
| Connect an AI | Copy ready-made configuration for Claude Desktop, VS Code, or Claude Code |

It listens on loopback only, rejects foreign `Host` and `Origin` headers, and requires a key that is
generated at each launch. The first start needs internet access to download Python packages. Details,
security notes, and what has been verified: [docs/DASHBOARD.md](docs/DASHBOARD.md).

## Example tool calls

These are real results from the demo project (after the demo introduces its bug), recorded through
the SDK's stdio client. In a host, the model makes these calls; you ask in plain language.

**`search_codebase`** with `{"query": "most_common", "extensions": ["py"]}`:

```json
{
  "query": "most_common",
  "case_sensitive": false,
  "extensions": [".py"],
  "matches": [
    {
      "path": "src/textstats/core.py",
      "line_number": 20,
      "line": "    return counts.most_common(n - 1)",
      "line_truncated": false
    }
  ],
  "files_scanned": 3,
  "files_skipped_unreadable": 0,
  "truncated": false
}
```

**`run_project_tests`** with `{"timeout_seconds": 60}` (stdout shortened):

```json
{
  "executed_subprocess": true,
  "command": ["python", "-m", "pytest", "-q", "-rfE", "--color=no", "-p", "no:cacheprovider"],
  "status": "failed",
  "exit_code": 1,
  "duration_seconds": 0.57,
  "timeout_seconds": 60.0,
  "counts": {"passed": 4, "failed": 1, "errors": 0, "skipped": 0, "xfailed": 0, "xpassed": 0, "deselected": 0},
  "summary_line": "1 failed, 4 passed in 0.02s",
  "stdout": "..F..    [100%]\n=================================== FAILURES ===...",
  "stderr": "",
  "stdout_truncated": false,
  "stderr_truncated": false
}
```

**`read_project_file`** with `{"path": ".env"}` returns an error result (`isError: true`):

```text
Error executing tool read_project_file: PATH_BLOCKED: Path '.env' matches a blocked pattern such as secrets or version-control internals.
```

Every tool, with inputs and outputs: [docs/TOOL_REFERENCE.md](docs/TOOL_REFERENCE.md). The demo
output for all of them: [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

## Connecting an MCP host

Generate a configuration entry that uses the absolute path of this environment's Python, so the host
does not need `uv` on its `PATH`:

```bash
uv run devops-mcp client-config --project-root /path/to/your/project
```

Example output for Claude Desktop, to merge into `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "devops-mcp": {
      "command": "/Users/you/devops-mcp/.venv/bin/python",
      "args": ["-m", "devops_mcp", "serve", "--project-root", "/path/to/your/project"]
    }
  }
}
```

`--client` accepts `claude-desktop` (default), `vscode`, or `claude-code`. Host setup was **not**
verified end to end in a host application; see [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) for the steps
and status.

The server speaks MCP protocol version `2026-07-28` and also accepts the older `initialize`
handshake. Both were checked by sending raw JSON-RPC over stdio; see
[docs/MCP_PROTOCOL.md](docs/MCP_PROTOCOL.md).

### Streamable HTTP (optional)

```bash
uv run devops-mcp serve --project-root /path/to/project --transport streamable-http --port 8000
```

The endpoint is `http://127.0.0.1:8000/mcp`. The CLI refuses non-loopback hosts, and the SDK rejects
requests whose `Host` header is not a loopback name. There is **no authentication**: any local process
that can reach the port can call the tools. Prefer stdio.

## Configuration

Settings come from command-line flags and `DEVOPS_MCP_*` environment variables. Each field of
`ServerSettings` in [src/devops_mcp/config.py](src/devops_mcp/config.py) can be set with
`DEVOPS_MCP_<FIELD_NAME_IN_UPPERCASE>`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEVOPS_MCP_PROJECT_ROOT` | none | Project to expose, if `--project-root` is not given |
| `DEVOPS_MCP_PYTHON_EXECUTABLE` | the server's Python | Interpreter used for `python -m pytest` |
| `DEVOPS_MCP_MAX_FILE_BYTES` | 1,000,000 | Largest file `read_project_file` and search will read |
| `DEVOPS_MCP_MAX_SEARCH_RESULTS` | 200 | Matches per search |
| `DEVOPS_MCP_MAX_SEARCH_BYTES` | 50,000,000 | Total bytes one search may read |
| `DEVOPS_MCP_MAX_SCANNED_FILES` | 5,000 | Files visited per directory walk |
| `DEVOPS_MCP_MAX_DIFF_BYTES` | 200,000 | Diff text returned |
| `DEVOPS_MCP_MAX_PROCESS_OUTPUT_BYTES` | 100,000 | pytest stdout and stderr kept (the tail) |
| `DEVOPS_MCP_GIT_TIMEOUT_SECONDS` | 15 | Per Git command |
| `DEVOPS_MCP_DEFAULT_TEST_TIMEOUT_SECONDS` | 60 | pytest timeout when the caller gives none |
| `DEVOPS_MCP_MAX_TEST_TIMEOUT_SECONDS` | 300 | Upper bound on any requested timeout |
| `DEVOPS_MCP_EXTRA_EXCLUDED_DIRS` | none | Comma-separated directory names to skip, added to the defaults |

Numeric limits have upper bounds, and all values are validated at startup; an invalid value stops the server with
exit code 2 and a message on stderr. The blocked-secret patterns **cannot** be loosened through the
environment.

The project root must be an existing directory. The filesystem root, your home directory, and any
directory that contains your home directory are refused.

To run another project's tests with that project's dependencies, point
`DEVOPS_MCP_PYTHON_EXECUTABLE` at the project's own virtual environment, for example
`/path/to/project/.venv/bin/python`.

## Security model in one minute

| Threat | Control |
| --- | --- |
| Reading outside the project (`../`, absolute paths, symlinks) | Canonical resolution, then containment check; reads use `O_NOFOLLOW` |
| Reading secrets inside the project | Case-insensitive blocklist (`.env*`, keys, `.git`, `.netrc`, ...) |
| Command injection | No shell; fixed executables (`git`, `python`) with fixed arguments |
| Code execution through Git config in a cloned repo | fsmonitor, external diff, textconv, and filter drivers disabled per call |
| Resource exhaustion | Timeouts, process-group kill, bounded capture, size and count limits |
| Credential leakage via subprocesses | Minimal environment; no tokens passed to children |
| Prompt injection via file content | Output is data; prompts say so; no tool can write or send |

**`run_project_tests` runs the project's test code with your user's permissions.** The server limits
which program starts and for how long, but this is not an operating-system sandbox. Only use it on
code you trust, or run the whole server inside a container or VM.

Details, the audit findings, and the residual risks: [docs/SECURITY.md](docs/SECURITY.md).

## Project layout

```text
src/devops_mcp/
├── cli.py              Command line: serve, demo, client-config, ui
├── server.py           Builds the MCPServer and registers capabilities
├── config.py           ServerSettings: validated limits and policies
├── errors.py           ErrorCode and DevOpsMCPError
├── models.py           Pydantic output models (become the tools' output schemas)
├── tools/              Thin MCP adapters: one module per capability area
├── resources/          project:// resources
├── prompts/            Prompt templates
├── services/           Business logic; no MCP imports
│   ├── paths.py        PathGuard: the only gate to the filesystem
│   ├── process.py      ProcessRunner: the only place subprocess is used
│   ├── filesystem.py   Walk, read, search
│   ├── git_service.py  Hardened Git invocations and parsers
│   ├── test_runner.py  pytest execution
│   ├── dependency_service.py, quality_analyzer.py, health.py
├── ui/                 Web dashboard: Starlette app, MCP session, wire log, static page
├── demo.py             Scripted stdio demo
└── client_config.py    Host configuration snippets
examples/sample_project/  Demo target
Open Dashboard.command, open-dashboard.sh  Dashboard launchers
scripts/check_no_comments.py  Enforces the no-comments rule
tests/unit, tests/integration
```

Architecture and request flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python scripts/check_no_comments.py
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the same checks, and the tests on
Ubuntu and macOS with Python 3.11 and 3.13. See [CONTRIBUTING.md](CONTRIBUTING.md).

## What has and has not been verified

| Claim | Status |
| --- | --- |
| Test suite passes on Python 3.11, 3.12, 3.13 | Verified locally on macOS (Apple Silicon) |
| Linux | Verified in GitHub Actions: lint, type check, and tests on Ubuntu with Python 3.11 and 3.13 |
| Windows | **Not supported or tested**. Process-group handling and `O_NOFOLLOW` are POSIX features |
| End-to-end demo over stdio | Verified, including from a fresh copy with an empty uv cache |
| Protocol `2026-07-28` and the legacy `initialize` handshake | Verified with raw JSON-RPC over stdio |
| HTTP DNS-rebinding protection | Verified manually (forged `Host` header returns 421) |
| MCP Inspector (command-line mode) | Verified: discovery, tool calls, resource read, prompt rendering |
| Claude Desktop, VS Code, Claude Code, MCP Inspector browser UI | **Not verified** |
| Dashboard pages, themes, and mobile layout | Verified on macOS in a Chromium-based browser; other browsers not verified |
| Dashboard launcher and clean shutdown | `open-dashboard.sh` verified on macOS; double-clicking in Finder not verified |

## Limitations

- Python projects only for tests and dependencies (pytest; `pyproject.toml` and `requirements*.txt`).
- Search is literal text, not regex or semantic search.
- One project per server process. Run several servers for several projects.
- Quality checks are presence heuristics, not a code review or a security audit.
- Hardlinks inside the project that point to outside files are not detected.
- Git LFS and other filter drivers are disabled for the Git commands the server runs, so diffs show
  pointer files rather than smudged content.

## Roadmap

Ideas, not commitments. None of these are implemented.

- Optional container-based test execution with no network, for untrusted projects.
- Content-based secret detection in addition to name-based blocking.
- Dependency parsing for `package.json`, `go.mod`, and `Cargo.toml`.
- Progress notifications during long test runs.
- Verified setup guides for specific MCP hosts, once tested.
- Windows support, which needs a replacement for process-group handling and `O_NOFOLLOW`.

## Documentation

| Document | Contents |
| --- | --- |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, request flow, module responsibilities |
| [ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md) | Problem, goals, decisions, lifecycles, limitations, and production gaps in one place |
| [MCP_PROTOCOL.md](docs/MCP_PROTOCOL.md) | MCP concepts with captured wire messages from this server |
| [TOOL_REFERENCE.md](docs/TOOL_REFERENCE.md) | Every tool, resource, and prompt in detail |
| [SECURITY.md](docs/SECURITY.md) | Threat model, controls, audit findings, residual risk |
| [DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | Demo walkthrough and host setup |
| [DASHBOARD.md](docs/DASHBOARD.md) | The web dashboard: pages, design, security, verification |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Symptoms, causes, and fixes |
| [DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | Choices made and alternatives rejected |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow and rules |

## License

[MIT](LICENSE)
