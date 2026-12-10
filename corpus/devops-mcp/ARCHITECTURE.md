# Architecture

## Goals that shaped the design

1. **Narrow, typed capabilities.** The model can only ask for things that have a name and a schema.
2. **One choke point per risk.** All caller paths pass through `PathGuard`; all subprocesses pass
   through `ProcessRunner`. Reviewing two classes covers the two most dangerous capabilities.
3. **Protocol-independent logic.** Services know nothing about MCP, so they can be tested directly
   and reused by the demo, a CLI, or another protocol.
4. **Honest output.** Truncation, skipped files, and unavailable sections are reported in the result,
   never hidden.

## Layers

```mermaid
flowchart TB
    Host["MCP host<br/>(Claude Desktop, VS Code, demo client)"]
    subgraph Process["devops-mcp process"]
        CLI["cli.py<br/>argument parsing, settings, transport choice"]
        SDK["MCP Python SDK (MCPServer)<br/>JSON-RPC, schema generation, input validation"]
        Adapters["tools/ resources/ prompts/<br/>thin adapters, error conversion"]
        Services["services/<br/>filesystem, git, tests, dependencies, quality, health"]
        Guard["PathGuard<br/>services/paths.py"]
        Runner["ProcessRunner<br/>services/process.py"]
    end
    FS[("Project directory")]
    Git["git"]
    Py["python -m pytest"]

    Host <-->|stdio or Streamable HTTP| SDK
    CLI --> SDK
    SDK --> Adapters
    Adapters --> Services
    Services --> Guard
    Services --> Runner
    Guard --> FS
    Runner --> Git
    Runner --> Py
```

| Layer | Modules | Responsibility | Must not |
| --- | --- | --- | --- |
| Entry | `cli.py`, `__main__.py` | Parse flags, load settings, refuse unsafe HTTP hosts, start a transport | Contain business logic |
| Protocol | `server.py`, SDK | Build the `MCPServer`, register capabilities, JSON-RPC framing | Touch the filesystem |
| Adapters | `tools/`, `resources/`, `prompts/` | Declare inputs with bounds, call one service, convert errors | Implement logic |
| Services | `services/*.py` | All behaviour; raise `DevOpsMCPError` with an `ErrorCode` | Import `mcp` |
| Gates | `PathGuard`, `ProcessRunner` | Enforce filesystem and process policy | Be bypassed |
| Data | `models.py`, `config.py`, `errors.py` | Output models, validated settings, error codes | Hold mutable state |

`ServiceContext` (`services/context.py`) bundles the settings, the `PathGuard`, the `ProcessRunner`,
and the test-run lock. It is created once in `create_server` and captured by each tool function, so
there is no global state and tests can build as many contexts as they need.

## Request flow: `read_project_file`

```mermaid
sequenceDiagram
    participant H as Host
    participant S as MCPServer (SDK)
    participant T as tools/project.py
    participant F as services/filesystem.py
    participant G as PathGuard

    H->>S: tools/call read_project_file {"path": "src/app.py"}
    S->>S: Validate arguments against the input schema
    S->>T: read_project_file(path="src/app.py") on a worker thread
    T->>F: filesystem.read_project_file(context, path, None, None)
    F->>G: resolve("src/app.py")
    G->>G: Reject empty, NUL, absolute, "~", over-long
    G->>G: (root / path).resolve(), then is_relative_to(root)
    G->>G: Reject blocked names, case-insensitively
    G-->>F: canonical Path
    F->>G: read_regular_file_bytes(path, max_bytes + 1) with O_NOFOLLOW
    F->>F: Reject binary or oversized, decode, slice lines
    F-->>T: FileContent
    T-->>S: FileContent
    S->>S: Serialize to structuredContent and a JSON text block
    S-->>H: result
```

On failure the service raises `DevOpsMCPError(ErrorCode.PATH_OUTSIDE_ROOT, ...)`. `tool_errors()`
turns it into the SDK's `ToolError`, and the host receives a normal result with `isError: true` and
the message `PATH_OUTSIDE_ROOT: Path '../x' resolves outside the project root.` The model can read
that and correct itself. An unexpected exception still becomes an error result, but with the SDK's
generic text.

## Request flow: `run_project_tests`

1. The adapter validates `test_path` (length) and `timeout_seconds` (positive).
2. `test_runner.run_project_tests` resolves `test_path` through `PathGuard` and caps the timeout at
   `max_test_timeout_seconds`.
3. It takes the context's test-run lock without waiting. If another run holds it, the call fails
   with `TEST_RUN_IN_PROGRESS`.
4. `ProcessRunner.run("python", [...])` looks up the fixed executable, starts it in a new session
   with `shell=False`, stdin closed, and a minimal environment.
5. Two reader threads drain stdout and stderr into `BoundedBuffer`s that keep the last
   `max_process_output_bytes`. Draining continuously means the child never blocks on a full pipe.
6. On timeout the whole process group is killed, so pytest's own child processes die too.
7. The summary line (`1 failed, 4 passed in 0.02s`) is parsed into counts; the exit code is mapped to
   a status (`passed`, `failed`, `no_tests_collected`, `interrupted`, `usage_error`, `timed_out`, ...).
8. The result always includes `executed_subprocess: true` and the exact command, so nobody can
   mistake it for a static analysis.

## Module guide

### `services/paths.py`

`PathGuard.resolve(raw)` is the only way a caller-supplied path becomes a `Path`. Order matters:
containment is checked **before** existence, so a probe for `../../etc/shadow` gets
`PATH_OUTSIDE_ROOT` whether or not the file exists, and leaks nothing. `exists_inside(raw)` answers
"does this exist inside the root?" without following a symlink out of it, and is used by the quality
and dependency checks. `matches_any` compares names with `casefold`, because macOS and Windows
filesystems treat `.ENV` and `.env` as the same file.

### `services/process.py`

`ProcessRunner` accepts a name from a fixed set (`git`, `python`) and a list of arguments. There is
no way to pass a shell string. `python` is the configured interpreter; `git` is found with
`shutil.which` once. Output capture is bounded while reading, not after, so a process printing
gigabytes cannot exhaust memory.

### `services/filesystem.py`

`walk_project` is an iterative depth-first walk over `os.scandir`, sorted for stable output. It never
follows symlinks, skips excluded and blocked directories, counts unreadable entries instead of
failing, and stops at `max_scanned_files`. `inspect_project`, `search_codebase`, and the health
summary all use it, so the same exclusions apply everywhere.

### `services/git_service.py`

Every Git call goes through `run_git`, which adds hardening options before the subcommand:

```text
git -c core.fsmonitor=false -c log.showSignature=false -c color.ui=false --no-pager
    --no-optional-locks [-c filter.<name>.clean= -c filter.<name>.smudge= ...] <subcommand>
```

and runs with `GIT_TERMINAL_PROMPT=0`, `GIT_OPTIONAL_LOCKS=0`, `LC_ALL=C`. Output formats are chosen
for parsing: porcelain v2 with NUL separators for status, `\x1f`/`\x1e` separators for log, and
`--numstat -z` for diff statistics. Parsers raise on malformed input rather than silently skipping
records.

### `services/test_runner.py`, `dependency_service.py`, `quality_analyzer.py`

Each produces one output model. The dependency parser reads TOML with the standard library's
`tomllib` and parses requirement strings with `packaging`; it never installs or resolves anything.
The quality analyzer is a table of `QualityCheck` entries, each a function returning evidence or a
finding, so adding a check is adding a row.

### `services/health.py`

`build_health_report` runs each section through `SectionRunner`. A section that raises
`DevOpsMCPError` (for example, the project is not a Git repository) becomes an entry in
`unavailable` with the error code and message, and the rest of the report is still produced. Fact
builders turn section results into plain sentences in `observed_facts`; `build_recommendations`
produces `recommendations`, each tagged with the evidence it is `based_on`.

## Concurrency

The SDK runs synchronous tool functions on worker threads, so two calls can run at once. Services are
stateless apart from the test-run lock, and `PathGuard` and `ProcessRunner` hold only immutable
settings. Test runs are serialized because two pytest runs in one project can interfere through
shared files.

## Transports

| Transport | Started by | Who can connect | Notes |
| --- | --- | --- | --- |
| stdio (default) | The host launches `devops-mcp serve` as a child | Only the parent process | No network, no port, no authentication needed |
| Streamable HTTP | The user runs `serve --transport streamable-http` | Any local process that can reach the port | Loopback only; `Host` header checked by the SDK; no authentication |

In stdio mode stdout is reserved for JSON-RPC, so all logging goes to stderr.

## Dashboard

`devops-mcp ui` adds a browser front end without changing the server. It is an MCP client:

```text
Page (static JS) ──HTTP /api/*──▶ ui/app.py ──▶ ui/session.py (mcp.Client)
                                                     │ RecordingTransport ─▶ WireLog
                                                     ▼
                                      devops-mcp serve (subprocess, stdio)
```

`DashboardSession` holds the client open in a background task, so one server process serves many
page actions, and switching projects stops one subprocess and starts another. Details:
[DASHBOARD.md](DASHBOARD.md).

## Testing strategy

| Level | Location | What it proves |
| --- | --- | --- |
| Unit | `tests/unit/` | Each service against real temporary directories and real Git repositories |
| In-process MCP | `tests/integration/test_mcp_server.py` | Discovery, schemas, annotations, error mapping through the SDK `Client` |
| Subprocess stdio | `tests/integration/test_stdio_transport.py` | The installed entry point works over a real pipe |
| Dashboard | `tests/integration/test_dashboard.py` | The web API's guards, a live stdio session, wire recording, project switching, cleanup |
| End to end | `tests/integration/test_demo.py` | The full demo, including test execution, passes and cleans up |

Security tests are written as attacks: traversal strings, symlinks out of the root, case variants of
secret names, malicious Git configuration that would run a script, processes that print 20 MB or
never exit.
