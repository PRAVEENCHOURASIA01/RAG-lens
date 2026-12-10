# Design decisions

Each entry states the decision, the alternatives considered, and why. Where a decision has a cost,
the cost is stated.

## 1. Typed tools instead of a general shell tool

**Decision:** ten narrow tools with schemas; no `run_command`.

**Alternatives:** a `run_command(cmd)` tool with an allowlist of command prefixes; a shell inside a
container.

**Why:** a shell tool's security depends on parsing shell syntax correctly, and allowlists of command
prefixes are routinely bypassed (`git -c core.pager=... log`, `pytest -p malicious_plugin`, `$(...)`).
Narrow tools also give the model better descriptions and give the host meaningful annotations.

**Cost:** every new capability needs code. That is intended.

## 2. The official MCP Python SDK (`MCPServer`)

**Decision:** use `mcp` 2.x and its high-level `MCPServer` API.

**Alternatives:** the SDK's low-level `Server`; a third-party framework; hand-written JSON-RPC.

**Why:** the high-level API generates input and output schemas from type hints, validates arguments,
runs synchronous tools on worker threads, and supports both the 2026-07-28 protocol and the older
`initialize` handshake. Hand-written JSON-RPC would mean re-implementing transport and version
negotiation and getting them subtly wrong.

**Cost:** SDK 2.x renamed `FastMCP` to `MCPServer` and moved the wire types to `mcp-types`, so most
tutorials online show older imports. The version is pinned to `>=2.3.0,<3`.

## 3. Services do not import MCP

**Decision:** `services/` is plain Python; `tools/` adapters are a few lines each.

**Why:** the logic can be unit-tested without a protocol session, the demo and any future CLI can
reuse it, and a protocol change touches only the adapters. It also makes the security-relevant code
easier to review because it is not mixed with registration code.

## 4. Two choke points: `PathGuard` and `ProcessRunner`

**Decision:** every caller path goes through `PathGuard.resolve`; every subprocess goes through
`ProcessRunner.run`. Ruff's `S603` rule is enabled everywhere except `process.py`, so lint fails if
`subprocess` is used anywhere else.

**Why:** reviewers can verify two classes instead of every call site, and the lint rule keeps it true
as the code grows.

## 5. Resolve, then check containment, then check existence

**Decision:** `(root / path).resolve()` followed by `is_relative_to(root)`, before any existence
check.

**Alternatives:** string checks for `..`; `os.path.commonprefix`; checking existence first.

**Why:** string checks miss symlinks and encodings. `commonprefix` treats `/project-evil` as inside
`/project`. Checking existence first would tell a caller whether `/etc/shadow` exists. Resolving
first means symlinks are followed to their real target, and the target is what gets checked.

**Cost:** a time-of-check to time-of-use race remains if files change between check and open.
`O_NOFOLLOW` closes it for the final path component only. See [SECURITY.md](SECURITY.md).

## 6. Case-insensitive blocklist

**Decision:** names are compared with `casefold()` on every platform.

**Why:** found in the security audit. On macOS's default filesystem, `.ENV` opens `.env`, and a
case-sensitive blocklist let it through. Matching case-insensitively everywhere costs nothing and
removes a platform-specific hole.

## 7. Blocklist that cannot be loosened by configuration

**Decision:** `blocked_path_patterns` is not read from the environment; `excluded_dir_patterns` can
only be extended.

**Why:** configuration is a common target. A prompt-injected model cannot change the environment,
but a careless setup script can. Keeping the secret list fixed means there is no setting to get
wrong.

## 8. pytest only, through `python -m pytest`

**Decision:** one test runner, a fixed argument list, the caller can choose only a path and a
timeout.

**Alternatives:** configurable test commands (`npm test`, `make test`); passing extra pytest
arguments.

**Why:** a configurable command is a shell tool by another name. Extra pytest arguments allow `-p`
(load a plugin), `--rootdir`, or `-c` (another config file). `python -m pytest` runs the configured
interpreter rather than whatever `pytest` is first on `PATH`.

**Cost:** non-Python projects cannot run tests through the server.

## 9. Disable Git's code-execution hooks per call

**Decision:** pass `-c core.fsmonitor=false`, `--no-ext-diff`, `--no-textconv`, and empty
`filter.<name>.clean`/`smudge` overrides for each filter defined in the repository.

**Alternatives:** trust the repository; use a Git library such as `pygit2` or `dulwich`.

**Why:** a cloned repository's `.git/config` can name programs that Git runs during `status` and
`diff`. The audit confirmed `core.fsmonitor`, `diff.external`, and filter drivers all executed
without these flags. Command-line `-c` options override repository configuration. A pure-Python Git
library would avoid this class of problem but adds a large dependency and differs from the user's
real `git` in edge cases.

**Cost:** Git LFS content is not smudged; diffs show pointer files.

## 10. Bounded capture while reading, not after

**Decision:** reader threads drain each pipe into a `BoundedBuffer` that keeps the first or last N
bytes.

**Alternatives:** `subprocess.run(capture_output=True)` then truncate; read with `communicate()`.

**Why:** `capture_output` holds all output in memory before you can truncate it. A test that prints
in a loop could exhaust the server's memory. The first version did exactly that; the audit replaced
it.

## 11. Keep the tail for pytest, the head for Git

**Why:** pytest prints the failure details and the summary line last. Diffs and logs are most useful
from the start, and parsers need complete leading records. `complete_records` drops a record cut in
half by truncation so parsers never see a partial one.

## 12. Kill the process group on timeout

**Decision:** start subprocesses with `start_new_session=True` and send `SIGKILL` to the group.

**Why:** pytest may start its own children (for example `pytest-xdist` workers or a test that
launches a server). Killing only the parent would leave them running and holding the pipes open.

**Cost:** POSIX only. Windows is not supported.

## 13. Errors as data with stable codes

**Decision:** services raise `DevOpsMCPError(ErrorCode, message)`; adapters convert to `ToolError`,
which MCP returns as a result with `isError: true`.

**Alternatives:** return error objects inside successful results; let exceptions become JSON-RPC
errors.

**Why:** the MCP specification says tool execution failures should be results the model can see, so
it can correct a path or ask the user. A stable code prefix lets tests, hosts, and models branch on
the failure type without parsing prose. Messages are written so they never contain absolute paths or
file contents.

## 14. Partial results over all-or-nothing

**Decision:** the health report runs each section independently and lists failures in
`unavailable`. Dependency parsing records malformed files in `sources` and continues.

**Why:** a project without Git is still worth reporting on. One bad `requirements-dev.txt` should not
hide `pyproject.toml`.

## 15. Facts and recommendations in separate fields

**Why:** models summarizing a report tend to blend measurements and advice. Separating
`observed_facts` from `recommendations`, and tagging each recommendation with what it is
`based_on`, lets the host or the model attribute claims correctly.

## 16. Structured output models for every tool

**Decision:** every tool returns a Pydantic model, which becomes its `outputSchema`.

**Why:** clients get a contract instead of free text, and the test suite can assert on fields. The
SDK also sends a JSON text rendering for hosts that only handle text.

## 17. stdio by default; HTTP loopback-only, no auth

**Decision:** stdio is the default. Streamable HTTP is available but the CLI refuses non-loopback
hosts.

**Why:** with stdio, only the parent process can talk to the server, so no authentication is needed.
Adding OAuth for HTTP would be the right answer for a remote server, but it is a large feature with
its own risks, and this project is local-first. Refusing to bind publicly is a safe default; the
limitation is documented rather than hidden.

## 18. Settings as a frozen Pydantic model with upper bounds

**Why:** one validated object built at startup means invalid configuration fails immediately with a
clear message rather than at the first tool call. Upper bounds stop a typo such as an extra zero
from turning a limit into no limit.

## 19. Refuse the home directory as a root

**Why:** found in the audit. A root of `/Users` exposes every user's files and `~/.ssh` through
`search_codebase`, since the blocklist covers names, not locations. A project root is supposed to be
a project.

## 20. The demo talks to a real subprocess over stdio

**Alternatives:** call service functions directly; use the in-process client.

**Why:** a demo that skips the transport proves less. Running `devops-mcp serve` as a child and using
the SDK's stdio client exercises the same path a host uses. The deterministic Git identity and dates
make the output reproducible enough to document exactly.

## 21. No comments in source code

**Decision:** enforced by `scripts/check_no_comments.py` in CI.

**Why:** a project requirement. It pushes explanations into names, small functions, docstrings for
public APIs, tests, and these documents. A side effect is that lint suppressions cannot hide in
`# noqa` comments; they are all in `pyproject.toml`, where they are visible.

**Cost:** some reasoning that would sit naturally next to the code lives in these documents instead.

## 22. uv, Ruff, mypy strict, and real Git in tests

**Why:** uv gives a lockfile and reproducible environments with one tool; Ruff replaces several
linters and includes the Bandit security rules (`S`); strict mypy catches `None` handling mistakes in
parsers. Tests use real temporary Git repositories because mocking Git would hide exactly the
behaviours (configuration, output formats, hooks) that matter for security.

## 23. A dashboard that is a real MCP client

**Decision:** `devops-mcp ui` serves a local page through Starlette and Uvicorn. Behind it, one
`mcp.Client` talks to a `devops-mcp serve` subprocess over stdio, and a transport wrapper records
every JSON-RPC message for the Live protocol page.

**Alternatives:** call the service functions directly from the web server; connect to the server
in-process; build the page with React and a bundler.

**Why:** a dashboard that skips MCP would show the services, not the protocol, and could drift from
what AI hosts see. Using the stdio subprocess means the page exercises exactly the path Claude
Desktop uses, and the recorded messages are the real wire traffic. The page is plain JavaScript
modules with no build step, so it needs no Node.js, works offline, and adds no npm supply chain.
Starlette and Uvicorn were already installed by the MCP SDK, so the lockfile gained no packages.

**Cost:** a second process and a local web server. The web server is a new attack surface, handled by
binding to loopback, checking `Host` and `Origin`, and requiring a per-launch key; see
[DASHBOARD.md](DASHBOARD.md#security).

## Rejected ideas

| Idea | Why not |
| --- | --- |
| Write tools (`apply_patch`, `write_file`) | Changes the threat model from disclosure to modification; out of scope |
| Regex search | Catastrophic backtracking is a denial-of-service risk; literal search covers most needs |
| Semantic or vector search | Needs a model or index; conflicts with offline and no-dependency goals |
| Running `pip install` for missing dependencies | Executes arbitrary package code and needs the network; explicitly excluded |
| Multiple projects per server | One root per process keeps the boundary obvious; run several servers instead |
| Docker sandbox built in | Adds a heavy dependency; documented as the way to isolate test execution instead |
| A React or Vite dashboard | Needs Node.js and an npm dependency tree for a page that plain modules handle; conflicts with offline use |
| A dashboard reachable from other machines | It can run project tests and read project files; it binds to loopback only, with no option to change it |
