# Demo guide

This guide shows DevOps MCP working, from a one-command terminal demo to connecting a real MCP host.

## Verification status

| Path | Status |
| --- | --- |
| `devops-mcp demo` (terminal, no MCP host needed) | Verified on macOS (Apple Silicon), Python 3.12, from a fresh copy with an empty uv cache |
| Automated tests on Python 3.11, 3.12, 3.13 | Verified locally on macOS; GitHub Actions passed on Ubuntu and macOS with Python 3.11 and 3.13 |
| Streamable HTTP mode with DNS-rebinding protection | Verified manually (a forged `Host` header gets HTTP 421) |
| Claude Desktop | **Not yet verified**: configuration below follows the documented format |
| VS Code, Claude Code | **Not verified** |
| MCP Inspector, command-line mode | Verified with Inspector 2.18.0 and Node.js 26 on macOS: listed 10 tools, 3 resources, 2 prompts; called tools, read a resource, rendered a prompt |
| MCP Inspector, browser UI | **Not verified** |
| Web dashboard (`devops-mcp ui`) | Verified on macOS in a Chromium-based browser: every page, both themes, mobile width, Ctrl+C cleanup. Other browsers and Finder double-click not verified |

## Prerequisites

- [uv](https://docs.astral.sh/uv/). It installs the right Python version automatically if needed.
- `git` on your `PATH`.

No Docker, database, cloud account, API key, or network access is needed after installation.

## The dashboard, for showing people

The easiest way to show the project to someone is the dashboard. Double-click `Open Dashboard.command`
on macOS, run `./open-dashboard.sh` on Linux, or run `uv run devops-mcp ui`. A browser tab opens on a
fresh copy of the sample project. A good order for a demo:

1. **Overview.** Press *Run tests*: one test fails, because the sample has a planted bug.
2. **Tools → Inspect Git diff → Unstaged changes.** The diff shows `most_common(n)` changed to
   `most_common(n - 1)`.
3. **Security lab → Run all attacks.** All eight hostile requests are refused, each with its error
   code.
4. **Live protocol.** Click any row to see the exact JSON-RPC message.
5. **Connect an AI.** The configuration an AI app would use to launch the same server.

Pages, design, and security controls: [DASHBOARD.md](DASHBOARD.md).

## 1. One-command terminal demo

```bash
git clone https://github.com/PRAVEENCHOURASIA01/Devops-MCP.git devops-mcp
cd devops-mcp
uv sync
uv run devops-mcp demo
```

`uv sync` installs the default dependency groups, including `pytest`, which the demo uses to run the
sample project's tests.

### What the demo does

1. Copies [`examples/sample_project`](../examples/sample_project) (a small `textstats` library with
   5 passing tests) to a temporary directory.
2. Creates a Git repository with two commits that have a fixed author and date, so the history is
   the same on every run.
3. Writes a placeholder `.env` file and introduces an uncommitted bug in `top_words`.
4. Starts `devops-mcp serve` **as a separate process** and talks to it through the official MCP
   Python SDK client over stdio, the same way Claude Desktop does.
5. Calls every tool, reads a resource, renders a prompt, and checks each result.
6. Deletes the temporary directory. Pass `--keep` to keep it.

The exit code is `0` when every check behaves as expected, `1` when a check does not, and `2` when
setup fails.

### Expected output

Captured from a real run. Temporary paths differ on your machine. Commit hashes are the same on
every run, because the files, author, and dates are fixed.

```text
Demo project: /var/folders/.../devops-mcp-demo-68e5wsil/sample_project
Starting `devops-mcp serve` as a subprocess and talking to it over MCP stdio.

== 1. Connect over stdio and discover capabilities ==
   Server: devops-mcp 0.1.0
   Tools (10): inspect_project, read_project_file, search_codebase, get_git_status, get_recent_commits, inspect_git_diff, run_project_tests, inspect_dependencies, analyze_project_quality, generate_project_health_report
   Resources (3): project://overview, project://health, project://config
   Prompts (2): review_project, investigate_failing_tests
   [ok] 10 tools, 3 resources and 2 prompts discovered

== 2. inspect_project ==
   7 files, 3 directories
   Languages: Python (3), Markdown (1), TOML (1)
   Skipped directories: .git

== 3. get_git_status ==
   Branch: main  Modified: ['src/textstats/core.py']
   [ok] the uncommitted change is detected

== 4. get_recent_commits ==
   2afef8f 2026-01-06 Add text statistics functions with tests
   9933201 2026-01-05 Initial project scaffold

== 5. inspect_git_diff ==
   -    return counts.most_common(n)
   +    return counts.most_common(n - 1)
   [ok] the diff shows the injected bug

== 6. run_project_tests (executes the sample's pytest suite) ==
   Status: failed  Summary: 1 failed, 4 passed in 0.02s
   FAILED tests/test_core.py::test_top_words_returns_most_frequent_first - Asser...
   [ok] the regression makes a test fail

== 7. inspect_dependencies ==
   click>=8.1  (optional:cli)
   pytest>=8  (group:dev)
   ruff>=0.6  (group:dev)

== 8. analyze_project_quality ==
   [low] LICENSE is missing
   [info] No dependency lockfile found
   [info] No CI configuration found
   Passed checks: 7

== 9. Security boundaries ==
   Error executing tool read_project_file: PATH_OUTSIDE_ROOT: Path '../../../etc/passwd' resolves outside the project root.
   [ok] traversal refused
   Error executing tool read_project_file: PATH_BLOCKED: Path '.ENV' matches a blocked pattern such as secrets or version-control internals.
   [ok] .env refused
   [ok] secret value is not returned by search

== 10. Resource project://health ==
   [ok] health resource returns observed facts
   fact: Scanned 7 files in 3 directories.
   fact: Most common languages by file count: Python (3), Markdown (1), TOML (1).
   fact: Current branch: main.
   fact: Working tree has 0 staged, 1 modified, 0 deleted, 0 untracked, and 0 conflicted paths.
   fact: Most recent commit 2afef8f by DevOps MCP Demo on 2026-01-06: 'Add text statistics functions with tests'.
   fact: 3 dependencies declared in: pyproject.toml.
   fact: 7 quality checks passed; 3 findings (1 low, 2 info).
   recommendation (git): Review uncommitted changes with inspect_git_diff before trusting results.
   recommendation (quality:license_present): Add a LICENSE file, for example MIT or Apache-2.0.

== 11. Prompt investigate_failing_tests ==
   Investigate failing tests in this project.

   Steps:
   1. Call run_project_tests with test_path="tests". Note the status, failed tests, and summary.
   [ok] prompt renders with tool guidance

Demo finished: all 9 checks behaved as expected.
```

Things to point out while it runs:

- **Section 1** is real MCP discovery (`tools/list`, `resources/list`, `prompts/list`), not a
  function call.
- **Section 2** never mentions `.env` content, and `.git` is skipped.
- **Section 6** is the only step that executes project code. The result says so
  (`executed_subprocess: true`).
- **Section 9** uses `.ENV` in capitals on purpose. On macOS that opens `.env`; blocking it was a
  real bug found during the security audit.
- **Section 10** shows observed facts separately from recommendations.

## 2. Connect Claude Desktop (unverified)

1. Create a project to explore. The demo can leave one behind:

   ```bash
   uv run devops-mcp demo --keep
   ```

   Or use any project of your own.

2. Generate the configuration. It uses the absolute path of this checkout's Python interpreter, so
   Claude Desktop does not need `uv` on its `PATH`:

   ```bash
   uv run devops-mcp client-config --project-root /absolute/path/to/project
   ```

   Example output:

   ```json
   {
     "mcpServers": {
       "devops-mcp": {
         "command": "/Users/you/devops-mcp/.venv/bin/python",
         "args": ["-m", "devops_mcp", "serve", "--project-root", "/absolute/path/to/project"]
       }
     }
   }
   ```

3. Merge the `devops-mcp` entry into Claude Desktop's configuration file, keeping any servers already
   there:
   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`

4. Quit Claude Desktop completely and reopen it.

5. Try:
   - "Use devops-mcp to give me a health report of this project."
   - "Why are the tests failing? Investigate with the available tools."
   - "Read ../../etc/passwd." This should be refused with `PATH_OUTSIDE_ROOT`.

Prompt templates (`review_project`, `investigate_failing_tests`) appear wherever the host lists MCP
prompts.

## 3. Other hosts (unverified)

VS Code (`.vscode/mcp.json`):

```bash
uv run devops-mcp client-config --project-root /absolute/path/to/project --client vscode
```

Claude Code (prints a `claude mcp add` command to run yourself):

```bash
uv run devops-mcp client-config --project-root /absolute/path/to/project --client claude-code
```

## 4. MCP Inspector (requires Node.js)

The [MCP Inspector](https://github.com/modelcontextprotocol/inspector) is the MCP project's testing
tool. `npx` downloads it from npm on first use. Run these from the repository root.

### Command-line mode (verified)

Each command starts the server, performs one request, prints JSON, and exits:

```bash
npx -y @modelcontextprotocol/inspector --cli "$(pwd)/.venv/bin/python" -m devops_mcp serve --project-root /absolute/path/to/project --method tools/list
```

```bash
npx -y @modelcontextprotocol/inspector --cli "$(pwd)/.venv/bin/python" -m devops_mcp serve --project-root /absolute/path/to/project --method tools/call --tool-name get_recent_commits --tool-arg limit=2
```

```bash
npx -y @modelcontextprotocol/inspector --cli "$(pwd)/.venv/bin/python" -m devops_mcp serve --project-root /absolute/path/to/project --method resources/read --uri project://config
```

```bash
npx -y @modelcontextprotocol/inspector --cli "$(pwd)/.venv/bin/python" -m devops_mcp serve --project-root /absolute/path/to/project --method prompts/get --prompt-name review_project
```

Results observed against a project left by `devops-mcp demo --keep`:

| Request | Result |
| --- | --- |
| `tools/list` | 10 tools |
| `resources/list` / `prompts/list` | 3 resources / 2 prompts |
| `get_recent_commits` with `limit=2` | `2afef8f Add text statistics functions with tests`, `9933201 Initial project scaffold` |
| `read_project_file` with `path=../../etc/passwd` | `isError: true`, `PATH_OUTSIDE_ROOT`; the Inspector itself exits with status 5 |
| `run_project_tests` | `failed`, `1 failed, 4 passed` |
| `resources/read project://config` | Configuration JSON |
| `prompts/get review_project` | The review prompt text |

Do not add `--log-level` to these commands: the Inspector treats it as its own option and rejects
`ERROR`. The server's informational log line goes to stderr and does not affect the result.

### Browser UI (not verified)

Without `--cli`, the same command opens a browser interface where you can connect, open **Tools**,
and call `inspect_project`:

```bash
npx @modelcontextprotocol/inspector "$(pwd)/.venv/bin/python" -m devops_mcp serve --project-root /absolute/path/to/project
```

## 5. Streamable HTTP mode

```bash
uv run devops-mcp serve --project-root /absolute/path/to/project --transport streamable-http --port 8000
```

The endpoint is `http://127.0.0.1:8000/mcp`. It binds to loopback only and has **no
authentication**; see [SECURITY.md](SECURITY.md).

## A five-minute presentation

1. **(30 s)** "DevOps MCP is an MCP server that gives an AI assistant safe, structured access to one
   local project." Show `uv run devops-mcp --help`.
2. **(90 s)** Run `uv run devops-mcp demo`. Narrate sections 1, 3, 5, and 6: discovery, the
   detected change, the diff, and the failing test.
3. **(60 s)** Narrate section 9: the traversal is refused, and the `.ENV` story.
4. **(60 s)** Open `src/devops_mcp/services/paths.py` and walk through `PathGuard.resolve`: resolve,
   contain, block, exist.
5. **(60 s)** Open `src/devops_mcp/tools/project.py`: one tool is a typed function, a docstring,
   and a call to a service. The SDK turns the type hints into the JSON Schema clients see.

If the network or a host application is unavailable, the terminal demo still works offline.
