# Dashboard

The dashboard is a local web page for seeing and controlling DevOps MCP without typing commands. It
is an **MCP client**, like Claude Desktop or VS Code: it starts the real `devops-mcp serve` process
and talks to it over stdio. Every number on the page comes from a real tool call. Nothing is mocked
or recorded in advance.

![Overview page](images/dashboard-overview.jpg)

## Opening it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and `git` installed once.
The first start downloads Python packages, so it needs internet access that one time.

| How | What to do |
| --- | --- |
| macOS, no terminal | Double-click `Open Dashboard.command` in the project folder |
| Linux | Run `./open-dashboard.sh`, or open it from a file manager that runs scripts |
| Any terminal | `uv run devops-mcp ui` |

A browser tab opens at `http://127.0.0.1:8765/`. If that port is busy, the next free one up to
8784 is used and printed. Keep the window that started it open; closing it or pressing Ctrl+C stops
the dashboard and the server process.

Options for `devops-mcp ui`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--project-root PATH` | none | Open this project. Without it, a fresh copy of the sample project is opened |
| `--port N` | `8765` | First port to try |
| `--no-browser` | off | Do not open a browser tab |

Windows is not supported, for the same reason the server is not: process-group handling and
`O_NOFOLLOW` are POSIX features.

## The pages

| Page | What it shows | MCP method behind it |
| --- | --- | --- |
| Overview | Health report as cards: files, languages, branch, latest commit, tests, quality, dependencies, observed facts, recommendations | `tools/call` → `generate_project_health_report`, `run_project_tests` |
| Tools | All ten tools. Forms are generated from each tool's JSON Schema; each result has a readable view, the raw response, and the exact JSON-RPC messages | `tools/call` |
| Resources | The three `project://` resources | `resources/read` |
| Prompts | The two prompt templates, rendered with your arguments | `prompts/get` |
| Live protocol | Every JSON-RPC message between the dashboard and the server, newest first, with filtering | all of them |
| Security lab | Eight hostile requests (path traversal, absolute paths, `.env`, `.ENV`, `.git/config`, schema limits, an unknown `run_shell` tool, searching for a secret) and whether each was refused with the expected error code | `tools/call` |
| Connect an AI | Generated configuration for Claude Desktop, VS Code, and Claude Code for the open project | none; uses `client-config` logic |
| How it works | The request path from the page to the project, and the server's own instructions | none |

The sample project is a disposable copy with a planted bug, so the Overview shows one failing test,
the Tools page shows the diff that caused it, and the Security lab can prove that the placeholder
secret in its `.env` is never returned.

![Security lab](images/dashboard-security-lab.jpg)

## How it is built

```text
Browser page ──HTTP, 127.0.0.1 only──▶ devops-mcp ui (Starlette + Uvicorn)
                                          │  DashboardSession owns one mcp.Client
                                          │  RecordingTransport copies each message into WireLog
                                          ▼
                                   devops-mcp serve (subprocess) ──stdio JSON-RPC──
```

| Module | Responsibility |
| --- | --- |
| `ui/runner.py` | Finds a free loopback port, starts Uvicorn, opens the browser |
| `ui/app.py` | Routes, request models, and `LoopbackGuard` |
| `ui/session.py` | Starts and stops the server subprocess, switches projects, makes calls, deletes sample copies |
| `ui/wire.py` | `RecordingTransport` wraps the SDK's stdio transport; `WireLog` keeps the last 1,000 messages |
| `ui/static/` | HTML, CSS, and JavaScript modules. No framework, no build step, no external fonts or CDNs |

The page has no build step and no npm dependencies. It works offline once Python packages are
installed.

## Security

The dashboard adds a web server, so it adds attack surface. These controls are in `LoopbackGuard`:

| Threat | Control |
| --- | --- |
| Another machine on the network | Uvicorn binds to `127.0.0.1` only; there is no option to change it |
| DNS rebinding from a malicious website | Requests whose `Host` header is not `127.0.0.1:<port>` or `localhost:<port>` get 421 |
| Another website calling the API from your browser | Every `/api/` request needs a random key generated at launch and embedded only in the page; a foreign `Origin` gets 403; POST bodies must be JSON |
| Script injection through repository content | The page builds every element with `textContent`, never `innerHTML`; a Content-Security-Policy allows scripts and styles only from the dashboard itself |
| Oversized requests | Bodies over 1 MB are refused; request models forbid unknown fields |

Residual risks, stated plainly:

- **Any program running as your user can read the launch key** from the page, the same way it could
  read your files. The key protects against websites, not local malware.
- The dashboard can open **any folder your user can read**, except the disk root and your home
  folder. That is the purpose of the project picker. The server still confines each session to the
  one folder chosen.
- **Run tests executes the project's code.** It has the same limits as `run_project_tests`, and it is
  not an operating-system sandbox. Only use it on projects you trust.
- Recorded messages contain project content and stay in memory while the dashboard runs. They are
  never written to disk.

## What has and has not been verified

| Claim | Status |
| --- | --- |
| Every page, in dark and light themes, at 1440×900 and at a 375 px mobile width | Verified on macOS in the Chromium-based browser built into the Claude desktop app |
| Safari, Firefox, Chrome | **Not verified** |
| `open-dashboard.sh` starts the dashboard; Ctrl+C stops the server and deletes the sample copy | Verified on macOS from a terminal |
| Double-clicking `Open Dashboard.command` in Finder | **Not verified**. macOS may ask for confirmation, especially if the project was downloaded as a ZIP rather than cloned |
| Linux | Backend tests run in CI on Ubuntu; the page itself has not been opened on Linux |
| Host and origin checks, launch key, sample cleanup, project switching | Covered by `tests/integration/test_dashboard.py` |
