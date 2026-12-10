# Troubleshooting

Start with the demo. If `uv run devops-mcp demo` exits `0`, the server, SDK, Git, and pytest all work
on this machine, and the problem is in the host configuration or the target project.

## Startup

### `devops-mcp: INVALID_CONFIGURATION: No project root configured.`

Pass `--project-root /path` or set `DEVOPS_MCP_PROJECT_ROOT`. The exit code is 2.

### `INVALID_CONFIGURATION: project_root: ...`

| Message contains | Cause | Fix |
| --- | --- | --- |
| `project root does not exist` | The path is wrong, or relative to a different working directory | Use an absolute path |
| `project root is not a directory` | The path is a file | Point at the project directory |
| `the filesystem root cannot be used` | `/` was given | Choose a project directory |
| `home directory or a directory containing it` | `~`, `/Users`, or `/home` was given | Choose a project directory inside your home directory |

### `INVALID_CONFIGURATION: <field>: Input should be ...`

A `DEVOPS_MCP_*` variable has a value outside its range or of the wrong type, for example
`DEVOPS_MCP_MAX_FILE_BYTES=abc`. Unset it or fix the value.

### `HTTP mode has no authentication and only binds to loopback addresses.`

`--host` was not `127.0.0.1`, `localhost`, or `::1`. This is deliberate. To reach the server from
another machine, put it behind an authenticating reverse proxy, and read the
[security notes](SECURITY.md) first.

### The server starts but seems to hang

That is normal in stdio mode: it is waiting for an MCP client on stdin. Press Ctrl+C. To check it
responds, run the demo, or send one request by hand (see [MCP_PROTOCOL.md](MCP_PROTOCOL.md)).

### `Address already in use` in HTTP mode

Another process has the port. Use `--port 8001`, or find it with `lsof -i :8000`.

## Host applications

### The server does not appear in the host

1. Validate the JSON in the host's configuration file. A trailing comma makes the whole file invalid.
2. Use absolute paths for `command` and `--project-root`. Desktop applications do not start in your
   project directory and on macOS do not inherit your shell's `PATH`, so `uv` or `python` may not be
   found. `devops-mcp client-config` prints the absolute interpreter path for this reason.
3. Quit the host completely and reopen it. Closing the window is often not enough.
4. Run the exact `command` and `args` from the config in a terminal. If it exits immediately, the
   error is on stderr.
5. Check the host's MCP logs. For Claude Desktop on macOS they are usually in
   `~/Library/Logs/Claude/` (not verified for every version).

### The host reports a JSON or parse error from the server

Something wrote to stdout that was not a protocol message. DevOps MCP logs only to stderr, so look
for a wrapper script, a `.pth` file, or a `sitecustomize.py` in the environment that prints on
startup.

### The host connects, but the model never uses the tools

Ask explicitly ("use the devops-mcp tools to ..."). Hosts differ in how they present tools, and some
require you to enable each server per conversation.

### The host asks for confirmation before every call

Hosts decide this. The read-only tools carry `readOnlyHint: true`, which some hosts use to skip
confirmation; `run_project_tests` is marked destructive so that a host asks.

## Tool results

### `PATH_BLOCKED` for a file I want the assistant to read

The file name matches a secret or version-control pattern such as `.env`, `*.key`, or `.git`. This
cannot be turned off through configuration, because a model can be tricked into reading such files.
Copy the non-secret parts into another file if the assistant needs them.

### `PATH_OUTSIDE_ROOT` for a path inside the project

The path is, or passes through, a symlink that points outside the project root. The server resolves
symlinks before checking containment.

### `FILE_TOO_LARGE`

The file is over `max_file_bytes` (1,000,000 by default). Raise `DEVOPS_MCP_MAX_FILE_BYTES`
(maximum 20,000,000), or search for the relevant part instead.

### `UNSUPPORTED_FILE_TYPE`

The file contains NUL bytes near the start or is not valid UTF-8. Only text files can be read.

### Search finds nothing in a file I can see

Check whether the file is in an excluded directory (`build`, `dist`, `node_modules`, `.venv`, ...),
has a blocked name, is larger than `max_file_bytes`, or is binary. Check `truncated` too: large
projects can hit `max_scanned_files` or `max_search_bytes` before reaching the file.

### `inspect_project` shows fewer files than exist

`scan_truncated` or `entries_truncated` is `true`. Use `subpath` to look at one directory at a time,
or raise `DEVOPS_MCP_MAX_SCANNED_FILES` / `DEVOPS_MCP_MAX_TREE_ENTRIES`.

## Git

### `NOT_A_GIT_REPOSITORY`

The project root is not inside a Git work tree. The other tools still work, and the health report
lists the Git sections as unavailable.

### `GIT_UNAVAILABLE`

`git` was not found on the server's `PATH`. Install Git. On macOS, `xcode-select --install` provides
it. If the host starts the server with a reduced `PATH`, Git may be missing only there.

### `GIT_COMMAND_FAILED` mentioning `dubious ownership`

Git refuses repositories owned by another user. If you trust the repository, add it with
`git config --global --add safe.directory /path/to/project`. The server does not do this for you.

### `GIT_COMMAND_FAILED: Refusing to run Git: a configured filter driver name cannot be disabled safely.`

The repository's configuration defines a filter driver whose name contains `=`, which the server
cannot safely override, so it refuses to run Git there. Inspect the repository's `.git/config`.

### Diffs show Git LFS pointer files

Filter drivers, including LFS, are disabled for safety. This is a known limitation.

### `PROCESS_TIMEOUT` on Git commands

Very large repositories can exceed `git_timeout_seconds` (15). Raise `DEVOPS_MCP_GIT_TIMEOUT_SECONDS`
(maximum 120).

## Tests

### `PYTEST_NOT_AVAILABLE`

The Python that runs the tests does not have pytest. By default that is the server's own
interpreter, which has pytest only if you ran `uv sync` with the default groups. For another
project, point `DEVOPS_MCP_PYTHON_EXECUTABLE` at that project's environment, for example
`/path/to/project/.venv/bin/python`, which should also have the project's dependencies.

### Tests fail with `ModuleNotFoundError` for the project's own dependencies

Same cause: the interpreter running pytest is not the project's environment. Set
`DEVOPS_MCP_PYTHON_EXECUTABLE`.

### Tests pass in my terminal but fail through the server

The server runs pytest with a minimal environment. Variables such as `DATABASE_URL` or API tokens
are not passed through, on purpose. Tests that need them will fail or skip. Make such tests skip
cleanly when the variable is missing.

### `status: timed_out`

The suite took longer than the timeout. Pass a larger `timeout_seconds` (capped by
`DEVOPS_MCP_MAX_TEST_TIMEOUT_SECONDS`, default 300), or run a subset with `test_path`.

### `TEST_RUN_IN_PROGRESS`

Only one test run is allowed at a time per server. Wait for the first to finish.

### `status: usage_error` or `no_tests_collected`

Exit code 4 usually means the project's pytest configuration has an option or plugin the
environment lacks. Exit code 5 means pytest found no tests at that path. `stdout` and `stderr` in the
result contain pytest's explanation.

## Demo

### `Demo setup failed: PATH_NOT_FOUND: The bundled sample project was not found.`

The demo needs `examples/sample_project` from the source checkout. It is not part of a wheel install.
Run it from a clone.

### The demo reports `[UNEXPECTED] pytest ran`

The environment has no pytest. Run `uv sync` (without `--no-dev`).

### The demo prints `UNEXPECTED` for another check

Something in this environment differs from the tested setup, for example a global Git configuration
that changes output. Run the demo with `--keep` and inspect the project it leaves behind. Please
report it with the full output.

## MCP Inspector

### `Invalid log level: ERROR`

The Inspector parsed `--log-level` as its own option. Remove it from the server arguments; the
server's log line goes to stderr and does not affect the Inspector's output.

### The Inspector exits with status 5 after a tool call

The tool returned `isError: true`, for example `PATH_BLOCKED`. The Inspector reports that through
its exit status; the server behaved correctly. Read the `content` text for the error code.

## Dashboard

### Double-clicking `Open Dashboard.command` does nothing or macOS refuses to open it

macOS may block scripts from downloaded ZIP files. Right-click the file, choose Open, and confirm,
or run `./open-dashboard.sh` from a terminal. This path has not been verified by the project.

### "DevOps MCP needs uv, and it is not installed"

Install uv from <https://docs.astral.sh/uv/getting-started/installation/>, then start the launcher
again. The launcher also looks in `~/.local/bin`, `~/.cargo/bin`, and Homebrew's directories.

### The dashboard opens on a port other than 8765

Another program was using 8765, so the next free port was chosen. The terminal window prints the
address. Pass `--port` to choose the first port to try.

### "The dashboard server is not reachable"

The window that started the dashboard was closed or stopped with Ctrl+C. Start it again.

### "INVALID_CONFIGURATION: ... cannot be used as a project root"

The project picker uses the same rules as `serve`: the folder must exist, and it cannot be the disk
root, your home folder, or a folder that contains your home folder.

## Development

### `scripts/check_no_comments.py` fails

A `#` comment was added to a Python file. Remove it; express the intent in a name, a docstring, or a
test. Lint suppressions belong in `pyproject.toml`.

### Ruff `S603` outside `services/process.py`

Subprocesses may only be started through `ProcessRunner`. Use it instead of `subprocess`.

### Tests behave differently on Linux and macOS

macOS filesystems are case-insensitive by default, Linux's are not. Tests involving name case must
pass on both; see `test_blocklist_is_case_insensitive` in `tests/unit/test_paths.py`.
