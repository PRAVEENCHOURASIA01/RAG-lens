# Contributing

## Setup

```bash
uv sync
```

This creates `.venv` with the runtime dependencies and the `dev` group (pytest, Ruff, mypy), using
the versions pinned in `uv.lock`. Do not install packages with `pip` into this environment; add them
with `uv add` (runtime) or `uv add --dev` (tooling) so the lockfile stays accurate.

## Checks

Run all of these before opening a pull request. CI runs the same commands.

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run python scripts/check_no_comments.py
uv run pytest
```

To run the tests on another Python version without disturbing `.venv`:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/devops-mcp-py313 uv run --locked --python 3.13 pytest
```

## Project rules

### No comments in source code

Python files in `src`, `tests`, `scripts`, and `examples` contain no `#` comments, including
`# noqa`, `# type: ignore`, and `TODO`. `scripts/check_no_comments.py` enforces this with the
`tokenize` module, so `#` inside strings is fine.

Explain intent through names, small functions, and tests. Docstrings are allowed where they describe
a public API or an MCP tool, because MCP sends tool docstrings to the model as the tool description.

Because suppression comments are not allowed, lint exceptions live in `pyproject.toml` under
`[tool.ruff.lint.per-file-ignores]`, where they are visible and reviewed.

The same rule applies to the dashboard's HTML, CSS, and JavaScript in `src/devops_mcp/ui/static/`.
The script only parses Python, so reviewers check those files. Build page elements with the `h()`
helper in `dom.js`, which uses text nodes; never assign `innerHTML`.

### Layering

- `services/` holds the logic and does not import `mcp`. Services raise `DevOpsMCPError` with an
  `ErrorCode`.
- `tools/`, `resources/`, and `prompts/` adapt services to MCP. They validate inputs with
  `Annotated[..., Field(...)]` and convert errors with `tool_errors()` or `resource_errors()`.
- Every filesystem path from a caller goes through `PathGuard`.
- `subprocess` is used only in `services/process.py`. Ruff's `S603` rule is allowed only for that
  file, so a new `subprocess` call anywhere else fails lint.

### Adding a tool

1. Add an output model to `models.py`. Its fields become the tool's `outputSchema`.
2. Implement the logic as a function in a service module that takes a `ServiceContext`.
3. Register a thin adapter in a `tools/` module with a title, the right annotations (`READ_ONLY` or
   `EXECUTES_PROJECT_CODE`), bounded inputs, and a docstring written for the model.
4. Add unit tests for the service, including the failure paths, and extend
   `tests/integration/test_mcp_server.py` so the tool count and schema checks still hold.
5. Document it in `docs/TOOL_REFERENCE.md`.

A new tool must not accept a command, an executable name, a shell fragment, or an absolute path.

### Tests

- Unit tests use real temporary directories and real Git repositories (`tests/support.py`), not
  mocks of the filesystem or Git.
- Security fixes need a test that fails without the fix. Check this by reverting the fix locally.
- Do not write results into documentation that you have not produced by running the command.

### Errors

Error messages may reach the model and the user. Include the relative path and the reason, never the
absolute project root, environment values, or file contents. `safe_git_message` in
`services/git_service.py` shows how Git errors are cleaned.

## Commits

Use the imperative mood and explain why in the body. Keep unrelated changes in separate commits.

## Reporting security issues

Do not open a public issue. See [docs/SECURITY.md](docs/SECURITY.md#reporting-a-vulnerability).
