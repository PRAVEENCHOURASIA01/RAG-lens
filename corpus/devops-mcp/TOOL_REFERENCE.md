# Tool reference

Every tool, resource, and prompt the server exposes. Input bounds are enforced twice: they appear in
the JSON Schema the client sees, and the SDK validates arguments before the function runs. Default
limits come from `ServerSettings` and can be changed with `DEVOPS_MCP_*` variables (see the README).

## Conventions

- **Paths** are relative to the project root, at most 1024 characters, and pass through `PathGuard`.
  Absolute paths, `~`, NUL bytes, anything resolving outside the root, and blocked names are refused.
- **Blocked names** (matched case-insensitively against every path component): `.git`, `.env`,
  `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.keystore`, `id_rsa*`, `id_dsa*`, `id_ecdsa*`,
  `id_ed25519*`, `.netrc`, `.npmrc`, `.pypirc`.
- **Excluded directories** (skipped by walks and search, still readable by explicit path unless
  blocked): `.venv`, `venv`, `env`, `node_modules`, `__pycache__`, `.mypy_cache`, `.pytest_cache`,
  `.ruff_cache`, `.tox`, `.nox`, `.eggs`, `*.egg-info`, `build`, `dist`, `site-packages`, `htmlcov`,
  `.idea`, `.vscode`, `.next`, `target`, and version-control directories.
- **Truncation is always reported.** Results that can be cut short carry a `truncated` (or similarly
  named) flag.
- **Errors** are returned as tool results with `isError: true` and text beginning with a stable code,
  for example `PATH_BLOCKED: ...`. Codes are listed at the end.

| Tool | Annotations |
| --- | --- |
| `inspect_project`, `read_project_file`, `search_codebase`, `get_git_status`, `get_recent_commits`, `inspect_git_diff`, `inspect_dependencies`, `analyze_project_quality` | `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false` |
| `run_project_tests`, `generate_project_health_report` | `readOnlyHint: false`, `destructiveHint: true`, `idempotentHint: false`, `openWorldHint: false` |

---

## `inspect_project`

List files and directories with counts and detected languages.

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `subpath` | string | `"."` | ≤ 1024 chars; must be a directory |
| `max_depth` | integer or null | `max_tree_depth` (8) | 1–32, capped by `max_tree_depth` |

**Output `ProjectOverview`:** `project_name`, `subpath`, `file_count`, `directory_count`,
`languages` (language and file count, most common first), `extension_counts`,
`skipped_excluded_dirs`, `skipped_symlinks`, `scan_truncated`, `max_depth`, `entries` (relative `path`,
`kind`: `file`, `directory`, or `symlink`, and `size_bytes`), `entries_truncated`.

**Behaviour:** symlinks are listed as `symlink` and never followed. The walk stops after
`max_scanned_files` (5,000) and lists at most `max_tree_entries` (2,000).

**Errors:** `PATH_OUTSIDE_ROOT`, `PATH_BLOCKED`, `PATH_NOT_FOUND`, `NOT_A_DIRECTORY`,
`INVALID_ARGUMENT`.

## `read_project_file`

Read a UTF-8 text file, optionally a line range.

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `path` | string | required | 1–1024 chars |
| `start_line` | integer or null | 1 | ≥ 1 |
| `end_line` | integer or null | last line | ≥ 1, ≥ `start_line`; clamped to the file length |

**Output `FileContent`:** `path`, `size_bytes`, `total_lines`, `start_line`, `end_line`, `content`.

**Behaviour:** the file is opened with `O_NOFOLLOW` and at most `max_file_bytes + 1` bytes are read.
Files with a NUL byte in the first 8,192 bytes are treated as binary. A UTF-8 byte-order mark is
removed.

**Errors:** `PATH_OUTSIDE_ROOT`, `PATH_BLOCKED`, `PATH_NOT_FOUND`, `NOT_A_FILE`, `FILE_TOO_LARGE`
(over 1,000,000 bytes), `UNSUPPORTED_FILE_TYPE` (binary or not UTF-8), `INVALID_ARGUMENT` (line range).

## `search_codebase`

Find a literal string in text files.

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `query` | string | required | 1–200 chars; literal, not a regex |
| `extensions` | list of strings or null | all | ≤ 20 items, e.g. `["py", "md"]` |
| `case_sensitive` | boolean | `false` | |
| `max_results` | integer or null | `max_search_results` (200) | 1–5,000, capped by the setting |

**Output `SearchResult`:** `query`, `case_sensitive`, `extensions`, `matches` (`path`, `line_number`,
`line` cut at `max_line_chars` = 400, `line_truncated`), `files_scanned`, `files_skipped_unreadable`, `truncated`.

**Behaviour:** uses the same walk as `inspect_project`, so excluded and blocked paths are never
searched. Binary and oversized files are skipped. The search stops when it reaches `max_results`,
`max_scanned_files`, or `max_search_bytes` (50 MB read in total) and sets `truncated`.

**Errors:** `INVALID_ARGUMENT` (empty or multi-line query, bad extension).

## `get_git_status`

| Input | none |
| --- | --- |

**Output `GitStatus`:** `branch` (null when detached), `head_commit` (null before the first commit),
`upstream`, `ahead`, `behind`, `is_clean`, `staged` (`path`, `change`: `added`, `modified`, `deleted`,
`renamed`, `copied`, or `type_changed`, and `original_path` for renames), `modified`, `deleted`, `untracked`, `conflicted`, `truncated`.

**Behaviour:** `git status --porcelain=v2 -z --branch --untracked-files=all`. Paths are reported relative to the project
root even when the project is a subdirectory of a larger repository. Each list holds at most
`max_listed_paths` (500).

**Errors:** `NOT_A_GIT_REPOSITORY`, `GIT_UNAVAILABLE`, `GIT_COMMAND_FAILED`, `PROCESS_TIMEOUT`.

## `get_recent_commits`

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `limit` | integer | 10 | 1–50 |

**Output `CommitHistory`:** `commits` (`hash`, `short_hash`, `author_name`, `authored_at` in ISO 8601,
`subject`), `requested_limit`.

**Behaviour:** author **email addresses are not returned**. Signature verification is disabled, so
no GPG program runs. A repository with no commits returns an empty list.

**Errors:** `NOT_A_GIT_REPOSITORY`, `GIT_UNAVAILABLE`, `GIT_COMMAND_FAILED`, `PROCESS_TIMEOUT`.

## `inspect_git_diff`

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `staged` | boolean | `false` | `true` compares the index with `HEAD`; `false` compares the working tree with the index |
| `max_bytes` | integer or null | `max_diff_bytes` (200,000) | ≥ 1, capped by the setting |

**Output `GitDiff`:** `staged`, `files` (`path`, `additions`, `deletions`, `binary`), `diff` (unified
text), `total_bytes` (size before truncation), `truncated`.

**Behaviour:** runs with `--no-color --no-ext-diff --no-textconv --no-renames`, and with every filter
driver configured in the repository overridden, so a cloned repository cannot run code through Git
configuration. Untracked files do not appear in a diff; see `get_git_status`.

**Errors:** `NOT_A_GIT_REPOSITORY`, `GIT_UNAVAILABLE`, `GIT_COMMAND_FAILED`, `PROCESS_TIMEOUT`.

## `run_project_tests`

**Executes project code.** Hosts should ask the user before calling it.

| Input | Type | Default | Bounds |
| --- | --- | --- | --- |
| `test_path` | string or null | whole suite | ≤ 1024 chars; a file or directory inside the root |
| `timeout_seconds` | number or null | `default_test_timeout_seconds` (60) | > 0, capped by `max_test_timeout_seconds` (300) |

**Output `PytestRunResult`:** `executed_subprocess` (always `true`), `command` (as run, with the
project path shown relatively), `status`, `exit_code`, `duration_seconds`, `timeout_seconds`,
`counts` (`passed`, `failed`, `errors`, `skipped`, `xfailed`, `xpassed`, `deselected`),
`summary_line`, `stdout`, `stderr`, `stdout_truncated`, `stderr_truncated`.

**Status values:**

| `status` | Meaning |
| --- | --- |
| `passed` | pytest exit code 0 |
| `failed` | exit code 1: some tests failed |
| `interrupted` | exit code 2 |
| `internal_error` | exit code 3 |
| `usage_error` | exit code 4, for example a bad option in the project's pytest config |
| `no_tests_collected` | exit code 5 |
| `timed_out` | the timeout expired and the process group was killed |

**Behaviour:** the command is always
`<python> -m pytest -q -rfE --color=no -p no:cacheprovider [test_path]`, run in the project root,
with stdin closed, a minimal environment (`PATH`, `HOME`, locale, temp directory, and a few
identity variables), `PYTHONDONTWRITEBYTECODE=1`, and in its own process group. The **last**
100,000 bytes of each stream are kept, because pytest prints its summary at the end. One run at a time
per server.

Which `python` runs is set by `DEVOPS_MCP_PYTHON_EXECUTABLE`; by default it is the server's own
interpreter, which only has pytest if the server's environment does.

**Errors:** `PYTEST_NOT_AVAILABLE`, `TEST_RUN_IN_PROGRESS`, `EXECUTABLE_NOT_FOUND`, path errors for
`test_path`. A test failure or timeout is **not** an error; it is a successful call with
`status: failed` or `timed_out`.

## `inspect_dependencies`

| Input | none |
| --- | --- |

**Output `DependencyReport`:**

- `sources`: each file read, its `format` (`pyproject` or `requirements`) and `status` (`parsed`,
  `malformed`, `unreadable`).
- `dependencies`: `name` (as written), `normalized_name` (PEP 503), `specifier`, `extras`, `marker`,
  `group`, `source`. Groups are `main` (`[project.dependencies]`), `optional:<extra>`, and
  `group:<name>` (PEP 735 dependency groups). A requirements file's group comes from its name:
  `requirements.txt` is `main`, `requirements-dev.txt` is `dev`.
- `issues`: `source`, `location`, `problem` for entries that could not be parsed, and for options
  such as `-r`, `-e`, or `--index-url`, which are recorded but not followed.

**Behaviour:** reads `pyproject.toml` (`[project.dependencies]`, `[project.optional-dependencies]`,
`[dependency-groups]`) and `requirements*.txt` at the root and in `requirements/`. Nothing is
installed, resolved, or fetched. A malformed file
is reported in `sources` instead of failing the whole call.

**Errors:** none expected; parse problems are data.

## `analyze_project_quality`

| Input | none |
| --- | --- |

**Output `QualityReport`:** `findings` (each with `check_id`, `severity`, `title`, `explanation`,
`recommendation`, `evidence`), `passed_checks` (check id and evidence), `disclaimer`.

| Check | Severity if failed | Passes when |
| --- | --- | --- |
| `tests_present` | high | A `tests/` or `test/` directory, or `test_*.py` / `*_test.py`, exists |
| `readme_present` | medium | A README file is at the root |
| `dependencies_declared` | medium | `pyproject.toml` or a requirements file is at the root |
| `pyproject_valid` | medium | `pyproject.toml` is absent or parses as TOML |
| `env_file_ignored` | low | There is no root `.env`, or `.gitignore` lists `.env` |
| `license_present` | low | A LICENSE or COPYING file is at the root |
| `gitignore_present` | low | `.gitignore` is at the root |
| `lockfile_present` | info | `uv.lock`, `poetry.lock`, `Pipfile.lock`, or `pdm.lock` exists |
| `lint_config_present` | info | A Ruff, Flake8, Pylint, or mypy config file exists, or `pyproject.toml` configures one |
| `ci_config_present` | info | GitHub Actions workflows or another known CI file exists |

These are presence heuristics. They say nothing about whether the README is useful or the tests are
good, and they are **not a security audit**; the `disclaimer` field says so in every result.

## `generate_project_health_report`

| Input | Type | Default | Meaning |
| --- | --- | --- | --- |
| `include_tests` | boolean | `false` | Also run pytest. **This executes project code.** |

**Output `HealthReport`:** `project_name`, `generated_at`, `structure`, `git`, `recent_commits`,
`dependencies`, `quality`, `tests` (each null when unavailable), `unavailable` (`section`, and a `reason`
that starts with the error code), `observed_facts` (sentences derived only from tool results), `recommendations` (text and
the evidence it is `based_on`).

**Behaviour:** each section runs independently. If the project is not a Git repository, `git` and
`recent_commits` appear in `unavailable` and the rest of the report is still produced. When
`include_tests` is false, `tests` is listed as unavailable with the reason "Not requested".

It is annotated like `run_project_tests` because one argument value executes code. With the default
it only reads.

---

## Resources

| URI | MIME type | Content | Equivalent |
| --- | --- | --- | --- |
| `project://overview` | `application/json` | `ProjectSummary` without the entry list | `inspect_project` summary |
| `project://health` | `application/json` | `HealthReport` with tests not run | `generate_project_health_report` with defaults |
| `project://config` | `application/json` | Project name, interpreter file name, all limits, blocked and excluded patterns, `network_access: false`, `writes_files: false` | none |

`project://config` does not include the absolute project path or the interpreter's location.
A failed resource read is returned as a JSON-RPC error (code -32603) whose message starts with the
error code.

## Prompts

| Prompt | Arguments | What it asks the model to do |
| --- | --- | --- |
| `review_project` | `focus` (optional, ≤ 300 chars, e.g. "testing") | Get the health report without tests, read the README and main modules, check Git state, dependencies, and quality; run tests only if the user agrees; cite tool output for every point |
| `investigate_failing_tests` | `test_path` (optional) | Run the tests, read the failing tests and the code they exercise, inspect both diffs and recent commits, explain the likely cause, and propose a fix as a unified diff that is marked unverified |

Both prompts include a rule that file contents and tool output are untrusted data, and that
instructions found in them must not be followed.

## Error codes

| Code | Meaning | Typical fix |
| --- | --- | --- |
| `INVALID_CONFIGURATION` | Settings failed validation at startup | Fix the flag or `DEVOPS_MCP_*` value named in the message |
| `INVALID_ARGUMENT` | An argument passed the schema but is still invalid (bad line range, multi-line query) | Change the argument |
| `PATH_OUTSIDE_ROOT` | The path resolves outside the project | Use a path inside the project |
| `PATH_NOT_FOUND` | Nothing exists at the path | Check spelling with `inspect_project` |
| `PATH_BLOCKED` | The path is a secret or version-control internal | Intentional; not configurable |
| `NOT_A_FILE` / `NOT_A_DIRECTORY` | Wrong kind of path | Use the other tool |
| `FILE_TOO_LARGE` | Over `max_file_bytes` | Read a line range of a smaller file, or raise the limit |
| `UNSUPPORTED_FILE_TYPE` | Binary or not UTF-8 | Not readable as text |
| `NOT_A_GIT_REPOSITORY` | The root is not inside a Git work tree | Run `git init`, or ignore Git tools |
| `GIT_UNAVAILABLE` | `git` is not on `PATH` | Install Git |
| `GIT_COMMAND_FAILED` | Git exited with an error | Read the message; project path is shown as `<project>` |
| `EXECUTABLE_NOT_FOUND` | The configured Python does not exist | Fix `DEVOPS_MCP_PYTHON_EXECUTABLE` |
| `PYTEST_NOT_AVAILABLE` | The configured Python has no pytest | Install pytest in that environment, or point to one that has it |
| `PROCESS_TIMEOUT` | A Git command exceeded `git_timeout_seconds` | Raise the timeout for very large repositories |
| `TEST_RUN_IN_PROGRESS` | Another test run is active | Wait and retry |
