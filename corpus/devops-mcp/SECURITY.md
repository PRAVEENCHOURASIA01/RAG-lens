# Security model

DevOps MCP lets an AI assistant inspect one local software project. This document states what the
server protects, what it trusts, how each protection is implemented and tested, and what it does
**not** protect against.

> **Not a sandbox.** The restrictions below reduce risk at the application level. They are not
> equivalent to operating-system isolation (containers, VMs, seccomp, sandbox-exec). In particular,
> `run_project_tests` executes the project's own code with your user's permissions.

## Trust boundaries

```mermaid
flowchart LR
    subgraph Trusted["Trusted: the operator"]
        OP["Person who starts the server<br/>(chooses --project-root, limits, Python)"]
    end
    subgraph Untrusted["Untrusted inputs"]
        MODEL["Tool arguments chosen by the model<br/>(may be influenced by prompt injection)"]
        REPO["Repository content<br/>files, .git/config, .gitattributes, commit messages"]
        TESTS["Project test code<br/>(conftest.py, plugins)"]
    end
    subgraph Server["DevOps MCP process"]
        GUARD["PathGuard<br/>services/paths.py"]
        RUNNER["ProcessRunner<br/>services/process.py"]
        SERVICES["Services"]
    end
    OP -->|ServerSettings, frozen at startup| Server
    MODEL -->|MCP tools/call| GUARD
    GUARD --> SERVICES
    SERVICES --> RUNNER
    RUNNER -->|git, python -m pytest only| OS[(Operating system)]
    REPO -.read through.-> GUARD
    TESTS -.executed by.-> RUNNER
```

| Actor or input | Trust | Why |
| --- | --- | --- |
| Operator (CLI arguments, `DEVOPS_MCP_*` variables) | Trusted | Chooses the project root and limits before any model is involved. |
| Tool and prompt arguments | Untrusted | The model may be manipulated by content it has read. |
| Repository files and Git config | Untrusted | A cloned repository is written by someone else, including `.git/config` and `.gitattributes`. |
| Test code | Untrusted, executed | Running pytest runs arbitrary Python. This is inherent to the feature. |
| Tool output returned to the model | Untrusted data | It contains repository text that may include prompt-injection attempts. |

## Assets

1. Files outside the project root, such as `~/.ssh` and other projects.
2. Secrets inside the project root, such as `.env`, private keys, and credentials in `.git/config` remote URLs.
3. Secrets in the server's environment, such as API keys exported in your shell.
4. Host stability: memory, CPU, and process count.

## Controls

| Threat | Control | Implementation | Tests |
| --- | --- | --- | --- |
| Directory traversal (`../`) | Resolve to a canonical path, then require `is_relative_to(root)` | `PathGuard.resolve` | `tests/unit/test_paths.py` |
| Absolute or `~` paths | Rejected before resolution | `PathGuard.resolve` | `test_absolute_and_home_paths_are_rejected` |
| Probing for files outside the root | The outside-root check runs before the existence check, so existing and missing outside paths give the same error | `PathGuard.resolve` | `test_escape_check_does_not_reveal_whether_outside_files_exist` |
| Symlink escape | Symlinks are resolved before the containment check; directory walks never follow symlinks | `PathGuard.resolve`, `walk_project` | `test_symlinked_file_pointing_outside_is_rejected`, `test_inspect_lists_but_never_follows_symlinked_directories` |
| Symlink swapped into the final path component after the check | Files are opened with `O_NOFOLLOW` | `read_regular_file_bytes` | `test_reader_refuses_symlink_in_final_component` |
| Reading secrets | Blocklist (`.env*`, `*.pem`, `*.key`, `id_rsa*`, `.git`, ...) applied to every path component, case-insensitively, after resolution | `PathGuard.is_blocked`, `matches_any` | `test_secret_and_vcs_paths_are_blocked`, `test_blocklist_is_case_insensitive`, `test_innocently_named_symlink_to_blocked_file_is_blocked` |
| Exposing the whole filesystem | The project root must exist, be a directory, and be neither `/` nor your home directory nor any directory containing it | `ServerSettings._validate_project_root` | `tests/unit/test_config.py` |
| Large files | Size limit checked on read; reads at most `limit + 1` bytes | `load_text_file` | `test_read_enforces_size_limit` |
| Expensive searches | Literal search only (no regex, so no ReDoS), with limits on results, files scanned, and total bytes read | `search_codebase` | `test_search_*` |
| Arbitrary command execution | Only `git` and the configured Python can be started; argument lists only; `shell=False`; tool arguments are never used as an executable or flag | `ProcessRunner.run` | `test_arguments_are_not_interpreted_by_a_shell` |
| Code execution through Git config | `core.fsmonitor=false`, `--no-ext-diff`, `--no-textconv`, `log.showSignature=false`, and every configured filter driver's `clean`/`smudge`/`process` set to empty on `status`, `diff`, and `log` | `GIT_HARDENING_ARGUMENTS`, `DIFF_SAFETY_ARGUMENTS`, `filter_override_arguments` | `test_repository_fsmonitor_hook_is_not_executed`, `test_repository_external_diff_driver_is_not_executed`, `test_repository_filter_drivers_are_not_executed` |
| Hanging processes | Hard timeouts; on timeout the whole process group is killed; stdin is closed | `ProcessRunner.run`, `terminate_process_group` | `test_timeout_kills_the_whole_process_group`, `test_stdin_is_closed_so_prompts_cannot_hang` |
| Memory exhaustion from output | Output is read in chunks into a bounded buffer that keeps only the head or tail | `BoundedBuffer` | `test_huge_output_is_bounded_in_memory_while_process_completes` |
| Many parallel test runs | One test run at a time per server | `ServiceContext.test_run_lock` | `test_concurrent_test_runs_are_refused` |
| Secrets in the environment leaking to test code | Child processes get a minimal environment (`PATH`, `HOME`, locale, temp dir) | `minimal_environment` | `test_secrets_in_parent_environment_are_not_inherited`, `test_test_code_cannot_see_server_secrets` |
| Personal data in output | Commit history omits author emails; errors never include the absolute project path | `get_recent_commits`, `safe_git_message`, `describe_path_argument` | `test_recent_commits_are_newest_first_without_author_email`, `test_error_messages_never_contain_the_absolute_root` |
| Network exposure of HTTP mode | Binds to loopback only; the SDK enables DNS-rebinding protection (Host and Origin checks) for loopback hosts | `cli.serve`, SDK `mcp.server.lowlevel.Server.streamable_http_app` | `test_non_loopback_http_host_is_refused_before_loading_settings` |
| Prompt injection in tool output | Server instructions and prompt templates tell the model that tool output is untrusted data; no tool can modify files | `SERVER_INSTRUCTIONS`, `prompts/templates.py` | `test_prompts_render_guidance_that_names_real_tools` |

Tools also carry MCP annotations (`readOnlyHint`, `destructiveHint`, `openWorldHint`). These are
**hints for the client's confirmation UI, not enforcement**. Enforcement is the code above.

## Findings from the Phase 5 audit

Each finding was reproduced before it was fixed, and each fix has a regression test that fails
without it.

| # | Finding | Impact | Fix |
| --- | --- | --- | --- |
| 1 | The blocklist was case-sensitive, but macOS filesystems are usually case-insensitive. `.ENV`, `.Env`, and `.GIT/config` returned file contents. | **High**: secret disclosure, including tokens in Git remote URLs | Case-insensitive matching with `casefold` and `fnmatchcase` |
| 2 | `git diff` on unstaged changes ran `filter.<driver>.clean` commands from repository config. | **High**: code execution from a cloned repository | Read filter driver names from config (reading does not execute) and override their commands with empty values |
| 3 | A parent of the home directory, such as `/Users`, was accepted as the project root. | Medium: exposes every user file | Reject any root that contains the home directory |
| 4 | Subprocess output was fully buffered in memory before truncation. | Medium: memory exhaustion from noisy tests | `BoundedBuffer` with chunked reads in reader threads |
| 5 | Any number of test runs could execute at once. | Medium: CPU and process exhaustion | Non-blocking lock, `TEST_RUN_IN_PROGRESS` error |
| 6 | Search could read up to `max_scanned_files × max_file_bytes` bytes. | Low: slow responses | `max_search_bytes` budget |
| 7 | A file deleted during a scan raised an unhandled error. | Low: tool failure | The failed entry is counted and skipped |
| 8 | Quality and dependency presence checks followed symlinks outside the root. | Low: leaked file names and existence outside the root | Checks go through `PathGuard.exists_inside` |

## Known limitations

These are accepted, documented risks rather than oversights.

- **Test execution is real code execution.** `conftest.py`, pytest plugins, and imported modules
  run with your permissions. They can read any file you can read, write files, and use the network.
  The minimal environment, timeout, and process-group kill limit some effects; only OS-level
  isolation would contain them. Run tests only for projects you trust, or inside a container.
- **Hardlinks are not detected.** A hardlink inside the project that points to a file elsewhere on
  the same filesystem looks like an ordinary file. Git cannot create hardlinks when cloning, so this
  requires someone with local access to plant it.
- **Partial race protection.** `O_NOFOLLOW` covers the final path component only. A directory
  swapped for a symlink between the check and the open is not prevented.
- **Global Git filters are disabled too.** Overriding filter drivers also disables trusted ones,
  such as Git LFS, for these read-only commands. LFS files may then appear as pointer-file diffs.
- **Repository-relative secrets are only blocked by name.** A secret in an ordinarily named file,
  such as `settings.py`, can be read, searched, and shown in diffs. The blocklist is a safety net,
  not secret detection.
- **Filesystem operations have no timeout.** Reading from a hung network mount can block a worker
  thread.
- **HTTP mode has no authentication.** Any local process that can reach the loopback port can call
  the tools. Use stdio, the default, unless you need HTTP.
- **The dashboard is a local web server.** It binds to loopback, rejects foreign `Host` and `Origin`
  headers, and requires a key generated at launch, which stops websites from driving it. A program
  already running as your user can read that key and use the dashboard, including its project picker
  and test runs. See [DASHBOARD.md](DASHBOARD.md#security).
- **Platform coverage.** Tested on macOS and Linux. Windows is untested: process-group termination
  falls back to killing only the direct child there.

## What production use would require

- OS-level sandboxing for test execution, such as a container with no network and a read-only mount.
- Authentication and authorization for HTTP mode, such as OAuth 2.1 as described in the MCP
  authorization specification, with per-user project allowlists.
- Audit logging of every tool call with arguments and outcome.
- Secret scanning on file and diff output before it reaches the model.
- Resource limits (CPU, memory, file descriptors) on child processes.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting on this repository instead of opening a public
issue.
