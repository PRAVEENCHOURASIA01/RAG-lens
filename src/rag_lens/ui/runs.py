import json
from pathlib import Path
from typing import Any

from rag_lens.evaluation.experiments import load_suite
from rag_lens.schema import StrictModel


class SuiteRun(StrictModel):
    """One `rag-lens experiment` run: the suite's question and its comparison table."""

    directory: str
    name: str
    question: str
    header: list[str]
    rows: list[list[str]]
    hardware: dict[str, Any]
    git_commit: str | None
    git_dirty: bool | None
    started_at: str | None


class SingleRun(StrictModel):
    """One `rag-lens eval` or `position-test` run: its command and summary."""

    directory: str
    command: str | None
    started_at: str | None
    git_commit: str | None
    git_dirty: bool | None
    hardware: dict[str, Any]
    summary: dict[str, Any]


def parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Header and rows of the first pipe table in ``text``; the separator row is skipped."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 2:
        return [], []

    def cells(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip("|").split("|")]

    return cells(lines[0]), [cells(line) for line in lines[2:]]


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def list_suite_runs(runs_dir: Path) -> list[SuiteRun]:
    """Every experiment run under ``runs_dir``, newest first."""
    found: list[SuiteRun] = []
    for comparison in sorted(runs_dir.glob("*/comparison.md"), reverse=True):
        directory = comparison.parent
        suite = load_suite(directory / "suite.toml")
        header, rows = parse_markdown_table(comparison.read_text(encoding="utf-8"))
        first = next((v for v in sorted(directory.iterdir()) if v.is_dir()), None)
        metadata = read_json(first / "metadata.json") if first else {}
        found.append(
            SuiteRun(
                directory=directory.name,
                name=suite.name,
                question=suite.question,
                header=header,
                rows=rows,
                hardware=metadata.get("hardware", {}),
                git_commit=metadata.get("git_commit"),
                git_dirty=metadata.get("git_dirty"),
                started_at=metadata.get("started_at"),
            )
        )
    return found


def list_single_runs(runs_dir: Path) -> list[SingleRun]:
    """Every evaluation or position run (a directory holding its own summary), newest first."""
    found: list[SingleRun] = []
    for summary_path in sorted(runs_dir.glob("*/summary.json"), reverse=True):
        directory = summary_path.parent
        metadata = read_json(directory / "metadata.json")
        found.append(
            SingleRun(
                directory=directory.name,
                command=metadata.get("command"),
                started_at=metadata.get("started_at"),
                git_commit=metadata.get("git_commit"),
                git_dirty=metadata.get("git_dirty"),
                hardware=metadata.get("hardware", {}),
                summary=read_json(summary_path),
            )
        )
    return found
