import sys
import tokenize
from collections.abc import Iterable, Iterator
from pathlib import Path

DEFAULT_TARGETS = ("src", "tests", "scripts")


def iter_python_files(targets: Iterable[str]) -> Iterator[Path]:
    for target in targets:
        path = Path(target)
        if path.is_file() and path.suffix == ".py":
            yield path
        elif path.is_dir():
            yield from sorted(path.rglob("*.py"))


def find_comments(path: Path) -> list[tuple[int, str]]:
    with tokenize.open(path) as handle:
        return [
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(handle.readline)
            if token.type == tokenize.COMMENT
        ]


def main(arguments: list[str]) -> int:
    python_files = list(iter_python_files(arguments or DEFAULT_TARGETS))
    violations = [
        (path, line_number, text)
        for path in python_files
        for line_number, text in find_comments(path)
    ]
    for path, line_number, text in violations:
        print(f"{path}:{line_number}: comment found: {text}")
    if violations:
        print(f"{len(violations)} comment(s) found in Python source.", file=sys.stderr)
        return 1
    print(f"No comments found in {len(python_files)} Python files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
