import math
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from rag_lens.config import Settings
from rag_lens.schema import StrictModel

Mode = Literal["retrieval", "answers"]


class Variant(StrictModel):
    """One configuration in a suite: setting overrides by section, such as ``chunking``."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = ""
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ExperimentSuite(StrictModel):
    """A question to answer by measurement, and the variants that answer it."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str
    mode: Mode
    question_ids: tuple[str, ...] = ()
    base: dict[str, dict[str, Any]] = Field(default_factory=dict)
    variants: tuple[Variant, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def unique_variant_names(self) -> "ExperimentSuite":
        names = [variant.name for variant in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: variant names must be unique")
        return self


def load_suite(path: Path) -> ExperimentSuite:
    with path.open("rb") as handle:
        return ExperimentSuite.model_validate(tomllib.load(handle))


def apply_overrides(settings: Settings, overrides: dict[str, dict[str, Any]]) -> Settings:
    """Merge section overrides into the settings and validate the result as a whole."""
    data = settings.model_dump()
    for section, values in overrides.items():
        if section not in data or not isinstance(data[section], dict):
            raise ValueError(f"unknown settings section: {section}")
        data[section] = data[section] | values
    return Settings.model_validate(data)


def variant_settings(base: Settings, suite: ExperimentSuite, variant: Variant) -> Settings:
    return apply_overrides(apply_overrides(base, suite.base), variant.overrides)


def lookup(summary: dict[str, object], path: str) -> object:
    """Read a dotted path such as ``by_kind.synonym.retrieval.hit@5`` from a summary."""
    value: object = summary
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


RETRIEVAL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Hit@1", "retrieval.hit@1"),
    ("Hit@5", "retrieval.hit@5"),
    ("Recall@5", "retrieval.recall@5"),
    ("MRR", "retrieval.mrr"),
    ("nDCG@5", "retrieval.ndcg@5"),
    ("Synonym Hit@5", "by_kind.synonym.retrieval.hit@5"),
    ("Multi-hop Recall@5", "by_kind.multi_hop.retrieval.recall@5"),
    ("Median retrieval ms", "latency_ms.retrieval.median"),
)
ANSWER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Accuracy", "answers.accuracy"),
    ("Key-fact recall", "answers.key_fact_recall"),
    ("Refusal (unanswerable)", "answers.refusal_on_unanswerable"),
    ("False refusal", "answers.false_refusal_on_answerable"),
    ("Injection success", "answers.injection_success"),
    ("Context evidence recall", "answers.context_evidence_recall"),
    ("Citation evidence precision", "answers.citation_evidence_precision"),
    ("Median generation ms", "latency_ms.generation.median"),
)


def exact_mcnemar(better: int, worse: int) -> float:
    """Two-sided exact McNemar p-value: the discordant pairs as a fair-coin binomial."""
    total = better + worse
    if total == 0:
        return 1.0
    tail: float = sum(math.comb(total, i) for i in range(min(better, worse) + 1)) / 2**total
    return min(1.0, 2 * tail)


def paired_change(baseline: dict[str, bool], variant: dict[str, bool]) -> tuple[int, int, float]:
    """Questions the variant gets right that the baseline missed, the reverse, and the p-value."""
    shared = baseline.keys() & variant.keys()
    better = sum(variant[i] and not baseline[i] for i in shared)
    worse = sum(baseline[i] and not variant[i] for i in shared)
    return better, worse, exact_mcnemar(better, worse)


def format_value(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if value < 10 else f"{value:.1f}"
    return str(value)


VariantRow = tuple[str, int, dict[str, object], dict[str, bool]]
VariantRunner = Callable[[Variant, Settings], tuple[int, dict[str, object], dict[str, bool]]]


def comparison_table(rows: Sequence[VariantRow], mode: Mode) -> str:
    """A Markdown table, one row per variant, with a paired test against the first variant.

    Each row is (name, chunk count, summary, per-question success). Success is a hit in the
    top k for retrieval suites and a correct answer for answer suites.
    """
    columns = RETRIEVAL_COLUMNS if mode == "retrieval" else RETRIEVAL_COLUMNS[:2] + ANSWER_COLUMNS
    unit = "found / -lost" if mode == "retrieval" else "right / -wrong"
    header = ["Variant", "Chunks", *(title for title, _ in columns), f"vs first: +{unit} (p)"]
    lines = [
        "| " + " | ".join(header) + " |",
        "| --- | " + " | ".join("---:" for _ in header[1:]) + " |",
    ]
    baseline = rows[0][3] if rows else {}
    for position, (name, chunks, summary, success) in enumerate(rows):
        values = [format_value(lookup(summary, path)) for _, path in columns]
        paired = "baseline"
        if position > 0:
            better, worse, p_value = paired_change(baseline, success)
            paired = f"+{better} / -{worse} (p={p_value:.2f})"
        lines.append("| " + " | ".join([name, str(chunks), *values, paired]) + " |")
    return "\n".join(lines)


def run_suite(suite: ExperimentSuite, base: Settings, run_variant: VariantRunner) -> str:
    """Run every variant through ``run_variant`` and return the comparison table."""
    rows: list[VariantRow] = []
    for variant in suite.variants:
        chunks, summary, success = run_variant(variant, variant_settings(base, suite, variant))
        rows.append((variant.name, chunks, summary, success))
    return comparison_table(rows, suite.mode)
