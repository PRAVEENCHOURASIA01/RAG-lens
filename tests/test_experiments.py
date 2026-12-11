from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_lens.config import Settings
from rag_lens.evaluation.experiments import (
    ExperimentSuite,
    Variant,
    apply_overrides,
    comparison_table,
    exact_mcnemar,
    load_suite,
    lookup,
    paired_change,
    run_suite,
    variant_settings,
)

ROOT = Path(__file__).resolve().parent.parent


def suite(**fields: object) -> ExperimentSuite:
    base: dict[str, object] = {
        "name": "s",
        "question": "?",
        "mode": "retrieval",
        "base": {"rerank": {"enabled": True}},
        "variants": [
            {"name": "a", "overrides": {"chunking": {"chunk_size_tokens": 128}}},
            {"name": "b", "overrides": {"rerank": {"enabled": False}}},
        ],
    }
    return ExperimentSuite.model_validate(base | fields)


def test_overrides_merge_by_section_and_are_validated() -> None:
    merged = apply_overrides(Settings(), {"chunking": {"chunk_size_tokens": 128}})
    assert merged.chunking.chunk_size_tokens == 128
    assert merged.chunking.overlap_tokens == Settings().chunking.overlap_tokens
    with pytest.raises(ValidationError):
        apply_overrides(Settings(), {"chunking": {"overlap_tokens": 999}})
    with pytest.raises(ValueError, match="unknown settings section"):
        apply_overrides(Settings(), {"seed": {"x": 1}})


def test_variant_overrides_apply_after_the_suite_base() -> None:
    first, second = (variant_settings(Settings(), suite(), v) for v in suite().variants)
    assert first.rerank.enabled
    assert first.chunking.chunk_size_tokens == 128
    assert not second.rerank.enabled


def test_variant_names_must_be_unique() -> None:
    with pytest.raises(ValidationError, match="unique"):
        suite(variants=[{"name": "a"}, {"name": "a"}])


def test_lookup_reads_dotted_paths() -> None:
    summary: dict[str, object] = {"by_kind": {"synonym": {"retrieval": {"hit@5": 0.5}}}}
    assert lookup(summary, "by_kind.synonym.retrieval.hit@5") == 0.5
    assert lookup(summary, "by_kind.factual.retrieval.hit@5") is None


def test_comparison_table_has_one_row_per_variant() -> None:
    summaries: dict[str, dict[str, object]] = {
        "a": {"retrieval": {"hit@1": 0.25, "mrr": 0.5}},
        "b": {},
    }

    success = {"a": {"q1": True, "q2": False}, "b": {"q1": False, "q2": False}}

    def fake_run(
        variant: Variant, settings: Settings
    ) -> tuple[int, dict[str, object], dict[str, bool]]:
        return settings.chunking.chunk_size_tokens, summaries[variant.name], success[variant.name]

    table = run_suite(suite(), Settings(), fake_run)
    lines = table.splitlines()
    assert lines[0].startswith("| Variant | Chunks | Hit@1 |")
    assert lines[2].startswith("| a | 128 | 0.250 |")
    assert lines[3].startswith("| b | 256 | - |")
    assert "| 0.500 |" in lines[2]
    assert lines[2].endswith("| baseline |")
    assert lines[3].endswith("| +0 / -1 (p=1.00) |")
    assert comparison_table([], "answers").count("Accuracy") == 1


def test_every_shipped_suite_is_valid() -> None:
    paths = sorted((ROOT / "configs" / "experiments").glob("*.toml"))
    assert len(paths) >= 5
    for path in paths:
        loaded = load_suite(path)
        for variant in loaded.variants:
            variant_settings(Settings(), loaded, variant)


def test_exact_mcnemar_by_hand() -> None:
    assert exact_mcnemar(0, 0) == 1.0
    assert exact_mcnemar(3, 0) == pytest.approx(2 * (1 / 8))
    assert exact_mcnemar(6, 1) == pytest.approx(2 * (1 + 7) / 128)
    assert exact_mcnemar(1, 6) == exact_mcnemar(6, 1)
    assert exact_mcnemar(5, 5) == 1.0


def test_paired_change_counts_only_shared_questions() -> None:
    baseline = {"a": True, "b": False, "c": True, "only-baseline": True}
    variant = {"a": True, "b": True, "c": False, "only-variant": True}
    assert paired_change(baseline, variant) == (1, 1, 1.0)
