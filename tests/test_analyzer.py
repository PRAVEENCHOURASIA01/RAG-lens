from rag_lens.retrieval.analyzer import Analyzer, AnalyzerSettings, identifier_parts, stem_plural


def test_default_analyzer_splits_identifiers_drops_stopwords_and_stems_plurals() -> None:
    terms = Analyzer().analyze("Why does read_project_file block .env files?")
    assert terms == ["read_project_file", "read", "project", "file", "block", "env", "file"]


def test_every_step_can_be_switched_off() -> None:
    plain = Analyzer(
        AnalyzerSettings(split_identifiers=False, remove_stopwords=False, stem_plurals=False)
    )
    assert plain.analyze("The getUserName files") == ["the", "getusername", "files"]


def test_identifier_parts() -> None:
    assert identifier_parts("getUserName") == ["get", "User", "Name"]
    assert identifier_parts("HTTPServer") == ["HTTP", "Server"]
    assert identifier_parts("pyproject.toml") == ["pyproject", "toml"]


def test_plural_stemming_rules() -> None:
    assert [stem_plural(w) for w in ("files", "queries", "class", "status", "is", "bus")] == [
        "file",
        "query",
        "class",
        "status",
        "is",
        "bus",
    ]


def test_version_numbers_stay_whole_and_split() -> None:
    assert Analyzer().analyze("Python 3.8") == ["python", "3.8", "3", "8"]
