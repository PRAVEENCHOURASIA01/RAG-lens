from rag_lens.ingest.structure import extract_sections, heading_title


def test_sections_carry_nested_heading_paths() -> None:
    text = "intro\n# A\none\n## B\ntwo\n# C\nthree"
    sections = extract_sections(text)
    assert [section.heading_path for section in sections] == [(), ("A",), ("A", "B"), ("C",)]
    assert "".join(text[s.start : s.end] for s in sections) == text


def test_hash_lines_inside_code_fences_are_not_headings() -> None:
    text = "# Real\n```\n# not a heading\n```\n"
    assert [s.heading_path for s in extract_sections(text)] == [("Real",)]


def test_heading_title_strips_markup_but_keeps_identifiers() -> None:
    assert heading_title("Using [`read_file`](x.md) **now**") == "Using read_file now"
