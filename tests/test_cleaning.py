from rag_lens.ingest.cleaning import clean_pdf_page, normalize_text, reflow_wrapped_lines


def test_normalize_fixes_line_endings_invisible_characters_and_blank_lines() -> None:
    raw = "Title  \r\n\r\n\r\n\r\nzero\u200bwidth\u00a0space\rend\n"
    assert normalize_text(raw) == "Title\n\nzerowidth space\nend"


def test_normalize_composes_unicode() -> None:
    assert normalize_text("café") == "café"


def test_reflow_joins_only_lines_that_fill_the_width() -> None:
    text = "aaaa aaaa aaaa\nbbbb bbb\nshort\n\nnext paragraph"
    assert reflow_wrapped_lines(text) == "aaaa aaaa aaaa bbbb bbb\nshort\n\nnext paragraph"


def test_pdf_cleaning_rejoins_hyphenation_ligatures_and_justified_spaces() -> None:
    raw = "the eﬃcient  index-\ning works"
    assert clean_pdf_page(raw) == "the efficient indexing works"
