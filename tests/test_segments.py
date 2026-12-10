from rag_lens.chunking.segments import (
    BlockKind,
    split_blocks,
    split_list_items,
    split_sentences,
)
from rag_lens.chunking.spans import Span


def texts(text: str, spans: list[Span]) -> list[str]:
    return [text[start:end].strip() for start, end in spans]


def test_blocks_recognise_headings_paragraphs_lists_tables_and_code() -> None:
    text = (
        "# H\npara one\npara two\n- item\n  more\n- item2\n\n| a |\n| b |\n\n```\nx\n\ny\n```\ntail"
    )
    blocks = split_blocks(text, Span(0, len(text)))
    assert [block.kind for block in blocks] == [
        BlockKind.HEADING,
        BlockKind.PARAGRAPH,
        BlockKind.LIST,
        BlockKind.TABLE,
        BlockKind.CODE,
        BlockKind.PARAGRAPH,
    ]
    assert text[blocks[4].start : blocks[4].end] == "```\nx\n\ny\n```"


def test_list_items_keep_continuation_lines() -> None:
    text = "- item\n  more\n- item2"
    assert texts(text, split_list_items(text, Span(0, len(text)))) == ["- item\n  more", "- item2"]


def test_sentences_respect_abbreviations_initials_and_decimals() -> None:
    text = "Use e.g. this one. Pi is 3.14 today. Dr. Who came. J. Smith wrote it! Next?"
    assert texts(text, split_sentences(text, Span(0, len(text)))) == [
        "Use e.g. this one.",
        "Pi is 3.14 today.",
        "Dr. Who came.",
        "J. Smith wrote it!",
        "Next?",
    ]


def test_sentence_needs_a_capital_or_digit_after_the_full_stop() -> None:
    text = "Call obj.method. then continue. Done"
    assert texts(text, split_sentences(text, Span(0, len(text)))) == [
        "Call obj.method. then continue.",
        "Done",
    ]
