import re
import unicodedata

INVISIBLE_CHARACTERS = dict.fromkeys(map(ord, "\u200b‌‍⁠﻿­"), None)
MANY_BLANK_LINES = re.compile(r"\n{3,}")
LINE_BREAK_HYPHEN = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
INNER_SPACE_RUN = re.compile(r"(?<=\S) {2,}(?=\S)")
FULL_LINE_RATIO = 0.8


def normalize_text(text: str) -> str:
    """Normalize line endings, Unicode form and whitespace without changing the wording."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text).translate(INVISIBLE_CHARACTERS)
    text = text.replace("\u00a0", " ")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def reflow_wrapped_lines(text: str, full_line_ratio: float = FULL_LINE_RATIO) -> str:
    """Join a line to the next one when it fills most of the page width, i.e. it was wrapped."""
    lines = text.split("\n")
    widest = max((len(line) for line in lines), default=0)
    threshold = widest * full_line_ratio
    output: list[str] = []
    for position, line in enumerate(lines):
        output.append(line)
        has_next = position + 1 < len(lines) and lines[position + 1].strip() != ""
        output.append(" " if has_next and line and len(line) >= threshold else "\n")
    return "".join(output[:-1]) if output else ""


def clean_pdf_page(text: str) -> str:
    """Clean one page of extracted PDF text.

    Expands ligatures, rejoins words hyphenated at line ends, collapses the extra spaces that
    justified text produces and rejoins lines that were wrapped by the page width.
    """
    text = unicodedata.normalize("NFKC", text)
    text = normalize_text(text)
    text = LINE_BREAK_HYPHEN.sub("", text)
    text = INNER_SPACE_RUN.sub(" ", text)
    return normalize_text(reflow_wrapped_lines(text))
