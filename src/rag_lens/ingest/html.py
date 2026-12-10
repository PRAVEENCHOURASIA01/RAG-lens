import re
from html.parser import HTMLParser

SKIPPED_TAGS = frozenset(
    {"script", "style", "nav", "header", "footer", "aside", "noscript", "template", "svg", "form"}
)
SKIPPED_CLASSES = frozenset({"visually-hidden", "headerlink"})
SKIPPED_IDS = frozenset({"contents", "table-of-contents"})
VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
PARAGRAPH_TAGS = frozenset(
    {"p", "div", "section", "article", "main", "blockquote", "figure", "table", "ul", "ol", "dl"}
)
HEADING_LEVELS = {f"h{level}": level for level in range(1, 7)}
WHITESPACE = re.compile(r"\s+")
CONTENT_ROOTS = ("main", "article", "body")

Attributes = list[tuple[str, str | None]]


def choose_content_root(html: str) -> str | None:
    """Pick the outermost tag that holds the main content, preferring <main> then <article>."""
    for tag in CONTENT_ROOTS:
        if re.search(rf"<{tag}[\s>]", html, flags=re.IGNORECASE):
            return tag
    return None


def is_skipped(tag: str, attributes: Attributes) -> bool:
    values = dict(attributes)
    classes = set((values.get("class") or "").split())
    return (
        tag in SKIPPED_TAGS
        or bool(classes & SKIPPED_CLASSES)
        or values.get("id") in SKIPPED_IDS
        or values.get("aria-hidden") == "true"
    )


class MarkdownTextExtractor(HTMLParser):
    """Turn HTML into Markdown-like text so headings, lists, tables and code survive."""

    def __init__(self, content_root: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self._content_root = content_root
        self._root_depth = 0 if content_root is None else -1
        self._stack: list[tuple[str, bool]] = []
        self._parts: list[str] = []
        self._trailing_newlines = 0
        self._inside_pre = 0
        self._list_counters: list[int | None] = []
        self._last_was_term = False

    def text(self) -> str:
        return "".join(self._parts)

    def _capturing(self) -> bool:
        return self._root_depth >= 0 and not any(skipped for _, skipped in self._stack)

    def _write(self, value: str) -> None:
        if not value:
            return
        self._parts.append(value)
        stripped = value.rstrip("\n")
        if stripped:
            self._trailing_newlines = len(value) - len(stripped)
        else:
            self._trailing_newlines += len(value)

    def _break(self, newlines: int) -> None:
        if self._parts and self._trailing_newlines < newlines:
            self._write("\n" * (newlines - self._trailing_newlines))

    def handle_starttag(self, tag: str, attrs: Attributes) -> None:
        if tag == self._content_root and self._root_depth < 0:
            self._root_depth = len(self._stack)
        if tag in VOID_TAGS:
            if tag == "br" and self._capturing():
                self._write("\n")
            elif tag == "hr" and self._capturing():
                self._break(2)
            return
        parent_skipped = bool(self._stack) and self._stack[-1][1]
        self._stack.append((tag, parent_skipped or is_skipped(tag, attrs)))
        if self._capturing():
            self._open_block(tag)

    def _open_block(self, tag: str) -> None:
        if tag in HEADING_LEVELS:
            self._break(2)
            self._write("#" * HEADING_LEVELS[tag] + " ")
        elif tag == "pre":
            self._break(2)
            self._write("```\n")
            self._inside_pre += 1
        elif tag in {"ul", "ol"}:
            self._list_counters.append(0 if tag == "ol" else None)
            self._break(2)
        elif tag == "li":
            self._open_list_item()
        elif tag == "dt":
            self._break(1)
            self._last_was_term = True
        elif tag == "dd":
            self._open_definition()
        elif tag == "tr":
            self._break(1)
            self._write("| ")
        elif tag in PARAGRAPH_TAGS:
            self._break(2)

    def _open_list_item(self) -> None:
        self._break(1)
        counter = self._list_counters[-1] if self._list_counters else None
        if counter is None:
            self._write("- ")
            return
        self._list_counters[-1] = counter + 1
        self._write(f"{counter + 1}. ")

    def _open_definition(self) -> None:
        if self._last_was_term:
            if not self.text().endswith(" "):
                self._write(" ")
        else:
            self._break(1)
        self._last_was_term = False

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID_TAGS or not any(open_tag == tag for open_tag, _ in self._stack):
            return
        while self._stack:
            capturing = self._capturing()
            open_tag, _ = self._stack.pop()
            if capturing:
                self._close_block(open_tag)
            if len(self._stack) == self._root_depth and open_tag == self._content_root:
                self._root_depth = -2
            if open_tag == tag:
                return

    def _close_block(self, tag: str) -> None:
        if tag == "pre":
            self._inside_pre = max(self._inside_pre - 1, 0)
            self._break(1)
            self._write("```")
            self._break(2)
        elif tag in {"ul", "ol"}:
            if self._list_counters:
                self._list_counters.pop()
            self._break(2)
        elif tag in {"td", "th"}:
            self._write(" | ")
        elif tag in HEADING_LEVELS or tag in PARAGRAPH_TAGS:
            self._break(2)
        elif tag == "dd":
            self._break(1)

    def handle_data(self, data: str) -> None:
        if not self._capturing():
            return
        if self._inside_pre:
            self._write(data)
            return
        collapsed = WHITESPACE.sub(" ", data)
        if self._trailing_newlines or not self._parts or self._parts[-1].endswith(" "):
            collapsed = collapsed.lstrip()
        self._write(collapsed)


def html_to_text(html: str) -> str:
    """Extract readable Markdown-like text from an HTML page's main content."""
    extractor = MarkdownTextExtractor(choose_content_root(html))
    extractor.feed(html)
    extractor.close()
    return extractor.text()
