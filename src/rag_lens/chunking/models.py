from rag_lens.schema import StrictModel


class Chunk(StrictModel):
    """A retrievable piece of a document. ``text == document.text[start:end]`` always holds."""

    chunk_id: str
    doc_id: str
    strategy: str
    index: int
    text: str
    start: int
    end: int
    token_count: int
    heading_path: tuple[str, ...]
    page_start: int | None = None
    page_end: int | None = None
