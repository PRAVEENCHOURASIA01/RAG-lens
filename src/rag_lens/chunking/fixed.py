from rag_lens.chunking.models import Chunk
from rag_lens.chunking.spans import Span, build_chunks, token_windows
from rag_lens.chunking.tokens import TokenIndex, Tokenizer
from rag_lens.ingest.models import Document


class FixedSizeChunker:
    """Windows of exactly ``size`` tokens that share ``overlap`` tokens, ignoring structure."""

    def __init__(self, size: int, overlap: int, tokenizer: Tokenizer) -> None:
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than size")
        self.size = size
        self.overlap = overlap
        self.tokenizer = tokenizer

    @property
    def signature(self) -> str:
        return f"fixed-{self.size}-{self.overlap}"

    def chunk(self, document: Document) -> list[Chunk]:
        index = TokenIndex(document.text, self.tokenizer)
        whole = Span(0, len(document.text))
        spans = token_windows(index, whole, self.size, self.overlap) if index.tokens else []
        return build_chunks(document, self.signature, spans, index)
