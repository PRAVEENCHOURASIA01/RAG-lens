from rag_lens.ingest.models import Document, DocumentFormat
from rag_lens.ingest.structure import extract_sections


def make_document(text: str, doc_id: str = "doc.md") -> Document:
    return Document(
        doc_id=doc_id,
        source_path=doc_id,
        format=DocumentFormat.MARKDOWN,
        title=doc_id,
        text=text,
        content_hash="0" * 64,
        sections=extract_sections(text),
    )
