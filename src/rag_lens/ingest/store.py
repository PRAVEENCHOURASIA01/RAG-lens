import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from rag_lens.config import CorpusSettings
from rag_lens.ingest.loaders import hash_bytes, load_document
from rag_lens.ingest.models import Document
from rag_lens.schema import StrictModel

PARSER_VERSION = "1"


class ManifestEntry(StrictModel):
    content_hash: str
    parser_version: str
    stored_as: str


class IngestReport(BaseModel):
    """What changed in the corpus since the last ingestion run."""

    added: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []
    removed: list[str] = []
    seconds: float = 0.0

    @property
    def parsed(self) -> int:
        return len(self.added) + len(self.changed)


def discover_files(settings: CorpusSettings) -> Iterator[Path]:
    """Yield corpus files with a supported suffix, in a stable order."""
    suffixes = {suffix.lower() for suffix in settings.include_suffixes}
    for path in sorted(settings.root.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.name in settings.exclude_names:
            continue
        if path.suffix.lower() in suffixes:
            yield path


class DocumentStore:
    """Parsed documents on disk, plus a manifest of the source hashes they were parsed from."""

    def __init__(self, cache_dir: Path) -> None:
        self.directory = cache_dir / "documents"
        self.manifest_path = self.directory / "manifest.json"

    def read_manifest(self) -> dict[str, ManifestEntry]:
        if not self.manifest_path.exists():
            return {}
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {doc_id: ManifestEntry.model_validate(entry) for doc_id, entry in raw.items()}

    def _write_manifest(self, manifest: dict[str, ManifestEntry]) -> None:
        payload = {doc_id: entry.model_dump() for doc_id, entry in sorted(manifest.items())}
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _is_current(self, entry: ManifestEntry, content_hash: str) -> bool:
        return (
            entry.content_hash == content_hash
            and entry.parser_version == PARSER_VERSION
            and (self.directory / entry.stored_as).exists()
        )

    def ingest(self, settings: CorpusSettings) -> IngestReport:
        """Parse only new or changed files and drop documents whose files were deleted."""
        started = time.perf_counter()
        self.directory.mkdir(parents=True, exist_ok=True)
        previous = self.read_manifest()
        manifest: dict[str, ManifestEntry] = {}
        report = IngestReport()
        for path in discover_files(settings):
            doc_id = path.relative_to(settings.root).as_posix()
            content_hash = hash_bytes(path.read_bytes())
            entry = previous.get(doc_id)
            if entry is not None and self._is_current(entry, content_hash):
                manifest[doc_id] = entry
                report.unchanged.append(doc_id)
                continue
            (report.changed if entry is not None else report.added).append(doc_id)
            manifest[doc_id] = self._store(load_document(path, settings.root))
        for doc_id in sorted(set(previous) - set(manifest)):
            (self.directory / previous[doc_id].stored_as).unlink(missing_ok=True)
            report.removed.append(doc_id)
        self._write_manifest(manifest)
        report.seconds = time.perf_counter() - started
        return report

    def _store(self, document: Document) -> ManifestEntry:
        stored_as = hashlib.sha256(document.doc_id.encode()).hexdigest()[:16] + ".json"
        (self.directory / stored_as).write_text(document.model_dump_json(), encoding="utf-8")
        return ManifestEntry(
            content_hash=document.content_hash,
            parser_version=PARSER_VERSION,
            stored_as=stored_as,
        )

    def load_all(self) -> list[Document]:
        """Load every stored document, ordered by ``doc_id``."""
        return [
            Document.model_validate_json((self.directory / entry.stored_as).read_text("utf-8"))
            for _, entry in sorted(self.read_manifest().items())
        ]
