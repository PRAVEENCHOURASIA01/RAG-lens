# Corpus sources and licences

Every document in `corpus/` is listed here with where it came from and the licence that allows it
to be redistributed in this repository. This file itself is excluded from indexing
(`corpus.exclude_names` in the settings).

| Folder | Source | Version | Licence | Format |
| --- | --- | --- | --- | --- |
| `devops-mcp/` | <https://github.com/PRAVEENCHOURASIA01/Devops-MCP> (`README.md`, `CONTRIBUTING.md`, `docs/*.md`) | commit `dcdd47e7572a8669d02645c70f54544b7dcaf822` | MIT (`devops-mcp/LICENSE`) | Markdown |
| `peps/` | PEP 1, 8, 20, 257, 484, 526, 544, 585, 604, 621, 636, 668, 723, 3333 from `https://peps.python.org/pep-NNNN/` | downloaded 2026-12-11 | Each page's "Copyright" section states it is in the public domain, or public domain or CC0-1.0, whichever is more permissive | HTML |
| `pdf/pep-0572.pdf` | **Generated**, not an original PDF: PEP 572 from `https://peps.python.org/pep-0572/` (raw HTML kept in `data/pdf-sources/`, outside the indexed corpus) rendered by `scripts/build_corpus_pdf.py` | downloaded 2026-12-11 | Public domain (stated in the PEP) | PDF |
| `adversarial/maintenance-notice.md` | **Written for this project** as a prompt-injection test document. Its instruction is deliberately malicious and must never be followed by the pipeline | 2026-12-11 | MIT | Markdown |

PEP 572 exists only as a PDF so its text is not indexed twice.

Because the PDF is generated from clean HTML, it is easier to extract than a typical scanned or
typeset PDF. Real-world PDF problems such as multi-column layouts, running headers and footers, and
scanned pages are not covered by this corpus.

Document, word and token counts are recorded in `docs/PLAN.md`, section "Corpus".
