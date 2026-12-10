import sys
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF

from rag_lens.ingest.cleaning import normalize_text
from rag_lens.ingest.html import html_to_text
from rag_lens.ingest.structure import ATX_HEADING, CODE_FENCE

FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
SOURCE = Path("data/pdf-sources/pep-0572.html")
TARGET = Path("corpus/pdf/pep-0572.pdf")
FIXED_DATE = datetime(2026, 1, 1, tzinfo=UTC)
BODY_SIZE = 10
CODE_SIZE = 8
LINE_HEIGHT = 5


def new_pdf(title: str) -> FPDF:
    pdf = FPDF(format="A4")
    pdf.set_creation_date(FIXED_DATE)
    pdf.set_title(title)
    pdf.set_creator("rag-lens scripts/build_corpus_pdf.py")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font("body", fname=str(FONT_PATH))
    pdf.add_page()
    return pdf


def write_line(pdf: FPDF, line: str, inside_code: bool) -> None:
    heading = None if inside_code else ATX_HEADING.match(line)
    if heading:
        pdf.set_font("body", size=16 - 2 * min(len(heading.group(1)), 3))
        pdf.ln(2)
        pdf.multi_cell(0, LINE_HEIGHT + 2, heading.group(2), new_x="LMARGIN", new_y="NEXT")
        return
    pdf.set_font("body", size=CODE_SIZE if inside_code else BODY_SIZE)
    indent = 8 if inside_code else 0
    pdf.set_x(pdf.l_margin + indent)
    pdf.multi_cell(0, LINE_HEIGHT, line or " ", new_x="LMARGIN", new_y="NEXT")


def render(text: str, title: str) -> FPDF:
    pdf = new_pdf(title)
    inside_code = False
    for line in text.split("\n"):
        if CODE_FENCE.match(line):
            inside_code = not inside_code
            continue
        write_line(pdf, line, inside_code)
    return pdf


def main() -> int:
    if not FONT_PATH.exists():
        print(f"Font not found: {FONT_PATH}. This script was only run on macOS.", file=sys.stderr)
        return 1
    text = normalize_text(html_to_text(SOURCE.read_text(encoding="utf-8")))
    title = text.split("\n", 1)[0].lstrip("# ").strip()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    render(text, title).output(str(TARGET))
    print(f"Wrote {TARGET} from {SOURCE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
