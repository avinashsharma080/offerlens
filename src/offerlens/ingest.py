"""Document ingestion: PDF / text -> clean text with line numbers. No LLM involved.

Line numbers matter: later agents must cite the exact line that supports each claim.
"""

import io
import re
from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PdfReadError

TEXT_SUFFIXES = {".txt", ".md"}


class IngestError(ValueError):
    """Raised with a user-friendly message when a document can't be read."""


class Document(BaseModel):
    source: str
    text: str
    pages: int = 1

    @property
    def lines(self) -> list[str]:
        return self.text.splitlines()

    def numbered(self) -> str:
        """Text with 'L<n>: ' prefixes, the form we show to the LLM."""
        return "\n".join(f"L{i}: {line}" for i, line in enumerate(self.lines, 1))


# In PDF layout mode, table columns are separated by wide gaps; justified prose has 2-4 spaces.
COLUMN_GAP = re.compile(r" {5,}")


def _clean(text: str, mark_columns: bool = False) -> str:
    if mark_columns:  # keep table columns visible as " | "
        text = "\n".join(COLUMN_GAP.sub(" | ", line.strip()) for line in text.splitlines())
    lines = [" ".join(line.split()) for line in text.splitlines()]
    # collapse runs of blank lines
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


def _read_pdf(data: bytes, password: str | None) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as e:
        raise IngestError(f"Not a readable PDF: {e}") from e
    # Many PDFs (payslips especially) are "encrypted" with an EMPTY open password: anyone can
    # open them, the encryption only restricts editing/printing. So try "" first and only ask
    # the user when the file really needs a password to open.
    if reader.is_encrypted and not reader.decrypt(""):
        if not password:
            raise IngestError("This PDF is password-protected. Enter its password.")
        if not reader.decrypt(password):
            raise IngestError("Wrong PDF password.")
    pages = [_page_text(page) for page in reader.pages]
    return "\n".join(pages), len(pages)


TABLE_ROW = re.compile(r"\S {5,}\S.*\d")  # text, a wide gap, then something with a digit
SAME_PAGE_NOTE = (
    "[The same page again in reading order: trust this for paragraphs, "
    "trust the version above for table rows]"
)


def _page_text(page) -> str:
    """Each extraction mode is good at one thing:
    - layout mode keeps table rows together (label + its numbers on one line),
    - plain mode keeps paragraphs in reading order (layout can interleave lines of a scan).
    Pages that contain a table get both; other pages get plain text only."""
    plain = page.extract_text() or ""
    try:
        layout = page.extract_text(extraction_mode="layout") or ""
    except Exception:  # noqa: BLE001 - layout mode is best-effort
        return plain
    table_rows = sum(1 for line in layout.splitlines() if TABLE_ROW.search(line.strip()))
    if table_rows >= 3:
        return f"{layout}\n{SAME_PAGE_NOTE}\n{plain}" if plain.strip() else layout
    return plain or layout


def load_document(data: bytes, filename: str, password: str | None = None) -> Document:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        raw, n_pages = _read_pdf(data, password)
    elif suffix in TEXT_SUFFIXES:
        raw, n_pages = data.decode("utf-8", errors="replace"), 1
    else:
        raise IngestError(f"Unsupported file type '{suffix}'. Use PDF, TXT or MD.")

    text = _clean(raw, mark_columns=suffix == ".pdf")
    if len(text) < 50:
        raise IngestError(
            "Almost no text found. If this is a scanned/photographed letter, it needs OCR "
            "(not supported yet) - try copy-pasting the text instead."
        )
    return Document(source=filename, text=text, pages=n_pages)


def load_path(path: str | Path, password: str | None = None) -> Document:
    p = Path(path)
    return load_document(p.read_bytes(), p.name, password)


def from_text(text: str, source: str = "pasted text") -> Document:
    return load_document(text.encode("utf-8"), f"{source}.txt")
