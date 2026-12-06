import pytest
from pypdf import PdfWriter

from offerlens.ingest import IngestError, from_text, load_document


def make_pdf(lines: list[str], password: str | None = None) -> bytes:
    """Build a tiny one-page text PDF by hand (no extra dependency needed)."""
    content = "BT /F1 12 Tf 14 TL 50 750 Td " + " ".join(f"({t}) Tj T*" for t in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    data = out.encode("latin-1")
    if password:
        import io

        from pypdf import PdfReader

        w = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
        w.encrypt(password, algorithm="AES-256")
        buf = io.BytesIO()
        w.write(buf)
        data = buf.getvalue()
    return data


LINES = ["Offer of Employment - Fictional Corp", "Annual CTC: INR 12,00,000", "Notice: 30 days"]


def test_text_gets_line_numbers_and_cleanup():
    d = from_text("Line one   with   spaces\n\n\n\nLine two of the offer letter text here, long enough.")
    assert d.lines == ["Line one with spaces", "", "Line two of the offer letter text here, long enough."]
    assert d.numbered().splitlines()[0] == "L1: Line one with spaces"


def test_pdf_text_extracted():
    d = load_document(make_pdf(LINES), "offer.pdf")
    assert "Annual CTC: INR 12,00,000" in d.text
    assert d.pages == 1


def test_password_pdf():
    data = make_pdf(LINES, password="ABCDE1234F")
    with pytest.raises(IngestError, match="password-protected"):
        load_document(data, "payslip.pdf")
    with pytest.raises(IngestError, match="Wrong PDF password"):
        load_document(data, "payslip.pdf", password="nope")
    assert "Notice: 30 days" in load_document(data, "payslip.pdf", password="ABCDE1234F").text


def test_scanned_or_empty_pdf_explains_ocr():
    with pytest.raises(IngestError, match="OCR"):
        load_document(make_pdf([""]), "scan.pdf")


def test_unsupported_type():
    with pytest.raises(IngestError, match="Unsupported"):
        load_document(b"hello", "offer.docx")


def test_pdf_encrypted_with_empty_open_password_needs_no_password():
    # Common for payslips: opens in any viewer, encryption only restricts editing/printing
    import io

    from pypdf import PdfReader

    w = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(LINES))))
    w.encrypt(user_password="", owner_password="payroll-owner-secret", algorithm="AES-256")
    buf = io.BytesIO()
    w.write(buf)
    assert "Notice: 30 days" in load_document(buf.getvalue(), "payslip.pdf").text
