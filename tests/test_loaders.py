from __future__ import annotations

import io
import shutil

import docx
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from loaders import DocumentLoadError, compute_hash, find_tesseract, load_document


def _pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _scanned_pdf_bytes(text: str) -> bytes:
    """A PDF whose only page is an image of text — no text layer, so OCR is required."""
    img = Image.new("RGB", (1400, 300), "white")
    ImageDraw.Draw(img).text((40, 100), text, fill="black", font=ImageFont.load_default(size=56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=700, height=150)
    page.insert_image(page.rect, stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def _docx_bytes(paragraphs: list[str], page_break_after: int | None = None) -> bytes:
    document = docx.Document()
    for i, text in enumerate(paragraphs):
        document.add_paragraph(text)
        if page_break_after is not None and i == page_break_after:
            document.add_page_break()
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- PDF


def test_pdf_extracts_text_per_page() -> None:
    data = _pdf_bytes(["First page content here.", "Second page content here."])
    doc = load_document("report.pdf", data)
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "First page" in doc.pages[0].text
    assert "Second page" in doc.pages[1].text
    assert doc.file_hash == compute_hash(data)


def test_pdf_skips_blank_pages_but_keeps_real_numbers() -> None:
    doc = load_document("gap.pdf", _pdf_bytes(["Page one has enough text.", "", "Page three has enough text."]))
    assert [p.page_number for p in doc.pages] == [1, 3]


@pytest.mark.skipif(find_tesseract() is None, reason="Tesseract not installed")
def test_pdf_scanned_page_uses_ocr() -> None:
    doc = load_document("scan.pdf", _scanned_pdf_bytes("Invoice total 4200 dollars"))
    assert doc.pages[0].ocr is True
    assert "invoice" in doc.pages[0].text.lower()
    assert doc.ocr_pages == 1


def test_corrupted_pdf_raises_friendly_error() -> None:
    with pytest.raises(DocumentLoadError, match="corrupted"):
        load_document("broken.pdf", b"%PDF-1.4 this is not really a pdf")


# --------------------------------------------------------------------------- DOCX


def test_docx_extracts_paragraphs() -> None:
    doc = load_document("notes.docx", _docx_bytes(["Hello world.", "مرحبا بالعالم."]))
    assert "Hello world." in doc.full_text
    assert "مرحبا بالعالم." in doc.full_text


def test_docx_page_breaks_become_pages() -> None:
    doc = load_document("two.docx", _docx_bytes(["On page one.", "On page two."], page_break_after=0))
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "page two" in doc.pages[1].text


def test_docx_tables_are_included() -> None:
    document = docx.Document()
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Price"
    table.cell(0, 1).text = "100"
    buf = io.BytesIO()
    document.save(buf)
    doc = load_document("table.docx", buf.getvalue())
    assert "Price | 100" in doc.full_text


def test_corrupted_docx_raises_friendly_error() -> None:
    with pytest.raises(DocumentLoadError, match="corrupted"):
        load_document("broken.docx", b"PK\x03\x04 not a real zip")


# --------------------------------------------------------------------------- TXT


def test_txt_utf8_arabic() -> None:
    doc = load_document("ar.txt", "السلام عليكم.\n\nهذا نص تجريبي.".encode("utf-8"))
    assert "السلام عليكم." in doc.full_text


def test_txt_legacy_arabic_encoding() -> None:
    text = "هذا ملف نصي مكتوب بترميز ويندوز العربي القديم، ويحتوي على جمل كافية للتعرف عليه."
    doc = load_document("legacy.txt", text.encode("cp1256"))
    assert "ملف نصي" in doc.full_text


def test_txt_form_feed_splits_pages() -> None:
    doc = load_document("paged.txt", b"Page one.\fPage two.")
    assert [p.page_number for p in doc.pages] == [1, 2]


def test_txt_normalizes_whitespace_but_keeps_paragraphs() -> None:
    doc = load_document("ws.txt", b"a   b\r\n\r\n\r\n\r\nc")
    assert doc.pages[0].text == "a b\n\nc"


# --------------------------------------------------------------------------- errors


def test_empty_file_raises() -> None:
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document("empty.txt", b"")


def test_whitespace_only_file_raises() -> None:
    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document("blank.txt", b"   \n\n  ")


def test_unsupported_extension_raises() -> None:
    with pytest.raises(DocumentLoadError, match="unsupported"):
        load_document("image.png", b"\x89PNG")


def test_arabic_presentation_forms_are_normalized() -> None:
    # "سياسة الاسترجاع" written with presentation-form code points, as many PDF text layers store it.
    presentation = "ﺳﻴﺎﺳﺔ ﺍﻻﺳﺘﺮﺟﺎﻉ"
    doc = load_document("forms.txt", presentation.encode("utf-8"))
    assert doc.pages[0].text == "سياسة الاسترجاع"


def test_direction_marks_are_removed() -> None:
    doc = load_document("marks.txt", "\u200eSahab\u200f منصة".encode("utf-8"))
    assert doc.pages[0].text == "Sahab منصة"
