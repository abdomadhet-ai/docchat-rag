"""Read PDF / DOCX / TXT into page-level text, with OCR fallback for scanned PDF pages."""

from __future__ import annotations

import hashlib
import io
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentLoadError(Exception):
    """Raised with a message that is safe to show directly to the end user."""


@dataclass
class Page:
    text: str
    page_number: int  # 1-based
    ocr: bool = False


@dataclass
class LoadedDocument:
    file_name: str
    file_hash: str
    pages: list[Page] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def ocr_pages(self) -> int:
        return sum(1 for p in self.pages if p.ocr)


def compute_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_document(file_name: str, data: bytes) -> LoadedDocument:
    """Parse raw file bytes. Raises DocumentLoadError for unsupported, corrupt or empty files."""
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"'{file_name}': unsupported file type '{ext or 'none'}'. Supported: PDF, DOCX, TXT. "
            "· نوع الملف غير مدعوم."
        )
    if not data:
        raise DocumentLoadError(f"'{file_name}' is empty. · الملف فاضي.")

    try:
        if ext == ".pdf":
            pages = _load_pdf(data)
        elif ext == ".docx":
            pages = _load_docx(data)
        else:
            pages = _load_txt(data)
    except DocumentLoadError:
        raise
    except Exception as exc:  # library-specific parse errors vary widely; normalise them
        logger.exception("Failed to parse %s", file_name)
        raise DocumentLoadError(
            f"'{file_name}' could not be read — the file may be corrupted ({type(exc).__name__}). "
            "· الملف بايظ أو مش مقروء."
        ) from exc

    pages = [Page(_normalize(p.text), p.page_number, p.ocr) for p in pages]
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise DocumentLoadError(
            f"'{file_name}' contains no extractable text. · الملف مفيهوش نص يتقري."
        )
    return LoadedDocument(file_name=file_name, file_hash=compute_hash(data), pages=pages)


# ---------------------------------------------------------------------------- PDF


def _load_pdf(data: bytes) -> list[Page]:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentLoadError(
            f"Invalid or corrupted PDF ({exc}). · ملف الـ PDF بايظ."
        ) from exc
    if doc.needs_pass:
        raise DocumentLoadError("The PDF is password-protected. · الملف محمي بكلمة سر.")

    pages: list[Page] = []
    with doc:
        for index, page in enumerate(doc, start=1):
            # sort=True gives natural reading order for multi-column layouts.
            text = page.get_text("text", sort=True)
            if len(text.strip()) >= settings.ocr_min_chars:
                pages.append(Page(text, index))
                continue
            ocr_text = _ocr_page(page)
            if ocr_text.strip():
                pages.append(Page(ocr_text, index, ocr=True))
            elif text.strip():
                pages.append(Page(text, index))
    return pages


def find_tesseract() -> str | None:
    """Locate the tesseract binary: explicit setting, PATH, or the active Python environment's bin/."""
    import shutil
    import sys

    candidates = [settings.tesseract_cmd, shutil.which("tesseract"), str(Path(sys.executable).parent / "tesseract")]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def _ocr_page(page) -> str:  # type: ignore[no-untyped-def]
    """Render a page to an image and OCR it. Returns '' if Tesseract is unavailable."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    cmd = find_tesseract()
    if cmd is None:
        logger.warning("Tesseract not installed — skipping OCR for page %s", page.number + 1)
        return ""
    pytesseract.pytesseract.tesseract_cmd = cmd
    # A conda-installed tesseract keeps its language data in <env>/share/tessdata. Point to it
    # explicitly so OCR keeps working even if the environment folder is moved.
    tessdata = Path(cmd).resolve().parent.parent / "share" / "tessdata"
    if "TESSDATA_PREFIX" not in os.environ and tessdata.is_dir():
        os.environ["TESSDATA_PREFIX"] = str(tessdata)
    pix = page.get_pixmap(dpi=settings.ocr_dpi)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        return pytesseract.image_to_string(image, lang=settings.ocr_languages)
    except pytesseract.TesseractNotFoundError:
        logger.warning("Tesseract not installed — skipping OCR for page %s", page.number + 1)
        return ""
    except pytesseract.TesseractError as exc:
        logger.warning("OCR failed on page %s: %s", page.number + 1, exc)
        return ""


# ---------------------------------------------------------------------------- DOCX


def _load_docx(data: bytes) -> list[Page]:
    import zipfile

    import docx
    from docx.oxml.ns import qn

    try:
        document = docx.Document(io.BytesIO(data))
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise DocumentLoadError(
            "Invalid or corrupted DOCX file. · ملف الـ Word بايظ."
        ) from exc

    # DOCX has no fixed pagination. We approximate page numbers from explicit page breaks and
    # Word's "last rendered page break" markers, which Word writes when it saves the file.
    pages: list[list[str]] = [[]]
    body = document.element.body
    for block in body.iterchildren():
        if block.tag == qn("w:p"):
            for run in block.iter(qn("w:r")):
                for child in run:
                    if child.tag == qn("w:t"):
                        pages[-1].append(child.text or "")
                    elif child.tag == qn("w:tab"):
                        pages[-1].append("\t")
                    elif child.tag == qn("w:br") and child.get(qn("w:type")) == "page":
                        pages.append([])
                    elif child.tag == qn("w:lastRenderedPageBreak") and any(s.strip() for s in pages[-1]):
                        pages.append([])
            pages[-1].append("\n\n")
        elif block.tag == qn("w:tbl"):
            for row in block.iter(qn("w:tr")):
                cells = ["".join(t.text or "" for t in cell.iter(qn("w:t"))) for cell in row.iter(qn("w:tc"))]
                pages[-1].append(" | ".join(c.strip() for c in cells) + "\n")
            pages[-1].append("\n")

    return [Page("".join(parts), i) for i, parts in enumerate(pages, start=1)]


# ---------------------------------------------------------------------------- TXT


def _load_txt(data: bytes) -> list[Page]:
    from charset_normalizer import from_bytes

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        if best is None:
            raise DocumentLoadError(
                "Could not detect the text encoding (is this really a text file?). · مش قادر أقرا ترميز الملف."
            )
        text = str(best)
    # Form-feed characters are the conventional page separator in plain text exports.
    return [Page(chunk, i) for i, chunk in enumerate(text.split("\f"), start=1)]


# ---------------------------------------------------------------------------- helpers


def _normalize(text: str) -> str:
    """Collapse noisy whitespace while keeping paragraph breaks (needed by the chunker)."""
    import re
    import unicodedata

    # NFKC folds Arabic presentation forms (e.g. "ﺳﻴﺎﺳﺔ", common in PDF text layers) back to standard
    # letters; otherwise they embed and match as completely different characters.
    text = unicodedata.normalize("NFKC", text)
    # Drop invisible direction marks that OCR and PDF extraction sprinkle into mixed Arabic/English text.
    text = re.sub("[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
