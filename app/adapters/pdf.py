"""PDF text extraction adapter."""

import re
import unicodedata
from hashlib import sha256
from io import BytesIO
from typing import BinaryIO

import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException
from pdfminer.pdfexceptions import PDFException
from pdfminer.psexceptions import PSEOF

from app.domain import (
    Page,
    Role,
    SourceDocument,
    InvalidPdfError,
    PdfLimitExceededError,
    UnusablePdfError,
)

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_PDF_CHARACTERS = 50_000
MIN_PAGE_ALNUM = 20
MIN_PAGE_ALNUM_RATIO = 0.30


def _read_pdf_bytes(stream: BinaryIO) -> bytes:
    content = bytearray()

    while len(content) <= MAX_PDF_BYTES:
        remaining = MAX_PDF_BYTES + 1 - len(content)

        chunk = stream.read(min(65_536, remaining))

        if chunk == b"":
            break

        content.extend(chunk)

    if len(content) > MAX_PDF_BYTES:
        raise PdfLimitExceededError(
            "PDF exceeds the maximum allowed size."
        )

    if not content:
        raise InvalidPdfError("The PDF is empty.")

    return bytes(content)

def _validate_page_text(text: str, page_number: int) -> None:

    visible = [char for char in text if not char.isspace()]

    alnum = sum(char.isalnum() for char in visible)

    if alnum < MIN_PAGE_ALNUM or alnum / max(1, len(visible)) < MIN_PAGE_ALNUM_RATIO:
        raise UnusablePdfError(f"Page {page_number} has insufficient readable text.")

    if (
        "\ufffd" in text
        or re.search(r"\(cid:\d+\)", text)
        or any(
            unicodedata.category(char) in {"Cc", "Cs"} and char not in "\t\n\r"
            for char in text
        )
    ):
        raise UnusablePdfError(f"Page {page_number} contains suspicious characters.")


class PdfPlumberParser:

    def extract(self, stream: BinaryIO, role: Role) -> SourceDocument:

        content = _read_pdf_bytes(stream)

        if not content.startswith(b"%PDF-"):
            raise InvalidPdfError("The file does not have a valid PDF header.")

        document_hash = sha256(content).hexdigest()

        pages = []

        try:
            with pdfplumber.open(BytesIO(content)) as pdf:

                if pdf.doc.encryption is not None:
                    raise InvalidPdfError("Encrypted PDFs are not supported.")

                if not pdf.pages:
                    raise UnusablePdfError("The PDF contains no pages.")

                if len(pdf.pages) > MAX_PDF_PAGES:
                    raise PdfLimitExceededError(
                        "PDF exceeds the maximum allowed page count."
                    )

                total_characters = 0

                for page_number, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""

                    total_characters += len(text)

                    if total_characters > MAX_PDF_CHARACTERS:
                        raise PdfLimitExceededError(
                            "PDF exceeds the maximum allowed character count."
                        )

                    _validate_page_text(text, page_number)

                    pages.append(Page(page_number=page_number, text=text))

        except (PdfminerException, PDFException, PSEOF) as exc:
            raise InvalidPdfError("The PDF is malformed or encrypted.") from exc

        return SourceDocument(
            role=role,
            pages=tuple(pages),
            sha256=document_hash,
            parser_version=pdfplumber.__version__,
        )
