"""Tests of actual PDF extraction using synthetic documents only."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pdfplumber
import pytest

from app.adapters.pdf import PdfPlumberParser
from app.domain import (
    InvalidPdfError,
    PdfLimitExceededError,
    UnusablePdfError,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdf"


def _extract(filename, role="sender"):
    with (FIXTURES / filename).open("rb") as stream:
        return PdfPlumberParser().extract(stream, role)


@pytest.mark.parametrize("role", ["sender", "receiver"])
def test_plain_pdf(role):
    document = _extract("plain.pdf", role)

    assert document.role == role
    assert len(document.pages) == 1
    assert document.pages[0].page_number == 1
    assert document.pages[0].text == (
        "Example company provides fictional engineering services."
    )
    assert document.sha256 == sha256(
        (FIXTURES / "plain.pdf").read_bytes()
    ).hexdigest()
    assert document.parser_version == pdfplumber.__version__


def test_multiple_pages_preserve_order():
    document = _extract("multi.pdf", "receiver")

    assert document.role == "receiver"
    assert [page.page_number for page in document.pages] == [1, 2]
    assert [page.text for page in document.pages] == [
        "Synthetic sender provides fictional engineering services.",
        "Synthetic receiver operates fictional distribution centers.",
    ]


@pytest.mark.parametrize(
    "content, message",
    [
        (b"", "empty"),
        (b"Hello world", "valid PDF header"),
        (b"%PDF-1.7\nInvalid content", "malformed or encrypted"),
    ],
)
def test_invalid_pdf(content, message):
    with pytest.raises(InvalidPdfError, match=message):
        PdfPlumberParser().extract(BytesIO(content), "sender")


@pytest.mark.parametrize("filename", ["password.pdf", "encrypted_open.pdf"])
def test_encrypted_pdf(filename):
    with pytest.raises(InvalidPdfError, match="[Ee]ncrypted"):
        _extract(filename)


@pytest.mark.parametrize(
    "filename, page_number",
    [
        ("blank.pdf", 1),
        ("image_only.pdf", 1),
        ("mixed_blank.pdf", 2),
        ("short.pdf", 1),
    ],
)
def test_unusable_pdf(filename, page_number):
    with pytest.raises(
        UnusablePdfError,
        match=f"Page {page_number} has insufficient readable text",
    ):
        _extract(filename)


@pytest.mark.parametrize("page_count", [19, 20])
def test_allowed_page_counts(page_count):
    document = _extract(f"pages_{page_count}.pdf")
    assert len(document.pages) == page_count


def test_excessive_page_count():
    with pytest.raises(PdfLimitExceededError, match="page count"):
        _extract("pages_21.pdf")


@pytest.mark.parametrize("character_count", [49_999, 50_000])
def test_allowed_character_counts(character_count):
    document = _extract(f"chars_{character_count}.pdf")
    assert sum(len(page.text) for page in document.pages) == character_count


def test_excessive_character_count():
    with pytest.raises(PdfLimitExceededError, match="character count"):
        _extract("chars_50001.pdf")
