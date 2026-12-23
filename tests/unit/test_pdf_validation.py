
"""Unit tests for PDF input and text validation."""

from io import BytesIO

import pytest

from app.adapters.pdf import (
    MAX_PDF_BYTES,
    _read_pdf_bytes,
    _validate_page_text,
)

from app.domain import (
    InvalidPdfError,
    PdfLimitExceededError,
    UnusablePdfError,
)


def test_read_valid_bytes():
    content = b"Example binary content"

    result = _read_pdf_bytes(BytesIO(content))

    assert result == content


def test_read_empty_input():
    with pytest.raises(InvalidPdfError):
        _read_pdf_bytes(BytesIO(b""))


@pytest.mark.parametrize(
    "size",
    [
        MAX_PDF_BYTES - 1,
        MAX_PDF_BYTES,
    ],
)
def test_read_allowed_sizes(size):
    content = b"x" * size

    result = _read_pdf_bytes(BytesIO(content))

    assert len(result) == size


def test_read_oversized_input():
    content = b"x" * (MAX_PDF_BYTES + 1)

    with pytest.raises(PdfLimitExceededError):
        _read_pdf_bytes(BytesIO(content))


class ShortReadStream(BytesIO):

    def read(self, size=-1):
        if size < 0:
            size = 7

        return super().read(min(size, 7))


def test_short_reads():
    content = b"Example company provides AI services."

    stream = ShortReadStream(content)

    result = _read_pdf_bytes(stream)

    assert result == content


@pytest.mark.parametrize(
    "text",
    [
        "Example company provides AI services.",
        "A" * 20,
        "A" * 30 + "!" * 70,
        "Example company\nprovides\tAI services.",
    ],
)
def test_usable_page_text(text):
    _validate_page_text(text, 1)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\t",
        "A" * 19,
        "A" * 29 + "!" * 71,
        "!" * 100,
    ],
)
def test_insufficient_page_text(text):
    with pytest.raises(UnusablePdfError):
        _validate_page_text(text, 1)


@pytest.mark.parametrize(
    "character",
    [
        "\ufffd",
        "(cid:123)",
        "\x00",
        "\ud800",
    ],
)
def test_suspicious_characters(character):
    text = (
        "Example company provides engineering services."
        + character
    )

    with pytest.raises(
        UnusablePdfError,
        match="suspicious characters",
    ):
        _validate_page_text(text, 1)
