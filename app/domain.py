"""Infrastructure-independent context values; adapters enforce input quality."""
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

Role = Literal["sender", "receiver"]


@dataclass(frozen=True, slots=True)
class Page:
    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class SourceDocument:
    role: Role
    pages: tuple[Page, ...]
    sha256: str
    parser_version: str


@dataclass(frozen=True, slots=True)
class Context:
    id: UUID
    scope_id: str
    sender: SourceDocument
    receiver: SourceDocument
    created_at: datetime
    expires_at: datetime
    schema_version: int = 1


class DomainError(Exception):
    """Base for expected application failures, not an HTTP exception."""


class InvalidPdfError(DomainError):
    """The supplied PDF is invalid."""


class PdfLimitExceededError(DomainError):
    """The PDF exceeds an allowed resource limit."""


class UnusablePdfError(DomainError):
    """The PDF does not contain usable textual evidence."""


class ContextLimitExceededError(DomainError):
    """The context exceeds an allowed resource limit."""


class ContextAlreadyExistsError(DomainError):
    """A context with the same identifier already exists."""


class StoreUnavailableError(DomainError):
    """The context storage operation is unavailable."""