"""Contracts to be implemented by the A2 adapters."""
from datetime import datetime
from typing import BinaryIO, Protocol
from uuid import UUID

from app.domain import Context, Role, SourceDocument


class PdfParser(Protocol):
    def extract(self, stream: BinaryIO, role: Role) -> SourceDocument: ...


class ContextStore(Protocol):
    def create(self, context: Context) -> None: ...

    def get_active(self, context_id: UUID, scope_id: str, now: datetime) -> Context | None: ...

    def purge_expired(self, now: datetime) -> int: ...
