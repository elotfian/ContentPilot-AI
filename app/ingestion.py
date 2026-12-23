
"""Application service for context creation."""

from datetime import datetime, timedelta, timezone
from typing import BinaryIO, Callable
from uuid import UUID, uuid4

from app.domain import Context
from app.ports import PdfParser, ContextStore


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ContextService:

    def __init__(
        self,
        parser: PdfParser,
        store: ContextStore,
        *,
        scope_id: str = "local-demo",
        ttl_seconds: int = 86400,
        clock: Callable[[], datetime] = utc_now,
        id_factory: Callable[[], UUID] = uuid4,
    ) -> None:

        if (
            not isinstance(scope_id, str)
            or not 1 <= len(scope_id) <= 100
        ):
            raise ValueError("Invalid context scope.")

        if (
            type(ttl_seconds) is not int
            or not 1 <= ttl_seconds <= 86400
        ):
            raise ValueError("Invalid context lifetime.")

        self.parser = parser
        self.store = store
        self.scope_id = scope_id
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self.id_factory = id_factory

    def create_context(
        self,
        sender_stream: BinaryIO,
        receiver_stream: BinaryIO,
    ) -> UUID:

        sender = self.parser.extract(
            sender_stream,
            "sender",
        )

        receiver = self.parser.extract(
            receiver_stream,
            "receiver",
        )

        if sender.role != "sender" or receiver.role != "receiver":
            raise RuntimeError("Unexpected document role.")

        created_at = self.clock()

        if created_at.utcoffset() is None:
            raise RuntimeError("Clock must return an aware datetime.")

        created_at = created_at.astimezone(timezone.utc)

        expires_at = created_at + timedelta(
            seconds=self.ttl_seconds
        )

        context_id = self.id_factory()

        if not isinstance(context_id, UUID) or context_id.version != 4:
            raise RuntimeError("ID factory must return UUIDv4.")

        context = Context(
            id=context_id,
            scope_id=self.scope_id,
            sender=sender,
            receiver=receiver,
            created_at=created_at,
            expires_at=expires_at,
            schema_version=1,
        )

        self.store.create(context)

        return context.id
