
"""SQLite adapter for persistent context storage."""

import sqlite3

from contextlib import closing
from pathlib import Path

import json

from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from app.domain import Page, Role, SourceDocument

from uuid import UUID

from app.domain import (
    Context,
    ContextLimitExceededError,
    ContextAlreadyExistsError,
    StoreUnavailableError,
)

BUSY_TIMEOUT_SECONDS = 5.0


CREATE_CONTEXTS_TABLE = """
CREATE TABLE IF NOT EXISTS contexts (
    context_id TEXT PRIMARY KEY NOT NULL,
    scope_id TEXT NOT NULL,
    sender_json TEXT NOT NULL,
    receiver_json TEXT NOT NULL,
    created_at_us INTEGER NOT NULL,
    expires_at_us INTEGER NOT NULL,
    schema_version INTEGER NOT NULL,

    CHECK (expires_at_us > created_at_us),
    CHECK (schema_version >= 1)
)
"""


CREATE_EXPIRY_INDEX = """
CREATE INDEX IF NOT EXISTS idx_contexts_expiry
ON contexts (expires_at_us)
"""

def _serialize_document(
    document: SourceDocument,
) -> str:

    return json.dumps(
        asdict(document),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _deserialize_document(
    payload: str,
    expected_role: Role,
) -> SourceDocument:

    data = json.loads(payload)

    if not isinstance(data, dict):
        raise ValueError("Invalid stored document.")

    if set(data) != {
        "role",
        "pages",
        "sha256",
        "parser_version",
    }:
        raise ValueError("Invalid stored document fields.")

    if data["role"] != expected_role:
        raise ValueError("Stored document role mismatch.")

    if not isinstance(data["pages"], list) or not data["pages"]:
        raise ValueError("Invalid stored pages.")

    pages = []

    for number, page in enumerate(
        data["pages"], start=1
    ):
        if not isinstance(page, dict):
            raise ValueError("Invalid stored page.")

        if set(page) != {"page_number", "text"}:
            raise ValueError("Invalid stored page fields.")

        if (
            type(page["page_number"]) is not int
            or page["page_number"] != number
            or not isinstance(page["text"], str)
        ):
            raise ValueError("Invalid stored page data.")

        pages.append(
            Page(
                page_number=number,
                text=page["text"],
            )
        )

    if (
        not isinstance(data["sha256"], str)
        or len(data["sha256"]) != 64
        or any(
            char not in "0123456789abcdef"
            for char in data["sha256"]
        )
    ):
        raise ValueError("Invalid stored document hash.")

    if (
        not isinstance(data["parser_version"], str)
        or not data["parser_version"]
    ):
        raise ValueError("Invalid stored parser version.")

    return SourceDocument(
        role=expected_role,
        pages=tuple(pages),
        sha256=data["sha256"],
        parser_version=data["parser_version"],
    )


EPOCH = datetime(
    1970, 1, 1,
    tzinfo=timezone.utc,
)


def _datetime_to_epoch_us(
    value: datetime,
) -> int:

    if value.utcoffset() is None:
        raise ValueError(
            "Datetime must be timezone-aware."
        )

    delta = value - EPOCH

    return delta // timedelta(microseconds=1)


def _epoch_us_to_datetime(
    value: int,
) -> datetime:

    if type(value) is not int:
        raise ValueError(
            "Stored timestamp must be an integer."
        )

    return EPOCH + timedelta(microseconds=value)


MAX_CONTEXT_BYTES = 256 * 1024


INSERT_CONTEXT = """
INSERT INTO contexts (
    context_id,
    scope_id,
    sender_json,
    receiver_json,
    created_at_us,
    expires_at_us,
    schema_version
)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""

def _context_to_row(context: Context) -> tuple:

    if (
        not isinstance(context.id, UUID)
        or context.id.version != 4
    ):
        raise ValueError("Context ID must be UUIDv4.")

    if (
        not isinstance(context.scope_id, str)
        or not 1 <= len(context.scope_id) <= 100
    ):
        raise ValueError("Invalid context scope.")

    if (
        type(context.schema_version) is not int
        or context.schema_version != 1
    ):
        raise ValueError("Unsupported context schema version.")

    created_at = _datetime_to_epoch_us(
        context.created_at
    )

    expires_at = _datetime_to_epoch_us(
        context.expires_at
    )

    if expires_at <= created_at:
        raise ValueError("Invalid context lifetime.")

    sender_json = _serialize_document(context.sender)
    receiver_json = _serialize_document(context.receiver)

    _deserialize_document(sender_json, "sender")
    _deserialize_document(receiver_json, "receiver")

    record = {
        "context_id": str(context.id),
        "scope_id": context.scope_id,
        "sender": json.loads(sender_json),
        "receiver": json.loads(receiver_json),
        "created_at_us": created_at,
        "expires_at_us": expires_at,
        "schema_version": context.schema_version,
    }

    payload = json.dumps(
        record,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    if len(payload) > MAX_CONTEXT_BYTES:
        raise ContextLimitExceededError(
            "Serialized context exceeds the maximum allowed size."
        )

    return (
        str(context.id),
        context.scope_id,
        sender_json,
        receiver_json,
        created_at,
        expires_at,
        context.schema_version,
    )

SELECT_ACTIVE_CONTEXT = """
SELECT
    context_id,
    scope_id,
    sender_json,
    receiver_json,
    created_at_us,
    expires_at_us,
    schema_version
FROM contexts
WHERE context_id = ?
    AND scope_id = ?
    AND expires_at_us > ?
"""
DELETE_EXPIRED_CONTEXTS = """
DELETE FROM contexts
WHERE expires_at_us <= ?
"""

def _row_to_context(row: sqlite3.Row) -> Context:

    try:

        if (
            type(row["schema_version"]) is not int
            or row["schema_version"] != 1
        ):
            raise ValueError(
                "Unsupported stored schema version."
            )

        if not isinstance(row["context_id"], str):
            raise ValueError("Invalid stored context ID.")

        context_id = UUID(row["context_id"])

        if str(context_id) != row["context_id"]:
            raise ValueError("Noncanonical context ID.")

        context = Context(
            id=context_id,
            scope_id=row["scope_id"],

            sender=_deserialize_document(
                row["sender_json"],
                "sender",
            ),

            receiver=_deserialize_document(
                row["receiver_json"],
                "receiver",
            ),

            created_at=_epoch_us_to_datetime(
                row["created_at_us"]
            ),

            expires_at=_epoch_us_to_datetime(
                row["expires_at_us"]
            ),

            schema_version=row["schema_version"],
        )

        _context_to_row(context)

        return context

    except (
        ValueError,
        TypeError,
        OverflowError,
        KeyError,
        IndexError,
        ContextLimitExceededError,
    ) as exc:

        raise RuntimeError(
            "Invalid stored context."
        ) from exc

class SQLiteContextStore:

    def __init__(self, db_path: Path) -> None:

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    def _connect(self) -> sqlite3.Connection:

        connection = sqlite3.connect(
            self.db_path,
            timeout=BUSY_TIMEOUT_SECONDS,
            autocommit=False,
        )

        connection.row_factory = sqlite3.Row

        return connection

    def _initialize(self) -> None:

        with closing(self._connect()) as connection:

            with connection:

                connection.execute(
                    CREATE_CONTEXTS_TABLE
                )

                connection.execute(
                    CREATE_EXPIRY_INDEX
                )


    def create(self, context: Context) -> None:

        values = _context_to_row(context)

        try:
            with closing(self._connect()) as connection:

                with connection:

                    connection.execute(
                        INSERT_CONTEXT,
                        values,
                    )

        except sqlite3.IntegrityError as exc:

            if (
                exc.sqlite_errorcode
                == sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY
            ):
                raise ContextAlreadyExistsError(
                    "Context identifier already exists."
                ) from exc

            raise RuntimeError(
                "Context integrity constraint failed."
            ) from exc

        except sqlite3.OperationalError as exc:

            raise StoreUnavailableError(
                "Context storage is unavailable."
            ) from exc

        except sqlite3.DatabaseError as exc:

            raise RuntimeError(
                "Context storage operation failed."
            ) from exc

    def get_active(
        self,
        context_id: UUID,
        scope_id: str,
        now: datetime,
    ) -> Context | None:

        if (
            not isinstance(context_id, UUID)
            or context_id.version != 4
        ):
            raise ValueError("Context ID must be UUIDv4.")

        if (
            not isinstance(scope_id, str)
            or not 1 <= len(scope_id) <= 100
        ):
            raise ValueError("Invalid context scope.")

        now_us = _datetime_to_epoch_us(now)

        try:
            with closing(self._connect()) as connection:

                with connection:

                    row = connection.execute(
                        SELECT_ACTIVE_CONTEXT,
                        (
                            str(context_id),
                            scope_id,
                            now_us,
                        ),
                    ).fetchone()

        except sqlite3.OperationalError as exc:

            raise StoreUnavailableError(
                "Context storage is unavailable."
            ) from exc

        except sqlite3.DatabaseError as exc:

            raise RuntimeError(
                "Context storage operation failed."
            ) from exc

        if row is None:
            return None

        return _row_to_context(row)


    def purge_expired(self, now: datetime) -> int:

        now_us = _datetime_to_epoch_us(now)

        try:
            with closing(self._connect()) as connection:

                with connection:

                    cursor = connection.execute(
                        DELETE_EXPIRED_CONTEXTS,
                        (now_us,),
                    )

                    deleted = cursor.rowcount

        except sqlite3.OperationalError as exc:

            raise StoreUnavailableError(
                "Context storage is unavailable."
            ) from exc

        except sqlite3.DatabaseError as exc:

            raise RuntimeError(
                "Context storage operation failed."
            ) from exc

        return deleted
