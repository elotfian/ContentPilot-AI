"""Storage boundaries and failures; synthetic data and temporary databases only."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import pytest

import app.adapters.sqlite_store as sqlite_store
from app.adapters.sqlite_store import SQLiteContextStore
from app.domain import (
    Context, ContextLimitExceededError, Page, SourceDocument,
    StoreUnavailableError,
)

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
LIMIT = 256 * 1024


def make_document(role, text):
    return SourceDocument(
        role=role,
        pages=(Page(1, text),),
        sha256=sha256(text.encode("utf-8")).hexdigest(),
        parser_version="synthetic",
    )


@pytest.fixture
def context():
    return Context(
        id=uuid4(),
        scope_id="agency-a",
        sender=make_document("sender", "Synthetic AI engineering services."),
        receiver=make_document("receiver", "Synthetic logistics services."),
        created_at=NOW,
        expires_at=NOW + timedelta(hours=24),
        schema_version=1,
    )


@pytest.fixture
def store(tmp_path):
    return SQLiteContextStore(tmp_path / "contexts.sqlite3")


def stored_ids(store):
    with closing(sqlite3.connect(store.db_path)) as connection:
        rows = connection.execute("SELECT context_id FROM contexts").fetchall()
    return {row[0] for row in rows}


def reference_size(context):
    """Independent calculation for the agreed compact JSON size convention."""
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)

    def microseconds(value):
        delta = value - epoch
        return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds

    record = {
        "context_id": str(context.id),
        "scope_id": context.scope_id,
        "sender": asdict(context.sender),
        "receiver": asdict(context.receiver),
        "created_at_us": microseconds(context.created_at),
        "expires_at_us": microseconds(context.expires_at),
        "schema_version": context.schema_version,
    }
    return len(json.dumps(record, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8"))


def sized_context(context, target):
    sender = make_document("sender", "界" * 44_000)
    receiver_text = "界" * 42_000
    base = replace(context, sender=sender,
                   receiver=make_document("receiver", receiver_text))
    padding = target - reference_size(base)
    assert padding >= 0
    result = replace(base, receiver=make_document("receiver", receiver_text + "A" * padding))
    assert reference_size(result) == target
    assert all(sum(len(p.text) for p in doc.pages) <= 50_000
               for doc in (result.sender, result.receiver))
    return result


@pytest.mark.parametrize("size", [LIMIT - 1, LIMIT, LIMIT + 1])
def test_serialized_byte_boundary(store, context, size):
    assert sqlite_store.MAX_CONTEXT_BYTES == LIMIT
    candidate = sized_context(context, size)
    if size <= LIMIT:
        store.create(candidate)
        assert store.get_active(candidate.id, candidate.scope_id, NOW) == candidate
    else:
        store.create(context)
        candidate = replace(candidate, id=uuid4())
        with pytest.raises(ContextLimitExceededError):
            store.create(candidate)
        assert stored_ids(store) == {str(context.id)}
        assert store.get_active(context.id, context.scope_id, NOW) == context


@pytest.mark.parametrize("defect", ["uuid", "empty_scope", "long_scope",
    "bool_version", "future_version", "naive_time", "zero_lifetime", "swapped_roles"])
def test_invalid_context_not_inserted(store, context, defect):
    store.create(context)
    candidate = replace(context, id=uuid4())
    changes = {
        "uuid": {"id": UUID(int=0)},
        "empty_scope": {"scope_id": ""},
        "long_scope": {"scope_id": "x" * 101},
        "bool_version": {"schema_version": True},
        "future_version": {"schema_version": 2},
        "naive_time": {"created_at": NOW.replace(tzinfo=None)},
        "zero_lifetime": {"expires_at": NOW},
        "swapped_roles": {"sender": context.receiver, "receiver": context.sender},
    }
    with pytest.raises(ValueError):
        store.create(replace(candidate, **changes[defect]))
    assert stored_ids(store) == {str(context.id)}
    assert store.get_active(context.id, context.scope_id, NOW) == context


@pytest.mark.parametrize("defect", ["malformed_json", "wrong_role", "page_order",
    "invalid_hash", "schema_version", "invalid_timestamp", "oversized_context"])
def test_invalid_stored_record_rejected(store, context, defect):
    store.create(context)
    other = replace(context, id=uuid4())
    store.create(other)
    payload = asdict(context.sender)
    # SQL identifiers below are fixed test constants, never external inputs.
    if defect == "schema_version":
        updates = {"schema_version": 2}
    elif defect == "invalid_timestamp":
        updates = {"expires_at_us": "not-an-integer"}
    elif defect == "oversized_context":
        large = sized_context(context, LIMIT + 1)
        updates = {"sender_json": json.dumps(asdict(large.sender), ensure_ascii=False),
                   "receiver_json": json.dumps(asdict(large.receiver), ensure_ascii=False)}
    else:
        if defect == "wrong_role":
            payload["role"] = "receiver"
        elif defect == "page_order":
            payload["pages"][0]["page_number"] = 2
        elif defect == "invalid_hash":
            payload["sha256"] = "invalid"
        updates = {"sender_json": "{" if defect == "malformed_json" else json.dumps(payload)}

    with closing(sqlite3.connect(store.db_path)) as connection:
        with connection:
            for column, value in updates.items():
                connection.execute(f"UPDATE contexts SET {column} = ? WHERE context_id = ?",
                                   (value, str(context.id)))

    with pytest.raises(RuntimeError, match="Invalid stored context"):
        store.get_active(context.id, context.scope_id, NOW)
    assert store.get_active(other.id, other.scope_id, NOW) == other
    assert stored_ids(store) == {str(context.id), str(other.id)}


@pytest.mark.parametrize("operation", ["create", "get_active", "purge_expired"])
def test_database_lock_is_controlled(store, context, monkeypatch, operation):
    store.create(context)
    candidate = replace(context, id=uuid4())
    # A shorter lock wait keeps this test fast; the application default stays 5 s.
    monkeypatch.setattr(sqlite_store, "BUSY_TIMEOUT_SECONDS", 0.05)
    with closing(sqlite3.connect(store.db_path, isolation_level=None)) as locker:
        # Explicit rollback-journal mode, so EXCLUSIVE blocks both reads and writes.
        assert locker.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
        locker.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(StoreUnavailableError, match="storage is unavailable") as exc:
                if operation == "create":
                    store.create(candidate)
                elif operation == "get_active":
                    store.get_active(context.id, context.scope_id, NOW)
                else:
                    store.purge_expired(context.expires_at)
            assert isinstance(exc.value.__cause__, sqlite3.OperationalError)
            assert exc.value.__cause__.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
        finally:
            locker.execute("ROLLBACK")
    # The lock has been released. No failed operation changed the records.
    assert stored_ids(store) == {str(context.id)}
    assert store.get_active(context.id, context.scope_id, NOW) == context
    store.create(candidate)
    assert store.get_active(candidate.id, candidate.scope_id, NOW) == candidate


PROCESS_SCRIPT = r'''
import sys
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID
from app.domain import Context, Page, SourceDocument
from app.adapters.sqlite_store import SQLiteContextStore

mode, db_path, identifier = sys.argv[1:]
now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

def doc(role, text):
    return SourceDocument(role=role, pages=(Page(1, text),),
        sha256=sha256(text.encode("utf-8")).hexdigest(), parser_version="synthetic")

context = Context(id=UUID(identifier), scope_id="agency-a",
    sender=doc("sender", "Synthetic engineering services.\nCafé"),
    receiver=doc("receiver", "Synthetic logistics services."),
    created_at=now, expires_at=now + timedelta(hours=24), schema_version=1)
store = SQLiteContextStore(Path(db_path))
if mode == "write":
    store.create(context)
    print("WRITE_OK")
elif mode == "read":
    assert store.get_active(context.id, context.scope_id, now) == context
    assert store.get_active(context.id, "agency-b", now) is None
    assert store.get_active(context.id, context.scope_id, context.expires_at) is None
    print("READ_OK")
else:
    raise ValueError("Unknown mode")
'''


def test_persistence_across_processes(tmp_path):
    path = tmp_path / "restart.sqlite3"
    identifier = str(uuid4())
    root = Path(__file__).resolve().parents[2]
    for mode in ("write", "read"):
        result = subprocess.run(
            [sys.executable, "-c", PROCESS_SCRIPT, mode, str(path), identifier],
            cwd=root, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == f"{mode.upper()}_OK"
    assert path.is_file()
