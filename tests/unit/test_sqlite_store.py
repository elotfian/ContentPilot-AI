"""Storage contract tests using synthetic contexts and temporary databases."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

import pytest

from app.adapters.sqlite_store import SQLiteContextStore
from app.domain import Context, ContextAlreadyExistsError, Page, SourceDocument


NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def make_document(role, text):
    return SourceDocument(
        role=role,
        pages=(Page(1, text), Page(2, "Additional synthetic evidence.")),
        sha256=sha256(text.encode("utf-8")).hexdigest(),
        parser_version="synthetic",
    )


@pytest.fixture
def context():
    return Context(
        id=uuid4(),
        scope_id="agency-a",
        sender=make_document("sender", "Synthetic AI services.\nCafé"),
        receiver=make_document("receiver", "Synthetic logistics services."),
        created_at=NOW,
        expires_at=NOW + timedelta(hours=24),
        schema_version=1,
    )


@pytest.fixture
def store(tmp_path):
    return SQLiteContextStore(tmp_path / "runtime" / "contexts.sqlite3")


def stored_ids(store):
    with closing(sqlite3.connect(store.db_path)) as connection:
        rows = connection.execute("SELECT context_id FROM contexts").fetchall()
    return {row[0] for row in rows}


def test_create_and_get(store, context):
    store.create(context)
    assert store.get_active(context.id, context.scope_id, NOW) == context


def test_reopen_store(store, context):
    store.create(context)
    reopened = SQLiteContextStore(store.db_path)
    assert reopened.get_active(context.id, context.scope_id, NOW) == context


def test_repeated_initialization_preserves_records(store, context):
    store.create(context)
    SQLiteContextStore(store.db_path)
    SQLiteContextStore(store.db_path)
    assert stored_ids(store) == {str(context.id)}


def test_unknown_context(store, context):
    store.create(context)
    assert store.get_active(uuid4(), context.scope_id, NOW) is None


@pytest.mark.parametrize("scope", ["agency-b", "agency-a' OR 1=1 --"])
def test_wrong_scope(store, context, scope):
    store.create(context)
    assert store.get_active(context.id, scope, NOW) is None
    assert store.get_active(context.id, context.scope_id, NOW) == context


@pytest.mark.parametrize("offset_us, expected_active", [(-1, True), (0, False), (1, False)])
def test_expiration_boundary(store, context, offset_us, expected_active):
    store.create(context)
    now = context.expires_at + timedelta(microseconds=offset_us)
    result = store.get_active(context.id, context.scope_id, now)
    assert result == (context if expected_active else None)


def test_duplicate_preserves_original(store, context):
    store.create(context)
    duplicate = replace(context, receiver=make_document("receiver", "Different evidence."))
    with pytest.raises(ContextAlreadyExistsError):
        store.create(duplicate)
    assert store.get_active(context.id, context.scope_id, NOW) == context
    assert stored_ids(store) == {str(context.id)}


def test_logical_expiry_does_not_delete_record(store, context):
    store.create(context)
    assert store.get_active(context.id, context.scope_id, context.expires_at) is None
    assert stored_ids(store) == {str(context.id)}


def test_purge_across_scopes_preserves_active(store, context):
    cutoff = context.expires_at
    def at_expiry(scope, offset):
        expiry = cutoff + offset
        return replace(
            context,
            id=uuid4(),
            scope_id=scope,
            created_at=expiry - timedelta(hours=24),
            expires_at=expiry,
        )

    expired = [
        at_expiry("agency-a", timedelta(microseconds=-1)),
        at_expiry("agency-a", timedelta(0)),
        at_expiry("agency-b", timedelta(0)),
    ]
    active = [
        at_expiry("agency-a", timedelta(seconds=1)),
        at_expiry("agency-b", timedelta(seconds=2)),
    ]
    for item in expired + active:
        store.create(item)
    assert store.purge_expired(cutoff) == 3
    assert stored_ids(store) == {str(item.id) for item in active}
    for item in active:
        assert store.get_active(item.id, item.scope_id, cutoff) == item


def test_purge_empty_store(store):
    assert store.purge_expired(NOW) == 0


def test_repeated_purge(store, context):
    store.create(context)
    assert store.purge_expired(context.expires_at) == 1
    assert store.purge_expired(context.expires_at) == 0
    assert stored_ids(store) == set()
