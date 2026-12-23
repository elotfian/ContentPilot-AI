"""Unit tests of context coordination, using controlled test doubles."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from uuid import UUID

import pytest

from app.domain import (
    Context,
    ContextAlreadyExistsError,
    ContextLimitExceededError,
    InvalidPdfError,
    Page,
    SourceDocument,
    StoreUnavailableError,
    UnusablePdfError,
)
from app.ingestion import ContextService

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CONTEXT_ID = UUID("550e8400-e29b-41d4-a716-446655440000")
SENDER = b"Synthetic sender text for a unit test."
RECEIVER = b"Synthetic receiver text for a unit test."


def make_document(role, content):
    return SourceDocument(
        role=role,
        pages=(Page(page_number=1, text=content.decode("utf-8")),),
        sha256=sha256(content).hexdigest(),
        parser_version="synthetic",
    )


class FakeParser:
    def __init__(self, events):
        self.events = events
        self.fail_role = None
        self.error = None
        self.wrong_role = None

    def extract(self, stream, role):
        self.events.append(f"parse:{role}")
        if role == self.fail_role:
            raise self.error
        content = stream.read()
        if role == self.wrong_role:
            role = "receiver" if role == "sender" else "sender"
        return make_document(role, content)


class RecordingStore:
    """Record creation attempts; simulate successful or rejected writes."""

    def __init__(self, events):
        self.events = events
        self.attempts = []
        self.saved = []
        self.error = None

    def create(self, context):
        self.events.append("store")
        self.attempts.append(context)
        if self.error is not None:
            raise self.error
        self.saved.append(context)

    def get_active(self, context_id, scope_id, now):
        raise NotImplementedError("Not needed for context creation tests.")

    def purge_expired(self, now):
        raise NotImplementedError("Not needed for context creation tests.")


@pytest.fixture
def rig():
    events = []
    parser = FakeParser(events)
    store = RecordingStore(events)

    def clock():
        events.append("clock")
        return NOW

    def id_factory():
        events.append("id")
        return CONTEXT_ID

    service = ContextService(
        parser, store, scope_id="test-scope", ttl_seconds=86400,
        clock=clock, id_factory=id_factory,
    )
    return service, parser, store, events


def run_creation(service):
    with BytesIO(SENDER) as sender, BytesIO(RECEIVER) as receiver:
        return service.create_context(sender, receiver)


def test_successful_creation(rig):
    service, parser, store, events = rig
    with BytesIO(SENDER) as sender, BytesIO(RECEIVER) as receiver:
        result = service.create_context(sender, receiver)
        assert not sender.closed and not receiver.closed

    expected = Context(
        id=CONTEXT_ID, scope_id="test-scope",
        sender=make_document("sender", SENDER),
        receiver=make_document("receiver", RECEIVER),
        created_at=NOW, expires_at=NOW + timedelta(hours=24),
        schema_version=1,
    )
    assert result == CONTEXT_ID
    assert store.attempts == store.saved == [expected]
    assert events == ["parse:sender", "parse:receiver", "clock", "id", "store"]


@pytest.mark.parametrize("role, error_type, expected_events", [
    ("sender", InvalidPdfError, ["parse:sender"]),
    ("receiver", UnusablePdfError, ["parse:sender", "parse:receiver"]),
])
def test_parser_failure_prevents_storage(rig, role, error_type, expected_events):
    service, parser, store, events = rig
    parser.fail_role = role
    parser.error = error_type("Synthetic extraction failure.")
    with pytest.raises(error_type) as caught:
        run_creation(service)
    assert caught.value is parser.error
    assert events == expected_events
    assert store.attempts == store.saved == []


@pytest.mark.parametrize("role", ["sender", "receiver"])
def test_wrong_document_role_rejected(rig, role):
    service, parser, store, events = rig
    parser.wrong_role = role
    with pytest.raises(RuntimeError, match="Unexpected document role"):
        run_creation(service)
    assert events == ["parse:sender", "parse:receiver"]
    assert store.attempts == store.saved == []


@pytest.mark.parametrize("error_type", [
    ContextLimitExceededError, ContextAlreadyExistsError, StoreUnavailableError,
])
def test_store_failure_propagates(rig, error_type):
    service, parser, store, events = rig
    store.error = error_type("Synthetic storage failure.")
    with pytest.raises(error_type) as caught:
        run_creation(service)
    assert caught.value is store.error
    assert len(store.attempts) == 1
    assert store.saved == []
    assert events == ["parse:sender", "parse:receiver", "clock", "id", "store"]


def test_naive_clock_rejected(rig):
    _, parser, store, events = rig
    service = ContextService(parser, store, clock=lambda: NOW.replace(tzinfo=None))
    with pytest.raises(RuntimeError, match="aware datetime"):
        run_creation(service)
    assert store.attempts == []


@pytest.mark.parametrize("bad_id", [
    UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8"), str(CONTEXT_ID),
])
def test_invalid_id_factory_rejected(rig, bad_id):
    _, parser, store, events = rig
    service = ContextService(parser, store, clock=lambda: NOW, id_factory=lambda: bad_id)
    with pytest.raises(RuntimeError, match="UUIDv4"):
        run_creation(service)
    assert store.attempts == []


@pytest.mark.parametrize("ttl", [0, -1, 86401, True, 1.5])
def test_invalid_ttl(rig, ttl):
    _, parser, store, events = rig
    with pytest.raises(ValueError, match="Invalid context lifetime"):
        ContextService(parser, store, ttl_seconds=ttl)
    assert events == []


@pytest.mark.parametrize("scope", ["", "x" * 101, None])
def test_invalid_scope(rig, scope):
    _, parser, store, events = rig
    with pytest.raises(ValueError, match="Invalid context scope"):
        ContextService(parser, store, scope_id=scope)
    assert events == []


@pytest.mark.parametrize("ttl", [1, 86400])
def test_valid_ttl_and_utc_normalization(rig, ttl):
    _, parser, store, events = rig
    offset = timezone(timedelta(hours=2))
    service = ContextService(
        parser, store, ttl_seconds=ttl,
        clock=lambda: NOW.astimezone(offset), id_factory=lambda: CONTEXT_ID,
    )
    assert run_creation(service) == CONTEXT_ID
    saved = store.saved[0]
    assert saved.created_at == NOW
    assert saved.created_at.tzinfo is timezone.utc
    assert saved.expires_at == NOW + timedelta(seconds=ttl)
