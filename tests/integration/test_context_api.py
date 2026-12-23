"""HTTP contract, upload limits, real PDF/SQLite integration and failure paths."""
import asyncio
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from app import http_policy
from app.adapters.isolated_pdf import IsolatedPdfParser
from app.adapters.sqlite_store import SQLiteContextStore
from app.config import Settings
from app.domain import (Context, Page, SourceDocument, InvalidPdfError,
    UnusablePdfError, PdfLimitExceededError, StoreUnavailableError,
    ContextLimitExceededError, ContextAlreadyExistsError)
from app.main import create_app

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdf"
BASE = "http://127.0.0.1"

class RecordingParser:
    def __init__(self):
        self.calls = []
        self.error = None
        self.started = None
        self.release = None

    def extract(self, stream, role):
        self.calls.append(role)
        content = stream.read()
        if self.started is not None:
            self.started.set()
            if not self.release.wait(10):
                raise RuntimeError("test synchronization timeout")
        if self.error is not None and role == "receiver":
            raise self.error
        return SourceDocument(role, (Page(1, "Synthetic document text."),), sha256(content).hexdigest(), "synthetic")

class RecordingStore:
    def __init__(self, real):
        self.real = real
        self.error = None
        self.attempts = 0
        self.purges = 0
    def create(self, context):
        self.attempts += 1
        if self.error is not None:
            raise self.error
        self.real.create(context)
    def get_active(self, *args):
        return self.real.get_active(*args)
    def purge_expired(self, now):
        self.purges += 1
        return self.real.purge_expired(now)

@pytest.fixture
def rig(tmp_path):
    parser = RecordingParser()
    store = RecordingStore(SQLiteContextStore(tmp_path / "contexts.sqlite3"))
    app = create_app(Settings(app_mode="test", app_scope="test-scope"), store=store, parser=parser)
    with TestClient(app, base_url=BASE) as client:
        yield client, parser, store


def files(sender=b"sender", receiver=b"receiver"):
    return [("sender", ("s.pdf", sender, "application/pdf")),
            ("receiver", ("r.pdf", receiver, "application/pdf"))]


def check_error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    assert UUID(body["error"]["request_id"]).version == 4
    assert response.headers["Cache-Control"] == "no-store"
    assert "private diagnostic" not in response.text


def test_success_and_trusted_scope(rig):
    client, parser, store = rig
    response = client.post("/contexts", files=files(), headers={"X-Request-ID": "caller-controlled"})
    assert response.status_code == 201
    assert set(response.json()) == {"context_id"}
    assert response.headers["X-Request-ID"] != "caller-controlled"
    assert response.headers["Cache-Control"] == "no-store"
    context_id = UUID(response.json()["context_id"])
    assert context_id.version == 4
    context = store.get_active(context_id, "test-scope", datetime.now(timezone.utc))
    assert context is not None
    assert context.sender.sha256 == sha256(b"sender").hexdigest()
    assert context.receiver.sha256 == sha256(b"receiver").hexdigest()
    assert context.expires_at - context.created_at == timedelta(hours=24)
    assert store.get_active(context_id, "other-scope", datetime.now(timezone.utc)) is None
    assert parser.calls == ["sender", "receiver"]
    assert store.attempts == 1 and store.purges == 1

@pytest.mark.parametrize("parts", [
    files()[:1], files()[1:], files() + files()[:1],
    [files()[0], files()[0]], files()+[("scope_id", (None, "other-scope"))],
    [("sender", (None, "text")), files()[1]],
])
def test_invalid_shape(rig, parts):
    client, parser, store = rig
    check_error(client.post("/contexts", files=parts), 422, "INVALID_REQUEST")
    assert parser.calls == [] and store.attempts == 0

@pytest.mark.parametrize("ctype,body,status,code", [
    ("application/json", b"{}", 415, "UNSUPPORTED_MEDIA_TYPE"),
    ("multipart/form-data", b"bad", 400, "INVALID_PDF"),
    ("multipart/form-data; boundary=b", b"not multipart", 400, "INVALID_PDF"),
    ("multipart/form-data; boundary=b", b'--b\r\nContent-Disposition: form-data; name="sender"; filename="s.pdf"\r\n\r\nabc\r\n--b\r\nContent-Disposition: form-data; name="receiver"; filename="r.pdf"\r\n\r\ndef', 400, "INVALID_PDF"),
])
def test_malformed_upload(rig, ctype, body, status, code):
    client, parser, store = rig
    check_error(client.post("/contexts", content=body, headers={"Content-Type": ctype}), status, code)
    assert parser.calls == [] and store.attempts == 0


def test_truncated_after_two_parts(rig):
    client, parser, store = rig
    # Both part payloads appear, but the terminating boundary is incomplete.
    body = b'--b\r\nContent-Disposition: form-data; name="sender"; filename="s.pdf"\r\n\r\na\r\n--b\r\nContent-Disposition: form-data; name="receiver"; filename="r.pdf"\r\n\r\nb\r\n--b-'
    check_error(client.post("/contexts", content=body, headers={"Content-Type":"multipart/form-data; boundary=b"}),400,"INVALID_PDF")
    assert not parser.calls and store.attempts == 0

@pytest.mark.parametrize("size,status", [(5*1024*1024,201), (5*1024*1024+1,413)])
def test_file_limit(rig, size, status):
    client, parser, store = rig
    response = client.post("/contexts", files=files(b"x"*size))
    assert response.status_code == status
    if status == 413:
        check_error(response, 413, "LIMIT_EXCEEDED")
        assert not parser.calls and store.attempts == 0


def test_content_length_limit(rig):
    client, parser, store = rig
    response = client.post("/contexts", content=b"x", headers={"Content-Type":"multipart/form-data; boundary=b", "Content-Length":str(11*1024*1024+1)})
    check_error(response,413,"LIMIT_EXCEEDED")
    assert not parser.calls and store.attempts == 0


def test_chunked_actual_body_limit(rig):
    client, parser, store = rig
    def stream():
        for _ in range(12):
            yield b"x"*(1024*1024)
    response = client.post("/contexts", content=stream(), headers={"Content-Type":"multipart/form-data; boundary=b"})
    check_error(response,413,"LIMIT_EXCEEDED")
    assert not parser.calls and store.attempts == 0

@pytest.mark.parametrize("error,status,code", [
    (InvalidPdfError,400,"INVALID_PDF"), (UnusablePdfError,422,"UNUSABLE_PDF"),
    (PdfLimitExceededError,413,"LIMIT_EXCEEDED"), (RuntimeError,500,"INTERNAL_ERROR"),
])
def test_receiver_failure(rig,error,status,code):
    client,parser,store=rig
    parser.error=error("private diagnostic")
    check_error(client.post("/contexts",files=files()),status,code)
    assert parser.calls==["sender","receiver"] and store.attempts==0

@pytest.mark.parametrize("error,status,code", [(StoreUnavailableError,503,"STORE_UNAVAILABLE"),(ContextLimitExceededError,413,"LIMIT_EXCEEDED"),(ContextAlreadyExistsError,500,"INTERNAL_ERROR")])
def test_storage_failure(rig,error,status,code):
    client,parser,store=rig
    store.error=error("private diagnostic")
    check_error(client.post("/contexts",files=files()),status,code)
    assert store.attempts==1


def test_origin_host_method(rig):
    client,parser,store=rig
    check_error(client.post("/contexts",files=files(),headers={"Origin":"https://untrusted.example"}),400,"REQUEST_REJECTED")
    check_error(client.post("/contexts",files=files(),headers={"Host":"untrusted.example"}),400,"REQUEST_REJECTED")
    response=client.get("/contexts")
    check_error(response,405,"METHOD_NOT_ALLOWED")
    assert "POST" in response.headers["Allow"]
    assert not parser.calls


def test_concurrent_ingestion(rig):
    client,parser,store=rig
    parser.started,parser.release=Event(),Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(client.post,"/contexts",files=files())
        try:
            assert parser.started.wait(5)
            check_error(client.post("/contexts",files=files()),429,"BUSY")
        finally:
            parser.release.set()
        assert pending.result(timeout=15).status_code==201
    assert client.post("/contexts",files=files()).status_code==201
    assert store.attempts==2


def test_startup_purge(tmp_path):
    store=SQLiteContextStore(tmp_path/"contexts.sqlite3")
    now=datetime.now(timezone.utc)
    sender=SourceDocument("sender",(Page(1,"Synthetic text."),),"a"*64,"synthetic")
    receiver=SourceDocument("receiver",(Page(1,"Synthetic text."),),"b"*64,"synthetic")
    expired=Context(uuid4(),"local-demo",sender,receiver,now-timedelta(hours=2),now-timedelta(hours=1))
    store.create(expired)
    with TestClient(create_app(Settings(app_mode="test"),store=store),base_url=BASE):
        assert store.purge_expired(now)==0

@pytest.mark.parametrize("receiver,status,code", [("multi.pdf",201,None),("blank.pdf",422,"UNUSABLE_PDF"),("image_only.pdf",422,"UNUSABLE_PDF"),("password.pdf",400,"INVALID_PDF"),("pages_21.pdf",413,"LIMIT_EXCEEDED")])
def test_real_parser_and_store(tmp_path,receiver,status,code):
    import sqlite3
    from contextlib import closing
    db=tmp_path/"contexts.sqlite3"
    store=SQLiteContextStore(db)
    with TestClient(create_app(Settings(app_mode="test"),store=store,parser=IsolatedPdfParser()),base_url=BASE) as client:
        response=client.post("/contexts",files=files((FIXTURES/"plain.pdf").read_bytes(),(FIXTURES/receiver).read_bytes()))
        assert response.status_code==status,response.text
        if status==201:
            context=store.get_active(UUID(response.json()["context_id"]),"local-demo",datetime.now(timezone.utc))
            assert len(context.sender.pages)==1 and len(context.receiver.pages)==2
        else:
            check_error(response,status,code)
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM contexts").fetchone()[0]==int(status==201)


def test_actual_asgi_receive_limits_and_disconnect():
    # Direct ASGI protocol test: proves chunks counted without relying on TestClient
    # implementation, and parser/inner app is never invoked on incomplete upload.
    async def run(messages):
        invoked=[]; sent=[]; iterator=iter(messages)
        async def inner(scope,receive,send):
            invoked.append(True)
        async def receive(): return next(iterator)
        async def send(message): sent.append(message)
        middleware=http_policy.RequestPolicy(inner)
        scope={"type":"http","method":"POST","path":"/contexts","headers":[(b"host",b"127.0.0.1"),(b"content-type",b"multipart/form-data; boundary=b")]}
        await middleware(scope,receive,send)
        assert not invoked
        assert middleware.ingestion_slot.acquire(blocking=False)
        middleware.ingestion_slot.release()
        return sent
    chunk=b"x"*(6*1024*1024)
    sent=asyncio.run(run([{"type":"http.request","body":chunk,"more_body":True},{"type":"http.request","body":chunk,"more_body":False}]))
    assert sent[0]["status"]==413
    assert json.loads(sent[1]["body"])["error"]["code"]=="LIMIT_EXCEEDED"
    assert asyncio.run(run([{"type":"http.request","body":b"x","more_body":True},{"type":"http.disconnect"}]))==[]


def _exit_before_reading(sender, content_receiver, role):
    os._exit(7)


def test_worker_failure_stores_nothing_and_frees_ingestion(tmp_path, monkeypatch):
    database = tmp_path / "contexts.sqlite3"
    content = (FIXTURES / "plain.pdf").read_bytes()
    app = create_app(Settings(app_mode="test"), store=SQLiteContextStore(database),
                     parser=IsolatedPdfParser())

    def stored():
        with closing(sqlite3.connect(database)) as connection:
            return connection.execute("SELECT count(*) FROM contexts").fetchone()[0]

    with TestClient(app, base_url=BASE) as client:
        with monkeypatch.context() as patch:
            patch.setattr("app.adapters.isolated_pdf._parse_worker", _exit_before_reading)
            check_error(client.post("/contexts", files=files(content, b"x" * 2 * 1024 * 1024)), 500, "INTERNAL_ERROR")
        assert stored() == 0
        assert client.post("/contexts", files=files(content, content)).status_code == 201
        assert stored() == 1
