"""UI HTTP client against a mock transport: contracts, limits and safe failures."""
import json
from email import message_from_bytes
from uuid import uuid4

import httpx
import pytest

from app import http_policy, uploads
from app.generation import POLICY_SECONDS
from app.synthetic_demo import ARTICLE, TOPIC
from ui import api_client
from ui.api_client import ApiClient, ClientError
from ui.settings import BACKEND_EXPERIMENTAL_SECONDS, UiSettings

CONTEXT_ID = "550e8400-e29b-41d4-a716-446655440000"
MARKER = "private-upstream-marker"
MODE = {"X-Artifact-Mode": "synthetic"}


@pytest.fixture
def build():
    def make(handler, *, settings=UiSettings(), **kwargs):
        requests = []

        def respond(request):
            requests.append(request)
            return handler(request)

        client = ApiClient(settings, transport=httpx.MockTransport(respond), **kwargs)
        client.requests = requests
        return client
    return make


def reply(status, data, headers=None):
    return lambda request: httpx.Response(status, json=data, headers=headers)


def error_body(code, request_id=None, message=MARKER):
    return {"error": {"code": code, "message": message, "request_id": request_id or str(uuid4())}}


def fails(code, call, *args):
    with pytest.raises(ClientError) as caught:
        call(*args)
    assert caught.value.code == code
    for text in (str(caught.value), caught.value.message, str(caught.value.request_id)):
        assert MARKER not in text
    # A chained exception would put upstream details into a traceback.
    assert caught.value.__cause__ is None
    return caught.value


def test_context_request_contract(build):
    client = build(reply(201, {"context_id": CONTEXT_ID}))
    assert client.create_context(b"sender bytes", b"receiver bytes") == CONTEXT_ID
    request, = client.requests
    assert (request.method, str(request.url)) == ("POST", "http://127.0.0.1:8000/contexts")
    assert "origin" not in request.headers
    raw = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
    parts = message_from_bytes(raw).get_payload()
    assert [(p.get_param("name", header="content-disposition"), p.get_filename(),
             p.get_content_type(), p.get_payload(decode=True)) for p in parts] == [
        ("sender", "sender.pdf", "application/pdf", b"sender bytes"),
        ("receiver", "receiver.pdf", "application/pdf", b"receiver bytes")]


def test_article_request_contract(build):
    client = build(reply(200, ARTICLE, MODE))
    article = client.create_article(CONTEXT_ID, f"  {TOPIC} ")
    assert article.model_dump(mode="json") == ARTICLE
    request, = client.requests
    assert (request.method, request.url.path) == ("POST", "/articles")
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {"context_id": CONTEXT_ID, "prompt": TOPIC}


@pytest.mark.parametrize("status,data", [
    (200, {"context_id": CONTEXT_ID}),
    (201, {"context_id": CONTEXT_ID, "extra": MARKER}),
    (201, {"context_id": CONTEXT_ID.upper()}),
    (201, {"context_id": "550e8400-e29b-11d4-a716-446655440000"}),
    (201, {"context_id": 4}), (201, {}), (201, [MARKER]), (201, None),
])
def test_bad_context_response(build, status, data):
    client = build(reply(status, data))
    fails("UNEXPECTED_RESPONSE", client.create_context, b"s", b"r")
    assert len(client.requests) == 1


@pytest.mark.parametrize("change", [
    {"extra": MARKER}, {"headline": ""}, {"headline": "word " * 11}, {"lead": "too short"},
    {"body": ["word"] * 3}, {"body": ARTICLE["body"][:2]}, {"call_to_action": "<b>go</b>"},
    {"headline": "Two  spaces"},  # would be valid only after changing the text
])
def test_bad_article_response(build, change):
    client = build(reply(200, {**ARTICLE, **change}, MODE))
    fails("UNEXPECTED_RESPONSE", client.create_article, CONTEXT_ID, TOPIC)


@pytest.mark.parametrize("headers", [
    None, {"X-Artifact-Mode": "experimental"}, {"X-Artifact-Mode": "release"},
    {"X-Artifact-Mode": "SYNTHETIC"}, {"X-Artifact-Mode": "unknown"},
    [("X-Artifact-Mode", "synthetic"), ("X-Artifact-Mode", "release")],
])
def test_wrong_mode_rejected(build, headers):
    client = build(reply(200, ARTICLE, headers))
    fails("MODE_MISMATCH", client.create_article, CONTEXT_ID, TOPIC)


@pytest.mark.parametrize("mode", ["synthetic", "experimental", "release"])
def test_configured_mode_accepted(build, mode):
    client = build(reply(200, ARTICLE, {"X-Artifact-Mode": mode}), settings=UiSettings(artifact_mode=mode))
    assert client.create_article(CONTEXT_ID, TOPIC).headline == ARTICLE["headline"]


def test_error_table_and_limits_match_backend():
    assert {code: status for code, (status, _) in api_client.BACKEND_ERRORS.items()} == {
        code: status for code, (status, _) in http_policy.MESSAGES.items()}
    assert api_client.MAX_FILE_BYTES == uploads.MAX_FILE_BYTES
    assert api_client.MAX_UPLOAD_BODY == http_policy.MAX_UPLOAD_BODY


@pytest.mark.parametrize("code", list(api_client.BACKEND_ERRORS))
def test_backend_error_uses_own_message(build, code):
    request_id = str(uuid4())
    client = build(reply(api_client.BACKEND_ERRORS[code][0], error_body(code, request_id)))
    error = fails(code, client.create_article, CONTEXT_ID, TOPIC)
    assert error.request_id == request_id
    assert len(client.requests) == 1


@pytest.mark.parametrize("status,data", [
    (500, error_body("SOMETHING_ELSE")), (500, error_body("BUSY")), (500, error_body(["BUSY"])),
    (429, error_body("BUSY", request_id=MARKER)), (500, {"detail": MARKER}), (500, {"error": MARKER}),
    (500, {**error_body("INTERNAL_ERROR"), "extra": 1}),
])
def test_unstructured_error(build, status, data):
    client = build(reply(status, data))
    assert fails("UNEXPECTED_RESPONSE", client.create_article, CONTEXT_ID, TOPIC).request_id is None


@pytest.mark.parametrize("content,media", [
    (MARKER.encode(), "application/json"), (b"", "application/json"), (b"\xff", "application/json"),
    (b'{"context_id":"a","context_id":"b"}', "application/json"), (b"[" * 60000, "application/json"),
    (json.dumps({"context_id": CONTEXT_ID}).encode(), "text/html"),
    (b" " * (api_client.MAX_RESPONSE_BYTES + 1), "application/json"),
], ids=["text", "empty", "utf8", "duplicate", "nested", "media", "oversized"])
def test_malformed_body(build, content, media):
    client = build(lambda request: httpx.Response(201, content=content, headers={"content-type": media}))
    fails("UNEXPECTED_RESPONSE", client.create_context, b"s", b"r")


@pytest.mark.parametrize("failure,code", [
    (httpx.ConnectTimeout, "API_TIMEOUT"), (httpx.ReadTimeout, "API_TIMEOUT"),
    (httpx.WriteTimeout, "API_TIMEOUT"), (httpx.ConnectError, "API_UNREACHABLE"),
    (httpx.ReadError, "API_UNREACHABLE"), (httpx.RemoteProtocolError, "API_UNREACHABLE"),
])
def test_transport_failure_is_not_retried(build, failure, code):
    def broken(request):
        raise failure(MARKER, request=request)
    client = build(broken)
    fails(code, client.create_context, b"s", b"r")
    fails(code, client.create_article, CONTEXT_ID, TOPIC)
    assert len(client.requests) == 2


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_not_followed(build, status):
    client = build(lambda request: httpx.Response(status, headers={"location": "http://127.0.0.1:8000/other"}))
    fails("UNEXPECTED_RESPONSE", client.create_context, b"s", b"r")
    assert len(client.requests) == 1


def test_slow_body_hits_overall_deadline(build):
    times = iter([0.0, 1.0, 100.0])
    client = build(lambda request: httpx.Response(200, content=iter([b"{", b"}"])), monotonic=lambda: next(times))
    fails("API_TIMEOUT", client.create_article, CONTEXT_ID, TOPIC)


def test_timeouts_and_environment_isolation(build, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    real, seen = httpx.Client, []

    def record(**kwargs):
        seen.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(api_client.httpx, "Client", record)
    client = build(reply(200, ARTICLE, MODE), settings=UiSettings(article_timeout_s=150))
    client.create_article(CONTEXT_ID, TOPIC)
    options, = seen
    assert options["trust_env"] is False and options["follow_redirects"] is False
    assert options["timeout"] == httpx.Timeout(150, connect=5)


def test_upload_limits_checked_before_sending(build, monkeypatch):
    client = build(reply(201, {"context_id": CONTEXT_ID}))
    limit = api_client.MAX_FILE_BYTES
    fails("FILE_EMPTY", client.create_context, b"", b"r")
    fails("FILE_TOO_LARGE", client.create_context, b"s", b"x" * (limit + 1))
    assert client.requests == []
    assert client.create_context(b"x" * limit, b"x" * limit) == CONTEXT_ID
    monkeypatch.setattr(api_client, "MAX_UPLOAD_BODY", 100)
    fails("UPLOAD_TOO_LARGE", client.create_context, b"s", b"r")
    assert len(client.requests) == 1


@pytest.mark.parametrize("topic", ["", "  ", "x" * 501, "x " * 81])
def test_invalid_topic_not_sent(build, topic):
    client = build(reply(200, ARTICLE, MODE))
    fails("TOPIC_INVALID", client.create_article, CONTEXT_ID, topic)
    assert client.requests == []


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8000", "http://example.com", "http://127.0.0.1.example.com", "http://user@127.0.0.1",
    "http://127.0.0.1/path", "http://127.0.0.1?x=1", "http://127.0.0.1:99999", "127.0.0.1:8000", "",
])
def test_base_url_must_be_loopback(url):
    with pytest.raises(ValueError):
        UiSettings(api_base_url=url)


def test_settings_from_environment(monkeypatch):
    for name in ("API_BASE_URL", "UI_ARTIFACT_MODE", "UI_CONTEXT_TIMEOUT_SECONDS", "UI_ARTICLE_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    assert UiSettings.from_env() == UiSettings("http://127.0.0.1:8000", "synthetic", 60, 35)
    monkeypatch.setenv("API_BASE_URL", "http://localhost:8123/")
    monkeypatch.setenv("UI_ARTICLE_TIMEOUT_SECONDS", "150")
    assert UiSettings.from_env() == UiSettings("http://localhost:8123", "synthetic", 60, 150)
    for name, value in (("UI_ARTICLE_TIMEOUT_SECONDS", "nan"), ("UI_ARTICLE_TIMEOUT_SECONDS", ""),
                        ("UI_ARTIFACT_MODE", "live")):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            with pytest.raises(ValueError):
                UiSettings.from_env()


def test_article_timeout_exceeds_the_backend_deadline(monkeypatch):
    for mode, backend_seconds in (("synthetic", POLICY_SECONDS["e2-v1"]), ("experimental", max(POLICY_SECONDS.values()))):
        assert UiSettings(artifact_mode=mode).article_timeout_s > backend_seconds
    # The UI must not import the backend, so it repeats this number.
    assert BACKEND_EXPERIMENTAL_SECONDS == max(POLICY_SECONDS.values())
    monkeypatch.delenv("UI_ARTICLE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("UI_ARTIFACT_MODE", "experimental")
    assert UiSettings.from_env().article_timeout_s == 135
    for seconds in (35, 120):
        with pytest.raises(ValueError, match="backend deadline"):
            UiSettings(artifact_mode="experimental", article_timeout_s=seconds)
