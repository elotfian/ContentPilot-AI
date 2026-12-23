"""The real Streamlit script run by AppTest, which simulates widgets without a browser.

Most tests use a scripted HTTP transport. The last ones use the real synthetic
backend over a loopback socket.
"""
import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from threading import Thread
from uuid import uuid4

import httpx
import pdfplumber
import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from app.adapters.sqlite_store import SQLiteContextStore
from app.config import Settings
from app.main import create_app
from app.synthetic_demo import ARTICLE, TOPIC, ScriptedDemoModel
from ui import api_client
from ui.api_client import ApiClient
from ui.settings import MODE_LABELS
from scripted_candidate import ScriptedCandidate

# Approved wording, written out here so the test does not depend on the app's own constant.
REUSE_HINT = "Create new articles using the same profiles"

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "synthetic"
SENDER, RECEIVER = ((FIXTURES / f"{role}.pdf").read_bytes() for role in ("sender", "receiver"))


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    for name in ("API_BASE_URL", "UI_ARTIFACT_MODE", "UI_CONTEXT_TIMEOUT_SECONDS", "UI_ARTICLE_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.failure = None
        self.mode = "synthetic"
        self.article = ARTICLE

    def __call__(self, request):
        self.calls.append(request)
        if self.failure:
            status, code = self.failure
            return httpx.Response(status, json={"error": {
                "code": code, "message": "private diagnostic", "request_id": str(uuid4())}})
        if request.url.path == "/contexts":
            return httpx.Response(201, json={"context_id": str(uuid4())})
        return httpx.Response(200, json=self.article, headers={"X-Artifact-Mode": self.mode})

    @property
    def paths(self):
        return [request.url.path for request in self.calls]


@pytest.fixture
def backend(monkeypatch):
    fake = FakeBackend()
    monkeypatch.setattr(api_client, "build_client",
                        lambda settings: ApiClient(settings, transport=httpx.MockTransport(fake)))
    return fake


def open_page():
    page = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=60).run()
    assert not page.exception
    return page


def button(page, label):
    return next(b for b in page.button if b.label == label)


def click(page, label):
    button(page, label).click().run()
    assert not page.exception
    return page


def upload(page, sender=SENDER, receiver=RECEIVER):
    page.file_uploader[0].set_value(("any name.pdf", sender, "application/pdf"))
    page.file_uploader[1].set_value(("other.pdf", receiver, "application/pdf"))
    page.run()


def state(page):
    return page.session_state["session"]


def ready_page(topic=TOPIC):
    page = open_page()
    upload(page)
    click(page, "Create context")
    page.text_input[0].set_value(topic).run()
    return click(page, "Generate article")


def visible_text(page):
    groups = (page.text, page.error, page.warning, page.success, page.caption, page.markdown, page.title)
    return "\n".join(item.value for group in groups for item in group)


def context_row_shown(page):
    text = visible_text(page)
    ready, reuse = "Context ready" in text, REUSE_HINT in text
    assert ready == reuse  # The two halves of the status row always appear together.
    return ready


def test_full_workflow(backend):
    page = open_page()
    assert page.title[0].value == "ContentPilot AI"
    assert "Personalised B2B content generation" in visible_text(page)
    assert "newsletter" not in visible_text(page).lower()
    assert page.text_input[0].label == "Marketing topic"
    assert backend.calls == [] and not context_row_shown(page)
    assert button(page, "Create context").disabled and button(page, "Generate article").disabled
    upload(page)
    assert backend.calls == [] and not button(page, "Create context").disabled
    assert not context_row_shown(page)
    click(page, "Create context")
    assert backend.paths == ["/contexts"] and state(page).context_id
    assert context_row_shown(page) and "Structure validated" not in visible_text(page)
    page.text_input[0].set_value(TOPIC).run()
    assert backend.paths == ["/contexts"]
    click(page, "Generate article")
    assert backend.paths == ["/contexts", "/articles"]
    assert [item.value for item in page.text] == [
        ARTICLE["headline"], ARTICLE["lead"], "\n\n".join(ARTICLE["body"]), ARTICLE["call_to_action"]]
    assert page.warning[0].value == MODE_LABELS["synthetic"]
    assert context_row_shown(page) and "Structure validated" in visible_text(page)
    assert [b.label for b in page.download_button] == ["Export PDF"]
    assert not any(widget.disabled for widget in (*page.button, *page.file_uploader, *page.text_input))


def test_rerun_and_download_make_no_calls(backend):
    page = ready_page()
    pdf = state(page).pdf
    for _ in range(3):
        page.run()
    page.download_button[0].click().run()
    assert backend.paths == ["/contexts", "/articles"]
    assert state(page).pdf is pdf and pdf.startswith(b"%PDF-")
    assert page.download_button[0].label == "Export PDF"


def test_context_reused_for_second_topic(backend):
    page = ready_page()
    page.text_input[0].set_value("Another topic").run()
    assert not page.text and not page.download_button and state(page).pdf is None
    click(page, "Generate article")
    assert backend.paths == ["/contexts", "/articles", "/articles"]
    first, second = (json.loads(request.content) for request in backend.calls[1:])
    assert first["context_id"] == second["context_id"] and second["prompt"] == "Another topic"


def test_renamed_same_file_keeps_context(backend):
    page = ready_page()
    context_id = state(page).context_id
    page.file_uploader[0].set_value(("renamed.pdf", SENDER, "application/pdf")).run()
    assert state(page).context_id == context_id and page.text


@pytest.mark.parametrize("replacement", [("sender.pdf", RECEIVER, "application/pdf"), None])
def test_source_change_clears_everything(backend, replacement):
    page = ready_page()
    page.file_uploader[0].set_value(replacement).run()
    assert state(page).context_id is None and not page.text and not page.download_button
    assert not context_row_shown(page) and "Structure validated" not in visible_text(page)
    assert button(page, "Generate article").disabled
    assert backend.paths == ["/contexts", "/articles"]


@pytest.mark.parametrize("failure,context_kept", [
    ((422, "UNSUPPORTED_TOPIC"), True), ((502, "INVALID_MODEL_OUTPUT"), True),
    ((429, "BUSY"), True), ((404, "CONTEXT_NOT_FOUND"), False),
])
def test_generation_failure_clears_output(backend, failure, context_kept):
    page = ready_page()
    backend.failure = failure
    click(page, "Generate article")
    assert not page.text and not page.download_button
    assert page.error[0].value == api_client.BACKEND_ERRORS[failure[1]][1]
    assert "private diagnostic" not in visible_text(page)
    assert (state(page).context_id is not None) == context_kept == context_row_shown(page)
    assert "Structure validated" not in visible_text(page)
    assert button(page, "Generate article").disabled != context_kept
    calls = len(backend.calls)
    page.run()
    assert len(backend.calls) == calls


def test_context_failure_clears_old_context(backend):
    page = ready_page()
    backend.failure = (422, "UNUSABLE_PDF")
    click(page, "Create context")
    assert state(page).context_id is None and not page.text and len(page.error) == 1
    assert not context_row_shown(page)


def test_unexpected_mode_rejected(backend):
    backend.mode = "release"
    page = ready_page()
    assert page.error[0].value == api_client.LOCAL_ERRORS["MODE_MISMATCH"]
    assert not page.text and not page.download_button


def test_configuration_change_invalidates_state(backend, monkeypatch):
    page = ready_page()
    monkeypatch.setenv("UI_ARTIFACT_MODE", "experimental")
    page.run()
    assert state(page).context_id is None and not page.text


def test_invalid_configuration_stops_page(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://example.com")
    page = open_page()
    assert len(page.error) == 1 and not page.button and "example.com" not in visible_text(page)


def test_blank_topic_not_sent(backend):
    page = ready_page(topic="   ")
    assert backend.paths == ["/contexts"]
    assert page.error[0].value == api_client.LOCAL_ERRORS["TOPIC_INVALID"]


def test_reset_clears_state_and_widgets(backend):
    page = ready_page()
    click(page, "Reset session")
    assert state(page).context_id is None and state(page).article is None and state(page).sources is None
    assert not page.text and page.text_input[0].value == ""
    assert not context_row_shown(page)
    assert button(page, "Create context").disabled
    assert backend.paths == ["/contexts", "/articles"]


def test_sessions_are_isolated(backend):
    first, second = ready_page(), open_page()
    assert state(second).context_id is None and not second.text
    first.run()
    assert first.text and state(first) is not state(second)


def test_unexportable_article_is_visible_without_pdf(backend):
    backend.article = {**ARTICLE, "headline": "Planning 界面"}
    page = ready_page()
    assert page.text[0].value == "Planning 界面" and not page.download_button
    assert "PDF font" in page.error[0].value


def test_markup_shown_as_plain_text(backend):
    backend.article = {**ARTICLE, "headline": "Costs $x$ and :smile: R&D a<b"}
    page = ready_page()
    assert page.text[0].value == "Costs $x$ and :smile: R&D a<b"


def test_ui_does_not_import_backend_internals():
    code = ("import sys, ui.streamlit_app; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('app', 'openai', 'sqlite3', 'pdfplumber')))")
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert result.returncode == 0 and result.stdout.strip() == "['app', 'app.article']"


class Clock:
    """Shifts the backend's view of time to make stored contexts expire."""
    offset = timedelta(0)


class ClockStore(SQLiteContextStore):
    def get_active(self, context_id, scope_id, now):
        return super().get_active(context_id, scope_id, now + Clock.offset)


@contextmanager
def serve(tmp_path, monkeypatch, policy, model):
    """Run the real backend on a loopback port and yield the paths it receives."""
    monkeypatch.setattr(Clock, "offset", timedelta(0))
    requests = []
    app = create_app(Settings(app_mode="test", app_scope="ui-test", generation_policy=policy),
                     store=ClockStore(tmp_path / "contexts.sqlite3"), model=model)

    @app.middleware("http")
    async def count(request, call_next):
        requests.append(request.url.path)
        return await call_next(request)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        monkeypatch.setenv("API_BASE_URL", f"http://127.0.0.1:{listener.getsockname()[1]}")
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        limit = time.monotonic() + 20
        while not server.started and time.monotonic() < limit:
            time.sleep(0.02)
        assert server.started
        try:
            yield requests
        finally:
            server.should_exit = True
            thread.join(20)
        assert not thread.is_alive()


@pytest.fixture
def live_backend(tmp_path, monkeypatch):
    with serve(tmp_path, monkeypatch, "e2-v1", ScriptedDemoModel()) as requests:
        yield requests


def test_real_http_workflow(live_backend):
    page = ready_page()
    assert live_backend == ["/contexts", "/articles"]
    with pdfplumber.open(BytesIO(state(page).pdf)) as pdf:
        exported = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
    shown = " ".join(" ".join(item.value for item in page.text).split())
    assert exported == f"{MODE_LABELS['synthetic']} {shown}"
    page.text_input[0].set_value("Quantum computing").run()
    click(page, "Generate article")
    assert page.error[0].value == api_client.BACKEND_ERRORS["UNSUPPORTED_TOPIC"][1]
    assert not page.text and state(page).context_id and len(live_backend) == 3


def test_real_http_context_expiry(live_backend):
    page = ready_page()
    Clock.offset = timedelta(days=1, seconds=1)
    click(page, "Generate article")
    assert page.error[0].value == api_client.BACKEND_ERRORS["CONTEXT_NOT_FOUND"][1]
    assert state(page).context_id is None and not page.text
    Clock.offset = timedelta(0)
    click(page, "Create context")
    click(page, "Generate article")
    assert page.text and not page.error


@pytest.mark.parametrize("policy,calls", [("e2-v3", 1), ("e3-v2", 2)])
def test_real_http_experimental_workflow(tmp_path, monkeypatch, policy, calls):
    """One mode label from the API header to the page and the PDF, and one generation."""
    model = ScriptedCandidate()
    monkeypatch.setenv("UI_ARTIFACT_MODE", "experimental")
    with serve(tmp_path, monkeypatch, policy, model) as requests:
        page = ready_page()
        assert requests == ["/contexts", "/articles"] and len(model.requests) == calls
        assert page.warning[0].value == MODE_LABELS["experimental"]
        assert state(page).article.model_dump(mode="json") == ARTICLE
        pdf = state(page).pdf
        page.download_button[0].click().run()
        page.run()
        # Export and reruns use the stored article: no request and no inference.
        assert state(page).pdf is pdf and len(requests) == 2 and len(model.requests) == calls
        with pdfplumber.open(BytesIO(pdf)) as document:
            exported = " ".join(" ".join(p.extract_text() for p in document.pages).split())
        words = " ".join([ARTICLE["headline"], ARTICLE["lead"], *ARTICLE["body"], ARTICLE["call_to_action"]])
        assert exported == f"{MODE_LABELS['experimental']} {words}"


@pytest.mark.parametrize("ui_mode,policy,model", [
    ("synthetic", "e3-v2", ScriptedCandidate), ("experimental", "e2-v1", ScriptedDemoModel)])
def test_real_http_mode_mismatch_shows_nothing(tmp_path, monkeypatch, ui_mode, policy, model):
    monkeypatch.setenv("UI_ARTIFACT_MODE", ui_mode)
    with serve(tmp_path, monkeypatch, policy, model()):
        page = ready_page()
    assert page.error[0].value == api_client.LOCAL_ERRORS["MODE_MISMATCH"]
    assert not page.text and not page.download_button and state(page).pdf is None
    assert state(page).context_id is None


def test_mode_change_discards_experimental_article(tmp_path, monkeypatch):
    monkeypatch.setenv("UI_ARTIFACT_MODE", "experimental")
    with serve(tmp_path, monkeypatch, "e3-v2", ScriptedCandidate()) as requests:
        page = ready_page()
        assert state(page).article and state(page).pdf
        monkeypatch.setenv("UI_ARTIFACT_MODE", "synthetic")
        page.run()
        assert state(page).context_id is None and state(page).article is None and state(page).pdf is None
        assert not page.text and not page.download_button and len(requests) == 2
