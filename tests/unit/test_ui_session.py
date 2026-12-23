"""Pure session-state rules. Widget behavior is tested in test_streamlit_app.py."""
import pytest

from app.article import Article
from app.synthetic_demo import ARTICLE
from ui.api_client import ClientError
from ui.session import Session, source_identity

SOURCES = source_identity(b"sender", b"receiver")
ARTICLE_OBJECT = Article.model_validate(ARTICLE)


@pytest.fixture
def session():
    """A session with a context, an article and its PDF."""
    state = Session()
    state.set_environment("http://127.0.0.1:8000", "synthetic")
    state.set_sources(SOURCES)
    state.set_topic("Pilot")
    assert state.finish_context(state.begin_context(), "context")
    assert state.finish_article(state.begin_article(), ARTICLE_OBJECT, b"pdf")
    return state


def contents(session):
    return session.context_id, session.article, session.pdf


def test_source_identity_uses_content_and_role():
    assert source_identity(b"sender", b"receiver") == SOURCES
    assert source_identity(b"receiver", b"sender") != SOURCES
    assert source_identity(b"sender", b"changed") != SOURCES
    assert source_identity(None, b"receiver") is None and source_identity(b"sender", None) is None


def test_unchanged_inputs_keep_everything(session):
    before = contents(session), session.revision
    session.set_environment("http://127.0.0.1:8000", "synthetic")
    session.set_sources(SOURCES)
    session.set_topic("Pilot")
    assert (contents(session), session.revision) == before


@pytest.mark.parametrize("change", [
    lambda s: s.set_sources(source_identity(b"new", b"receiver")),
    lambda s: s.set_sources(None),
    lambda s: s.set_environment("http://127.0.0.1:9000", "synthetic"),
    lambda s: s.set_environment("http://127.0.0.1:8000", "experimental"),
    lambda s: s.begin_context(),
    lambda s: s.fail(s.begin_context(), ClientError("INVALID_PDF")),
    lambda s: s.fail(s.begin_article(), ClientError("CONTEXT_NOT_FOUND")),
    lambda s: s.fail(s.begin_article(), ClientError("MODE_MISMATCH")),
])
def test_context_and_output_cleared(session, change):
    change(session)
    assert contents(session) == (None, None, None)


@pytest.mark.parametrize("change", [
    lambda s: s.set_topic("Other"),
    lambda s: s.begin_article(),
    lambda s: s.fail(s.begin_article(), ClientError("UNSUPPORTED_TOPIC")),
    lambda s: s.fail(s.begin_article(), ClientError("API_TIMEOUT")),
])
def test_only_output_cleared(session, change):
    change(session)
    assert contents(session) == ("context", None, None)


@pytest.mark.parametrize("change", [
    lambda s: s.set_topic("Other"),
    lambda s: s.set_sources(None),
    lambda s: s.set_environment("http://127.0.0.1:8000", "release"),
    lambda s: s.begin_article(),
])
def test_late_response_is_ignored(session, change):
    ticket = session.begin_article()
    change(session)
    before = contents(session)
    assert not session.finish_article(ticket, ARTICLE_OBJECT, b"late")
    assert not session.fail(ticket, ClientError("CONTEXT_NOT_FOUND"))
    assert contents(session) == before and session.error is None


def test_late_context_is_ignored(session):
    ticket = session.begin_context()
    session.set_sources(source_identity(b"new", b"receiver"))
    assert not session.finish_context(ticket, "late")
    assert session.context_id is None


def test_error_kept_until_next_change(session):
    session.fail(session.begin_article(), ClientError("BUSY"))
    assert session.error.code == "BUSY"
    session.set_topic("Other")
    assert session.error is None
