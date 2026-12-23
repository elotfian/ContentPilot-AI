"""Per-session workflow state, independent of Streamlit.

Every input change and every new operation increases `revision`. An operation
keeps the revision it started with, and its result is stored only if that is
still current. A late response therefore cannot attach to changed inputs.
"""
from dataclasses import dataclass
from hashlib import sha256

from app.article import Article
from ui.api_client import ClientError

# After these, the stored context ID can no longer be used.
CONTEXT_LOST = {"CONTEXT_NOT_FOUND", "MODE_MISMATCH"}


def source_identity(sender: bytes | None, receiver: bytes | None) -> tuple[str, str] | None:
    """Identify the pair by content and role; file names are irrelevant."""
    if sender is None or receiver is None:
        return None
    return sha256(sender).hexdigest(), sha256(receiver).hexdigest()


@dataclass
class Session:
    revision: int = 0
    environment: tuple[str, str] | None = None
    sources: tuple[str, str] | None = None
    topic: str = ""
    context_id: str | None = None
    article: Article | None = None
    pdf: bytes | None = None
    error: ClientError | None = None

    def _clear_output(self):
        self.revision += 1
        self.article = self.pdf = self.error = None

    def _clear_context(self):
        self._clear_output()
        self.context_id = None

    def set_environment(self, api_base_url: str, artifact_mode: str):
        if self.environment != (api_base_url, artifact_mode):
            self._clear_context()
            self.environment = (api_base_url, artifact_mode)

    def set_sources(self, sources: tuple[str, str] | None):
        if self.sources != sources:
            self._clear_context()
            self.sources = sources

    def set_topic(self, topic: str):
        if self.topic != topic:
            self._clear_output()
            self.topic = topic

    def begin_context(self) -> int:
        self._clear_context()
        return self.revision

    def begin_article(self) -> int:
        self._clear_output()
        return self.revision

    def finish_context(self, ticket: int, context_id: str) -> bool:
        if ticket != self.revision:
            return False
        self.context_id = context_id
        return True

    def finish_article(self, ticket: int, article: Article, pdf: bytes | None) -> bool:
        """`pdf` is None when the article cannot be exported faithfully."""
        if ticket != self.revision:
            return False
        self.article, self.pdf = article, pdf
        return True

    def fail(self, ticket: int, error: ClientError) -> bool:
        if ticket != self.revision:
            return False
        if error.code in CONTEXT_LOST:
            self._clear_context()
        self.error = error
        return True
