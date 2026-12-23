"""Operator configuration for the UI process; never derived from user input."""
import os
from dataclasses import dataclass
from math import isfinite
from urllib.parse import urlsplit

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
MAX_TIMEOUT_SECONDS = 300.0

# The UI must wait longer than the backend, or it gives up on a running generation.
BACKEND_EXPERIMENTAL_SECONDS = 120.0
ARTICLE_TIMEOUT_SECONDS = {"synthetic": 35.0, "experimental": 135.0, "release": 135.0}

# Label shown outside the article text, in the preview and on every PDF page.
MODE_LABELS = {
    "synthetic": "SYNTHETIC: scripted demonstration text, not AI generated",
    "experimental": "EXPERIMENTAL: unreviewed AI output, not for distribution",
    "release": None,
}


def _base_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise ValueError("API_BASE_URL is invalid.") from None
    # Loopback only: the local backend has no authentication. A cloud deployment
    # needs HTTPS and an identity token, which must be added together.
    if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost")
            or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise ValueError("API_BASE_URL must be a plain loopback HTTP address.")
    return f"http://{parts.hostname}:{port or 80}"


@dataclass(frozen=True)
class UiSettings:
    api_base_url: str = DEFAULT_API_BASE_URL
    artifact_mode: str = "synthetic"
    # The backend may parse two files at 15 s each, plus worker cleanup.
    context_timeout_s: float = 60.0
    # None selects the default for the artifact mode.
    article_timeout_s: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "api_base_url", _base_url(self.api_base_url))
        if self.artifact_mode not in MODE_LABELS:
            raise ValueError("UI_ARTIFACT_MODE is not a known mode.")
        if self.article_timeout_s is None:
            object.__setattr__(self, "article_timeout_s", ARTICLE_TIMEOUT_SECONDS[self.artifact_mode])
        for seconds in (self.context_timeout_s, self.article_timeout_s):
            if not isfinite(seconds) or not 0 < seconds <= MAX_TIMEOUT_SECONDS:
                raise ValueError("UI timeout is out of range.")
        if self.artifact_mode != "synthetic" and self.article_timeout_s <= BACKEND_EXPERIMENTAL_SECONDS:
            raise ValueError("UI article timeout must exceed the backend deadline.")

    @classmethod
    def from_env(cls) -> "UiSettings":
        article_timeout = os.getenv("UI_ARTICLE_TIMEOUT_SECONDS")
        return cls(
            api_base_url=os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL),
            artifact_mode=os.getenv("UI_ARTIFACT_MODE", "synthetic"),
            context_timeout_s=float(os.getenv("UI_CONTEXT_TIMEOUT_SECONDS", "60")),
            article_timeout_s=None if article_timeout is None else float(article_timeout),
        )
