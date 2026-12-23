"""HTTP client for the two business endpoints.

Each method sends at most one request. Responses are untrusted: anything outside
the documented contract becomes a ClientError that carries no response content.
"""
import time
import unicodedata
from uuid import UUID

import httpx

from app.article import Article, strict_json_loads
from ui.settings import UiSettings

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_BODY = 11 * 1024 * 1024
MAX_TOPIC_CHARS = 500
MAX_TOPIC_WORDS = 80
MAX_RESPONSE_BYTES = 64 * 1024

# Backend error codes with the status each must arrive with, and our own wording.
BACKEND_ERRORS = {
    "INVALID_PDF": (400, "A file is not a valid PDF. Encrypted or damaged PDFs are not accepted."),
    "INVALID_REQUEST": (422, "The request was not accepted. Check the topic and the files."),
    "LIMIT_EXCEEDED": (413, "The files or their text exceed a size limit. Use shorter company profiles."),
    "UNSUPPORTED_MEDIA_TYPE": (415, "The backend did not accept the request format."),
    "UNUSABLE_PDF": (422, "A PDF has no usable text or took too long to read. Scanned PDFs are not supported."),
    "UNSUPPORTED_TOPIC": (422, "The company profiles do not support this topic. Try a different topic."),
    "CONTEXT_NOT_FOUND": (404, "The context has expired or no longer exists. Create it again."),
    "METHOD_NOT_ALLOWED": (405, "The backend did not accept the request."),
    "BUSY": (429, "The backend is busy with another request. Try again in a moment."),
    "INVALID_MODEL_OUTPUT": (502, "The generated article did not pass validation, so it was discarded."),
    "MODEL_UNAVAILABLE": (503, "Article generation is not available."),
    "STORE_UNAVAILABLE": (503, "Context storage is not available."),
    "UPSTREAM_TIMEOUT": (504, "Article generation took too long."),
    "INTERNAL_ERROR": (500, "The backend reported an internal error."),
    "NOT_FOUND": (404, "The backend does not offer this function. Check its version."),
    "REQUEST_REJECTED": (400, "The backend rejected the request."),
}
LOCAL_ERRORS = {
    "FILE_EMPTY": "A selected file is empty.",
    "FILE_TOO_LARGE": "Each PDF must be 5 MiB or smaller.",
    "UPLOAD_TOO_LARGE": "The two PDFs together are too large.",
    "TOPIC_INVALID": "Enter a topic of at most 80 words and 500 characters.",
    "API_TIMEOUT": "The backend did not answer in time. It may still be finishing the request.",
    "API_UNREACHABLE": "The backend cannot be reached. Check that it is running.",
    "UNEXPECTED_RESPONSE": "The backend sent an unexpected response, so it was discarded.",
    "MODE_MISMATCH": "The backend runs in a different artifact mode, so its article was discarded.",
}


class ClientError(Exception):
    """A failure that is safe to display."""

    def __init__(self, code: str, request_id: str | None = None):
        self.code = code
        self.message = LOCAL_ERRORS[code] if code in LOCAL_ERRORS else BACKEND_ERRORS[code][1]
        self.request_id = request_id
        super().__init__(code)


def _is_uuid4(value) -> bool:
    try:
        return type(value) is str and UUID(value).version == 4 and str(UUID(value)) == value
    except ValueError:
        return False


def check_topic(topic: str) -> str:
    """Early check for quick feedback; the backend still validates the topic."""
    topic = unicodedata.normalize("NFC", topic).strip()
    if not topic or len(topic) > MAX_TOPIC_CHARS or len(topic.split()) > MAX_TOPIC_WORDS:
        raise ClientError("TOPIC_INVALID")
    return topic


def _backend_error(response: httpx.Response, data) -> ClientError:
    unexpected = ClientError("UNEXPECTED_RESPONSE")
    if type(data) is not dict or set(data) != {"error"}:
        return unexpected
    error = data["error"]
    if type(error) is not dict or set(error) != {"code", "message", "request_id"}:
        return unexpected
    code, request_id = error["code"], error["request_id"]
    if type(code) is not str or code not in BACKEND_ERRORS or not _is_uuid4(request_id):
        return unexpected
    if response.status_code != BACKEND_ERRORS[code][0]:
        return unexpected
    return ClientError(code, request_id)


class ApiClient:
    def __init__(self, settings: UiSettings, *, transport: httpx.BaseTransport | None = None,
                 monotonic=time.monotonic):
        self.settings = settings
        self._transport = transport
        self._monotonic = monotonic

    def create_context(self, sender: bytes, receiver: bytes) -> str:
        for content in (sender, receiver):
            if not content:
                raise ClientError("FILE_EMPTY")
            if len(content) > MAX_FILE_BYTES:
                raise ClientError("FILE_TOO_LARGE")
        # Fixed names: the backend does not need the user's own file names.
        files = {role: (f"{role}.pdf", content, "application/pdf")
                 for role, content in (("sender", sender), ("receiver", receiver))}
        _, data = self._post("/contexts", 201, self.settings.context_timeout_s, files=files)
        if type(data) is not dict or set(data) != {"context_id"} or not _is_uuid4(data["context_id"]):
            raise ClientError("UNEXPECTED_RESPONSE")
        return data["context_id"]

    def create_article(self, context_id: str, topic: str) -> Article:
        payload = {"context_id": context_id, "prompt": check_topic(topic)}
        response, data = self._post("/articles", 200, self.settings.article_timeout_s, json=payload)
        if response.headers.get_list("X-Artifact-Mode") != [self.settings.artifact_mode]:
            raise ClientError("MODE_MISMATCH")
        try:
            article = Article.model_validate(data)
        except (ValueError, TypeError):
            raise ClientError("UNEXPECTED_RESPONSE") from None
        if article.model_dump(mode="json") != data:
            # The backend promises normalized text, so validation must not alter it.
            raise ClientError("UNEXPECTED_RESPONSE")
        return article

    def _post(self, path: str, success: int, timeout_s: float, **content):
        deadline = self._monotonic() + timeout_s
        body = bytearray()
        try:
            # No environment proxies, no redirects; httpx does not retry by default.
            with httpx.Client(base_url=self.settings.api_base_url, transport=self._transport,
                              trust_env=False, follow_redirects=False,
                              timeout=httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))) as client:
                request = client.build_request("POST", path, **content)
                if int(request.headers.get("Content-Length", "0")) > MAX_UPLOAD_BODY:
                    raise ClientError("UPLOAD_TOO_LARGE")
                response = client.send(request, stream=True)
                try:
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > MAX_RESPONSE_BYTES:
                            raise ClientError("UNEXPECTED_RESPONSE")
                        # httpx limits each read, not the whole exchange.
                        if self._monotonic() >= deadline:
                            raise ClientError("API_TIMEOUT")
                finally:
                    response.close()
        except httpx.TimeoutException:
            raise ClientError("API_TIMEOUT") from None
        except (httpx.NetworkError, httpx.RemoteProtocolError):
            raise ClientError("API_UNREACHABLE") from None
        except httpx.HTTPError:
            raise ClientError("UNEXPECTED_RESPONSE") from None
        media = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media != "application/json":
            raise ClientError("UNEXPECTED_RESPONSE")
        try:
            data = strict_json_loads(bytes(body))
        except (ValueError, RecursionError):
            raise ClientError("UNEXPECTED_RESPONSE") from None
        if response.status_code != success:
            raise _backend_error(response, data)
        return response, data


def build_client(settings: UiSettings) -> ApiClient:
    """Single construction point, replaced by tests."""
    return ApiClient(settings)
