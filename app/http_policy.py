"""Safe HTTP errors, request metadata and loopback request protections."""
import logging
from threading import Lock
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

MAX_UPLOAD_BODY = 11 * 1024 * 1024
MAX_JSON_BODY = 16 * 1024
ALLOWED_ORIGINS = {"http://127.0.0.1:8000", "http://localhost:8000"}
MESSAGES = {
    "INVALID_PDF": (400, "Invalid PDF or multipart request."),
    "INVALID_REQUEST": (422, "Invalid request."),
    "LIMIT_EXCEEDED": (413, "Request exceeds an allowed limit."),
    "UNSUPPORTED_MEDIA_TYPE": (415, "Unsupported request content type."),
    "UNUSABLE_PDF": (422, "PDF text is unusable."),
    "UNSUPPORTED_TOPIC": (422, "Topic cannot be supported safely."),
    "CONTEXT_NOT_FOUND": (404, "Context not found or expired."),
    "METHOD_NOT_ALLOWED": (405, "Method not allowed."),
    "BUSY": (429, "Application is busy. Try again later."),
    "INVALID_MODEL_OUTPUT": (502, "Model output could not be accepted."),
    "MODEL_UNAVAILABLE": (503, "Model service is unavailable."),
    "STORE_UNAVAILABLE": (503, "Context storage is unavailable."),
    "UPSTREAM_TIMEOUT": (504, "Model request timed out."),
    "INTERNAL_ERROR": (500, "Internal application error."),
    "NOT_FOUND": (404, "Resource not found."),
    "REQUEST_REJECTED": (400, "Request rejected."),
}

class ApiError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def error_response(code, request_id, headers=None):
    status, message = MESSAGES[code]
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": request_id}},
        status_code=status, headers=headers,
    )


class RequestPolicy:
    """ASGI middleware. Guard before body reads and before multipart parsing.

    Buffers at most 11 MiB of upload payload in application memory; does not
    cap server buffers or native PDF decompression memory. One local upload.
    """
    def __init__(self, app):
        self.app = app
        self.ingestion_slot = Lock()
        self.worker_slot = Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        started = False
        acquired = False

        async def send_safe(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["Cache-Control"] = "no-store"
            await send(message)

        async def reject(code, headers=None):
            await error_response(code, request_id, headers)(scope, receive, send_safe)

        try:
            headers = Headers(scope=scope)
            # Trusted loopback only; server-to-server httpx normally sends no Origin.
            hosts = headers.getlist("host")
            if len(hosts) != 1 or hosts[0].lower().split(":", 1)[0] not in {"localhost", "127.0.0.1"}:
                await reject("REQUEST_REJECTED")
                return
            origins = headers.getlist("origin")
            if origins and (len(origins) != 1 or origins[0] not in ALLOWED_ORIGINS):
                await reject("REQUEST_REJECTED")
                return
            path = scope["path"]
            is_upload = scope["method"] == "POST" and path == "/contexts"
            is_article = scope["method"] == "POST" and path == "/articles"
            if is_upload:
                acquired = self.ingestion_slot.acquire(blocking=False)
                if not acquired:
                    await reject("BUSY", {"Retry-After": "1"})
                    return
                if self.worker_slot.locked():
                    await reject("BUSY", {"Retry-After": "1"})
                    return
                scope["state"]["ingestion_worker_slot"] = self.worker_slot
            if is_upload or is_article:
                limit = MAX_UPLOAD_BODY if is_upload else MAX_JSON_BODY
                malformed = "INVALID_PDF" if is_upload else "INVALID_REQUEST"
                content_types = headers.getlist("content-type")
                media = "multipart/form-data" if is_upload else "application/json"
                if len(content_types) != 1 or content_types[0].split(";", 1)[0].strip().lower() != media:
                    await reject("UNSUPPORTED_MEDIA_TYPE")
                    return
                lengths = headers.getlist("content-length")
                if lengths:
                    value = lengths[0]
                    if len(lengths) != 1 or not value.isascii() or not value.isdecimal() or len(value) > 20:
                        await reject(malformed)
                        return
                    if int(value) > limit:
                        await reject("LIMIT_EXCEEDED")
                        return
                chunks = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return  # nothing parsed or stored
                    part = message.get("body", b"")
                    if len(chunks) + len(part) > limit:
                        await reject("LIMIT_EXCEEDED")
                        return
                    chunks.extend(part)
                    if not message.get("more_body", False):
                        break
                if lengths and int(lengths[0]) != len(chunks):
                    await reject(malformed)
                    return
                body = bytes(chunks)
                del chunks
                delivered = False

                async def replay():
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": body, "more_body": False}
                    return await receive()

                await self.app(scope, replay, send_safe)
            else:
                await self.app(scope, receive, send_safe)
        except Exception as exc:
            # No exception strings, payloads, filenames or provider details in logs.
            logging.getLogger(__name__).error("request_failed id=%s type=%s", request_id, type(exc).__name__)
            if started:
                raise
            await reject("INTERNAL_ERROR")
        finally:
            if acquired:
                self.ingestion_slot.release()
